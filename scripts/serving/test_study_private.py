"""Exercise the private-cache study with virtual time and two in-memory workers."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import report_private as report
import study_private as study

A, B = "101", "202"


class Clock:
    """Let every replay coroutine register its deadline, then advance in arrival order."""

    now = 0.0

    def __init__(self):
        self.pending = []

    async def sleep(self, delay):
        loop = asyncio.get_running_loop()
        ready = loop.create_future()
        if not self.pending:
            loop.call_soon(self.advance)
        self.pending.append((self.now + delay, ready))
        await ready

    def advance(self):
        self.pending.sort(key=lambda pair: pair[0])
        self.now, ready = self.pending.pop(0)
        ready.set_result(None)
        if self.pending:
            asyncio.get_running_loop().call_soon(self.advance)


class Workers:
    """A is under pressure. B has one waiting request only in the two-sided case."""

    def __init__(self, both):
        self.both = both
        self.calls = []
        self.ready = set()

    def clients(self, shared):
        assert not shared
        return self, []

    def metrics(self, shared):
        return {
            worker: {
                "vllm:num_requests_waiting": int(worker == A or self.both),
                "vllm:num_requests_running": 2,
            }
            for worker in (A, B)
        }

    def generate(self, model, ids, scope, output, worker=None):
        assert model == study.MODEL and scope == ""
        self.calls.append((worker, output, tuple(ids)))
        prefix = tuple(ids[: study.PREFIX])
        cached = study.PREFIX if worker is None and prefix in self.ready else 0
        if worker == B and output == 1:
            self.ready.add(prefix)
        return dict(
            worker=worker or B,
            prompt_verified=True,
            cached_tokens=cached,
            output_tokens=output,
            ttft_ms=10 if cached else 20,
            ttft_source="completion_token_ids",
        )


@pytest.fixture
def execute(monkeypatch, tmp_path):
    async def inline(pool, fn, *args):
        return fn(*args)

    async def wait_for_stop(stop, timeout):
        # Hold the initial metrics sample so late adaptive hints see a stale observation.
        return await stop

    def run(arm, scenario="uneven"):
        clock = Clock()
        api = Workers(scenario == "both")
        monkeypatch.setattr(study, "Endpoints", lambda: api)
        monkeypatch.setattr(
            study, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda _: None)
        )
        monkeypatch.setattr(
            study,
            "asyncio",
            SimpleNamespace(
                run=asyncio.run,
                gather=asyncio.gather,
                Event=asyncio.Event,
                create_task=asyncio.create_task,
                sleep=clock.sleep,
                get_running_loop=lambda: SimpleNamespace(run_in_executor=inline),
                to_thread=lambda fn, *args: inline(None, fn, *args),
                wait_for=wait_for_stop,
            ),
        )
        folder = tmp_path / arm
        arms = study.ARMS + study.INTENT_ARMS
        study.execute(folder, scenario, 67, arm, 1000 + arms.index(arm), 14, 20)
        return json.loads((folder / "run.json").read_text()), api.calls

    return run


def test_scheduling_comparison_preserves_arrivals_and_isolates_hint_work(execute):
    schedules = []
    for arm in study.INTENT_ARMS:
        run, calls = execute(arm)
        schedules.append([(r["scheduled_ms"], r["group"], r["client"]) for r in run["demand"]])
        assert all((worker is None) == (arm == "dynamo") for worker, n, _ in calls if n == 4)
        if arm != "dynamo":
            assert all(r["worker"] == run["workers"][r["selected"]] for r in run["demand"])
        if arm in ("dynamo", "reactive"):
            assert run["hints"] == []
        else:
            assert len(run["hints"]) == 12
            assert all(r["index"] % 7 != 6 for r in run["hints"])
            if arm == "intent":
                assert {r["decision"] for r in run["hints"]} == {"reserve"}
        if arm != "selective":
            assert sum(n == 1 for _, n, _ in calls) == study.GROUPS
    assert all(s == schedules[0] for s in schedules)


@pytest.mark.parametrize("scenario", ["uneven", "both"])
def test_same_demand_and_pressure_with_distinct_cache_namespaces(execute, tmp_path, scenario):
    schedules = []
    prompts = []
    for arm in study.ARMS:
        run, calls = execute(arm, scenario)
        assert all(ids[0] == run["namespace"] for _, _, ids in calls)
        assert sum(w == A and n == 1 for w, n, _ in calls) == study.GROUPS
        assert sum(w is None and n == 4 for w, n, _ in calls) == 14
        assert [r["worker"] for r in run["pressure"]] == [A] * 8 + [B] * (
            8 if scenario == "both" else 0
        )
        schedules.append([(r["scheduled_ms"], r["group"], r["client"]) for r in run["demand"]])
        prompts.append([(w, n, ids[1:]) for w, n, ids in calls if n != 1])
        offered = [r["index"] for r in run["hints"]]
        assert offered == ([] if arm == "off" else [i for i in range(14) if i % 7 != 6])
        decisions = [r["decision"] for r in run["hints"]]
        sent = decisions.count("dispatch")
        assert sum(w == B and n == 1 for w, n, _ in calls) == sent
        if arm == "always":
            assert sent == 12
        if arm == "adaptive":
            assert decisions[0] == ("busy" if scenario == "both" else "dispatch")
            assert decisions[-1] == "stale"
            assert sent == (0 if scenario == "both" else 7)

    assert schedules[0] == schedules[1] == schedules[2]
    assert prompts[0] == prompts[1] == prompts[2]
    report.main(tmp_path)
    data = json.loads((tmp_path / "summary.json").read_text())
    off, always, adaptive = data["groups"]
    assert off["held_out"] == always["held_out"] == adaptive["held_out"] == 2
    assert always["timely_same_worker_hit"] == 12
    assert always["targets"]["B"] == {"demand": 14, "slowest_five": 5}
    assert always["within_150_ms"] == 14
    assert always["demand_prefill"] == off["demand_prefill"] - 12 * study.PREFIX
    assert always["total_prefill"] == off["total_prefill"] + 12
    assert len(data["pairs"]) == 2
    assert "Scheduled p95" in (tmp_path / "report.md").read_text()


def test_report_keeps_queue_and_latency_evidence_separate(execute):
    run, _ = execute("always")
    run["metrics"][A] = {
        "vllm:request_success_total": 8,
        "vllm:request_queue_time_seconds_sum": 0.4,
    }
    # The largest lag and highest TTFT are on different requests.
    run["demand"][0].update(submitted_ms=335, finished_ms=350)
    run["hints"][1]["finished_ms"] = run["demand"][1]["submitted_ms"] + 1
    run["demand"][2]["worker"] = A
    result = report.summarize(run)
    assert result["lag_p95_ms"] == pytest.approx(35)
    assert result["scheduled_p95_ms"] == pytest.approx(45)
    assert result["held_out_p95_ms"] == result["p95_ms"] == 20
    assert result["timely"] == 11 and result["timely_same_worker_hit"] == 10
    assert result["workers"]["A"]["queue_ms_per_success"] == 50
    assert result["workers"]["B"]["queue_ms_per_success"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"index": 1},
        {"prompt_verified": False},
        {"worker": "unknown"},
        {"cached_tokens": 4096},
        {"ttft_ms": float("nan")},
    ],
)
def test_reject_invalid_measurement(execute, change):
    run, _ = execute("off")
    run["demand"][0].update(change)
    with pytest.raises(ValueError):
        report.summarize(run)


def test_reject_unmatched_pair_before_writing_summary(execute, tmp_path):
    execute("off")
    run, _ = execute("adaptive")
    run["pressure"][0]["scheduled_ms"] += 1
    (tmp_path / "adaptive/run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="unmatched"):
        report.main(tmp_path)
    assert not (tmp_path / "summary.json").exists()


def test_reject_modified_timing_before_writing_summary(execute, tmp_path):
    run, _ = execute("always")
    run["demand"][0]["ttft_ms"] += 1
    (tmp_path / "always/run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="mismatched saved evidence"):
        report.main(tmp_path)


def test_reject_existing_prefix_at_start_of_run(execute, tmp_path):
    execute("off")
    path = tmp_path / "off/prime.json"
    primes = json.loads(path.read_text())
    primes[0]["cached_tokens"] = 16
    path.write_text(json.dumps(primes))
    with pytest.raises(ValueError, match="dirty or unverified prime"):
        report.main(tmp_path)
