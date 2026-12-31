# Variant A · Local KV cache

Protocol 1 uses a cold start and an open-loop input trace. The driver fixes
arrivals before simulation so slow responses cannot reduce offered traffic.

## Workload and resources

- Default seed 42, 1,000 requests, first arrival at 1 ms. Subsequent gaps
  range uniformly from 10 to 40 ms.
- Each request selects one of 16 prefix groups, each with a 256-token prefix.
  The suffix contains 16–64 tokens and the output length is 4, 8 or 16 tokens.
- [Two simulated replicas](../../configs/blis/scenario.yaml) serve a Llama 3.1 70B
  configuration with tensor parallelism of four on virtual H200s. This is a
  simulator fixture. It does not select the model for CPU or GPU validation.
- Each simulated device has 128 MiB of KV budget. BLIS reports 203 usable
  16-token blocks per worker. The [router](../../configs/blis/load-only.yaml)
  scores active requests without a prefix score.
- Replay supplies a 60-second deadline per request and sets the simulation
  horizon 120 seconds after the last arrival. Verify the outcome counts.

## Reproduce

Follow the [runbook](../runbook.md) for setup and a worked example. Use a fresh directory
for each run to protect past results.

```sh
make baseline ARGS="--requests 1000 --seed 42 --out runs/local"
make baseline ARGS="--trace runs/local/trace.json --out runs/repeat"
cmp runs/local/results.jsonl runs/repeat/results.jsonl
```

Each saved run contains a portable workload in `trace.json`, per-request rows
in `results.jsonl`, `summary.json` and a [readable report](runbook.md#read-the-report)
in `report.md`. The `raw/` folder holds the executed
configuration, BLIS version, native v4 trace, logs, and result. Keep the raw
files with the experiment. Git ignores `runs/` and `.tools/`.

## Capacity check

For a pressure test, copy `configs/blis/` to a new directory, change
`kv_cache_memory_bytes` in the copy to `67108864`, and pass the new directory
with `--config`. Replay the same `trace.json`.

| Simulated KV budget per device | Usable blocks per worker | Completed | Local tokens reused | p95 TTFT | p99 TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 MiB | 203 | 1,000 | 165,280 | 79.989 ms | 89.548 ms |
| 64 MiB | 101 | 1,000 | 92,512 | 100.962 ms | 137.303 ms |

One seed on BLIS v0.26.3 produced these observations. The default run and
its replay had byte-identical normalized request rows and summaries.
This checks replay and sensitivity to capacity. It provides no evidence yet
about the benefit of prefetching.

## Interpretation

KVCue uses nearest-rank percentiles over completed requests. TTFT starts at
request arrival. The engine's scheduling delay measures time until the first
scheduled step. Outcomes include failures and requests still pending when
simulation ends. BLIS may use a different percentile estimator.

Uncached prompt tokens equal prompt length minus local and external hits.
They include new tokens. Measuring redundant computation requires tracking
which missed prefixes were computed earlier. This run does not expose a
direct eviction count. Preemptions are reported separately. See `raw/blis.log`
for modeling assumptions and `raw/result.json` for native measurements.
