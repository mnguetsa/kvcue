UV ?= $(if $(wildcard .venv/bin/uv),.venv/bin/uv,uv)
UV_RUN = $(UV) run --locked --no-editable
CPU_PYTHON = .tools/validation-env/bin/python
SIM_PYTHON ?= $(if $(wildcard .tools/aisim-env/bin/aisim),.tools/aisim-env/bin/python,python3)
AISIM_DATA_CACHE ?= $(CURDIR)/.tools/aisim-data
export PYTHONPATH := $(CURDIR)/src

.PHONY: help setup-blis setup-shared setup-transfer setup-policy baseline shared prefetch hint-study routing-study transfer-study capacity-study prefix-study policy-study report diagnose-ttft test test-core check setup-hardware test-hardware validate-cpu
.PHONY: setup-serving serving-check serving-plan serving-study serving-report test-serving
.PHONY: mocker-study cpu-cache setup-dynosim dynosim-study
.PHONY: local-hints local-serving-plan local-load private-study private-report
.PHONY: intent-sim intent-study intent-report results help-all
help:
	@echo 'KVCue research     docs/findings.md and docs/runbook.md'
	@echo 'make results       Read the 58 A100 trial summaries offline'
	@echo 'make intent-sim    Compare scheduling policies in a CPU model'
	@echo 'make setup-blis    Build the pinned BLIS simulator'
	@echo 'make baseline      Run a BLIS trace after setup'
	@echo 'make test-core     Run unit tests without BLIS'
	@echo 'make help-all      List every setup, experiment and test command'

results:
	@python3 scripts/results.py

help-all: help
	@echo ''
	@echo 'Worker-local experiments'
	@echo 'make local-hints Compare local cache-aware routing with and without hints in BLIS'
	@echo 'make local-load  Sweep balanced and uneven traffic with local KV in BLIS'
	@echo 'make local-serving-plan Save the worker-local serving comparisons offline'
	@echo 'make private-study  Compare three hint policies on an already running private stack'
	@echo 'make private-report Rebuild the worker-local hardware report offline with RUN=...'
	@echo 'make intent-study Compare scheduling on a running private two-worker stack'
	@echo 'make intent-report Check saved scheduling results offline with RUN=...'
	@echo ''
	@echo 'Component validation and shared-cache serving'
	@echo 'make setup-hardware Install the isolated CPU stack and verify pinned Qwen3 weights'
	@echo 'make test-hardware Check tensor transport and inference using a tiny offline model'
	@echo 'make validate-cpu Time prefix reuse across two Qwen3 CPU processes offline'
	@echo 'make mocker-study Compare Dynamo routers on two simulated workers (Linux)'
	@echo 'make cpu-cache    Check real vLLM and LMCache on CPU (Linux)'
	@echo 'make setup-dynosim Install the AISim engine and cache Qwen configuration'
	@echo 'make dynosim-study Replay schedules across simulated GPU types and replica counts'
	@echo 'make serving-plan Save the matched GPU experiment schedules offline'
	@echo 'make setup-serving Prepare the pinned container and weights on a Linux GPU host'
	@echo 'make serving-check Check the dedicated Docker host and GPU prerequisites'
	@echo 'make serving-study Run the matched Dynamo, vLLM and LMCache arms'
	@echo 'make serving-report Recheck saved GPU results with RUN=runs/serving-study'
	@echo 'make test-serving Exercise the serving adapters and experiment offline'
	@echo ''
	@echo 'BLIS simulations and checks'
	@echo 'make setup-blis Build the pinned external BLIS executable'
	@echo 'make setup-shared Build the separate BLIS binary with storage callbacks'
	@echo 'make setup-transfer Build BLIS with dedicated KV reads'
	@echo 'make setup-policy Build BLIS with write and demand policy callbacks'
	@echo 'make baseline   Run variant A. Optional ARGS="--out runs/example" or FORMAT=json'
	@echo 'make shared     Run variant B. Optional ARGS="--trace runs/example/trace.json"'
	@echo 'make prefetch   Replay client hints with shared KV. Set TRACE=path to change inputs'
	@echo 'make hint-study Compare local and shared preparation across both hint fixtures'
	@echo 'make routing-study Compare routing policies with hints off and on'
	@echo 'make transfer-study Compare routing alone, warm-ups, direct and adaptive reads'
	@echo 'make capacity-study Compare matched policies across shared cache sizes'
	@echo 'make prefix-study Test prefix length, traffic, reuse and signal quality'
	@echo 'make policy-study Test write filtering, prediction budgets and demand decisions'
	@echo 'Use ARGS="--routing cache-aware" with baseline, shared or prefetch for locality.'
	@echo 'make report     Read a saved RUN=runs/example and optionally COMPARE=runs/other'
	@echo 'make diagnose-ttft  Replay TTFT controls. Optional ARGS="--seeds 42 43"'
	@echo 'make test       Run all tests, including BLIS integration'
	@echo 'make test-core  Run unit tests without the simulator'
	@echo 'make check      Check formatting, lint, and run tests'

setup-blis:
	python3 scripts/build_blis.py

setup-shared:
	python3 scripts/build_blis.py --shared

setup-transfer:
	python3 scripts/build_blis.py --transfer

setup-policy:
	python3 scripts/build_blis.py --policy

setup-hardware:
	@test -x $(CPU_PYTHON) || $(UV) venv --python 3.13 .tools/validation-env
	$(UV) pip install --no-cache --torch-backend cpu --python $(CPU_PYTHON) -r requirements/hardware.txt
	HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=180 $(CPU_PYTHON) scripts/validate_cpu.py --download

test-hardware:
	HF_HUB_OFFLINE=1 $(CPU_PYTHON) scripts/check_cpu_validation.py

validate-cpu:
	HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false $(CPU_PYTHON) scripts/validate_cpu.py $(ARGS)

mocker-study:
	python3 scripts/serving/mocker.py $(ARGS)

cpu-cache:
	python3 scripts/serving/cpu_cache.py --out "$(if $(RUN),$(RUN),runs/cpu-cache)" $(ARGS)

setup-dynosim:
	@test -x .tools/aisim-env/bin/python || $(UV) venv --python 3.13 .tools/aisim-env
	$(UV) pip install --no-cache --python .tools/aisim-env/bin/python --find-links https://pypi.nvidia.com/aisim/ aisim==0.15.0
	AISIM_DATA_CACHE="$(AISIM_DATA_CACHE)" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .tools/aisim-env/bin/aisim data fetch --category model-config --model Qwen/Qwen3-0.6B

dynosim-study:
	AISIM_DATA_CACHE="$(AISIM_DATA_CACHE)" $(SIM_PYTHON) scripts/serving/dynosim.py $(ARGS)

setup-serving:
	python3 scripts/serving/stack.py prepare

serving-check:
	python3 scripts/serving/stack.py check

serving-plan:
	python3 scripts/serving/study.py --plan-only $(ARGS)

serving-study:
	python3 scripts/serving/study.py $(ARGS)

serving-report:
	python3 scripts/serving/study.py --summarize "$(if $(RUN),$(RUN),runs/serving-study)"

test-serving:
	$(UV_RUN) pytest -q scripts/serving/test_*.py tests/unit/test_serving*.py tests/integration/test_serving.py

FORMAT ?= text
baseline:
	@python3 -m kvcue.cli --format $(FORMAT) $(ARGS)

local-hints:
	@python3 scripts/study_local_hints.py $(ARGS)

local-load:
	@python3 scripts/study_local_load.py $(ARGS)

local-serving-plan:
	@python3 scripts/plan_local_serving.py $(ARGS)

private-study:
	@python3 scripts/serving/study_private.py $(ARGS)

private-report:
	@python3 scripts/serving/report_private.py "$(if $(RUN),$(RUN),runs/a100-private/measurements)"

intent-sim:
	@python3 scripts/serving/simulate_intent.py $(ARGS)

intent-study:
	@python3 scripts/serving/study_private.py --intent --quick --out "$(if $(RUN),$(RUN),runs/a100-intent/measurements)" $(ARGS)

intent-report:
	@python3 scripts/serving/report_intent.py "$(if $(RUN),$(RUN),runs/a100-intent/measurements)"

shared:
	@python3 -m kvcue.cli --shared --format $(FORMAT) $(ARGS)

prefetch:
	@python3 -m kvcue.cli --shared --prefetch $(if $(TRACE),--trace "$(TRACE)") --format $(FORMAT) $(ARGS)

hint-study:
	@python3 scripts/study_hints.py $(ARGS)

routing-study:
	@python3 scripts/study_routing.py $(ARGS)

transfer-study:
	@python3 scripts/study_transfers.py $(ARGS)

capacity-study:
	@python3 scripts/study_capacity.py $(ARGS)

prefix-study:
	@python3 scripts/study_prefixes.py $(ARGS)

policy-study:
	@python3 scripts/study_policies.py $(ARGS)

report:
	@python3 -m kvcue.report $(if $(RUN),"$(RUN)") $(if $(COMPARE),--compare "$(COMPARE)")

diagnose-ttft:
	@python3 scripts/diagnose_ttft.py $(ARGS)

test:
	$(UV_RUN) pytest -q

test-core:
	$(UV_RUN) pytest -q tests/unit

check:
	$(UV_RUN) ruff format --check src tests scripts
	$(UV_RUN) ruff check src tests scripts
	$(MAKE) test
