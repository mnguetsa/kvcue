UV ?= $(if $(wildcard .venv/bin/uv),.venv/bin/uv,uv)
UV_RUN = $(UV) run --locked --no-editable
export PYTHONPATH := $(CURDIR)/src

.PHONY: help setup-blis setup-shared setup-transfer setup-policy baseline shared prefetch hint-study routing-study transfer-study capacity-study prefix-study policy-study report diagnose-ttft test test-core check
help:
	@echo 'See docs/runbook.md for setup, examples, and troubleshooting.'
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

FORMAT ?= text
baseline:
	@python3 -m kvcue.cli --format $(FORMAT) $(ARGS)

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
