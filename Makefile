UV ?= $(if $(wildcard .venv/bin/uv),.venv/bin/uv,uv)
UV_RUN = $(UV) run --locked --no-editable
export PYTHONPATH := $(CURDIR)/src

.PHONY: help setup-blis baseline report test test-core check
help:
	@echo 'See docs/runbook.md for setup, examples, and troubleshooting.'
	@echo 'make setup-blis Build the pinned external BLIS executable'
	@echo 'make baseline   Run variant A. Optional ARGS="--out runs/example" or FORMAT=json'
	@echo 'make report     Read a saved RUN=runs/example and optionally COMPARE=runs/other'
	@echo 'make test       Run all tests, including BLIS integration'
	@echo 'make test-core  Run unit tests without the simulator'
	@echo 'make check      Check formatting, lint, and run tests'

setup-blis:
	python3 scripts/build_blis.py

FORMAT ?= text
baseline:
	@python3 -m kvcue.cli --format $(FORMAT) $(ARGS)

report:
	@python3 -m kvcue.report $(if $(RUN),"$(RUN)") $(if $(COMPARE),--compare "$(COMPARE)")

test:
	$(UV_RUN) pytest -q

test-core:
	$(UV_RUN) pytest -q tests/unit

check:
	$(UV_RUN) ruff format --check src tests scripts
	$(UV_RUN) ruff check src tests scripts
	$(MAKE) test
