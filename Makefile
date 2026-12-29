UV ?= $(if $(wildcard .venv/bin/uv),.venv/bin/uv,uv)
RUN = $(UV) run --locked --no-editable
export PYTHONPATH := $(CURDIR)/src

.PHONY: help setup-blis baseline test test-core check
help:
	@echo 'See docs/runbook.md for setup, examples, and troubleshooting.'
	@echo 'make setup-blis Build the pinned external BLIS executable'
	@echo 'make baseline   Run variant A. Optional ARGS="--out runs/example"'
	@echo 'make test       Run all tests, including BLIS integration'
	@echo 'make test-core  Run unit tests without the simulator'
	@echo 'make check      Check formatting, lint, and run tests'

setup-blis:
	python3 scripts/build_blis.py

baseline:
	python3 -m kvcue.cli $(ARGS)

test:
	$(RUN) pytest -q

test-core:
	$(RUN) pytest -q tests/unit

check:
	$(RUN) ruff format --check src tests scripts
	$(RUN) ruff check src tests scripts
	$(MAKE) test
