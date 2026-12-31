UV ?= $(if $(wildcard .venv/bin/uv),.venv/bin/uv,uv)
RUN = $(UV) run --locked --inexact --no-editable --extra server

.PHONY: help demo check smoke build trace

help:
	@echo "make demo   Run the in-memory SDK example"
	@echo "make check  Run lint, format checks and offline tests"
	@echo "make smoke  Test a running sidecar against a local test worker"
	@echo "make build  Build the Python wheel and source distribution"
	@echo "make trace  Fetch or verify Qwen Trace A and replay it locally"

demo:
	$(RUN) kvcue demo

check:
	$(RUN) ruff format --check src tests examples benchmarks tools
	$(RUN) ruff check src tests examples benchmarks tools
	$(RUN) pytest -q

smoke:
	$(RUN) python tools/smoke_service.py

build:
	$(UV) build

trace:
	python3 benchmarks/fetch_qwen_trace.py
	python3 benchmarks/study_trace.py $(ARGS)
