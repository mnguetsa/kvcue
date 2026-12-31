UV ?= $(if $(wildcard .venv/bin/uv),.venv/bin/uv,uv)
RUN = $(UV) run --locked --inexact --no-editable --extra server
DOCS = $(UV) tool run --from zensical==0.1.8 zensical

.PHONY: help demo check smoke build trace docs docs-serve

help:
	@echo "make demo   Run the in-memory SDK example"
	@echo "make check  Run lint, format checks and offline tests"
	@echo "make smoke  Test a running sidecar against a local test worker"
	@echo "make build  Build the Python wheel and source distribution"
	@echo "make trace  Replay Qwen Trace A and report long-history follow-ups"
	@echo "make docs   Build and check the documentation site"
	@echo "make docs-serve  Preview the documentation locally"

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

docs:
	$(DOCS) build --clean --strict
	python3 tools/check_docs.py

docs-serve:
	$(DOCS) serve --dev-addr 127.0.0.1:8080

trace:
ifeq (,$(filter --report-only,$(ARGS)))
	python3 benchmarks/fetch_qwen_trace.py
endif
	python3 benchmarks/study_trace.py $(ARGS)
