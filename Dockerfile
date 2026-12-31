FROM python:3.12-slim-trixie AS build
WORKDIR /app
RUN pip install --no-cache-dir uv==0.14.0
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable --extra server --no-cache

FROM python:3.12-slim-trixie
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
USER 65532:65532
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=4s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/healthz',timeout=2).close()"]
ENTRYPOINT ["kvcue"]
CMD ["serve", "--config", "/etc/kvcue/config.toml", "--host", "0.0.0.0"]
