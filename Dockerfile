# syntax=docker/dockerfile:1
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .
COPY examples ./examples
RUN useradd --create-home --uid 10001 agentflow && mkdir -p /data && chown agentflow /data
USER agentflow
ENV AGENTFLOW_DB=/data/agentflow.sqlite AGENTFLOW_TRACE_DIR=/data/traces AGENTFLOW_EXAMPLES=/app/examples
EXPOSE 8800
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8800/api/health', timeout=2)"
CMD ["agentflow", "serve", "--host", "0.0.0.0", "--port", "8800"]
