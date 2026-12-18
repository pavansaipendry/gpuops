# The gpuops MCP server. With the local backend the replicas also run the training jobs, so
# the image carries CPU PyTorch; for the kubernetes or modal backends build with TORCH=none.
#   docker build -f docker/server.Dockerfile -t gpuops-server:dev .
#   docker build -f docker/server.Dockerfile --build-arg TORCH=none -t gpuops-server:slim .
FROM python:3.12-slim
ARG TORCH=cpu
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN if [ "$TORCH" != "none" ]; then pip install torch --index-url "$TORCH_INDEX_URL"; fi
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[postgres,s3,otel]" && useradd --uid 10001 --create-home gpuops \
    && mkdir -p /data && chown gpuops /data
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"
ENTRYPOINT ["gpuops"]
CMD ["serve", "--transport", "http", "--host", "0.0.0.0", "--port", "8000", "--allow-insecure"]
