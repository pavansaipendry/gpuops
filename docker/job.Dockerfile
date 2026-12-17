# Image for the built-in training job (CPU PyTorch).
#   docker build -f docker/job.Dockerfile -t gpuops-job:dev .
#   k3d image import gpuops-job:dev -c gpuops
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[s3]" && useradd --uid 10001 --create-home trainer
USER 10001
ENTRYPOINT []
