.PHONY: install test test-fast lint format up down cluster image serve serve-http

PY ?= python

install:
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -e ".[dev,postgres,kubernetes,s3]" -e "./reporter[transformers,lightning]"

test:            ## everything, including real training runs (about a minute on a laptop)
	$(PY) -m pytest -q

test-fast:       ## skip the tests that start PyTorch jobs
	$(PY) -m pytest -q -m "not torch"

lint:
	ruff check src tests reporter
	ruff format --check src tests reporter

format:
	ruff format src tests reporter
	ruff check --fix src tests reporter

up:              ## Postgres and an S3-compatible store for checkpoints
	docker compose up -d

down:
	docker compose down

cluster:         ## local k3d cluster with the gpuops namespace and RBAC
	k3d cluster create --config deploy/k3d.yaml
	kubectl apply -f deploy/k8s/gpuops.yaml

image:           ## build the training job image and load it into k3d
	docker build -f docker/job.Dockerfile -t gpuops-job:dev .
	k3d image import gpuops-job:dev -c gpuops

serve:           ## stdio, for Claude Code, Claude Desktop or MCP Inspector
	gpuops serve

serve-http:      ## Streamable HTTP on 127.0.0.1:8000/mcp (no auth yet, keep it on localhost)
	gpuops serve --transport http
