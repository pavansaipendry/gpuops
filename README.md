# gpuops

A remote MCP server that lets an agent run the whole loop of an ML training job: launch it, watch it, catch it going wrong, explain why, and recover it from a good checkpoint, without spending money it was not allowed to spend.

It is built against the current MCP spec (revision 2026-07-28: stateless, Multi Round-Trip Requests, tasks as an extension) with the official Python SDK v2.

## The loop it is built for

1. You ask the agent to train a model with a budget.
2. gpuops estimates the cost and, past your threshold, pauses for your approval.
3. The run starts as a long-running task. Logs and metrics stream as MCP resources.
4. A fault blows up the loss. The detector flags it, a small fine-tuned model explains it, and the agent rolls back to the last healthy checkpoint with a lower learning rate.
5. The run finishes under budget.

The end goal: the diagnosis model in step 4 is trained by gpuops itself, through this same loop.

## Status

| Phase | What | State |
|---|---|---|
| 0. Skeleton | MCP server on stdio, Postgres, checkpoint store, tiny GPT job, launch / get / list / cancel | Done |
| 1. See and recover | Metric ingest, log and metric resources with cursors, `subscriptions/listen`, checkpoints with lineage, fault injector, deterministic detector, `rollback_run` | Done, except multi-pod `gloo` runs and the hung-rank fault |
| 2. Real infra | Stateless HTTP with 2 replicas, OAuth scopes, budget ledger, `estimate_cost`, approval via MRTR, tasks extension, Kueue quotas | Next |
| 3. Train the diagnostician | Labelled fault windows, QLoRA on a 3B model, served on Ollama, `diagnose_run` | Planned |
| 4. Real GPU | Cloud GPU backend with TTLs and auto-cancel | Planned |
| 5. Prove it | Agent scenarios, traces and dashboards, numbers in this README | Planned |

The full plan, with the reasoning behind each choice, is in [docs/roadmap.md](docs/roadmap.md).

What Phase 1 proves today, in `tests/test_e2e.py`: a real PyTorch run is launched through MCP with an injected learning-rate spike at step 80. `detect_anomalies` reports a loss divergence right after the spike and names the checkpoint from step 75 as the last healthy one. `rollback_run` with `{"lr": 0.001}` starts a child run from that checkpoint, which resumes at step 76 and finishes with a lower loss than the parent. A second server instance pointed at the same database then reports the same state, because nothing lives in process memory.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
make install          # CPU PyTorch plus gpuops with dev extras
make test             # about a minute: unit tests plus real training runs
```

Use it from Claude Code:

```bash
claude mcp add gpuops -- gpuops serve
```

or from any MCP client config:

```json
{
  "mcpServers": {
    "gpuops": { "command": "gpuops", "args": ["serve"] }
  }
}
```

Then ask something like: *"Launch a run called spike-test with an lr_spike fault at step 80, wait for it to finish, find out what went wrong and recover it."*

By default gpuops keeps its state in `.gpuops/` (SQLite, local checkpoints) and runs jobs as local processes, so nothing else is needed. `make up` starts Postgres and an S3-compatible store when you want the shared setup.

## MCP surface

**Tools.** Every tool returns a typed result with an `outputSchema`, and carries annotations (`readOnlyHint` on reads, `destructiveHint` on cancel).

| Tool | What it does |
|---|---|
| `launch_run` | Start a training run. Optional `fault` injects a failure on purpose. |
| `get_run` | Status refreshed from the backend, latest step and loss. |
| `list_runs` | Recent runs, filterable by status. |
| `cancel_run` | SIGTERM to the job, which saves a checkpoint on the way out. |
| `query_metrics` | Step-indexed series, paged. NaN and Inf come back as strings. |
| `detect_anomalies` | NaN/Inf, loss spikes and divergence, gradient spikes, throughput drops, stalls, plus the last healthy checkpoint. |
| `rollback_run` | Child run from a healthy checkpoint with changed hyperparameters. The parent is never modified. |

**Resources.**

| URI | Contents |
|---|---|
| `run://{run_id}/logs{?since,limit}` | Job output, paged by line, so a huge log never lands in the context window |
| `run://{run_id}/metrics/{key}{?since}` | One metric series |
| `run://{run_id}/config` | Hyperparameters, injected fault, parent and resume checkpoint |
| `run://{run_id}/checkpoints` | Checkpoint manifest (step, loss, sha256) and lineage |
| `cluster://queue` | Queued and running runs |

Metric resources can be watched with `subscriptions/listen`; the server pushes `resources/updated` whenever the job reports new points.

**Prompts.** `triage-run` walks an agent through status, detection, cause and a proposed recovery, and asks before rolling back.

## Fault injection

Every faulted run carries a ground-truth label, which is what makes the detector testable and what will produce labelled training data for the diagnosis model in Phase 3.

| Kind | What happens at `at_step` |
|---|---|
| `lr_spike` | Learning rate multiplied by `factor` from then on |
| `nan` | Loss pushed past float range, like an fp16 overflow without a loss scaler |
| `stall` | Data loader hangs for `seconds` |
| `oom` | Process dies with an out-of-memory error |
| `bad_shard` | Random tokens for `duration_steps` steps |
| `preemption` | SIGTERM, like a reclaimed spot instance; the job checkpoints and exits 143 |

## Architecture

```mermaid
flowchart LR
    agent[Agent / MCP client] -- "tools, resources, listen" --> server[gpuops MCP server]
    server -- "runs, metrics, checkpoints" --> db[(Postgres or SQLite)]
    server -- "submit / status / logs / cancel" --> backend{{Backend}}
    backend --> local[Local processes]
    backend --> k8s[Kubernetes Jobs + Kueue]
    job[Training job] -- "metrics, checkpoint manifests (per-run token)" --> ingest[Ingest API]
    ingest --> db
    ingest -- "resources/updated" --> server
    job -- "checkpoint files" --> store[(Local disk or S3 / MinIO)]
```

```
src/gpuops/
  server.py      MCP tools, resources and prompts (thin adapter)
  service.py     launch, reconcile, detect, rollback: all the logic, no MCP types
  store.py       runs, metrics, checkpoints
  db.py          one SQL layer for SQLite and Postgres
  detect.py      deterministic anomaly detection
  ingest.py      HTTP API the jobs report to
  backends/      local subprocesses and Kubernetes Jobs behind one interface
  job/           the char-level GPT training job and its fault injector
```

Design choices worth calling out:

- **No in-memory state.** Runs, metrics and checkpoints live in the database; run status is reconciled from the backend on every read. Any replica can answer any request, which is what the stateless 2026-07-28 transport wants.
- **Jobs never hold database credentials.** They report through the ingest API with a per-run HMAC token that can write to their own run and nothing else. Checkpoint URIs outside the run's own prefix are rejected.
- **Detection is statistics, diagnosis is the model.** Rolling median and MAD z-scores, NaN checks, throughput and stall checks. Cheap, explainable and unit-tested. The language model only explains what the detector found.
- **Rollback never mutates a run.** It starts a child from a checkpoint, linked by lineage, so every recovery is auditable. Architecture fields cannot change on rollback because the checkpoint fixes them.
- **The agent never touches the cluster.** gpuops uses its own ServiceAccount, limited to managing Jobs in one namespace (`deploy/k8s/gpuops.yaml`). Job pods do not mount a service account token.
- **Sampling and logging are not used.** Both are deprecated in 2026-07-28. Logs go to stderr and, from Phase 5, OpenTelemetry.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `GPUOPS_DATABASE_URL` | `sqlite:///.gpuops/gpuops.db` | or `postgresql://...` |
| `GPUOPS_BACKEND` | `local` | `local` or `kubernetes` |
| `GPUOPS_ARTIFACT_ROOT` | `.gpuops/artifacts` | path, `file://` or `s3://bucket/prefix` |
| `GPUOPS_INGEST_URL` | `http://127.0.0.1:8765` | how jobs reach the ingest API |
| `GPUOPS_INGEST_HOST` / `GPUOPS_INGEST_PORT` | `127.0.0.1` / `8765` | where stdio mode serves ingest |
| `GPUOPS_INGEST_SECRET` | random per process | set it when more than one replica runs |
| `GPUOPS_K8S_NAMESPACE` | `gpuops-jobs` | |
| `GPUOPS_K8S_IMAGE` | `gpuops-job:dev` | job image |
| `GPUOPS_K8S_QUEUE` | unset | Kueue LocalQueue; Jobs start suspended until admitted |
| `GPUOPS_K8S_JOB_SECRET` | unset | Secret exposed to job pods as env vars (S3 credentials) |
| `GPUOPS_STALL_SECONDS` | `120` | silence before a running job counts as stalled |

In HTTP mode (`gpuops serve --transport http`) the ingest API is served on the same port as `/mcp`.

## Running on Kubernetes (k3d)

```bash
make cluster                     # k3d cluster, namespace, RBAC
make image                       # build the CPU job image and import it
kubectl apply -f deploy/k8s/kueue.yaml   # optional, after installing Kueue
export GPUOPS_BACKEND=kubernetes
export GPUOPS_INGEST_URL=http://host.k3d.internal:8765 GPUOPS_INGEST_HOST=0.0.0.0
gpuops serve
```

Job pods need a shared checkpoint store, so use `make up` and an `s3://` artifact root with `GPUOPS_K8S_JOB_SECRET` holding the credentials.

## Known limits

- The HTTP transport has no auth until Phase 2. Keep it on localhost.
- The Kubernetes backend is tested against fake API objects. Running it against a live k3d cluster is a manual step for now.
- Multi-pod `gloo` runs and the hung-rank fault are not built yet.
- Kubernetes logs are read whole and then paged; fine for small jobs, to be replaced by archived logs in object storage.

## Cost

The whole plan is designed to run on about $2.40 of rented GPU time (a $5 minimum deposit) plus about $26 of API credit. Phases 0 to 2 cost nothing: everything runs on a laptop. No GPU gets rented before Phase 4, and only after the budget ledger from Phase 2 exists.

## License

MIT
