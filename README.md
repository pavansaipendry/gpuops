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
| 2. Real infra | Sign-in with OAuth scopes, budget ledger, `estimate_cost`, single-use spend approval via MRTR, time caps, tasks extension, per-team Kueue queues | Done, except a live Kueue check and a load-balanced 2-replica deploy |
| 3. Train the diagnostician | Labelled fault windows, QLoRA on a 3B model, served on Ollama, `diagnose_run` | Next |
| 4. Real GPU | Cloud GPU backend with TTLs and auto-cancel | Planned |
| 5. Prove it | Agent scenarios, traces and dashboards, numbers in this README | Planned |

The full plan, with the reasoning behind each choice, is in [docs/roadmap.md](docs/roadmap.md).

What Phase 1 proves today, in `tests/test_e2e.py`: a real PyTorch run is launched through MCP with an injected learning-rate spike at step 80. `detect_anomalies` reports a loss divergence right after the spike and names the checkpoint from step 75 as the last healthy one. `rollback_run` with `{"lr": 0.001}` starts a child run from that checkpoint, which resumes at step 76 and finishes with a lower loss than the parent. A second server instance pointed at the same database then reports the same state, because nothing lives in process memory.

What Phase 2 proves, in `tests/test_budget.py`, `tests/test_mcp_auth.py`, `tests/test_auth.py` and `tests/test_keycloak.py`:

- A run on a paid machine type asks the user first, with the worst-case cost in the question. Saying no starts nothing.
- An approval works once. Replaying it, moving it to a bigger run or another user, or sending it to a replica without the shared keys is refused.
- Two replicas racing for the last dollars of one budget: exactly one launch wins, on SQLite and on Postgres.
- A hung run is stopped at its time cap and charged no more than the cap. Finished runs are charged their real time, once, even with every replica settling.
- Tokens from a real Keycloak decide what each user sees: a read-only token never even lists `launch_run`, Keycloak only grants `gpu:spend` to users with the role, and one user's runs are invisible to another.
- A client that declares the tasks extension gets `launch_run` back as a task it can poll and cancel, and other users cannot read it.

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
| `estimate_cost` | Expected and worst-case cost of a run on a machine type, and whether it fits your budget. |
| `get_budget` | Your limit, what you have spent and what running jobs are holding. |
| `set_budget` | Admins only: set someone's limit. |

**Resources.**

| URI | Contents |
|---|---|
| `run://{run_id}/logs{?since,limit}` | Job output, paged by line, so a huge log never lands in the context window |
| `run://{run_id}/metrics/{key}{?since}` | One metric series |
| `run://{run_id}/config` | Hyperparameters, injected fault, parent and resume checkpoint |
| `run://{run_id}/checkpoints` | Checkpoint manifest (step, loss, sha256) and lineage |
| `cluster://queue` | Queued and running runs |
| `cluster://resource-classes` | Machine types, their prices, and which ones this server can run |

Metric resources can be watched with `subscriptions/listen`; the server pushes `resources/updated` whenever the job reports new points.

**Prompts.** `triage-run` walks an agent through status, detection, cause and a proposed recovery, and asks before rolling back.

**Tasks.** Clients that declare the `io.modelcontextprotocol/tasks` extension get `launch_run` and `rollback_run` back as tasks (`tasks/get`, `tasks/cancel`, `tasks/update`). Task ids are random, stored in the database so any replica can answer, tied to the user who made them, and kept for 7 days. Clients that do not declare it get the plain result, as before.

## Money and sign-in

Over stdio there is one user, the person at the terminal, and they can do everything. Over HTTP, gpuops is an OAuth 2.1 resource server: it never issues tokens, it checks the signature, issuer, audience and expiry of tokens from your identity provider, and maps their scopes to tools.

| Scope | Allows |
|---|---|
| `runs:read` | Reading your runs, metrics, logs, estimates and budget |
| `runs:write` | Launching, cancelling and rolling back your runs |
| `gpu:spend` | Launching on a machine type that costs money |
| `admin` | All of the above on everyone's runs, and setting budgets |

Tools a token cannot use are left out of `tools/list` and refused if called anyway. Someone else's run reads as "not found", so run ids cannot be probed. The caller's team (a `team` claim, or their first group) labels their Jobs and picks their Kueue queue.

Spending is guarded in layers, and none of them trusts the agent:

1. **Estimate.** Cost is predicted from the model size and steps (6 x parameters x tokens) and the machine type's price. Every run gets a time cap of twice the estimate plus 5 minutes, and its worst-case cost is the price times that cap.
2. **Budget.** Launching reserves the worst-case cost against your budget in the same database transaction that creates the run. Over budget means no launch, whatever anyone approved.
3. **Approval.** Above `GPUOPS_APPROVAL_USD` the user is asked, through an MRTR elicitation, with the expected and worst-case cost. The approval is sealed into the request state, bound to the user, the tool and its exact arguments, and recorded the first time it is used so it cannot be replayed. The approval is not a tool argument, so the model cannot fill it in.
4. **Time cap.** A background sweeper on every replica stops runs at their cap. On Kubernetes the cap is also set as `activeDeadlineSeconds`, so it holds even if every gpuops replica is down.
5. **Settlement.** When a run ends, the hold is released and the real wall-clock cost is charged, once.

Prices come from a price book. The built-in one has a free `cpu` class and an example `gpu-small` at a placeholder price; set `GPUOPS_PRICE_BOOK` to a JSON list with your provider's real numbers before trusting any estimate.

To try sign-in locally:

```bash
docker compose --profile auth up -d keycloak        # realm with dev-only users alice, bob and root
export GPUOPS_AUTH_ISSUER=http://127.0.0.1:8081/realms/gpuops
export GPUOPS_STATE_KEYS=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
gpuops serve --transport http
```

`alice` (team vision) holds the `gpu-spender` role, `bob` (team nlp) does not, and `root` is an admin. MCP clients sign in through the `gpuops-mcp` client with PKCE; `gpuops-dev` allows the password grant for local testing only. Without `GPUOPS_AUTH_ISSUER`, HTTP refuses to listen on anything but localhost unless you pass `--allow-insecure`.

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
    idp[Keycloak or any OAuth server] -. "signed tokens" .-> agent
    server -. "checks tokens against JWKS" .-> idp
```

```
src/gpuops/
  server.py      MCP tools, resources and prompts (thin adapter)
  service.py     launch, reconcile, detect, rollback: all the logic, no MCP types
  budget.py      price book, estimates, the budget ledger
  auth.py        token verification and who-may-do-what
  guards.py      scope checks and single-use approvals (server middleware)
  tasks.py       the tasks extension
  store.py       runs, metrics, checkpoints
  db.py          one SQL layer for SQLite and Postgres
  detect.py      deterministic anomaly detection
  ingest.py      HTTP API the jobs report to
  backends/      local subprocesses and Kubernetes Jobs behind one interface
  job/           the char-level GPT training job and its fault injector
```

Design choices worth calling out:

- **No in-memory state.** Runs, metrics, checkpoints, budgets, tasks and used approvals live in the database; run status is reconciled from the backend on every read. Any replica can answer any request, which is what the stateless 2026-07-28 transport wants. Replicas share `GPUOPS_STATE_KEYS` so an approval asked by one can be finished on another.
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
| `GPUOPS_K8S_QUEUE` | unset | Kueue LocalQueue; `{team}` is replaced by the caller's team. Jobs start suspended until admitted |
| `GPUOPS_K8S_JOB_SECRET` | unset | Secret exposed to job pods as env vars (S3 credentials) |
| `GPUOPS_STALL_SECONDS` | `120` | silence before a running job counts as stalled |
| `GPUOPS_AUTH_ISSUER` | unset | turns on sign-in for HTTP, e.g. `https://sso.example.com/realms/gpuops` |
| `GPUOPS_AUTH_AUDIENCE` | `gpuops` | the `aud` tokens must carry |
| `GPUOPS_AUTH_JWKS_URL` | Keycloak's path under the issuer | where the signing keys are |
| `GPUOPS_PUBLIC_URL` | `http://127.0.0.1:8000/mcp` | this server's address, advertised to clients |
| `GPUOPS_STATE_KEYS` | random per process | comma-separated, 32+ characters each; the first seals, all unseal. Set it when more than one replica runs |
| `GPUOPS_PRICE_BOOK` | built-in | JSON list of machine types and prices |
| `GPUOPS_DEFAULT_BUDGET_USD` | `5` | each user's limit until an admin sets one |
| `GPUOPS_APPROVAL_USD` | `0` | worst-case cost above which the user is asked; 0 asks for every paid run |
| `GPUOPS_SWEEP_SECONDS` | `15` | how often each replica checks time caps and settles costs |

In HTTP mode (`gpuops serve --transport http`) the ingest API is served on the same port as `/mcp`.

## Running on Kubernetes (k3d)

```bash
make cluster                     # k3d cluster, namespace, RBAC
make image                       # build the CPU job image and import it
kubectl apply -f deploy/k8s/kueue.yaml   # optional, after installing Kueue
# or per-team queues that borrow from each other: deploy/k8s/kueue-teams.yaml with GPUOPS_K8S_QUEUE='gpuops-{team}' 
export GPUOPS_BACKEND=kubernetes
export GPUOPS_INGEST_URL=http://host.k3d.internal:8765 GPUOPS_INGEST_HOST=0.0.0.0
gpuops serve
```

Job pods need a shared checkpoint store, so use `make up` and an `s3://` artifact root with `GPUOPS_K8S_JOB_SECRET` holding the credentials.

## Known limits

- The Kubernetes backend, the per-team Kueue queues and GPU requests are tested against fake API objects, not a live cluster yet.
- Two replicas are tested sharing one database and keys, in one process. A real two-container deploy behind a load balancer comes with Phase 5.
- The ledger charges by wall-clock time at the price book's rate. It does not read your provider's bill, so the price book has to be right.
- `tasks/update` accepts and ignores input, because a run never waits for input once it has started.
- Multi-pod `gloo` runs and the hung-rank fault are not built yet.
- Kubernetes logs are read whole and then paged; fine for small jobs, to be replaced by archived logs in object storage.

## Cost

The whole plan is designed to run on about $2.40 of rented GPU time (a $5 minimum deposit) plus about $26 of API credit. Phases 0 to 2 cost nothing: everything runs on a laptop. No GPU gets rented before Phase 4, and only now that the budget ledger exists.

## License

MIT
