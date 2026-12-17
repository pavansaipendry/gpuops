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
| 3. Train the diagnostician | Labelled fault windows, teacher rationales under a spend cap, QLoRA notebook, Ollama serving, `diagnose_run`, evals | Built and baseline scored. The paid teacher run and the GPU fine-tune are yours to start (see below) |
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

What Phase 3 has so far, in `src/gpuops/diagnose/` and `tests/test_diagnose.py`:

- 300 real runs of the tiny GPT job, each with a randomized config and one of six injected faults (or none), cut into 1,983 windows a monitor would actually see: mid-run, at the end, and just as a job dies. Labels come from the fault injector, never from a model, and a window only counts as faulty once the fault is visible in it. Train, val and test are split by run, so no run leaks across splits.
- `diagnose_run` names the failure class, the step it started, evidence quoted from the run's own numbers, and one action. It is served by the rules today, or by the fine-tuned model on Ollama with `GPUOPS_DIAGNOSER=ollama`. If the model is down, returns invalid JSON, pairs a class with the wrong action, or cites a number that is not in the run, the rules answer instead and the reply says why.
- The rules score 100% class accuracy and 93.6% onset accuracy on the 197 held-out test windows. That is the bar the 3B model has to meet, and an honest warning: on clean synthetic faults, rules are hard to beat. The model's job is to match them while writing explanations, and to cope with runs messier than these.

| Diagnoser | Test windows | Valid JSON | Class accuracy | Macro-F1 | Right action | Onset within 5% | Evidence grounded | Cost |
|---|---|---|---|---|---|---|---|---|
| Rules | 197 | 100% | 100% | 1.000 | 100% | 93.6% | 100% | free |
| Llama 3.2 3B, base | | | | | | | | not run yet |
| Llama 3.2 3B, fine-tuned | | | | | | | | not run yet |
| Claude Haiku 5.5 | | | | | | | | not run yet |
| Claude Sonnet 5.5 | | | | | | | | not run yet |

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
| `diagnose_run` | Failure class, onset step, evidence and the one recovery action. Read-only. |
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

**Prompts.** `triage-run` walks an agent through status, diagnosis, cause and a proposed recovery, and asks before rolling back.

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
- **Detection is statistics, diagnosis is the model.** Rolling median and MAD z-scores, NaN checks, throughput and stall checks. Cheap, explainable and unit-tested. The language model reads the detector's findings with the metrics and logs, and its answer is only used if it holds up against them; otherwise the rules answer.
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
| `GPUOPS_DIAGNOSER` | `rules` | `rules`, or `ollama` for the fine-tuned model with the rules as fallback |
| `GPUOPS_OLLAMA_URL` | `http://127.0.0.1:11434` | |
| `GPUOPS_OLLAMA_MODEL` | `gpuops-diagnose` | the name you gave `ollama create` |
| `GPUOPS_OLLAMA_TIMEOUT` | `60` | seconds before the rules answer instead |

In HTTP mode (`gpuops serve --transport http`) the ingest API is served on the same port as `/mcp`.

## Training the diagnostician

Everything up to the paid and GPU steps is in the repo and reproducible for free:

```bash
python -m gpuops.diagnose.dataset generate --out data/diagnosis   # 300 runs, about 30 minutes on 4 CPU cores
python -m gpuops.diagnose.dataset windows --out data/diagnosis    # labelled windows and manifest.json
python -m gpuops.diagnose.evals run --backend rules                # the baseline
python -m gpuops.diagnose.teacher plan                             # free: what the teacher step would cost
```

The committed `data/diagnosis/` already holds the runs, windows and manifest (with sha256 of each file), so you can skip straight to the next part.

**1. Teacher rationales (paid, optional).** A large model rewrites the evidence and explanation for each train and val window. It is told the true class and onset and never changes them. Every answer is checked: valid JSON, 1 to 4 evidence lines, each quoting a number that is in the window. Failures keep the plain template text. Skipping this step is fine: the model then trains on the template text, and everything after works the same.

Pick one provider. Either way the key stays in your own terminal; nothing in the repo stores it.

With DeepSeek (about $3 off-peak for `deepseek-v4-pro`, about $0.80 for `deepseek-flash`; peak hours cost double):

```bash
export DEEPSEEK_API_KEY=...                                    # in your own shell, never in a file you commit
python -m gpuops.diagnose.teacher plan --provider deepseek     # free: shows the estimate first
python -m gpuops.diagnose.teacher run --provider deepseek --max-usd 8.00
```

With Claude (Opus 5.5 through the Batches API at half price, about $8 at the cap):

```bash
pip install -e ".[teacher]"
ant auth login                       # or set ANTHROPIC_API_KEY in your own shell
python -m gpuops.diagnose.teacher run --max-usd 8.00
```

The cap is hard for both. For DeepSeek, each request is only sent if its worst case (all 1,500 output tokens at the peak price) fits in what is left of the cap, and the recorded spend uses peak prices too, so as long as the prices in `deepseek.py` match DeepSeek's page, your bill should not be higher than what the script reports. A timeout or server error is counted at its full worst case, since it may have been billed. For Claude, a batch is only sent if its worst case fits after the real cost of earlier batches. Both resume without paying twice. Failure windows go first, so if the cap is reached the windows left on template text are healthy ones. Commit `data/diagnosis/teacher/rationales.jsonl` afterwards so the notebook can use it.

**2. Fine-tune (free, Kaggle).** Open `training/qlora_kaggle.ipynb` on Kaggle with a T4, add your Hugging Face token as the `HF_TOKEN` secret after accepting the Llama 3.2 license, and run it. It builds the SFT files, trains a rank-16 QLoRA adapter for 2 epochs with the loss on the answer only, scores the merged model on test windows, and writes a q8_0 GGUF. `training/sft.py` is the same training code for any CUDA machine.

**3. Serve.** Put the GGUF next to `deploy/ollama/Modelfile`, then:

```bash
ollama create gpuops-diagnose -f deploy/ollama/Modelfile
GPUOPS_DIAGNOSER=ollama gpuops serve
```

**4. Score.** Every backend gets the same prompt and the same windows:

```bash
ollama pull llama3.2:3b
python -m gpuops.diagnose.evals run --backend ollama:llama3.2:3b          # base model, free
python -m gpuops.diagnose.evals run --backend ollama:gpuops-diagnose      # fine-tuned, free
python -m gpuops.diagnose.evals run --backend anthropic:claude-haiku-5-5 --max-usd 0.25
python -m gpuops.diagnose.evals run --backend anthropic:claude-sonnet-5-5 --max-usd 1.25
python -m gpuops.diagnose.evals report
```

The two hosted evals add at most $1.50, keeping all of Phase 3 inside $9.50. They run at low effort with structured outputs and no fallback model, so a refusal counts as a miss rather than being answered by another model.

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
- The diagnosis data is synthetic: six injected faults on one tiny model. The training notebook has been run end to end on the CPU with a tiny stand-in model to check the code path, but not yet on Kaggle with Llama 3.2.

## Cost

The whole plan is designed to run on about $2.40 of rented GPU time (a $5 minimum deposit) plus about $26 of API credit. Phases 0 to 2 cost nothing: everything runs on a laptop. No GPU gets rented before Phase 4, and only now that the budget ledger exists.

## License

MIT
