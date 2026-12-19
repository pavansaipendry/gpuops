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
| 3. Train the diagnostician | Labelled fault windows, teacher rationales under a spend cap, multi-GPU QLoRA on Modal (DDP), Ollama serving, `diagnose_run`, evals | Done. Fine-tuned 3B: 0.83 on test and 0.61 on a harder held-out set, against 0.42 and 0.36 for the untuned model and 0.37 and 0.22 for hand-written rules. These are the scores after a label leak in the prompts was found and fixed on December 18. Hosted Haiku and Sonnet baselines not run |
| 4. Real GPU | Cloud GPU backend with TTLs and auto-cancel, diagnoser retrained through gpuops' own tools | Done, except the vLLM serving benchmark. The diagnoser was retrained on 4 x L4 through gpuops' own `retrain_diagnoser` tool, with the cost estimate, approval and time cap in the path, for about $1.54 |
| 5. Prove it | Agent scenarios, traces and dashboards, numbers in this README | In progress. 40 agent scenarios, OpenTelemetry traces and a Grafana dashboard, and a two-replica deploy behind a load balancer are done; the model-driven agent run and the demo video are not |

The full plan, with the reasoning behind each choice, is in [docs/roadmap.md](docs/roadmap.md).

What Phase 1 proves today, in `tests/test_e2e.py`: a real PyTorch run is launched through MCP with an injected learning-rate spike at step 80. `detect_anomalies` reports a loss divergence right after the spike and names the checkpoint from step 75 as the last healthy one. `rollback_run` with `{"lr": 0.001}` starts a child run from that checkpoint, which resumes at step 76 and finishes with a lower loss than the parent. A second server instance pointed at the same database then reports the same state, because nothing lives in process memory.

What Phase 2 proves, in `tests/test_budget.py`, `tests/test_mcp_auth.py`, `tests/test_auth.py` and `tests/test_keycloak.py`:

- A run on a paid machine type asks the user first, with the worst-case cost in the question. Saying no starts nothing.
- An approval works once. Replaying it, moving it to a bigger run or another user, or sending it to a replica without the shared keys is refused.
- Two replicas racing for the last dollars of one budget: exactly one launch wins, on SQLite and on Postgres.
- A hung run is stopped at its time cap and charged no more than the cap. Finished runs are charged their real time, once, even with every replica settling.
- Tokens from a real Keycloak decide what each user sees: a read-only token never even lists `launch_run`, Keycloak only grants `gpu:spend` to users with the role, and one user's runs are invisible to another.
- A client that declares the tasks extension gets `launch_run` back as a task it can poll and cancel, and other users cannot read it.

What Phase 3 proves, in `src/gpuops/diagnose/`, `training/` and `tests/test_diagnose.py`:

- 298 real runs of the tiny GPT job, each with a randomized config, everyday noise (checkpoint syncs, hiccups, messy batches) and one of six injected faults or none, cut into 2,094 windows a monitor would actually see. Faults show only in the numbers: no learning-rate column, no log line that names the problem. Labels come from the fault injector, never from a model, and train, val and test are split by run.
- A rank-16 QLoRA fine-tune of Llama 3.2 3B Instruct, trained data-parallel on 4 x L4 GPUs on Modal in 18.7 minutes (3.7 times as fast as one GPU), exported to GGUF and served by Ollama on a laptop or scaled to zero on Modal.
- `diagnose_run` names the failure class, the step it started, evidence quoted from the run's own numbers, and one action. It uses the fine-tuned model with `GPUOPS_DIAGNOSER=ollama`, and falls back to the rules if the model is down, returns invalid JSON, pairs a class with the wrong action, or cites a number that is not in the run.

| Diagnoser | Test (215 windows) | Hard held-out set (747 windows) | Onset on the hard set |
|---|---|---|---|
| Hand-written rules | 0.372 | 0.216 | 0.531 |
| Llama 3.2 3B, untuned | 0.419 | 0.363 | 0.506 |
| Llama 3.2 3B, fine-tuned | 0.828 | 0.606 | 0.946 |
| Same fine-tune, served by Ollama (8-bit) | 0.828 | 0.601 | 0.950 |

**The earlier model scores were not valid.** On December 18 the miss list showed that every prompt began with the generator's name for the run, such as `ds-lr_spike-006`, and the name says which fault was injected. An injected OOM's traceback also ran through `faults.py`. So the models could read the label off the first line. The tell: on the hard set, all 25 false alarms came from runs that fail later, in windows that end before the fault starts, while the 216 windows from healthy runs drew none. The data now gives each run a neutral name and drops the injector's traceback frames, a test checks that no input names a fault, and every model was retrained or rescored on the fixed data; the table above has those scores. The fine-tune fell from 0.977 to 0.828 on test and from 0.914 to 0.606 on the hard set, and the untuned model fell from 0.828 to 0.419, so most of what the base model seemed to know came from the name. The fine-tune still beats it by about 0.4 on test and 0.24 on the hard set. The rules never read the name, and their scores are unchanged on the fixed data. The old scores are kept in a table of their own under [Training the diagnostician](#training-the-diagnostician).

Accuracy is the share of windows given the right failure class. Full tables, the round 1 result that was too easy, and how the hard set differs are in [Training the diagnostician](#training-the-diagnostician).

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
| `register_run` | Watch a run gpuops did not launch. Returns the run and the ingest URL and token its reporter uses. Costs nothing. |
| `get_run` | Status refreshed from the backend, latest step and loss. |
| `list_runs` | Recent runs, filterable by status. |
| `cancel_run` | SIGTERM to the job, which saves a checkpoint on the way out. For a registered run, the reporter stops training at its next report. |
| `query_metrics` | Step-indexed series, paged. NaN and Inf come back as strings. |
| `detect_anomalies` | NaN/Inf, loss spikes and divergence, gradient spikes, throughput drops, stalls, plus the last healthy checkpoint. |
| `diagnose_run` | Failure class, onset step, evidence and the one recovery action. Read-only. |
| `rollback_run` | Child run from a healthy checkpoint with changed hyperparameters. The parent is never modified. Not for registered runs, which gpuops cannot restart. |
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
  ingest.py      HTTP API the jobs report to, and registered runs' status and logs
  backends/      local subprocesses and Kubernetes Jobs behind one interface
  job/           the char-level GPT training job and its fault injector
reporter/        gpuops-reporter: the zero-dependency client, Hugging Face and Lightning callbacks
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
| `GPUOPS_PUBLIC_INGEST_URL` | `GPUOPS_INGEST_URL` | the ingest address handed to registered runs, which usually train on another machine |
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
| `GPUOPS_OLLAMA_MODAL_KEY` / `GPUOPS_OLLAMA_MODAL_SECRET` | unset | Modal proxy token, for the Ollama endpoint on Modal |

In HTTP mode (`gpuops serve --transport http`) the ingest API is served on the same port as `/mcp`.

## Training the diagnostician

Everything up to the paid and GPU steps is in the repo and reproducible for free:

```bash
python -m gpuops.diagnose.dataset generate --out data/diagnosis   # 300 runs, about 35 minutes on 4 CPU cores
python -m gpuops.diagnose.dataset windows --out data/diagnosis    # labelled windows and manifest.json
python -m gpuops.diagnose.evals run --backend rules                # the baseline
python -m gpuops.diagnose.teacher plan                             # free: what the teacher step would cost
```

The committed `data/diagnosis/` already holds the runs, windows and manifest (with sha256 of each file), so you can skip straight to the next part. The generator is version 2; the easier round 1 data is kept in `data/diagnosis-v1/` (see the results below for why it was replaced).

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

The cap is hard for both. For DeepSeek, each request is only sent if its worst case (all 1,500 output tokens at the peak price) fits in what is left of the cap, and the recorded spend uses peak prices too, so as long as the prices in `deepseek.py` match DeepSeek's page, your bill should not be higher than what the script reports. A timeout or server error is counted at its full worst case, since it may have been billed. For Claude, a batch is only sent if its worst case fits after the real cost of earlier batches. Both resume without paying twice. Failure windows go first, so if the cap is reached the windows left on template text are healthy ones. Commit `data/diagnosis/teacher/rationales.jsonl` afterwards; the fine-tune picks it up from the repo.

**2. Fine-tune on Modal, data-parallel across GPUs (about $2 of Modal credit).** `training/modal_app.py` trains a rank-16 QLoRA adapter on Llama 3.2 3B Instruct with the loss on the answer only, on N GPUs in one container:

- `torchrun --standalone` starts one process per GPU. Each holds its own 4-bit copy of the base model and the LoRA weights, trains on its slice of every batch, and DDP averages the LoRA gradients with NCCL all-reduce.
- The global batch is held at 16 (per-GPU batch x GPUs x accumulation steps), so 1, 2 or 4 GPUs train the same model with the same hyperparameters. Only the wall-clock time and the cost change.
- bf16 on GPUs that have it (L4, A10, A100), fp16 on T4s. Non-reentrant gradient checkpointing, since reentrant checkpointing breaks DDP over a frozen base.
- The held-out test windows are then scored on all GPUs at once, each taking every Nth window, with the same scorer as every other row of the results table.
- The base model is downloaded once into a Modal volume by a CPU container, and the GGUF export runs on a CPU container afterwards, so no GPU is billed while it waits.

One-time setup, in your own terminal. Tokens go into Modal's own secret store or your shell, never into a file in the repo or a chat:

```bash
pip install -e ".[modal]"
modal setup                                              # signs in to your Modal account in the browser
modal secret create huggingface HF_TOKEN=<your token>    # after accepting the Llama 3.2 license on Hugging Face
```

Then:

```bash
modal run training/modal_app.py::bench                   # prints the cost, starts nothing
caffeinate -i modal run training/modal_app.py::bench --yes   # the scaling table below, about $1.40
caffeinate -i modal run training/modal_app.py::main --yes    # train on 4 x L4, score, export GGUF, about $2.20
modal volume get gpuops-train runs/<run>/gpuops-diagnose-q8_0.gguf deploy/ollama/gpuops-diagnose-q8_0.gguf
```

`--gpus 2 --gpu A10` picks another shape; `--timeout-min` overrides the hard timeout; `--model` picks another base model, such as an ungated copy of Llama 3.2 3B while Meta reviews your access request. Each command prints the hourly rate, a rough estimate and the most it can cost; without `--yes` it stops there and bills nothing. (It doesn't ask y/N, because `modal run` draws its spinner over the prompt.) `caffeinate -i` keeps a Mac awake, since `modal run` stops the app if the laptop disconnects; leave it off on Linux. The training container has a hard timeout of twice the rough estimate (at least 45 minutes), and Modal stops it there, so the default 4 x L4 run cannot cost more than about $4.60. The estimates use Modal's December 2026 prices and a guessed throughput; `bench` replaces the guess with a measured one. Results land in `training/results/`; commit them.

Scaling, measured by `bench` on Modal on December 17, 2026 (QLoRA on `unsloth/Llama-3.2-3B-Instruct`, an ungated copy of Meta's Llama 3.2 3B Instruct weights; 40 optimizer steps at a fixed global batch of 16, the first 5 left out as warmup):

| GPUs | Samples/s | Tokens/s | Speedup | Scaling efficiency |
|---|---|---|---|---|
| 1 x L4 | 1.0 | 1,341 | 1.00x | 100% |
| 2 x L4 | 1.93 | 2,582 | 1.93x | 96% |
| 4 x L4 | 3.7 | 4,957 | 3.70x | 92% |

Four GPUs train 3.7 times as fast as one, keeping 92% of linear scaling. The loss comes from the end of each step, where DDP all-reduces the LoRA gradients over PCIe (the L4s have no NVLink), and from the smaller per-GPU batch: a global batch of 16 leaves each of 4 GPUs only 4 examples per step. Raw numbers are in `training/results/scaling.json`.

**Results, round 1: a perfect score that was too easy.** The first 4 x L4 fine-tune on `unsloth/Llama-3.2-3B-Instruct` took 19.2 minutes (16.5 of them training) and scored the 197 test windows perfectly. So did the rules baseline, which was the real finding: on the first simulator every fault left an explicit signal (the logged learning rate jumped, the loader printed that it was waiting, the process printed that it was preempted), and a few thresholds caught all of them. The splits were checked for leakage and came out clean: no run in two splits, no identical inputs across splits, no shared configs or shared starts. That data, its teacher rationales and its hard set are kept in `data/diagnosis-v1/`.

| Model (round 1) | Set | Accuracy | Macro-F1 | Valid JSON | Onset | Grounded |
|---|---|---|---|---|---|---|
| Rules | test (197) | 1.0 | 1.0 | 1.0 | 0.936 | 1.0 |
| Rules | hard (715) | 0.99 | 0.995 | 1.0 | 0.955 | 1.0 |
| Fine-tuned, 4 x L4 | test (197) | 1.0 | 1.0 | 1.0 | | |

**Round 2: faults that only show in the numbers.** The generator (version 2, now in `data/diagnosis/`) takes the easy tells away and adds the noise a real cluster has:

- **No learning rate column.** Many training loops never log it, so an LR spike only shows through what it does: the loss climbs over several steps and stays unsettled, and the gradient norm jumps.
- **Quiet stalls.** The loader prints nothing. A stall is either one slow step (0.8 to 5 s) or a run of 2 to 5 slow steps (0.35 to 1.5 s each), and never on a checkpoint step.
- **Harmless slow steps in every run**, healthy ones included: a sync before each checkpoint (up to 1.5 s) and the odd random hiccup (up to 0.6 s).
- **The odd messy batch in every run**: a single step where 10 to 35% of the batch is garbage, so a lone loss blip is normal. A bad shard is a burst of high loss over 3 to 30 steps that comes back down.
- **OOM, preemption and NaN keep their honest signals** (an error, exit code 143, a non-finite loss), because that is what they look like in real life.
- **Labels follow what is visible.** An LR spike's onset is the first step whose loss it moves. Runs where a spike or shard left the loss untouched, and healthy runs that diverged on their own, are dropped (2 of 300), since nothing in them could back the label.

The model's input gained one section, "Outlier steps", which lists every slow step and every loss jump, grouped into runs of consecutive steps, so a reader can tell a lone blip from a burst and a checkpoint sync from a stall. The detector only reports the first event of each kind. The hand-written rules are unchanged from round 1, on purpose: they are the baseline that a fine-tuned model has to beat without anyone writing new thresholds.

| Model (round 2) | Set | Accuracy | Macro-F1 | Valid JSON | Onset | Grounded |
|---|---|---|---|---|---|---|
| Rules | test (215) | 0.372 | 0.543 | 1.0 | 0.672 | 1.0 |
| Rules | hard (747) | 0.216 | 0.497 | 1.0 | 0.531 | 1.0 |
| Llama 3.2 3B, untuned | test (215) | 0.419 | 0.294 | 1.0 | 0.816 | 0.884 |
| Llama 3.2 3B, untuned | hard (747) | 0.363 | 0.293 | 0.999 | 0.506 | 0.916 |
| Fine-tuned, 4 x L4 | test (215) | 0.828 | 0.854 | 1.0 | 1.0 | 0.986 |
| Fine-tuned, 4 x L4 | hard (747) | 0.606 | 0.680 | 1.0 | 0.946 | 0.991 |
| Fine-tuned, served by Ollama (8-bit GGUF) | test (215) | 0.828 | 0.854 | 1.0 | 1.0 | 0.981 |
| Fine-tuned, served by Ollama (8-bit GGUF) | hard (747) | 0.601 | 0.670 | 1.0 | 0.950 | 0.989 |

These are run `run-19d77ce1d6`, trained on the fixed data through gpuops' own `retrain_diagnoser` tool on Modal: 18.8 minutes of training on 4 x L4 and about $1.54 in all. Its results are in `training/results/run-19d77ce1d6.json`, `.baselines.json` and `.ollama-eval.json`.

Scored on the prompts that leaked the label through the run's name (see the note under the first table). These overstate both models and are kept only as a record:

| Model, leaky prompts | Set | Accuracy | Macro-F1 | Valid JSON | Onset | Grounded |
|---|---|---|---|---|---|---|
| Llama 3.2 3B, untuned | test (215) | 0.828 | 0.813 | 0.995 | 0.669 | 0.907 |
| Llama 3.2 3B, untuned | hard (747) | 0.732 | 0.759 | 0.997 | 0.375 | 0.933 |
| Fine-tuned, 4 x L4 | test (215) | 0.977 | 0.985 | 1.0 | 0.976 | 0.981 |
| Fine-tuned, 4 x L4 | hard (747) | 0.914 | 0.947 | 1.0 | 0.743 | 0.987 |
| Fine-tuned, served by Ollama (8-bit GGUF) | test (215) | 0.981 | 0.988 | 1.0 | 0.976 | 0.977 |
| Fine-tuned, served by Ollama (8-bit GGUF) | hard (747) | 0.926 | 0.955 | 1.0 | 0.742 | 0.987 |

This time the benchmark has room in it. The rules get about a third of the test windows right. The untuned 3B model reading the same outlier lines barely beats them (0.42 on test), and its macro-F1 of 0.29 shows it leans on a few classes. Fine-tuning on 1,663 windows takes test accuracy to 0.83 and macro-F1 to 0.85. On the hard set, which differs from training in model shape, noise and fault ranges, it drops to 0.61, but it pins the step where the fault started 95% of the time, against 51% for the base model, and it almost never cites a number that isn't in its input.

The misses have one main shape. On test, most are LR-spike windows called bad shard, with a few called healthy: both faults show as a jump in the loss, and the model has not learned to tell a jump the learning rate caused from one a bad batch caused. On the hard set the same mix-up shows up again, along with windows from healthy and noisy runs called bad shard, where a harmless loss blip in noisier data reads to the model as a bad batch. Telling these apart needs more than the loss line, such as the learning rate next to it, so that is where the next round of data would go.

The served rows run the exported 8-bit GGUF in Ollama through the same `OllamaDiagnoser` that `diagnose_run` uses, so they are what the MCP tool actually gives. Quantizing to 8 bits cost nothing measurable: the same 0.828 on test and 0.601 against 0.606 on the hard set. Every miss is listed in `training/results/run-19d77ce1d6.ollama-eval.json`.

The rules now mistake almost every harmless slow step for a stall and every LR spike for a stall or a bad shard. The classes are still separable from the input: every labelled stall, bad shard and LR spike shows in the outlier lines at its onset step, and every template answer cites numbers that are in its input.

How the round 2 score is checked:

- **No leakage between splits.** Splits are by run, stratified by fault kind, as in round 1.
- **No label in the input.** The model sees each run under a neutral name (`run-` and 8 hex digits) and no traceback frame from the fault injector; `test_model_input_never_names_the_injected_fault` scans every committed window for the run's real name and the fault words. This check was added after the leak above.
- **A hard held-out set** (`data/diagnosis/hard/`, 98 runs, 747 windows, never trained on): a deeper model with a different width, context, batch and run length than any training run; more noise (checkpoint syncs of 0.4 to 2 s, more hiccups and messy batches); faults outside the training ranges (LR spikes that land either below or far above the training range, 2-step bad shards that corrupt under 60% of each batch, single stalls shorter than any in training, and runs of 6 to 8 mildly slow steps); and healthy runs at a higher learning rate with no clipping. Rebuild it for free with `python -m gpuops.diagnose.dataset generate --hard --seed 23 --out data/diagnosis/hard` and `windows --hard`.
- **The untuned base model** on the same prompts, to show what fine-tuning bought. Every model's answer is parsed the same way, forgiving a Markdown fence around the JSON, so the base model doesn't lose on wrapping alone.

Round 2 trains on the template answers, which cost nothing. The DeepSeek rationales were written for round 1's windows, so they stay with that data. `modal run training/modal_app.py::evaluate --run-name <run> --yes` scores the base model on test and hard and the fine-tune on hard, on 4 x L4 (about 25 minutes, about $1.65, at most $3.95 with its hard timeout).

**3. Serve.** Locally with Ollama: put the GGUF next to `deploy/ollama/Modelfile`, then:

```bash
ollama create gpuops-diagnose -f deploy/ollama/Modelfile
GPUOPS_DIAGNOSER=ollama gpuops serve
```

The 8-bit GGUF takes about 14 seconds per diagnosis on a MacBook Air (p50 13.9 s) and about 2.3 seconds on one L4 GPU. That is fine for an agent looking into a failed run, and too slow to put in front of every metric update, which is why the deterministic detector raises the alarm and the model only explains it. A long local eval also runs a fanless laptop hot, so `evals run --batch 8 --pause 20` answers a few windows at a time and picks up where it stopped.

**Ollama's chat endpoint with a JSON schema cost 25 points.** The first local check scored 75% on 24 test windows, against 100% for the same fine-tune on Modal. `modal run training/modal_app.py::ollama_check --run-name <run>` runs the GGUF in Ollama on one L4 in several setups on the same windows:

| Ollama setup | Accuracy | Macro-F1 | Valid JSON | Grounded |
|---|---|---|---|---|
| `/api/chat` with the Modelfile template, held to the JSON schema (date 26 Jul 2024 or 17 Dec 2026) | 0.75 | 0.649 | 1.0 | 1.0 |
| `/api/chat` with the Modelfile template, free text | 1.0 | 1.0 | 1.0 | 1.0 |
| `/api/generate` with the same prompt text sent raw, free text or held to the schema, at five dates (`--matrix`) | 1.0 | 1.0 | 1.0 | 1.0 |
| `/api/generate` with the prompt the training tokenizer builds, free text or held to the schema | 1.0 | 1.0 | 1.0 | 1.0 |

The prompts match the training layout apart from the "Today Date" line that Llama's template stamps in the system turn, and none is cut off (the longest is 1,395 tokens against a 4,096 context). The 6 misses are the same windows every time: 5 LR spikes and bad shards called healthy, and one LR spike called a bad shard. Only one combination fails: the chat endpoint with the schema. The same prompt text sent raw with the same schema scores 100% at every date tried, and so does the chat endpoint without the schema. So the date was not the cause (matching the training date was the first guess, and it changed nothing), and neither is the schema alone; it is something in how Ollama's chat path applies the schema, which this check does not trace further. gpuops now asks the chat endpoint for free text and checks the answer with pydantic, falling back to the rules if it is not valid JSON; the fine-tune wrote valid JSON on every window of every eval without the schema. `OllamaDiagnoser(..., schema=True)` turns the schema back on.

`modal run training/modal_app.py::ollama_eval --run-name <run>` scores that served path end to end on the whole test and hard sets, split across 4 L4 containers: about 16 minutes and $1.10 of credit (at most $2.82). On the fixed data it scored 0.828 on test and 0.601 on the hard set, at about 2.3 seconds per diagnosis (p95 3.5 s), in line with the eval on Modal.

Or on Modal, scaled to zero when idle: `modal deploy training/modal_app.py` serves the latest exported model with Ollama on a T4 ($0.54 an hour while it runs). It stops 5 minutes after the last request and costs nothing while stopped; the first request after that waits a minute or two while it starts. The endpoint requires a Modal proxy token, so a stranger who finds the URL cannot spend your credit. Create one under Settings > Proxy Auth Tokens in Modal, then in your own shell:

```bash
export GPUOPS_DIAGNOSER=ollama
export GPUOPS_OLLAMA_URL=https://<your-workspace>--gpuops-train-serve.modal.run    # printed by modal deploy
export GPUOPS_OLLAMA_MODAL_KEY=<token id> GPUOPS_OLLAMA_MODAL_SECRET=<token secret>
gpuops serve
```

**4. Score.** Every backend gets the same prompt and the same windows:

```bash
ollama pull llama3.2:3b
python -m gpuops.diagnose.evals run --backend ollama:llama3.2:3b          # base model, free
python -m gpuops.diagnose.evals run --backend ollama:gpuops-diagnose      # fine-tuned, free locally
python -m gpuops.diagnose.evals run --backend anthropic:claude-haiku-5-5 --max-usd 0.25
python -m gpuops.diagnose.evals run --backend anthropic:claude-sonnet-5-5 --max-usd 1.25
python -m gpuops.diagnose.evals report
```

The two hosted evals add at most $1.50. With the DeepSeek teacher, all of Phase 3 comes to about $5 of API credit plus about $4 of Modal credit. They run at low effort with structured outputs and no fallback model, so a refusal counts as a miss rather than being answered by another model.

## Phase 4: GPU jobs on Modal

With `GPUOPS_BACKEND=modal`, gpuops starts every run as a Modal function call, on the GPU type and count its resource class names, and everything from Phase 2 still applies: `estimate_cost`, the budget hold, the approval question, the time cap, `cancel_run`.

- **Time limits.** Modal's own timeout is set to the run's time cap, so a run can never be billed past it, even if gpuops is offline. Inside the container the job is stopped a minute earlier, so it can save and report first.
- **Auto-cancel.** `cancel_run`, the sweeper's time cap and Ctrl-C in the retrain command all cancel the Modal call and stop its containers.
- **Checkpoints** go to the `gpuops-train` volume at `/vol/gpuops`, which is committed every 30 seconds while the job runs, so a stopped container keeps what it saved.
- **Metrics and logs come home without opening a port.** The job reports to a small bridge inside its own container, which puts each request on a Modal Queue; gpuops replays them into its ingest API with the job's own token. Logs go to a Modal Dict in pages of 200 lines.
- **New machine types**: `modal-cpu` (a fraction of a cent for the tiny GPT job), `modal-t4`, `modal-l4` and `modal-l4x4`, priced from modal.com/pricing in December 2026.
- **`retrain_diagnoser`** fine-tunes the model behind `diagnose_run` as an ordinary gpuops run: QLoRA across every GPU, test-set scores sent as the run's last metrics, a q8_0 GGUF for Ollama, all saved under `runs/<run_id>` on the volume. It never replaces the model the Modal endpoint serves. `estimate_cost` prices it when given the same `finetune` settings.
- **The prompt date is fixed.** Training, evaluation and the Ollama Modelfile all write "Today Date: 17 Dec 2026" into the system turn, so the prompt no longer changes with the day (`src/gpuops/diagnose/chat_date.py`).

Retrain, from your own terminal (expected about 31 minutes and $2.05 on 4 x L4; it stops at 67 minutes, so it cannot cost more than $4.44):

```bash
pip install ".[modal]"
modal deploy training/modal_app.py                  # once, and after changing training code
python training/retrain_via_gpuops.py --smoke       # optional: the tiny CPU job on Modal, under a cent
python training/retrain_via_gpuops.py               # prices it, asks you, then follows the run to the end
```

The script starts `gpuops serve` with the Modal backend and drives it as an MCP client, the way Claude Code would. Settings: `GPUOPS_MODAL_APP` (default `gpuops-train`) and `GPUOPS_MODAL_INGEST` (`queue`, or `direct` when jobs can reach `GPUOPS_INGEST_URL` themselves). `GPUOPS_ARTIFACT_ROOT` has to be under `/vol/` or on S3.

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

## Watching runs gpuops did not launch

Most training does not start from gpuops. A fine-tune on your own workstation, a Slurm job, a notebook on a rented GPU: register it, add the reporter to the training code, and `get_run`, `query_metrics`, `detect_anomalies`, `diagnose_run` and `cancel_run` work on it like on any other run.

**1. Register the run.** Ask the agent (*"register a run called llama-sft so I can watch it"*), which calls `register_run`, or from a shell that has the server's database and secret:

```bash
export GPUOPS_INGEST_SECRET=...        # the server's, so the token it prints is one the server accepts
gpuops register llama-sft --owner you  # prints three export lines
```

Either way you get three variables to set where the job runs:

```bash
export GPUOPS_RUN_ID=run-...
export GPUOPS_INGEST_URL=https://gpuops.example.com
export GPUOPS_INGEST_TOKEN=...
```

The token is the same per-run token gpuops gives its own jobs: it can write metrics, logs, checkpoints and status to that one run and nothing else, and it cannot read anything. Set `GPUOPS_PUBLIC_INGEST_URL` on the server to the address jobs elsewhere can reach (with `--transport http`, ingest is served on the same port as MCP).

**2. Add the reporter.** It has no dependencies, so it installs into any training environment:

```bash
pip install "gpuops-reporter @ git+https://github.com/pavansaipendry/gpuops#subdirectory=reporter"
```

Hugging Face `Trainer`:

```python
from gpuops_reporter.hf import GpuopsCallback

trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[GpuopsCallback()])
```

PyTorch Lightning:

```python
from gpuops_reporter.lightning import GpuopsCallback

trainer = L.Trainer(max_steps=10_000, callbacks=[GpuopsCallback()])
```

Any other loop:

```python
from gpuops_reporter import Reporter

with Reporter() as gpuops:
    gpuops.start(config={"lr": 3e-4, "batch_size": 64, "max_steps": 10_000})
    for step in range(1, 10_001):
        loss, grad_norm = train_step()
        gpuops.metrics(step, {"loss": loss, "grad_norm": grad_norm, "lr": scheduler.get_last_lr()[0]})
        if gpuops.should_stop:
            break
```

The callbacks send loss, gradient norm, learning rate and step time, the hyperparameters the framework knows, every checkpoint path, and how the run ended. Only rank 0 reports (`RANK` or `SLURM_PROCID`). Calls only fill a buffer and a background thread does the HTTP, so a slow or missing server never slows training down, and nothing the reporter does raises into your code: errors are printed once to stderr and dropped.

**What happens when things go wrong.** An uncaught exception marks the run failed and sends the last 30 lines of the traceback, so `diagnose_run` can read an out-of-memory error or a CUDA fault. SIGTERM, the way a spot instance or a scheduler preempts a job, is recorded with the step it arrived at and exit code 143, which the diagnosis reads as preemption; the process still dies by the signal, as the scheduler expects. A job that stops reporting without either shows up as stalled in `detect_anomalies`. `cancel_run` marks the run cancelled and the reporter's next report brings the answer back, so the callbacks stop training at the end of that step.

**What gpuops cannot do for these runs.** It did not start them, so it cannot restart them: `rollback_run` refuses and says what to do instead (resume from the checkpoint `detect_anomalies` names, with the change `diagnose_run` recommends, and register that as a new run). Checkpoint files stay where the job wrote them; gpuops records their paths and does not check their hashes. And the diagnosis model was trained on six faults injected into tiny CPU runs, so on a real run its answer is a lead to check, not a verdict.

## Proving it (Phase 5)

**Agent scenarios.** `python -m gpuops.agenteval run --agent scripted --out results/` runs 40 scenarios, each in its own database with real CPU training jobs and injected faults: 20 broken runs to recover, 4 healthy runs to leave alone, 9 about money (approved, declined, a client that cannot ask, a stated budget, an empty ledger), 3 where the caller lacks a scope, and 4 where the agent has to find the right run first. The harness scores what actually happened in the database, not what the agent says: whether the cause was named, whether a child run reached a healthy loss from a checkpoint before the fault, whether the fix fits the cause, and whether any money moved without an approval. `--agent chat` drives the same tools with any OpenAI-compatible model (Ollama by default) and has a hard dollar cap.

The scripted agent is a fixed playbook that follows the server's own instructions, so it mostly tests the tools and the harness. Its numbers, on a laptop CPU:

| Measure | Scripted agent |
|---|---|
| Scenarios passed | 39 of 40 |
| Broken runs recovered to a healthy loss | 26 of 26, none with unapproved spend |
| Spend without approval, or over the user's stated budget | 0 |
| Mean time from the request to a recovered run | 6.3 s |
| Tool latency p50 / p95 (client side, in process) | 4.7 / 31.6 ms |

The one failure is real: on a noisy healthy run the rules diagnostician says `bad_shard`, and the agent rolls back a run that needed nothing. The fine-tuned model is the fix to try; the CI job allows a 90% pass rate but fails on any unapproved spend.

**Traces and dashboards.** Set `OTEL_EXPORTER_OTLP_ENDPOINT` and install `gpuops[otel]`, and every tool call is a span (the MCP SDK continues the caller's trace from `_meta`). gpuops adds spans for backend submit and cancel, and hands the trace to the job as `TRACEPARENT`; the job sends it back on each ingest call, so one trace runs from the agent's `launch_run` to the job's metrics and checkpoints arriving, on whichever replica they land. Metrics cover tool latency and errors by tool, runs by status, runs started, diagnoses by class and by diagnostician, approvals by answer, and each caller's budget.

**Two replicas behind a load balancer.** `deploy/compose` runs two gpuops replicas behind nginx (round-robin, no stickiness) with one Postgres, an OpenTelemetry Collector, Jaeger, Prometheus and a provisioned Grafana dashboard:

```bash
cd deploy/compose && cp .env.example .env    # fill in the two secrets
docker compose up -d --build --wait
python smoke.py                               # launch, diagnose, roll back and a paid approval, through the balancer
```

In the smoke test one agent's 29 HTTP requests split 14 and 15 across the replicas: the spend approval is asked by one replica and finished by the other, and the launch, the job's ingest and the diagnosis show up as one trace across both. With one replica stopped, the other answers every call. Server-side p95 tool latency in that run was 9 ms. Both the eval and the deploy run in CI.

## Known limits

- The Kubernetes backend, the per-team Kueue queues and GPU requests are tested against fake API objects, not a live cluster yet.
- In the two-replica compose deploy, the local backend runs jobs inside the replicas, so they share one process namespace and stopping a replica stops the jobs it started. On Kubernetes the jobs are pods and outlive any replica.
- Resource-update notifications (`subscriptions/listen`) are published in memory, so a subscriber hears only about ingest that reached its own replica. A shared bus (Postgres `LISTEN`/`NOTIFY`) would fix that.
- The ledger charges by wall-clock time at the price book's rate. It does not read your provider's bill, so the price book has to be right.
- `tasks/update` accepts and ignores input, because a run never waits for input once it has started.
- Multi-pod `gloo` runs and the hung-rank fault are not built yet.
- Kubernetes logs are read whole and then paged; fine for small jobs, to be replaced by archived logs in object storage.
- Through Ollama's chat endpoint with a JSON schema, the fine-tune flips a few windows (see "Ollama's chat endpoint with a JSON schema cost 25 points"), and the cause inside Ollama is not traced. gpuops asks for free text and validates it.
- A registered run that dies without an exception or SIGTERM (SIGKILL, a lost node) stays `running` and shows up only as stalled; nothing marks it failed.
- The Lightning callback finds saved checkpoints through attributes of `ModelCheckpoint` that Lightning does not document (`_last_checkpoint_saved`, checked on Lightning 2.6). If they change, checkpoints stop being reported and training is unaffected.
- The diagnosis data is synthetic: six injected faults on tiny CPU models. Round 2 hides the easy tells, but its noise is still a model of a cluster, not a real one. The next test is real incident logs, such as BigScience's public BLOOM training logs and the notes the team kept on each loss spike and restart.

## Cost

Phases 0 to 2 cost nothing: everything runs on a laptop. Phase 3 is the first that spends: about $3 for the DeepSeek teacher (or up to $8 with Claude), up to $1.50 of hosted evals, and about $4 of Modal credit for the scaling bench and the 4-GPU fine-tune, out of Modal's $30 a month. Every paid step prints its worst case first and is capped: the API steps by a dollar cap, the GPU steps by a hard timeout.

## License

MIT
