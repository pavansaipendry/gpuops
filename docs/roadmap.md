# gpuops roadmap

About 8 weeks at around 15 hours a week, or about 4 weeks full time. Every phase ends with something that can be demoed, so stopping early still leaves a working project.

## Decisions

1. **Language and SDK.** Python 3.12 and the official MCP SDK 2.x (`MCPServer`). The training stack is Python, so the server and the jobs share types. The SDK speaks 2026-07-28 and still answers 2025-era clients. It does not implement the tasks extension yet, so gpuops builds it.
2. **Transport.** Streamable HTTP, stateless, behind a plain load balancer, with stdio for local development. No `Mcp-Session-Id`, so there is no in-memory state anywhere: runs, tasks, budgets and approvals live in Postgres, and cross-call state is a server-minted handle (`run_id`, `task_id`).
3. **Primitives.** Tools for actions and computed answers, resources for data a host attaches (logs paged by cursor), `subscriptions/listen` for live updates, prompts for user-invoked workflows, the tasks extension for long work, MRTR elicitation for approvals. Sampling and logging are not used (both deprecated).
4. **Long-running work.** `io.modelcontextprotocol/tasks`: `launch_run` and `rollback_run` return a task handle; `tasks/get`, `tasks/update`, `tasks/cancel`. Each task is bound to the OAuth subject and written durably before the response. Clients without the extension get a normal result with a `run_id` and poll `get_run`.
5. **Approval before spend.** `estimate_cost` computes GPU-hours times price. Past the caller's threshold, `launch_run` returns `InputRequiredResult` with a form and a signed `requestState` (subject, expiry, digest of the launch params). Approvals are single use. The real guard is a per-subject budget ledger the launcher checks, a hard TTL on every cloud instance and an auto-cancel at the cap.
6. **Auth.** gpuops is an OAuth 2.1 resource server; Keycloak is the authorization server. Scopes `runs:read`, `runs:write`, `gpu:spend`, `admin`. Tools a token cannot use are hidden and refused. Protected Resource Metadata, audience-bound tokens, no token passthrough.
7. **Compute backend.** One `Backend` interface (`submit`, `status`, `logs`, `cancel`) with local, Kubernetes (k3d plus Kueue) and cloud GPU implementations. Multi-worker CPU runs use `torch.distributed` with `gloo` to simulate hung ranks and stragglers for free.
8. **Data path.** Metrics into Postgres through the ingest API, logs from the backend and archived to object storage, checkpoints in object storage with a manifest in Postgres. Detection is deterministic; the model only explains.
9. **The diagnostician.** QLoRA on an open ~3B instruct model, data-parallel across several GPUs on Modal (torchrun DDP), exported to GGUF and served by Ollama, on a laptop CPU or scaled to zero on Modal. Input: config, windowed metric summary, last log lines, detector flags. Output: strict JSON with failure class, evidence, root cause, recommended action and confidence. Labels come from the fault injector, not from a teacher model.
10. **Evals.** Protocol conformance in pytest plus MCP Inspector in CI; diagnosis accuracy on a held-out set against base 3B, Haiku and Sonnet; about 40 scripted agent scenarios scored on root cause, recovery, unapproved spend and time to recovery.
11. **Observability.** OpenTelemetry spans from the SDK, trace context carried in `_meta`, Jaeger, Prometheus and Grafana.
12. **Clients.** MCP Inspector, Claude Code and Claude Desktop as real hosts, plus a small custom agent that speaks the full 2026 client side, which doubles as the eval harness.

## Phases

### Phase 0: Skeleton (week 1, $0)

- [x] `MCPServer` on stdio (and Streamable HTTP)
- [x] Postgres and SQLite behind one SQL layer
- [x] Checkpoint store: local files and S3
- [x] Tiny char-level GPT job
- [x] `launch_run`, `get_run`, `list_runs`, `cancel_run`
- [x] k3d config, namespace and RBAC, job image (not yet exercised against a live cluster)

### Phase 1: See and recover (weeks 2 to 3, $0)

- [x] Metric ingest with per-run tokens
- [x] Log and metric resources with cursors
- [x] `subscriptions/listen` updates on new metrics and checkpoints
- [x] Checkpoints with lineage
- [x] Fault injector: lr_spike, nan, stall, oom, bad_shard, preemption
- [x] Deterministic detector
- [x] `rollback_run`
- [ ] Hung-rank fault
- [ ] Multi-pod `gloo` runs on k3d

Demo: inject an LR spike; the agent spots it, finds the last healthy checkpoint and relaunches a child run that converges.

### Phase 2: Real infra (week 4, $0)

- [x] Stateless Streamable HTTP; two replicas sharing a database and state keys (tested in one process; a load-balanced deploy moves to Phase 5)
- [x] Keycloak OAuth with scopes; tools filtered by scope (tested against a live Keycloak 26.4 with `deploy/keycloak/realm-gpuops.json`)
- [x] Budget ledger and `estimate_cost`, with time caps and settlement
- [x] MRTR approval with signed `requestState`, single use
- [x] Tasks extension, with the plain-result fallback
- [x] Kueue quotas per team (`deploy/k8s/kueue-teams.yaml`; not yet applied to a live cluster)

Demo: an over-threshold launch pauses for approval; runs are tasks that survive a client restart. Both are tests in `tests/test_mcp_auth.py`.

What changed from the plan while building it:

- The approval is a hidden, resolver-filled parameter, not a tool argument, so the model cannot approve its own spend. The SDK seals it into `requestState` bound to the user, the tool and its exact arguments; gpuops adds a table of used approvals so each one works once, across replicas.
- The user is only asked when their answer could matter. A caller without `gpu:spend`, or a run that does not fit the budget, is refused without a prompt.
- The time cap is enforced twice: by a sweeper on every replica, and by `activeDeadlineSeconds` on the Kubernetes Job.
- Over HTTP without sign-in, gpuops refuses to listen beyond localhost unless told to, because every caller would hold every scope.

### Phase 3: Train the diagnostician (weeks 5 to 6, about $5 of API credit and $4 of Modal credit)

- [x] About 300 fault-injected runs, about 2,000 labelled windows (round 2: 298 runs, 2,094 windows, plus a 747-window hard set)
- [x] Teacher rationales through the Claude batch API or DeepSeek: the script, with a hard spend cap and resume
- [x] Teacher run itself (DeepSeek, $3.37, on the round 1 data)
- [x] QLoRA training script, data-parallel with torchrun DDP; Modal app with hard timeouts and cost estimates; sharded eval; GGUF export; Ollama Modelfile; scale-to-zero Modal endpoint
- [x] Scaling bench on 1, 2 and 4 L4 GPUs (3.7 times as fast on 4), and the fine-tune run on Modal (18.7 minutes of training)
- [x] `ollama create`, locally and on Modal
- [x] `diagnose_run`, with the rules as fallback
- [x] Eval harness; rules, untuned 3B and fine-tuned 3B scored on test and the hard set
- [x] Rerun the fine-tune and the model evals on the fixed data (the run name in each prompt named the injected fault until December 18)
- [ ] Diagnosis evals against Haiku and Sonnet (optional, up to $1.50)

What changed from the plan: the label for each window comes from the fault injector, and the teacher only writes the wording, so a wrong teacher answer can never become a wrong label. On the first simulator the rules scored 100%, because every fault left an explicit signal, so the simulator was rebuilt (round 2) to hide those signals and add the noise of a real cluster. There the rules fall to 37%. The fine-tune first scored 98%, but its prompts leaked the label through the run's name; retrained on the fixed data it scores 83% on test and 61% on the hard set, against 42% and 36% for the untuned model. Round 2 trains on template answers; the DeepSeek rationales belong to round 1's windows. The fine-tune moved from a free Kaggle T4 to Modal so it could run data-parallel across several GPUs, which is closer to how real training is run and gives a scaling measurement to report. Serving it in Ollama turned up one trap: through Ollama's chat endpoint with a JSON schema, the model got 6 of 24 windows wrong that it gets right in free text or with the schema on the raw endpoint, so gpuops asks for free text and validates it with pydantic. Served that way it scores 0.828 on test and 0.601 on the hard set on the fixed data.

### Phase 4: Real GPU (week 7, about $2.40 of a $5 deposit)

- [x] Cloud GPU backend with checkpoint sync, instance TTL and auto-cancel (Modal: the run's time cap is the container's hard timeout, cancel stops the container, artifacts go to a Modal volume)
- [x] Retrain the diagnostician through gpuops itself, with a fixed date in the chat template so the prompt never changes with the day (`run-19d77ce1d6`, about $1.54 of Modal credit)
- [ ] One hour of vLLM serving benchmark

Nothing is rented before this phase, and only once the Phase 2 budget guard exists.

### Phase 5: Prove it (week 8, about $13 of API credit)

- [x] 40 agent scenarios (`gpuops.agenteval`), scored from the database; scripted agent run in CI
- [ ] The same scenarios driven by a model (`--agent chat`), local or hosted under a dollar cap
- [x] OTel traces and a Grafana dashboard (`deploy/compose`), with the trace carried into the job and back on ingest
- [x] Two replicas behind a load balancer, with a smoke test through it in CI (moved from Phase 2)
- [ ] Headline numbers in the README: diagnosis macro-F1, mean time to recovery, scenarios recovered without unapproved spend, p95 tool latency, dollars per diagnosis (all but dollars per diagnosis are in, for the scripted agent)
- [ ] Short demo video and architecture write-up (after Phase 4 lands)

## Stretch goals

- Package the tasks-extension implementation for the Python SDK and offer it upstream.
- Slurm backend in a containerised Slurm cluster.
- RL on diagnosis with verifiable rewards from the injector's labels.
- vLLM with LoRA hot-swap per team.
- Multi-tenant mode: per-team queues, budgets and audit log.
- `plan_sweep`: a small hyperparameter sweep under a dollar cap.
