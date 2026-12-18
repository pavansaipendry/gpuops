# gpuops-reporter

Report a training run to [gpuops](https://github.com/pavansaipendry/gpuops) from wherever it trains: your laptop, a cluster, any cloud. Once it reports, gpuops' `get_run`, `query_metrics`, `detect_anomalies` and `diagnose_run` work on it like on any run gpuops launched itself.

No dependencies, Python 3.10 or newer. It never raises into your training loop and never blocks it: reports are buffered and sent from a background thread, and if the server is down they are dropped with one line on stderr.

```bash
pip install "gpuops-reporter @ git+https://github.com/pavansaipendry/gpuops#subdirectory=reporter"
```

Register the run with gpuops (the `register_run` tool, or `gpuops register NAME`) and export the three values it gives you where the job runs:

```bash
export GPUOPS_RUN_ID=run-...  GPUOPS_INGEST_URL=https://...  GPUOPS_INGEST_TOKEN=...
```

Hugging Face Trainer:

```python
from gpuops_reporter.hf import GpuopsCallback

Trainer(model=model, args=args, train_dataset=ds, callbacks=[GpuopsCallback()]).train()
```

PyTorch Lightning:

```python
from gpuops_reporter.lightning import GpuopsCallback

L.Trainer(max_steps=10_000, callbacks=[GpuopsCallback()]).fit(model, datamodule)
```

Plain Python:

```python
from gpuops_reporter import Reporter

with Reporter() as gpuops:
    gpuops.start(config={"lr": 3e-4, "batch_size": 256, "max_steps": 10_000, "grad_clip": 1.0})
    for step in range(1, 10_001):
        loss, grad_norm = train_step()
        gpuops.metrics(step, {"loss": loss, "grad_norm": grad_norm, "lr": sched.get_last_lr()[0]})
        if step % 500 == 0:
            gpuops.checkpoint(step, save(step), loss=loss)
        if gpuops.should_stop:  # cancelled in gpuops
            break
```

Only rank 0 reports (the `RANK` or `SLURM_PROCID` variable). An uncaught exception sends its traceback and marks the run failed; SIGTERM marks it failed with exit code 143, which is how a preemption shows up. See the main README's "Watching runs gpuops did not launch" section for the whole picture.
