"""Run jobs as local subprocesses.

This is the zero-dependency backend for development and tests. Each job runs
under a small supervisor (`gpuops.backends.local_runner`) that captures output
to a log file and records the exit code, so status survives a server restart:
the reference is just the job directory and the supervisor's pid.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

from .base import BackendError, JobSpec, JobState, JobStatus, LogChunk


def _pid_alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    # Field 3 is the state; a zombie has exited and is only waiting to be reaped.
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


class LocalBackend:
    name = "local"

    def __init__(self, job_dir: str | Path, python: str | None = None) -> None:
        self.job_dir = Path(job_dir).resolve()
        self.python = python or sys.executable

    def _dir(self, run_id: str) -> Path:
        return self.job_dir / run_id

    def submit(self, spec: JobSpec) -> str:
        workdir = self._dir(spec.run_id)
        workdir.mkdir(parents=True, exist_ok=True)
        log_file = workdir / "output.log"
        exit_file = workdir / "exit_code"
        exit_file.unlink(missing_ok=True)
        argv = [self.python if a == "{python}" else a for a in spec.argv]
        cmd = [
            self.python,
            "-m",
            "gpuops.backends.local_runner",
            "--log-file",
            str(log_file),
            "--exit-file",
            str(exit_file),
            "--",
            *argv,
        ]
        # stdout and stderr share one log file, so keep Python unbuffered or the two
        # streams land out of order (stderr first, stdout only when a buffer fills).
        env = {**os.environ, "PYTHONUNBUFFERED": "1", **spec.env}
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                cwd=workdir,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            raise BackendError(f"could not start job: {exc}") from exc
        # Reap the supervisor when it exits so it never lingers as a zombie.
        threading.Thread(target=proc.wait, daemon=True).start()
        return json.dumps({"pid": proc.pid, "dir": str(workdir)})

    @staticmethod
    def _parse(ref: str) -> tuple[int, Path]:
        data = json.loads(ref)
        return int(data["pid"]), Path(data["dir"])

    def status(self, ref: str) -> JobStatus:
        pid, workdir = self._parse(ref)
        exit_file = workdir / "exit_code"
        if exit_file.exists():
            text = exit_file.read_text().strip()
            if text:
                code = int(text)
                state = JobState.SUCCEEDED if code == 0 else JobState.FAILED
                return JobStatus(state, exit_code=code)
        if _pid_alive(pid):
            return JobStatus(JobState.RUNNING)
        if exit_file.exists():  # written between the two checks
            return self.status(ref)
        return JobStatus(JobState.FAILED, message="job supervisor exited without recording an exit code")

    def logs(self, ref: str, since: int = 0, limit: int = 200) -> LogChunk:
        _, workdir = self._parse(ref)
        log_file = workdir / "output.log"
        lines: list[str] = []
        if log_file.exists():
            with log_file.open("r", errors="replace") as fh:
                for i, line in enumerate(fh):
                    if i < since:
                        continue
                    if len(lines) >= limit:
                        break
                    lines.append(line.rstrip("\n"))
        finished = self.status(ref).state in (JobState.SUCCEEDED, JobState.FAILED)
        return LogChunk(lines=lines, next_since=since + len(lines), finished=finished)

    def cancel(self, ref: str) -> None:
        pid, _ = self._parse(ref)
        # Signal the supervisor only; it forwards SIGTERM to the job exactly once. Signalling the
        # whole process group would deliver it twice. If the supervisor is gone, fall back to the group.
        with contextlib.suppress(ProcessLookupError):
            if _pid_alive(pid):
                os.kill(pid, signal.SIGTERM)
            else:
                os.killpg(pid, signal.SIGTERM)
