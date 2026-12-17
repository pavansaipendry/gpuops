"""Supervisor for one local job: run it, capture its output, record its exit code.

    python -m gpuops.backends.local_runner --log-file out.log --exit-file code -- cmd args...

SIGTERM is forwarded to the job so it can checkpoint before it stops.
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-file", required=True)
    parser.add_argument("--exit-file", required=True)
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        parser.error("no command given")

    exit_file = Path(args.exit_file)
    with open(args.log_file, "ab", buffering=0) as log:
        try:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        except OSError as exc:
            log.write(f"gpuops: could not start job: {exc}\n".encode())
            exit_file.write_text("127")
            return 127

        def forward(signum: int, _frame: object) -> None:
            child.send_signal(signum)

        signal.signal(signal.SIGTERM, forward)
        signal.signal(signal.SIGINT, forward)
        code = child.wait()
        # A job killed by a signal reports -N; record it the way a shell would (128 + N).
        if code < 0:
            code = 128 - code
    tmp = exit_file.with_suffix(".tmp")
    tmp.write_text(str(code))
    tmp.replace(exit_file)
    return code


if __name__ == "__main__":
    sys.exit(main())
