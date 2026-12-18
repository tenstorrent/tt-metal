"""Run a committed module on an idle QB2 with timeout and hang diagnostics."""

import argparse
import datetime
import fcntl
import os
import signal
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = HERE / ".work"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def idle():
    nodes = sorted(Path("/dev/tenstorrent").glob("[0-9]"))
    assert len(nodes) == 4
    status = sp.run(["lsof", "-w", *nodes], capture_output=True, text=True)
    if status.returncode != 1 or status.stdout or status.stderr:
        raise RuntimeError(f"Cannot confirm idle devices {status.stdout} {status.stderr}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--stall", type=int, default=180)
    p.add_argument("module")
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    os.chdir(ROOT)
    WORK.mkdir(exist_ok=True)
    lock = (WORK / "job.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    idle()
    rev = sp.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    name = f"{int(time.time())}-{rev[:10]}"
    snapshot = WORK / name
    snapshot.mkdir()
    # Separate transient sources from persistent logs so cleanup cannot race
    # repository-wide static analysis on the next commit.
    source = tempfile.TemporaryDirectory(prefix="nemochonk-")
    archive = sp.check_output(["git", "archive", rev, HERE.relative_to(ROOT)])
    sp.run(["tar", "-xf", "-"], cwd=source.name, input=archive, check=True)
    env = dict(os.environ, TT_METAL_HOME=str(ROOT), PYTHONPATH=f"{source.name}:{ROOT}", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-m", "models.autoports.nemochonk." + a.module, *a.args]
    log = snapshot / "output.log"
    with (WORK / "jobs.log").open("a", buffering=1) as jobs, log.open("w") as out:
        print(now(), rev, name, cmd, file=jobs)
        print(log, flush=True)
        proc = sp.Popen(cmd, cwd=snapshot, env=env, stdout=out, stderr=sp.STDOUT, start_new_session=True)
        start = time.monotonic()
        try:
            while proc.poll() is None:
                if time.monotonic() - start > a.timeout or time.time() - log.stat().st_mtime > a.stall:
                    print(now(), "watchdog", file=jobs)
                    try:
                        diag = sp.Popen([sys.executable, "tools/tt-triage.py"], stdout=out, stderr=sp.STDOUT, env=env)
                        diag.wait(timeout=30)
                    except sp.TimeoutExpired:
                        print("triage timed out", file=jobs)
                        # A power-state ioctl can block until the holder exits.
                        diag.kill()
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        diag.wait(timeout=30)
                    break
                time.sleep(1)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            print(now(), name, proc.returncode, file=jobs)
            idle()
        # Regenerate the exported sources from the logged Git revision.
        # Retain job logs and generated diagnostics, avoid accumulating copies.
        source.cleanup()
        data = log.read_text(errors="replace")
        print(data[-2400:])
        if proc.returncode < 0 or any(
            term in data for term in ("TT_FATAL", "TT_THROW", "TT_ASSERT", "force killing remaining process EngineCore")
        ):
            print(now(), "unclean exit, resetting QB2", file=jobs)
            sp.run([Path.home() / ".tenstorrent-venv/bin/tt-smi", "-r"], timeout=120, check=True)
            time.sleep(60)
            idle()
        return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
