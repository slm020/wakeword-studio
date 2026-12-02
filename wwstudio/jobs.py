"""Background jobs: one at a time (the GPU is shared), detached so they survive closing the browser."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

from .config import HOME, child_env, env_python

STATE = HOME / "jobs"
CURRENT = STATE / "current.json"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # zombie / reused pid check
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.split(") ")[-1][0] != "Z"
    except OSError:
        return True


def current() -> dict | None:
    if not CURRENT.exists():
        return None
    try:
        job = json.loads(CURRENT.read_text())
    except ValueError:
        return None
    done = Path(job["log"]).with_suffix(".exit")
    if done.exists():
        job["exit"] = int(done.read_text().strip() or 1)
        job["running"] = False
    else:
        job["running"] = _alive(job["pid"])
        if not job["running"]:
            job["exit"] = -1  # killed / crashed without writing an exit code
    return job


def start(title: str, args: list[str]) -> dict:
    job = current()
    if job and job["running"]:
        raise RuntimeError(f"Another job is running: {job['title']}. Wait for it or press Stop.")
    STATE.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = STATE / f"{stamp}.log"
    env = child_env("voice")
    env["WWSTUDIO_JOB_EXIT"] = str(log.with_suffix(".exit"))
    with open(log, "w") as lf:
        lf.write(f"# {title}\n# {' '.join(args)}\n")
        lf.flush()
        proc = subprocess.Popen([env_python("voice"), "-u", "-m", "wwstudio.cli", *args], stdout=lf,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                start_new_session=True)
    job = {"pid": proc.pid, "title": title, "args": args, "log": str(log), "started": time.time()}
    CURRENT.write_text(json.dumps(job))
    return job


def stop() -> str:
    job = current()
    if not job or not job["running"]:
        return "Nothing is running."
    try:
        os.killpg(job["pid"], signal.SIGTERM)
        for _ in range(20):
            time.sleep(0.25)
            if not _alive(job["pid"]):
                break
        else:
            os.killpg(job["pid"], signal.SIGKILL)
    except ProcessLookupError:
        pass
    Path(job["log"]).with_suffix(".exit").write_text("143")
    with open(job["log"], "a") as lf:
        lf.write("\nStopped by user.\n")
    return f"Stopped: {job['title']}"


def tail(job: dict | None, lines: int = 40) -> str:
    if not job:
        return ""
    try:
        with open(job["log"], "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 64000))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    text = text.replace("\r", "\n")
    keep = [l for l in text.splitlines() if l.strip() and not l.startswith("PROGRESS ")]
    return "\n".join(keep[-lines:])


STEP = re.compile(r"Step #(\d+)")
PROG = re.compile(r"^PROGRESS (.+) (\d+)/(\d+)$", re.M)


def progress(job: dict | None) -> str:
    """Short human status line from the log."""
    if not job:
        return "No job has run yet."
    try:
        with open(job["log"], "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 200000))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        text = ""
    mins = (time.time() - job["started"]) / 60
    state = "running" if job["running"] else ("finished" if job.get("exit") == 0 else
                                              ("stopped" if job.get("exit") == 143 else "FAILED"))
    parts = [f"{job['title']}: {state}, {mins:.0f} min"]
    steps = STEP.findall(text)
    if steps:
        parts.append(f"training step {steps[-1]}")
    prog = PROG.findall(text)
    if prog and job["running"]:
        label, done, tot = prog[-1]
        parts.append(f"{label} {done}/{tot}")
    return " · ".join(parts)
