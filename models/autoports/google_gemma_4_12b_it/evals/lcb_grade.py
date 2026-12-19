"""Grade LiveCodeBench replies (OUT/replies.jsonl from lcb.py) in Docker: one container per reply, never on the host.

Used by `lcb.py` (after generation, or `lcb.py --grade-only --out DIR`). Each reply's code runs in its own container:
  docker run --rm -i --network none --read-only --tmpfs /work (workdir) --memory 4g --memory-swap 4g --cpus 1
             --pids-limit 64 --user 65534:65534 --cap-drop ALL --security-opt no-new-privileges
             -v lcb_sandbox.py:/opt/lcb/lcb_sandbox.py:ro -v <numpy dir>:/opt/lcbdeps:ro  python:3.11-slim@sha256:...
with lcb_sandbox.py (the official testing_util semantics) inside; per-test timeout 6 s (official), the sandbox's
global timeout (6+1) x tests + 5 s (official), and a host-side kill at that + 60 s. At most 4 containers at once,
and a container starts only while MemAvailable stays >= 40 GB + its memory limit. Containers carry the label
lcb.grade.run=<run id>; leftovers of this run are removed at the end. Results: OUT/grades.jsonl (one line per
graded reply, keyed by response id + code sha256 + grader settings; grading resumes from it).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import secrets
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

HERE = Path(__file__).resolve().parent
SANDBOX = HERE / "lcb_sandbox.py"
# python:3.11-slim pulled 2026-12-19 (Python 3.11.18; the official runner uses 3.11)
IMAGE = "python@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf"
DEPS = common.WORK / "venvs" / "lcb_sandbox_deps"  # numpy 2.2.6 (cp311 manylinux wheel), mounted read-only
MAX_WORKERS = 4  # host is shared: never more than 4 grading containers
OUTCOME = {-1: "global_timeout", -2: "wrong_answer", -3: "time_limit", -4: "runtime_error"}


def add_grade_args(ap: argparse.ArgumentParser):
    g = ap.add_argument_group("grading (Docker sandbox)")
    g.add_argument("--workers", type=int, default=4, help=f"parallel containers (capped at {MAX_WORKERS})")
    g.add_argument("--test-timeout", type=int, default=6, help="seconds per test (official 6)")
    g.add_argument("--image", default=IMAGE)
    g.add_argument("--mem", default="4g", help="container memory (and memory+swap) limit")
    g.add_argument("--cpus", default="1")
    g.add_argument("--pids", type=int, default=64)
    g.add_argument("--min-free-gb", type=float, default=40.0, help="keep this much host RAM available")
    g.add_argument("--host-slack", type=int, default=60, help="host kill = sandbox global timeout + this (s)")


def mem_available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def _gb(s: str) -> float:
    s = s.lower().strip()
    mult = {"g": 1.0, "m": 1 / 1024, "k": 1 / 2**20}
    return float(s[:-1]) * mult[s[-1]] if s[-1] in mult else float(s) / 2**30


STAGE = common.WORK / "venvs" / "lcb_sandbox_stage"


def stage_sandbox() -> Path:
    """Copy lcb_sandbox.py to a world-readable file (the container user 65534 cannot read the 0660 original) and
    make the numpy dir world-readable. Returns the staged script path (named by content hash)."""
    import os
    import stat

    data = SANDBOX.read_bytes()
    d = STAGE / hashlib.sha256(data).hexdigest()[:16]
    d.mkdir(parents=True, exist_ok=True)
    f = d / "lcb_sandbox.py"
    if not f.exists() or f.read_bytes() != data:
        f.write_bytes(data)
    os.chmod(STAGE, 0o755)
    os.chmod(d, 0o755)
    os.chmod(f, 0o644)
    if DEPS.is_dir():
        for root, dirs, files in os.walk(DEPS):
            for x in [root] + [os.path.join(root, y) for y in dirs]:
                m = os.stat(x).st_mode
                if (m & 0o005) != 0o005:
                    os.chmod(x, m | 0o005)
            for y in files:
                x = os.path.join(root, y)
                m = os.stat(x).st_mode
                if not m & stat.S_IROTH:
                    os.chmod(x, m | 0o004)
    return f


def docker_cmd(name: str, run_label: str, a) -> list[str]:
    cmd = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--label",
        f"lcb.grade.run={run_label}",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/work:rw,nosuid,nodev,size=64m,mode=1777",
        "--workdir",
        "/work",
        "--memory",
        a.mem,
        "--memory-swap",
        a.mem,
        "--cpus",
        str(a.cpus),
        "--pids-limit",
        str(a.pids),
        "--user",
        "65534:65534",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--ulimit",
        "core=0",
        "-e",
        "HOME=/work",
        "-v",
        f"{stage_sandbox()}:/opt/lcb/lcb_sandbox.py:ro",
    ]
    if DEPS.is_dir():
        cmd += ["-v", f"{DEPS}:/opt/lcbdeps:ro"]
    return cmd + [a.image, "python", "-I", "/opt/lcb/lcb_sandbox.py"]


_mem_lock = threading.Lock()


def run_in_sandbox(code: str, tests: dict, a, run_label: str) -> dict:
    """Run one program against its tests in a fresh container; returns the sandbox's output plus host status."""
    n = len(tests["inputs"])
    nonce = "LCBRESULT_" + secrets.token_hex(16) + ":"
    job = {
        "code": code,
        "inputs": tests["inputs"],
        "outputs": tests["outputs"],
        "fn_name": tests["fn_name"],
        "timeout": a.test_timeout,
        "nonce": nonce,
    }
    name = f"lcbgrade_{run_label[:8]}_{uuid.uuid4().hex[:10]}"
    host_timeout = (a.test_timeout + 1) * n + 5 + a.host_slack
    need = a.min_free_gb + _gb(a.mem)
    with _mem_lock:  # one launch at a time while checking memory
        waited = 0.0
        while mem_available_gb() < need:
            if waited == 0:
                print(f"  waiting: MemAvailable {mem_available_gb():.0f} GB < {need:.0f} GB", flush=True)
            time.sleep(5)
            waited += 5
        proc = subprocess.Popen(
            docker_cmd(name, run_label, a), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    t0 = time.time()
    status = "ok"
    try:
        out, err = proc.communicate(json.dumps(job).encode("utf-8"), timeout=host_timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        out, err = proc.communicate()
        status = "host_timeout"
    res = None
    for line in out.decode("utf-8", "replace").splitlines()[::-1]:
        if line.startswith(nonce):
            res = json.loads(line[len(nonce) :])
            break
    if res is None:
        status = status if status != "ok" else f"no_result(rc={proc.returncode})"
        res = {"results": [-1] * n, "metadata": {"error_code": -1, "error_message": status}}
    res["status"] = status
    res["docker_rc"] = proc.returncode
    res["host_wall_s"] = round(time.time() - t0, 2)
    if status != "ok":
        res["stderr_tail"] = err.decode("utf-8", "replace")[-500:]
    return res


def outcome_of(res: dict) -> str:
    r = res["results"]
    if r and all(x is True or (not isinstance(x, bool) and x > 0) for x in r):
        return "passed"
    bad = [x for x in r if not (x is True)]
    if res.get("metadata", {}).get("error_code") == -5:
        return "runner_error"
    if not bad:
        return "no_tests"
    x = bad[0]
    if x is False:
        return "wrong_answer"
    return OUTCOME.get(x, f"code_{x}")


def is_pass(res: dict, n_tests: int) -> bool:
    """Official: np.all(results > 0) over the returned list; the list must cover every test (early exit = fail)."""
    r = res["results"]
    return len(r) == n_tests and all(x is True or (not isinstance(x, bool) and x > 0) for x in r)


def load_replies(out: Path) -> list[dict]:
    """First successful record per (task_id, repeat), as qa_runner keeps them."""
    recs, seen = [], set()
    p = out / "replies.jsonl"
    if not p.exists():
        return recs
    for line in p.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            key = (r["task_id"], r["repeat"])
            if not r.get("error") and key not in seen:
                seen.add(key)
                recs.append(r)
    return recs


def grade_key(r: dict, a) -> str:
    code = r.get("pred")
    h = hashlib.sha256((code if code is not None else "\0none").encode("utf-8")).hexdigest()[:16]
    return f"{r['task_id']}#{r['repeat']}|{r.get('response_id')}|{h}|t{a.test_timeout}|{a.image[-12:]}"


def cleanup(run_label: str):
    ids = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label=lcb.grade.run={run_label}"], capture_output=True, text=True
    ).stdout.split()
    if ids:
        subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)
    return len(ids)


def grade_dir(out: Path, a, data_dir: Path) -> tuple[list[dict], dict]:
    """Grade every successful reply in out/replies.jsonl not yet in out/grades.jsonl; return graded records."""
    import lcb

    if not SANDBOX.exists():
        raise FileNotFoundError(SANDBOX)
    workers = max(1, min(a.workers, MAX_WORKERS))
    recs = load_replies(out)
    gpath = out / "grades.jsonl"
    done = {}
    if gpath.exists():
        for line in gpath.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                g = json.loads(line)
                done[g["key"]] = g
    todo = [r for r in recs if grade_key(r, a) not in done]
    run_label = uuid.uuid4().hex
    print(
        f"grading: {len(recs)} replies, {len(recs) - len(todo)} already graded, {len(todo)} to grade "
        f"({workers} containers, {a.test_timeout} s per test, image {a.image[:30]}...)",
        flush=True,
    )
    tests_cache: dict = {}
    lock = threading.Lock()
    t0 = time.time()

    def one(r):
        qid = r["question_id"]
        with lock:
            if qid not in tests_cache:
                tests_cache[qid] = lcb.load_tests(qid, data_dir)
            tests = tests_cache[qid]
        n = len(tests["inputs"])
        if r.get("pred") is None:
            res = {"results": [], "metadata": {"error_message": "no code block"}, "status": "not_run"}
            outcome, passed = "no_code", False
        else:
            res = run_in_sandbox(r["pred"], tests, a, run_label)
            passed = is_pass(res, n)
            outcome = "passed" if passed else outcome_of(res)
            if not passed and outcome == "passed":
                outcome = "incomplete"
        return {
            "key": grade_key(r, a),
            "task_id": r["task_id"],
            "repeat": r["repeat"],
            "response_id": r.get("response_id"),
            "question_id": qid,
            "passed": passed,
            "outcome": outcome,
            "n_tests": n,
            "n_run": len(res["results"]),
            "results_tail": res["results"][-3:],
            "metadata": res.get("metadata"),
            "status": res.get("status"),
            "sandbox_wall_s": res.get("wall_s"),
            "host_wall_s": res.get("host_wall_s"),
            "stderr_tail": res.get("stderr_tail"),
            "graded_at": common.now_utc(),
            "grader": {"test_timeout": a.test_timeout, "image": a.image, "mem": a.mem, "cpus": a.cpus},
        }

    try:
        with cf.ThreadPoolExecutor(workers) as ex, open(gpath, "a", encoding="utf-8") as fh:
            futs = [ex.submit(one, r) for r in todo]
            for i, f in enumerate(cf.as_completed(futs), 1):
                g = f.result()
                with lock:
                    fh.write(json.dumps(g) + "\n")
                    fh.flush()
                    done[g["key"]] = g
                print(
                    f"  [grade {i}/{len(todo)}] {g['task_id']}#{g['repeat']} {g['outcome']} "
                    f"({g['n_run']}/{g['n_tests']} tests, {g['host_wall_s']}s)",
                    flush=True,
                )
    finally:
        left = cleanup(run_label)
        if left:
            print(f"removed {left} leftover grading containers", flush=True)
    graded = []
    for r in recs:
        g = done[grade_key(r, a)]
        graded.append({**r, "passed": g["passed"], "grade": g})
    stats = {
        "graded_now": len(todo),
        "wall_s": round(time.time() - t0, 1),
        "workers": workers,
        "test_timeout_s": a.test_timeout,
        "image": a.image,
        "limits": {"memory": a.mem, "cpus": a.cpus, "pids": a.pids, "network": "none", "user": "65534:65534"},
        "host_timeouts": sum(1 for r in graded if r["grade"].get("status") == "host_timeout"),
        "sandbox_failures": sum(1 for r in graded if (r["grade"].get("status") or "").startswith("no_result")),
    }
    return graded, stats
