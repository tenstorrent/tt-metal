"""Docker sandbox tests for LiveCodeBench grading: every program here runs only inside the grading container.

Run: python -m pytest tests/test_lcb_sandbox.py -q --noconftest -c /dev/null --rootdir=. -p no:cacheprovider
Needs Docker and the pinned python:3.11-slim image (skipped otherwise); real-problem tests need the prepared data.
Covers: hand-written correct solutions pass on real problems (stdin and functional, sys.stdin.buffer, __main__ guard,
names from the official import header), a wrong solution fails, an infinite loop hits the per-test limit, network
and filesystem writes fail, the pids and memory limits hold, the global and host timeouts fire and remove the
container, and the official comparison rules (line strip, Decimal equality, tuple -> list, exact floats).
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lcb  # noqa: E402
import lcb_grade  # noqa: E402
import lcb_solutions as S  # noqa: E402


def _docker_ok() -> bool:
    try:
        r = subprocess.run(["docker", "image", "inspect", lcb_grade.IMAGE], capture_output=True, timeout=30)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _docker_ok(), reason="docker or the pinned python:3.11-slim image unavailable")
needs_data = pytest.mark.skipif(not (lcb.DATA_DIR / "index.jsonl").exists(), reason="LCB data not prepared")
LABEL = "pytest" + str(int(time.time()))


def args(*extra):
    ap = argparse.ArgumentParser()
    lcb_grade.add_grade_args(ap)
    return ap.parse_args(list(extra))


def run(code, tests, a=None):
    a = a or args()
    r = lcb_grade.run_in_sandbox(code, tests, a, LABEL)
    return r, lcb_grade.is_pass(r, len(tests["inputs"])), lcb_grade.outcome_of(r)


def stdin_tests(pairs):
    return {"fn_name": None, "inputs": [p[0] for p in pairs], "outputs": [p[1] for p in pairs]}


@needs_data
@pytest.mark.parametrize("qid", sorted(S.SOLUTIONS))
def test_known_good_solutions_pass(qid):
    t = lcb.load_tests(qid)
    r, ok, out = run(S.SOLUTIONS[qid], t)
    assert ok and out == "passed" and len(r["results"]) == len(t["inputs"]), (r["metadata"], r.get("stderr_tail"))


@needs_data
@pytest.mark.parametrize("qid", sorted(S.WRONG))
def test_wrong_solution_fails(qid):
    r, ok, out = run(S.WRONG[qid], lcb.load_tests(qid))
    assert not ok and out == "wrong_answer"


@needs_data
def test_infinite_loop_times_out():
    t0 = time.time()
    r, ok, out = run(S.INFINITE_LOOP, lcb.load_tests("abc391_a"))
    assert not ok and out == "time_limit" and r["results"] == [-3]
    assert 5 < time.time() - t0 < 30  # per-test limit 6 s, early exit


@needs_data
@pytest.mark.parametrize("code", [S.NETWORK, S.NETWORK_DNS])
def test_network_blocked(code):
    r, ok, out = run(code, lcb.load_tests("abc391_a"))
    assert not ok and out == "runtime_error"
    assert any(s in r["metadata"]["error"] for s in ("unreachable", "resolution", "Errno", "URLError"))


@needs_data
def test_root_read_only():
    r, ok, out = run(S.WRITE_ROOT, lcb.load_tests("abc391_a"))
    e = r["metadata"]["error"]
    assert not ok and ("Read-only" in e or "Permission" in e)


def test_non_root_and_tmpfs():
    code = "import os\nprint(os.getuid(), os.geteuid())\nfd = os.open('/work/x', os.O_CREAT | os.O_WRONLY)\nos.write(fd, b'1')\n"
    r, ok, out = run(code, stdin_tests([("", "65534 65534")]))
    assert ok, r["metadata"]


def test_pids_limit():
    code = (
        "import threading, time\n"
        "ts = [threading.Thread(target=time.sleep, args=(3,)) for _ in range(200)]\n"
        "for t in ts: t.start()\n"
        "print('started')\n"
    )
    r, ok, out = run(code, stdin_tests([("", "started")]))
    assert not ok and out == "runtime_error" and "thread" in r["metadata"]["error"].lower()


def test_memory_limit():
    code = "x = bytearray(1 << 30)\nprint('ok')\n"
    r, ok, out = run(code, stdin_tests([("", "ok")]), args("--mem", "256m"))
    assert not ok and out in ("runtime_error", "global_timeout"), (out, r["metadata"])


def test_global_timeout_when_alarm_ignored():
    code = "import signal\nsignal.signal(signal.SIGALRM, signal.SIG_IGN)\nwhile True:\n    pass\n"
    t0 = time.time()
    r, ok, out = run(code, stdin_tests([("", "1")]), args("--test-timeout", "2"))
    dt = time.time() - t0
    assert not ok and out == "global_timeout" and r["status"] == "ok" and r["results"] == [-1]
    assert 7 < dt < 20  # (2 + 1) x 1 + 5 = 8 s


def test_host_timeout_kills_container():
    code = "import signal\nsignal.signal(signal.SIGALRM, signal.SIG_IGN)\nwhile True:\n    pass\n"
    t0 = time.time()
    r, ok, out = run(code, stdin_tests([("", "1")]), args("--test-timeout", "2", "--host-slack", "-5"))
    assert not ok and r["status"] == "host_timeout" and time.time() - t0 < 10
    time.sleep(1)
    left = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label=lcb.grade.run={LABEL}"], capture_output=True, text=True
    ).stdout.split()
    assert left == []


# --------------------------------------------------------------------------------------------- comparison rules
@pytest.mark.parametrize(
    "code,inp,exp,want",
    [
        ("print('1 2  ')\nprint()\n", "", "1 2\n", True),  # trailing spaces and blank lines stripped
        ("print(1.0)", "", "1", True),  # Decimal equality: 1.0 == 1
        ("print('1e2')", "", "100", True),
        ("print(0.1 + 0.2)", "", "0.3", False),  # exact: no tolerance
        ("print('yes')", "", "Yes", False),  # case matters
        ("print(1)\nprint(2)", "", "1", False),  # line count differs
        ("print('1  2')", "", "1 2", True),  # Decimal path splits on whitespace
        ("import sys\nprint(sum(map(int, sys.stdin.read().split())))", "1 2\n3\n", "6", True),
        ("import sys\nprint(sys.stdin.buffer.read().split()[1].decode())", "a b\n", "b", True),
        ("a = input()\nb = input()\nprint(a + b)", "x\ny\n", "xy", True),
        ("import sys\nsys.exit(0)\nprint('no')", "", "", True),  # SystemExit is swallowed, output so far counts
        ("def main():\n    print(7)\n\nif __name__ == '__main__':\n    main()\n", "", "7", True),
        ("print(gcd(12, 18))", "", "6", True),  # official import header (from math import *)
        ("x = (", "", "1", False),  # syntax error
    ],
)
def test_stdin_rules(code, inp, exp, want):
    r, ok, out = run(code, stdin_tests([(inp, exp)]))
    assert ok == want, (out, r["metadata"])


@pytest.mark.parametrize(
    "body,inp,exp,want",
    [
        ("return (a, b)", "1\n2", "[1, 2]", True),  # tuple -> list
        ("return [a, b]", "1\n2", "[1, 2]", True),
        ("return a / b", "1\n4", "0.25", True),
        ("return 0.1 + 0.2", "1\n2", "0.3", False),  # exact equality
        ("return str(a)", "1\n2", "1", False),  # type matters
        ("return a + b", "1\n2", "3", True),
        ("return a == b", "1\n1", "true", True),  # JSON true -> True
    ],
)
def test_functional_rules(body, inp, exp, want):
    code = f"class Solution:\n    def f(self, a, b):\n        {body}\n"
    r, ok, out = run(code, {"fn_name": "f", "inputs": [inp], "outputs": [exp]})
    assert ok == want, (out, r["metadata"])


def test_functional_missing_method():
    r, ok, out = run(
        "class Solution:\n    def g(self, a):\n        return a\n", {"fn_name": "f", "inputs": ["1"], "outputs": ["1"]}
    )
    assert not ok and out == "runtime_error"


def test_early_exit_on_first_failure():
    r, ok, out = run("print(input())", stdin_tests([("a", "a"), ("b", "x"), ("c", "c")]))
    assert not ok and r["results"] == [True, -2]
