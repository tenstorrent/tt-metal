"""F349 (owner 2026-12-07, DeepSeek-V4.1 MO.1): the code under test leaves out test modules no gate unit runs, so an
edit of another test file (a probe, a perf test) does not make every passed unit stale; the gate's own tests, the
helpers and conftest.py still count."""

from models.demos.common.bringup.core import gate as G
from models.demos.common.bringup.core import stamps


def _write(repo, rel, text):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_only_the_gates_own_test_modules_count(sandbox):
    repo = sandbox.repo
    for rel in (
        "src/tests/test_gate_one.py",
        "src/tests/test_probe.py",
        "src/tests/helpers.py",
        "src/tests/conftest.py",
    ):
        _write(repo, rel, "x = 1\n")
    tests = {"src/tests/test_gate_one.py"}
    key = lambda: stamps.under_test_key(repo, sandbox.spec, ["src"], tests=tests)  # noqa: E731
    before = key()
    _write(repo, "src/tests/test_probe.py", "x = 2\n")  # a test no unit runs
    assert key() == before
    for rel in ("src/tests/test_gate_one.py", "src/tests/helpers.py", "src/tests/conftest.py"):
        _write(repo, rel, "y = 3\n")
        assert key() != before, rel
        before = key()


def test_a_folder_argument_runs_every_test_under_it(sandbox):
    repo = sandbox.repo
    _write(repo, "src/tests/packed/test_a.py", "x = 1\n")
    key = lambda: stamps.under_test_key(repo, sandbox.spec, ["src"], tests={"src/tests/packed"})  # noqa: E731
    before = key()
    _write(repo, "src/tests/packed/test_a.py", "x = 2\n")
    assert key() != before


def test_gate_tests_reads_the_units_commands():
    task = {
        "id": "T.1",
        "gate": {
            "cmd": "BRINGUP_CHUNK=8192 scripts/run_safe_pytest.sh --run-all --no-precompile m/tests/test_a.py::test_x"
            " && A=1 scripts/run_safe_pytest.sh --run-all m/tests/packed"
        },
    }
    assert G.gate_tests(task, {"T.1": task}) == {"m/tests/test_a.py", "m/tests/packed"}
    assert G.gate_tests({"id": "T.2", "gate": {"cmd": "true"}}, {}) is None
