# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Locking, hang handling and exit codes of .claude/scripts/run_test.sh, with a
fake worktree, pytest and tt-smi."""

import fcntl
import os
import subprocess
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / ".claude" / "scripts" / "run_test.sh"

# Logs its arguments, then acts by phase: PRODUCER_RC / CONSUMER_RC / CONSUMER_SLEEP.
FAKE_PYTEST = """#!/bin/bash
echo "pytest $*" >>"$FAKE_LOG"
trap 'echo "nanobind: leaked 1 instances!"' EXIT  # as real runs end
if [[ "$*" == *"--co "* ]]; then echo "${COLLECTED:-7 tests collected in 0.10s}"; exit; fi
if [[ "$*" == *--compile-producer* ]]; then exit "${PRODUCER_RC:-0}"; fi
echo "consumer started"
sleep "${CONSUMER_SLEEP:-0}"
echo "consumer finished" >>"$FAKE_LOG"
if [[ -n "${NOT_COMPILED:-}" && "$*" =~ --junitxml=([^ ]+) ]]; then
  echo '<skipped type="pytest.skip" message="no ELFs: the compile session">' >"${BASH_REMATCH[1]}"
fi
exit "${CONSUMER_RC:-0}"
"""


class Runner:
    def __init__(self, root: Path):
        self.root = root
        self.log = root / "calls.log"
        self.lock = root / "device.lock"
        self.bin = root / "bin"
        self.bin.mkdir()
        self.log.touch()
        (root / "tests/.venv/bin").mkdir(parents=True)
        (root / "tests/.venv/bin/activate").touch()
        tests = root / "tests/python_tests"
        (tests / "quasar").mkdir(parents=True)
        for name in ("test_a.py", "test_b.py", "quasar/test_q_quasar.py"):
            (tests / name).touch()
        self.fake("pytest", FAKE_PYTEST)
        self.fake("tt-smi", '#!/bin/bash\necho "tt-smi $*" >>"$FAKE_LOG"\n')

    def fake(self, name: str, text: str):
        (self.bin / name).write_text(text)
        (self.bin / name).chmod(0o755)

    def __call__(self, command, *args, arch="blackhole", tests=("test_a.py",), **env):
        return subprocess.run(
            ["bash", SCRIPT, command, "--worktree", self.root, "--arch", arch]
            + ["--lock", self.lock, "--test", *tests, *args],
            env={
                **os.environ,
                "PATH": f"{self.bin}:{os.environ['PATH']}",
                "FAKE_LOG": str(self.log),
                "HANG_POLL_SECS": "1",
                "HANG_STALL_SILICON": "3",
                "HANG_STALL_QUASAR": "3",
                **{key: str(value) for key, value in env.items()},
            },
            capture_output=True,
            text=True,
            timeout=60,
        )

    def calls(self) -> str:
        return self.log.read_text()


@pytest.fixture
def run(tmp_path):
    return Runner(tmp_path)


@pytest.fixture
def held_lock(run):
    with open(run.lock, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield handle


def test_waiting_for_the_lock_is_not_a_hang(run, held_lock):
    timer = threading.Timer(6, fcntl.flock, (held_lock, fcntl.LOCK_UN))
    timer.start()
    result = run("simulate")
    timer.join()
    assert result.returncode == 0, result.stderr
    assert "tt-smi" not in run.calls()


def test_lock_timeout_is_an_environment_error(run, held_lock):
    result = run("simulate", "--lock-timeout", "5")
    assert result.returncode == 3, result.stderr
    assert "ENV_ERROR" in result.stderr
    assert run.calls() == ""


def test_hang_is_reported_and_cleaned_up_under_the_lock(run):
    run.fake(
        "tt-smi",
        "#!/bin/bash\n"
        f'if flock --nonblock "{run.lock}" true; then echo "tt-smi unlocked"; '
        'else echo "tt-smi locked"; fi >>"$FAKE_LOG"\n',
    )
    result = run("simulate", CONSUMER_SLEEP=30)
    assert result.returncode == 5, result.stderr
    assert "tt-smi locked" in run.calls()
    assert "consumer finished" not in run.calls()
    with open(run.lock, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_hang_cleanup_spares_other_runs(run):
    # A consumer of another run, for example on the card of another architecture.
    other = subprocess.Popen(
        ["bash", "-c", "exec -a 'pytest --compile-consumer other' sleep 60"]
    )
    try:
        assert run("simulate", CONSUMER_SLEEP=30).returncode == 5
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


@pytest.mark.parametrize(
    "command, env, code, verdict",
    [
        ("run", {}, 0, "PASS"),
        ("run", {"CONSUMER_RC": 1}, 1, "FAIL"),
        ("simulate", {"CONSUMER_RC": 2}, 1, "FAIL"),
        ("run", {"PRODUCER_RC": 1}, 2, "COMPILE_FAIL"),
        ("compile", {"PRODUCER_RC": 1}, 2, "COMPILE_FAIL"),
        ("compile", {"PRODUCER_RC": 5}, 4, "BAD_ARGS"),
        ("run", {"PRODUCER_RC": 5}, 4, "BAD_ARGS"),
        ("simulate", {"CONSUMER_RC": 5}, 4, "BAD_ARGS"),
    ],
)
def test_exit_codes(run, command, env, code, verdict):
    result = run(command, **env)
    assert result.returncode == code, result.stderr
    assert f"=== RUN_LLK_TESTS_VERDICT === {verdict} " in result.stderr


@pytest.mark.parametrize("exit_code, reported", [(0, 4), (1, 1)])
def test_variants_without_elfs_do_not_pass(run, exit_code, reported):
    result = run("simulate", NOT_COMPILED=1, CONSUMER_RC=exit_code)
    assert result.returncode == reported
    assert "ERROR: 1 selected variant(s) did not run" in result.stderr


@pytest.mark.parametrize(
    "line, count",
    [
        ("7 tests collected in 0.10s", "7"),
        ("1 test collected in 0.10s", "1"),
        ("5/7 tests collected (2 deselected) in 0.10s", "5"),
    ],
)
def test_count_ignores_output_after_the_summary(run, line, count):
    result = run("count", COLLECTED=line)
    assert result.returncode == 0 and result.stdout == f"{count}\n"
    assert f"elf={count} runtime={count}" in result.stderr


def test_several_files_reach_both_phases(run):
    assert run("run", "--k", "a or b", tests=("test_a.py", "test_b.py")).returncode == 0
    producer, consumer = [
        line for line in run.calls().splitlines() if line.startswith("pytest")
    ]
    assert producer.endswith("-k a or b test_a.py test_b.py")
    assert consumer.endswith("-k a or b test_a.py test_b.py")


def test_test_id_takes_one_file(run):
    result = run("run", "--test-id", "x", tests=("test_a.py", "test_b.py"))
    assert result.returncode == 4


def test_quasar_id_printed_by_pytest_is_accepted(run):
    test_id = "test_q_quasar.py::test_q[formats:A->B-dims:[32, 32]]"
    result = run(
        "run",
        "--test-id",
        f"quasar/{test_id}",
        arch="quasar",
        tests=("test_q_quasar.py",),
    )
    assert result.returncode == 0, result.stderr
    calls = [line for line in run.calls().splitlines() if line.startswith("pytest")]
    assert len(calls) == 2 and all(line.endswith(f" {test_id}") for line in calls)
