# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The profiled child is started through a shell, so the arguments tracy received must survive it."""

import subprocess
import sys

import pytest

from tracy.__main__ import workload_command


def _split_by_shell(command):
    output = subprocess.run(f"printf '%s\\0' {command}", shell=True, check=True, capture_output=True, text=True)
    return output.stdout.split("\0")[:-1]


@pytest.mark.parametrize(
    "options, workload",
    [
        (["-m"], ["pytest", "test_demo.py", "-k", "test_a or test_b"]),
        (["-m"], ["pytest", "test_demo.py::test_p[x (1)]"]),
        (["-o", "/tmp/my reports", "-n", "llama prefill", "-m"], ["pytest", "test_demo.py"]),
    ],
)
def test_arguments_reach_the_child_unchanged(options, workload):
    command = workload_command(options + workload, workload)

    assert _split_by_shell(command) == options + workload


def test_command_given_as_one_string_is_split_by_the_shell():
    workload = ["pytest test_demo.py -k 'test_a or test_b'"]

    command = workload_command(["-m"] + workload, workload)

    assert _split_by_shell(command) == ["-m", "pytest", "test_demo.py", "-k", "test_a or test_b"]


def test_script_path_with_a_space_is_one_argument(tmp_path):
    script = tmp_path / "my script.py"
    script.write_text("")

    command = workload_command([str(script)], [str(script)])

    assert _split_by_shell(command) == [str(script)]


def test_non_python_workload_receives_its_arguments_unchanged(tmp_path):
    script = tmp_path / "workload.sh"
    script.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    script.chmod(0o755)

    command = [sys.executable, "-m", "tracy", "--no-capture-tool", str(script), "a or b", "x (1)"]
    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert result.stdout.splitlines()[-2:] == ["a or b", "x (1)"]
