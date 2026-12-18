# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Which tests marked llk_sweep a run selects (helpers/llk_pytest_plugin.py: llk_sweep marker, _thin_sweep, pytest_ignore_collect).

A test marked llk_sweep is a study sweep: a default run leaves it out, LLK_SWEEP_ALL=1 runs all of it, LLK_SWEEP_STRIDE=n one id in n (chosen by
a hash of the node id), a test id named on the command line or in --node-list runs, and the perf runner (--perf-splits) leaves it out. A module
whose top-level pytestmark carries llk_sweep (read from the syntax tree, in whatever form) is not collected from a default directory run, is
collected when its file is named, and is collected and thinned by the stride under LLK_SWEEP_STRIDE. Each test collects small modules in a child
pytest, as a run would, and compares the selected ids.
"""

import functools
import os
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import pytest

PYTHON_TESTS = Path(__file__).resolve().parents[2] / "python_tests"

# run_hardware_free.sh passes --timeout=120; the child has to give up first, so that its output is reported rather than lost with it.
TIMEOUT_SECONDS = 90

FUNCTION_MARK = """import pytest


@pytest.mark.llk_sweep
@pytest.mark.parametrize("x", range(12))
def test_sweep(x):
    pass


@pytest.mark.parametrize("y", range(3))
def test_plain(y):
    pass
"""

MODULE_MARK = """import pytest

pytestmark = pytest.mark.llk_sweep


@pytest.mark.parametrize("z", range(4))
def test_module_sweep(z):
    pass
"""

# The forms a Black-formatted module can spell its mark in, and a plain module that only mentions the assignment in its docstring.
LIST_MARK = """import pytest

pytestmark = [
    pytest.mark.skipif(False, reason="never"),
    pytest.mark.llk_sweep,
]


@pytest.mark.parametrize("a", range(3))
def test_listed(a):
    pass
"""

ALIAS_MARK = """import pytest

STUDY = pytest.mark.llk_sweep
pytestmark = STUDY


@pytest.mark.parametrize("b", range(2))
def test_aliased(b):
    pass
"""

DOCSTRING_ONLY = '''"""A plain module: the next line is documentation, not an assignment.

pytestmark = pytest.mark.llk_sweep
"""

import pytest


@pytest.mark.parametrize("c", range(2))
def test_documented(c):
    pass
'''


# The final binding of pytestmark decides what the module carries: a mark that a later assignment replaces is gone, one that an augmented
# assignment extends is kept, and an alias rebound before it is read no longer carries the mark.
REPLACED_MARK = """import pytest

pytestmark = pytest.mark.llk_sweep
pytestmark = []


@pytest.mark.parametrize("d", range(2))
def test_replaced(d):
    pass
"""

REPLACED_ALIAS = """import pytest

STUDY = pytest.mark.llk_sweep
STUDY = []
pytestmark = STUDY


@pytest.mark.parametrize("e", range(3))
def test_rebound_alias(e):
    pass
"""

EXTENDED_MARK = """import pytest

pytestmark = pytest.mark.llk_sweep
pytestmark += [pytest.mark.skipif(False, reason="never")]


@pytest.mark.parametrize("f", range(2))
def test_extended(f):
    pass
"""

LATE_MARK = """import pytest

pytestmark = []
pytestmark = [pytest.mark.llk_sweep]


@pytest.mark.parametrize("g", range(2))
def test_late(g):
    pass
"""

ADDED_MARK = """import pytest

pytestmark = [pytest.mark.skipif(False, reason="never")]
pytestmark += [pytest.mark.llk_sweep]


@pytest.mark.parametrize("h", range(2))
def test_added(h):
    pass
"""


@pytest.fixture(scope="module")
def study_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("sweep")
    (d / "test_fn_mark.py").write_text(FUNCTION_MARK)
    (d / "test_mod_mark.py").write_text(MODULE_MARK)
    return d


@pytest.fixture(scope="module")
def form_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("forms")
    (d / "test_list_mark.py").write_text(LIST_MARK)
    (d / "test_alias_mark.py").write_text(ALIAS_MARK)
    (d / "test_docstring_only.py").write_text(DOCSTRING_ONLY)
    return d


@pytest.fixture(scope="module")
def rebind_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("rebind")
    (d / "test_replaced_mark.py").write_text(REPLACED_MARK)
    (d / "test_replaced_alias.py").write_text(REPLACED_ALIAS)
    (d / "test_extended_mark.py").write_text(EXTENDED_MARK)
    (d / "test_late_mark.py").write_text(LATE_MARK)
    (d / "test_added_mark.py").write_text(ADDED_MARK)
    return d


def run_child(*args, **env):
    """A child pytest that only collects, in the environment a run would have plus env; its CompletedProcess."""
    child = {k: v for k, v in os.environ.items() if not k.startswith("LLK_SWEEP")}
    # The children of tests running side by side must not share this session's artefact tree: a hardware-free session wipes its
    # order_records folder on startup, so a shared run id makes concurrent children fail with FileExistsError.
    child.pop("LLK_HARDWARE_FREE_RUN_ID", None)
    child.update(CHIP_ARCH="blackhole", LLK_HARDWARE_FREE="1", **env)
    with tempfile.TemporaryDirectory(prefix="llk-sweep-child-") as scratch:
        child["RUNNER_TEMP"] = scratch
        try:
            return subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-c",
                    "pytest.ini",
                    "--rootdir=.",
                    "--confcutdir=.",
                    "-p",
                    "helpers.llk_pytest_plugin",
                    "-p",
                    "no:cacheprovider",
                    "--collect-only",
                    "-q",
                    *map(str, args),
                ],
                cwd=PYTHON_TESTS,
                env=child,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as hung:
            pytest.fail(
                f"the child pytest did not finish within {TIMEOUT_SECONDS}s: {hung.stdout!r} {hung.stderr!r}"
            )


def collect(*args, **env):
    """The ids a run with these arguments and environment selects, grouped by test name."""
    return _collect(tuple(map(str, args)), tuple(sorted(env.items())))


@functools.lru_cache(maxsize=None)
def _collect(args, env):
    # Collecting costs seconds of imports per child, and several tests ask the same question.
    out = run_child(*args, **dict(env))
    assert out.returncode in (0, 5), out.stdout[-2000:] + out.stderr[-2000:]
    ids = {"test_sweep": [], "test_plain": [], "test_module_sweep": []}
    for line in out.stdout.splitlines():
        m = re.match(r".*::(test_\w+)\[.*\]$", line.strip())
        if m:
            ids.setdefault(m.group(1), []).append(line.strip())
    return {k: len(v) for k, v in ids.items()}, ids


def counts(*args, **env):
    return collect(*args, **env)[0]


def node_ids(module, name, count):
    """The ids a child pytest prints (a run of the module's directory) for the parameters 0..count-1 of a test of the module."""
    return [f"{module}::{name}[{i}]" for i in range(count)]


def thinned_by(stride, ids):
    return [i for i in ids if zlib.crc32(i.encode()) % stride == 0]


def test_a_default_directory_run_leaves_the_study_tests_out(study_dir):
    assert counts(study_dir) == {
        "test_sweep": 0,
        "test_plain": 3,
        "test_module_sweep": 0,
    }


@pytest.mark.parametrize(
    "module, expected",
    [
        (
            "test_mod_mark.py",
            {"test_sweep": 0, "test_plain": 0, "test_module_sweep": 4},
        ),
        ("test_fn_mark.py", {"test_sweep": 0, "test_plain": 3, "test_module_sweep": 0}),
    ],
)
def test_a_named_file_runs_a_module_marked_study_but_thins_a_function_mark(
    study_dir, module, expected
):
    assert counts(study_dir / module) == expected


def test_llk_sweep_all_runs_everything(study_dir):
    assert counts(study_dir, LLK_SWEEP_ALL="1") == {
        "test_sweep": 12,
        "test_plain": 3,
        "test_module_sweep": 4,
    }


def test_a_stride_keeps_the_ids_whose_hash_is_a_multiple(study_dir):
    kept = collect(study_dir, LLK_SWEEP_STRIDE="3")[1]
    expected = thinned_by(3, node_ids("test_fn_mark.py", "test_sweep", 12))
    assert kept["test_sweep"] == expected
    assert 0 < len(kept["test_sweep"]) < 12
    assert len(kept["test_plain"]) == 3


def test_a_stride_thins_a_module_marked_study_of_a_directory_run(study_dir):
    kept = collect(study_dir, LLK_SWEEP_STRIDE="3")[1]
    expected = thinned_by(3, node_ids("test_mod_mark.py", "test_module_sweep", 4))
    assert kept["test_module_sweep"] == expected
    # Both studies together: a stride that kept every id or none of them would not be thinning.
    assert 0 < len(kept["test_sweep"]) + len(kept["test_module_sweep"]) < 12 + 4


def test_a_stride_leaves_a_named_module_marked_study_whole(study_dir):
    assert counts(study_dir / "test_mod_mark.py", LLK_SWEEP_STRIDE="3") == {
        "test_sweep": 0,
        "test_plain": 0,
        "test_module_sweep": 4,
    }


@pytest.mark.parametrize("stride", ["", "   ", "0"])
def test_an_unset_blank_or_zero_stride_thins_nothing_by_stride(study_dir, stride):
    # The same ids as a run without LLK_SWEEP_STRIDE (test_a_default_directory_run_leaves_the_study_tests_out).
    assert counts(study_dir, LLK_SWEEP_STRIDE=stride) == {
        "test_sweep": 0,
        "test_plain": 3,
        "test_module_sweep": 0,
    }


@pytest.mark.parametrize("stride", ["x", "1.5", "-2"])
def test_a_stride_that_is_not_a_count_is_a_usage_error(study_dir, stride):
    out = run_child(study_dir, LLK_SWEEP_STRIDE=stride)
    assert out.returncode == 4, out.stdout[-2000:] + out.stderr[-2000:]
    assert f"LLK_SWEEP_STRIDE={stride!r}" in out.stderr


def test_an_id_named_on_the_command_line_runs(study_dir):
    assert counts(f"{study_dir / 'test_fn_mark.py'}::test_sweep[5]") == {
        "test_sweep": 1,
        "test_plain": 0,
        "test_module_sweep": 0,
    }


def test_ids_listed_in_a_node_list_run(study_dir, tmp_path):
    # A function mark and a module mark, from a directory run: the listed ids are named, and the module that holds one is collected.
    listed = [
        node_ids("test_fn_mark.py", "test_sweep", 12)[5],
        node_ids("test_mod_mark.py", "test_module_sweep", 4)[1],
    ]
    node_list = tmp_path / "nodes.txt"
    node_list.write_text("\n".join(listed) + "\n")
    selected = collect(study_dir, "--node-list", node_list)[1]
    assert selected["test_sweep"] == [listed[0]]
    assert selected["test_module_sweep"] == [listed[1]]
    assert selected["test_plain"] == []


@pytest.mark.parametrize(
    "module, expected",
    [
        (None, {"test_sweep": 0, "test_plain": 3, "test_module_sweep": 0}),
        (
            "test_mod_mark.py",
            {"test_sweep": 0, "test_plain": 0, "test_module_sweep": 0},
        ),
    ],
)
def test_the_perf_runner_leaves_the_study_tests_out_even_when_named(
    study_dir, module, expected
):
    perf = ("--perf-splits", "1", "--perf-group", "1")
    assert counts(study_dir / module if module else study_dir, *perf) == expected


def test_a_module_mark_in_a_list_or_alias_is_read_but_a_docstring_is_not(form_dir):
    # A list and an alias are study modules, left out of a directory run; a docstring that spells the assignment makes none.
    assert counts(form_dir) == {
        "test_sweep": 0,
        "test_plain": 0,
        "test_module_sweep": 0,
        "test_documented": 2,
    }


def test_a_named_list_or_alias_marked_module_is_not_thinned_to_nothing(form_dir):
    named = counts(form_dir / "test_list_mark.py", form_dir / "test_alias_mark.py")
    assert (named["test_listed"], named["test_aliased"]) == (3, 2)


def test_a_module_mark_that_a_later_assignment_replaces_is_not_a_study(rebind_dir):
    # The final pytestmark decides: a replaced mark or a rebound alias leaves a plain module, a mark that is extended or assigned late a study.
    assert counts(rebind_dir) == {
        "test_sweep": 0,
        "test_plain": 0,
        "test_module_sweep": 0,
        "test_replaced": 2,
        "test_rebound_alias": 3,
    }
