# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import shutil

import pytest
import torch
from loguru import logger

from models.tt_dit.utils import walltime

# Kernel/JIT cache per worktree: build_key ignores the source tree, so a shared cache root lets
# sibling worktrees stomp each other's compiled kernels + prewarm manifest (a stale manifest then
# batch-compiles with another tree's include paths and fails). Root it under this tree unless the
# caller pinned TT_METAL_CACHE. Weights stay on the shared TT_DIT_CACHE_DIR (tree-independent key).
_TREE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([os.pardir] * 3)))
os.environ.setdefault(
    "TT_METAL_CACHE",
    os.path.join(os.path.expanduser("~"), ".cache", "tt-metal-cache", os.path.basename(_TREE_ROOT)),
)

_WALLTIME_ON = os.environ.get("TT_WALLTIME", "1") != "0"
_walltime_items = 0
_walltime_wall = 0.0


def pytest_configure(config: pytest.Config) -> None:
    """Register the log-start plugin only when output capture is disabled."""
    if config.option.capture == "no":
        config.pluginmanager.register(_LogStartPlugin(), "tt_dit_logstart")


class _LogStartPlugin:
    @staticmethod
    def pytest_runtest_logstart(nodeid: str, location: tuple[str, int | None, str]) -> None:  # noqa: ARG004
        parts = nodeid.split("::")
        filename = parts[0].rsplit("/", 1)[-1]
        rest = "::".join(parts[1:])

        # split off params from last part
        params = []
        if "[" in rest:
            rest, param_str = rest.split("[", 1)
            params = param_str.rstrip("]").split("-")

        dim = "\033[2m"
        bold = "\033[1m"
        reset = "\033[0m"

        label = f"{dim}{filename}{reset}  {bold}{rest}{reset}"
        if params:
            label += f"  {dim}({', '.join(params)}){reset}"

        raw = f"{filename}  {rest}"
        if params:
            raw += f"  ({', '.join(params)})"

        width = shutil.get_terminal_size()[0]
        print(f"\n\n{'━' * width}\n{label}\n", flush=True)  # noqa: T201


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Print each item's wall-time block at the end of its call phase, then reset so the
    next parametrized item starts clean. The session ledger keeps accumulating underneath."""
    if not _WALLTIME_ON or report.when != "call":
        return
    global _walltime_items, _walltime_wall
    _walltime_items += 1
    _walltime_wall += report.duration
    print(walltime.render(report.nodeid, wall=report.duration))  # noqa: T201
    walltime.reset()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:  # noqa: ARG001
    if _WALLTIME_ON and _walltime_items > 1:
        print(
            walltime.render_session(f"session aggregate ({_walltime_items} items)", wall=_walltime_wall)
        )  # noqa: T201


num_torch_threads = max(1, os.cpu_count())
logger.info(f"Setting torch num_threads to {num_torch_threads}")
torch.set_num_threads(num_torch_threads)


@pytest.fixture
def vbench_after_device():
    """VBench bundles to score on the device after the test has released it.

    A test requests this fixture before ``mesh_device``, so pytest tears it down after the test's mesh
    is closed: the scorer then opens a mesh of its own (all local chips, or VBENCH_TT_MESH). Scoring
    cannot share the test's mesh, which reserves no L1_SMALL. A gate failure here is reported as an
    error in the test's teardown, which fails the run like a test failure. Single host only.
    """
    bundles = []
    yield bundles
    if not bundles:
        return
    from models.tt_dit.utils import vbench_bundle
    from models.tt_dit.vbench_tt.scorer import close_scorer

    try:
        for bundle in bundles:
            vbench_bundle.evaluate(bundle, **vbench_bundle.device_scorer())
    finally:
        close_scorer("tt")
