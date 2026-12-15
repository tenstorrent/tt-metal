# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import shutil

import pytest
import torch
from loguru import logger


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
