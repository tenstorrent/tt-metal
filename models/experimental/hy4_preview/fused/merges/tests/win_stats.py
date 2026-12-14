# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A pytest plugin: after every test, the counters of the windowed hub merges built in the process
(topk_merge.TopkMergeHub.read_stats: merges run, merges whose cut lay outside the windows per user, merges in which
everything was kept), logged as HY4_WIN lines. For runs of a whole model with HY4_TOPK_WIN=1:

    pytest -p models.experimental.hy4_preview.fused.merges.tests.win_stats ...
"""

import pytest
from loguru import logger

from models.experimental.hy4_preview.fused.merges import topk_merge as tm


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    yield
    for n, hub in enumerate(tm.WIN_HUBS):
        try:
            s = hub.read_stats()
        except Exception as e:  # (a merge whose tensors the test released)
            logger.info(f"HY4_WIN hub {n}: counters not readable ({type(e).__name__})")
            continue
        merges = s["merges"]
        logger.info(
            f"HY4_WIN hub {n} ({item.name}): merges per chip {int(merges.min())} to {int(merges.max())}; per user, "
            f"merges with a COARSE cut (max over chips) {s['coarse'].max(0).values.tolist()}, chips that disagree on it "
            f"{int((s['coarse'].min(0).values != s['coarse'].max(0).values).sum())}; merges that kept everything "
            f"{s['all'].max(0).values.tolist()}"
        )
    tm.WIN_HUBS.clear()
