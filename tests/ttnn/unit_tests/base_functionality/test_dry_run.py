# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch

import ttnn


def _dry(function, *args):
    ttnn._ttnn.device.BeginDryRun()
    try:
        return function(*args)
    finally:
        ttnn._ttnn.device.EndDryRun()


# Left out of the mock cache warm: it finishes the queue in its body, which then builds everything queued before it.
@pytest.mark.mock_warm(skip=True)
def test_dry_run_queues_kernel_builds(device):
    """On a mock, an op launched in a dry run has its kernel builds listed, and nothing is built until the queue is
    finished. Finishing it accounts for every listed build without the op being launched for real: built by the queue,
    or found built where an earlier run built the kernel. On a board a dry run does nothing: the op runs and nothing is
    listed."""
    tt_input = ttnn.from_torch(torch.rand(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    # Forget which kernels this process has built already, so the builds are not skipped as known.
    ttnn.device.ClearKernelCache()
    ttnn._ttnn.device.FinishQueuedBuilds(drop_queued=False)
    before = ttnn._ttnn.device.QueuedBuildsReport()
    assert before["listed"] == 0

    _dry(ttnn.log, tt_input)

    listed = ttnn._ttnn.device.QueuedBuildsReport()["listed"]
    if not os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        assert listed == 0
        return
    assert listed > 0
    ttnn._ttnn.device.FinishQueuedBuilds(drop_queued=False)
    after = ttnn._ttnn.device.QueuedBuildsReport()
    assert after["listed"] == 0
    assert (after["built"] + after["present"]) - (before["built"] + before["present"]) == listed
    assert (after["failed"], after["dropped"]) == (before["failed"], before["dropped"])
