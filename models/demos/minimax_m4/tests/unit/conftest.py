# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only (CPU) M4 tests: cap torch's intra-op threads.

The reference's small ops (rms / rope / gathers on [T, heads, dim]) thrash with torch's default thread count on a
shared many-core host: one shrunk-config layer took 62 s at 32 threads and 0.5 s at 4 (2026-12-14 sandbox).
M4_HOST_THREADS overrides (default 4).

Host block-float round trips (bf4 / bf8 expert quantization in the goldens) go through ttnn's host conversion, which
opens a MetalContext: on a runner without chips that needs a mock cluster. TT_METAL_MOCK_CLUSTER_DESC_PATH is set to
the in-tree Blackhole Galaxy descriptor when there is no /dev/tenstorrent and it is unset, and always with
M4_HOST_ONLY=1 (host runs on held galaxies: the real UMD must not be opened, t4 2026-12-16).
"""

import os
from pathlib import Path

import pytest
import torch

_MOCK = Path(__file__).resolve().parents[5] / "tests/tt_metal/tt_fabric/inter_domain/cluster_descriptors"
_HOST_ONLY = os.environ.get("M4_HOST_ONLY") == "1"
if (_HOST_ONLY or not os.path.exists("/dev/tenstorrent")) and not os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
    os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = str(_MOCK / "bh_galaxy_half_a_cluster_desc.yaml")


@pytest.fixture(scope="session", autouse=True)
def _m4_host_threads():
    prev = torch.get_num_threads()
    torch.set_num_threads(int(os.environ.get("M4_HOST_THREADS", "4")))
    yield
    torch.set_num_threads(prev)
