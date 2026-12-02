# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Layer 2, tt-run and tt-metal's MPI context: tt-run --transport <t> launches two tt-metal ranks on the mock dual
galaxy (ttrun_transport_probe.py), which allgather, then send 1 B .. 16 MiB each way through the distributed context
and check every byte. tt-run picks TT_RUN_ROCE_HOME up as its --roce-home."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transport_common as t  # noqa: E402


@pytest.mark.parametrize("transport", ["tcp", "roce"])
def test_tt_metal_ranks_exchange_data_through_tt_run(transport):
    why = t.unavailable(transport)
    if why:
        pytest.skip(f"{transport}: {why}")
    rc, log = t.run(t.ttrun_cmd(transport), 600)
    assert f"MPI transport: {transport}" in log, log[-3000:]
    assert rc == 0 and t.ok_ranks(log, "transport") == {0, 1}, log[-3000:]
