# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MLP half's two cross-chip steps alone (tests/test_transport.py: broadcast X1', reduce X6, nothing between
them) with 4 and with 8 reduce cores a head (layer_mlp/program.py REDUCE_SETS), in one job.

    HY4_MOCK=1 pytest <this file>
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k "exact and r8 and row"      (4 chips of a mesh row)
    ... -k "exact and r8 and col", -k "exact and r8 and galaxy"
    pytest <this file> -x -k latency

exact: test_transport.py's check (x bit-equal on every chip, F the exact sum of the partials, every word at rest),
three rounds. latency: traced, 20 replays and one synchronize, 1 and 8 calls per trace, and the root's stage stamps.
Log lines start with HY4_G50 (the check's own with HY4_MK8)."""

import os

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.layer_mlp.program import REDUCE16, REDUCE_SETS
from models.experimental.hy4_preview.fused.layer_mlp.tests import test_transport as tt

galaxy = tt.galaxy


# HY4_XFER_ROWS=16: the payload of a 16-row pass (196,608 B; REDUCE16 on the heads). HY4_XFER_PAIR_SUM=1: the reduce
# cores sum two slots at a time through the FPU (layer_common Transport(pair_sum=True)).
ROWS = int(os.environ.get("HY4_XFER_ROWS", "8"))
PAIR_SUM = os.environ.get("HY4_XFER_PAIR_SUM", "0") == "1"
# HY4_XFER_SPLIT=1 (16 rows): F written as two 8-row payloads, one per site (Transport.add_reduce(f_split=)).
# HY4_XFER_REDUCE16=1: 16 reduce cores a head (the attention half's count at 16 rows: a part is 12 tiles).
SPLIT = os.environ.get("HY4_XFER_SPLIT", "0") == "1"
# (goal50/dec S4: the transport of a GROUP of chips) HY4_XFER_LAT_RUNG: the rung test_latency times (default
# "galaxy"; "col": the 8 chips of the root's mesh column, every one a head: the broadcast to 7 chips and a one-stage
# reduce; "row": the 4 chips of the root's mesh row). HY4_XFER_PAYLOAD: the bytes of x and of a partial (default the
# rows' 98,304; a multiple of 2,048 B a reduce core, e.g. 24,576 with r4: a quarter of the rows' bytes).
# HY4_XFER_F_ROWS4=noc / sfpu (the half-height program set): x the rows' payload, a partial HALF of it ([4, 32] row
# tiles), F delivered into the site cores' [8, 32] row tiles (Transport.reduce_view, add_reduce(f_rows4=)).
F_ROWS4 = os.environ.get("HY4_XFER_F_ROWS4") or None
LAT_RUNG = os.environ.get("HY4_XFER_LAT_RUNG", "galaxy")
PAYLOAD_BYTES = int(os.environ.get("HY4_XFER_PAYLOAD", "0"))


def setup(mesh_device, cores, rung, timing=False):
    tt.REDUCE, tt.ROOT_REDUCE = REDUCE_SETS[cores]
    # (HY4_XFER_PLANES=2: the second sender core: with 8 reduce cores the MLP program's own, layer_mlp SENDER2)
    tt.SENDER2 = (6, 8) if cores == 8 else (6, 7)
    if ROWS == 16:
        assert cores == 8
        tt.REDUCE = list(REDUCE16)
    payload = PAYLOAD_BYTES or tt.PAYLOAD * ROWS // 8
    return tt.Setup(mesh_device, rung, timing=timing, payload=payload, pair_sum=PAIR_SUM, split=SPLIT, f_rows4=F_ROWS4)


@galaxy
@pytest.mark.parametrize("rung", ["row", "col", "galaxy"])
@pytest.mark.parametrize("cores", [4, 8], ids=["r4", "r8"])
def test_exact(mesh_device, cores, rung):
    if tp.is_mock() and tt.RUNGS[rung] is not None:
        pytest.skip("the mock runs whole-mesh programs only")
    s = setup(mesh_device, cores, rung)
    if tp.is_mock():
        s.run()
        return
    for round_ in range(3):
        x, partial = s.set(100 * round_ + cores)
        s.run()
        ttnn.synchronize_device(mesh_device)
        s.check(x, partial, f"{cores} reduce cores {rung} round {round_}")


@galaxy
@pytest.mark.parametrize("cores", [4, 8], ids=["r4", "r8"])
def test_latency(mesh_device, cores):
    rung = LAT_RUNG
    if tp.is_mock() and tt.RUNGS[rung] is not None:
        pytest.skip("the mock runs whole-mesh programs only")
    if tp.is_mock():
        setup(mesh_device, cores, rung, timing=True).run()
        return
    out = {}
    for timing in (False, True):
        s = setup(mesh_device, cores, rung, timing=timing)
        x, partial = s.set(7)
        s.run()
        ttnn.synchronize_device(mesh_device)
        s.check(x, partial, f"{cores} reduce cores before the trace")
        for calls in (1, 8):
            out[(timing, calls)] = tracing.traced_ms(mesh_device, s.run, calls=calls)["replay_ms"] * 1e3
        s.check(x, partial, f"{cores} reduce cores after the traces")
        if timing:
            hub = s.t.stamps(lambda c: tt.HUB)[s.topo.root]
            reds = [
                s.t.stamps(lambda c, k=k: s.t.reduce_cores(c)[k] if c == s.topo.root else None)[s.topo.root]
                for k in range(cores)
            ]
            x_sent = tt.us(hub[1] - hub[0])
            stage = lambda i: [round(tt.us(r[i] - r[0]), 1) for r in reds]
            logger.info(
                f"HY4_G50 xfer {cores} reduce cores, {ROWS} rows, pair_sum {PAIR_SUM}, f_rows4 {F_ROWS4}, {'8x4' if rung == 'galaxy' else 'rung ' + rung}, payload {s.payload} B: {out[(False, 8)]:.1f} us per call with 8 calls per trace, "
                f"{out[(False, 1)]:.1f} as a trace of its own (stamped build {out[(True, 8)]:.1f} / {out[(True, 1)]:.1f}); "
                f"X1' sent and the root's own copy counted {x_sent:.1f}; per root reduce core, us from its start: stage 1 "
                f"landed {stage(1)}, stage 2 landed {stage(2)}, F written {stage(3)}; X6 from the root's x to F "
                f"{max(stage(3)) - x_sent:.1f}"
            )
        for t in (s.source, s.partial, s.f, s.t.x):
            ttnn.deallocate(t)
        s.t0.release()
