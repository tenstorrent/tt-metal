# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Debug probes for swa_halo_attention (not a gate): per-row ring errors and per-chip output PCC."""

import pytest
import torch
import ttnn

from eval.golden_tests.swa_halo_attention.helpers import Case, call, read_back, _bf8_step, _pcc
from eval.golden_tests.swa_halo_attention import reference as R
from ttnn.operations.swa_halo_attention import swa_halo_attention

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


@pytest.mark.parametrize(
    "chunk",
    [(0, 0, 5120), (1, 5120, 10240), (1, 5120, 9000), (0, 1280, 6400)],
    ids=["first", "steady", "partial", "wrapped"],
)
def test_debug_chunk(mesh_device, chunk):
    slot, start, end = chunk
    case = Case(mesh_device, seed=42, slot=slot, start=start, end=end)
    before = case.ring()
    exp_out, new_rows = case.expected(before)
    out = call(swa_halo_attention, case)
    got = read_back(out)
    rk1, rv1 = case.ring()
    pos = R.chunk_positions(start)
    for i in range(len(got)):
        real = pos[i // R.TP] < end
        print(
            f"chip {i}: pcc {_pcc(got[i][0, 0][real], exp_out[i][0, 0][real]):.7f} "
            f"finite {bool(torch.isfinite(got[i]).all())}"
        )
    bad = 0
    for (c, g_), kv_ in sorted(new_rows.items()):
        row = g_ % R.RING
        for i in (c, c + R.TP):
            for w, after in ((0, rk1), (1, rv1)):
                ref = kv_[w].to(torch.float32)
                err = (after[i][slot, :, row] - ref).abs()
                step = _bf8_step(ref)
                if (err > step).any() and bad < 12:
                    bad += 1
                    idx = (err > step).nonzero()[0].tolist()
                    print(
                        f"pos {g_} chip {i} {'kv'[w]} row {row} head {idx[0]} col {idx[1]}: got "
                        f"{float(after[i][slot, idx[0], row, idx[1]]):.5f} ref {float(ref[idx[0], idx[1]]):.5f} "
                        f"step {float(step[idx[0], idx[1]]):.5f} nbad {int((err > step).sum())}"
                    )
    print("bad rows:", bad)


def _ring_report(case, before, new_rows, slot, limit=80):
    rk1, rv1 = case.ring()
    rk0, rv0 = before
    bad = 0
    written = {(c, g % R.RING): kv for (c, g), kv in new_rows.items()}
    pos_of = {(c, g % R.RING): g for (c, g) in new_rows}
    for i in range(8):
        c = i % R.TP
        for w, after, bef in ((0, rk1, rk0), (1, rv1, rv0)):
            for row in range(R.RING):
                if (c, row) in written:
                    ref = written[(c, row)][w].to(torch.float32)
                    err = (after[i][slot, :, row] - ref).abs()
                    if (err > _bf8_step(ref)).any():
                        bad += 1
                        same = torch.equal(after[i][slot, :, row], bef[i][slot, :, row])
                        nb = int((err > _bf8_step(ref)).sum())
                        if bad <= limit:
                            print(
                                f"WRONG chip {i} {'kv'[w]} row {row} pos {pos_of[(c, row)]} maxerr {float(err.max()):.3f} "
                                f"unchanged {same} nbad {nb}"
                            )
                elif not torch.equal(after[i][slot, :, row], bef[i][slot, :, row]):
                    bad += 1
                    if bad <= limit:
                        print(f"CLOBBERED chip {i} {'kv'[w]} row {row}")
    print("ring bad:", bad)


def test_debug_sequence(mesh_device):
    seq = [(0, 0, 5120), (0, 5120, 10240), (0, 10240, 12345)]
    case = Case(mesh_device, seed=43, slot=0, start=0, end=5120)
    for k, (slot, start, end) in enumerate(seq):
        if k:
            case.stage(slot=slot, start=start, end=end)
        before = case.ring()
        exp_out, new_rows = case.expected(before)
        out = call(swa_halo_attention, case)
        got = read_back(out)
        pos = R.chunk_positions(start)
        pccs = [_pcc(got[i][0, 0][pos[i // R.TP] < end], exp_out[i][0, 0][pos[i // R.TP] < end]) for i in range(8)]
        print(f"call {k} {(slot, start, end)}: min pcc {min(pccs):.7f}")
        _ring_report(case, before, new_rows, slot)
