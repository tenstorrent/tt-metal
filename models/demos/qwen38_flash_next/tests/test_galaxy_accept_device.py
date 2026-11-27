# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A verify step's accept on device (tt/accept_device.py) against its host emulation (TorchOps, itself equal to the host
formulas: tests/test_accept_device.py), bit for bit on every chip of the Galaxy (8, 4), and its traced time. Random
ids (below the vocab), picks that copy the next input often (every kept count shows up), random draft counts, limits
and positions. No model: the accept reads only its inputs. Prints ACCEPT_DEVICE lines.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_accept_device.py -s | grep ACCEPT_DEVICE"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_galaxy_verify_layer_costs import time_traced
from models.demos.qwen38_flash_next.tt.accept_device import AcceptLayout, TtnnOps, accept_device, accept_state, emulate
from models.demos.qwen38_flash_next.tt.decode_pack_device import state_rows
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE
from models.demos.qwen38_flash_next.tt.slots import packed_host_tensor

VOCAB = 248_320
SEL_WIDTH = 32
CONV_TAPS = 4
OUTPUTS = ("sel", "sel_row", "own_sel", "conv", "chain_select", "chain_state", "firsts")


def _id_rows(mesh, values):
    """int [rows, n, cols] (input / pick / draft t of user c of mesh row r) -> uint32 ROW_MAJOR [1, n * cols] on every
    chip of row r (token-major)."""
    rows, n, cols = values.shape
    row = values.reshape(rows, n * cols)
    host = row.repeat(1, cols).to(torch.int32)  # [rows, cols * n * cols]: chip (r, c) gets row r
    return ttnn.from_torch(
        host,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=(0, 1)),
    )


def _per_chip(mesh, t, rows, cols):
    """A [1, 1, r, w] tensor per chip -> host [rows, cols, r, w] (fp32 values; uint32 as their integers)."""
    compose = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(rows, cols), dims=(0, 1))
    host = ttnn.to_torch(t, mesh_composer=compose)
    return host.reshape(rows, cols, *host.shape[-2:]).float()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.parametrize("k", [1, 2, 3])
def test_device_accept_equals_emulation(mesh_device, k):
    rows, cols = tuple(mesh_device.shape)
    n = k + 1
    lay = AcceptLayout(cols=cols, k=k, taps=CONV_TAPS, slots=n, sel_width=SEL_WIDTH, chain_rows=max(k - 1, 1))
    ops = TtnnOps(
        mesh_device,
        ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        ),
    )
    ops.prepare(lay)
    g = torch.Generator().manual_seed(31 + k)
    worst = []
    for case in range(4):
        ids = torch.randint(0, VOCAB, (rows, n, cols), generator=g)
        picks = torch.randint(0, VOCAB, (rows, n, cols), generator=g)
        copy = torch.rand(rows, n, cols, generator=g) < 0.7
        picks[:, :k] = torch.where(copy[:, :k], ids[:, 1:], picks[:, :k])
        drafts = torch.randint(0, VOCAB, (rows, n, cols), generator=g)
        d = torch.randint(-1, k + 1, (rows, cols), generator=g)
        limits = torch.randint(0, 2 * k + 3, (rows, cols), generator=g)
        start = torch.randint(0, 1 << 20, (rows, cols), generator=g)  # up to a 1M context: past bf16 / FPU precision
        state = accept_state(state_rows(start, d >= 0), d, limits)  # [rows, cols, STATE_WIDTH]
        dev = {
            "ids": _id_rows(mesh_device, ids),
            "picks": _id_rows(mesh_device, picks),
            "drafts": _id_rows(mesh_device, drafts),
            "state": ttnn.to_device(
                packed_host_tensor(mesh_device, state.contiguous().view(torch.int32)[:, :, None]),
                mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
        }
        try:
            out = accept_device(ops, dev["ids"], dev["picks"], dev["drafts"], dev["state"], lay)
            got = {name: _per_chip(mesh_device, out[name], rows, cols) for name in OUTPUTS}
            got["sel_u32"] = _per_chip(mesh_device, out["sel_u32"], rows, cols)
            compose = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(rows, cols), dims=(0, 1))
            got["firsts_u32"] = ttnn.to_torch(out["firsts_u32"], mesh_composer=compose).reshape(rows, cols, cols)
            ops.free_owned()
            bad = {}
            for r in range(rows):
                for c in range(cols):
                    want = emulate(
                        ids[r].reshape(1, -1), picks[r].reshape(1, -1), drafts[r].reshape(1, -1), state[r, c], lay
                    )
                    for name in OUTPUTS:
                        w = want[name][0, 0]
                        if not torch.equal(got[name][r, c], w):
                            if name not in bad:  # the first differing chip's values
                                cols_bad = (got[name][r, c] != w).nonzero().tolist()[:6]
                                print(
                                    f"ACCEPT_DEVICE k={k} case={case} {name} chip ({r}, {c}) at {cols_bad}: "
                                    f"got {[float(got[name][r, c][tuple(i)]) for i in cols_bad]} "
                                    f"want {[float(w[tuple(i)]) for i in cols_bad]} d={d[r].tolist()} "
                                    f"limits={limits[r].tolist()} start={start[r].tolist()}",
                                    flush=True,
                                )
                            bad[name] = bad.get(name, 0) + 1
                    if not torch.equal(got["sel_u32"][r, c].reshape(-1), want["sel_row"].reshape(-1)):
                        bad["sel_u32"] = bad.get("sel_u32", 0) + 1
                    if not torch.equal(got["firsts_u32"][r, c].float(), want["firsts"].reshape(-1)):
                        bad["firsts_u32"] = bad.get("firsts_u32", 0) + 1
            print(f"ACCEPT_DEVICE k={k} case={case} bitwise={not bad} chips_differing={bad}", flush=True)
            worst.append(bad)
        finally:
            for t in dev.values():
                ttnn.deallocate(t)

    def run():
        out = accept_device(ops, dev2["ids"], dev2["picks"], dev2["drafts"], dev2["state"], lay)
        made = list(ops.owned)
        ops.owned = []
        return made

    dev2 = {
        "ids": _id_rows(mesh_device, ids),
        "picks": _id_rows(mesh_device, picks),
        "drafts": _id_rows(mesh_device, drafts),
        "state": ttnn.to_device(
            packed_host_tensor(mesh_device, state.contiguous().view(torch.int32)[:, :, None]),
            mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        ),
    }
    try:
        ms = time_traced(mesh_device, run)
        print(f"ACCEPT_DEVICE k={k} traced_ms={ms:.4f}", flush=True)
    finally:
        for t in dev2.values():
            ttnn.deallocate(t)
        ops.free()
    assert not any(worst), f"device accept differs from the emulation: {worst}"
