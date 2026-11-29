# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused GDN decode conv (ttnn.transformer.gdn_conv_decode) on Galaxy (8, 4), against the op chain it replaces and a
float64 torch reference.

The op shifts the K-tap conv window in place and returns silu(conv) of the shifted window (TEN-106 step 2). Over
several steps, with a different set of paused users each step:
- the window of a user that takes the step shifts exactly (bf16 copies), and a paused user's window stays bit for bit;
- the output of a user that takes the step matches the model's chain (where shift, multiply / mac, silu; the
  chain runs in bf16, the op accumulates in fp32) and the fp64 reference.
"""
import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc

K = 4  # Flash-Next linear_conv_kernel_dim
C = 2560  # qkv_dim_tp of one chip: q 512 | k 512 | v 1536
STEPS = 6
PCC = 0.9999


def _upload(mesh_device, x, memory_config):
    return ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _device0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _chain_step(window, weights, x, mask):
    """The model's decode conv before the op (Qwen38GatedDeltaNet._conv_window_push, TPGatedDeltaNet.forward_decode):
    the masked shift as one where per tap in place, then multiply / mac and silu."""
    for w, new in zip(window, [*window[1:], x]):
        ttnn.where(mask, new, w, output_tensor=w)
    conv = ttnn.multiply(window[0], weights[0], memory_config=ttnn.L1_MEMORY_CONFIG)
    for j in range(1, K):
        conv = ttnn.mac(window[j], weights[j], conv)
    return ttnn.silu(conv, memory_config=ttnn.L1_MEMORY_CONFIG)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("batch", [4, 32])  # the users of one mesh row (Galaxy 8x4), a full tile row
def test_gdn_conv_decode(mesh_device, batch):
    gen = torch.Generator().manual_seed(0)
    dram, l1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
    win_h = [torch.randn(1, batch, C, generator=gen).to(torch.bfloat16) for _ in range(K)]
    w_h = [(torch.randn(1, 1, C, generator=gen) * 0.5).to(torch.bfloat16) for _ in range(K)]
    weights = [_upload(mesh_device, w, dram) for w in w_h]
    window_op = [_upload(mesh_device, w, dram) for w in win_h]
    window_chain = [_upload(mesh_device, w, dram) for w in win_h]
    addrs = [w.buffer_address() for w in window_op]

    for step in range(STEPS):
        x_h = torch.randn(1, batch, C, generator=gen).to(torch.bfloat16)
        take = torch.rand(batch, generator=gen) < 0.5
        take[step % batch] = True  # at least one user takes the step
        if step == 0:
            take[:] = True  # every user, and the op without a mask: its whole-tile shift
        mask_h = take.to(torch.bfloat16)[None, :, None]

        # Reference: the shifted window on the users that take the step, silu(conv) in fp64.
        shifted = [*win_h[1:], x_h]
        new_h = [torch.where(take[None, :, None], s, w) for s, w in zip(shifted, win_h)]
        conv = sum(w.double() * s.double() for w, s in zip(w_h, shifted))
        out_ref = torch.nn.functional.silu(conv)

        x = _upload(mesh_device, x_h, l1)
        mask = _upload(mesh_device, mask_h, l1)
        op_mask = None if step == 0 else mask
        out = ttnn.transformer.gdn_conv_decode(x, window_op, weights, mask=op_mask, memory_config=l1)
        out_chain = _chain_step(window_chain, weights, x, mask)

        got = _device0(out)
        chain = _device0(out_chain)
        for t in (out, out_chain, x, mask):
            ttnn.deallocate(t)

        assert [w.buffer_address() for w in window_op] == addrs, "the window must be updated in place"
        for j, (w, ref) in enumerate(zip(window_op, new_h)):
            assert torch.equal(_device0(w), ref), f"step {step}: window tap {j} differs from the exact shift"

        rows = take.nonzero().flatten()
        op_pcc = pcc(got[0, rows], out_ref[0, rows])
        chain_pcc = pcc(got[0, rows], chain[0, rows])
        print(
            f"step {step}: {len(rows)}/{batch} users take it, op vs fp64 pcc {op_pcc:.7f} "
            f"max|diff| {(got[0, rows].double() - out_ref[0, rows]).abs().max():.3e}; "
            f"op vs chain pcc {chain_pcc:.7f}, chain vs fp64 max|diff| "
            f"{(chain[0, rows].double() - out_ref[0, rows]).abs().max():.3e}"
        )
        assert op_pcc >= PCC, f"step {step}: op vs fp64 PCC {op_pcc:.7f} < {PCC}"
        assert chain_pcc >= PCC, f"step {step}: op vs chain PCC {chain_pcc:.7f} < {PCC}"
        win_h = new_h

    for t in (*weights, *window_op, *window_chain):
        ttnn.deallocate(t)
