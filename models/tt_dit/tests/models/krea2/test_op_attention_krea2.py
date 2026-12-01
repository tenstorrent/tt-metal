# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Krea-2 DiT attention on ring SDPA vs an fp32 CPU reference, at 2048x2048 on a BH Galaxy.

The reference (krea-2 mmdit.py, SingleStreamDiT) runs GQA attention (48 q / 12 kv heads,
head_dim 128) over [512 text | 16384 image] tokens, with the padded text tokens masked out as
keys. Ring SDPA takes no mask, so the device sees the tokens reordered to
[valid text | image | text padding] and masks the tail with logical_n. Positions are explicit
(RoPE is applied before attention), so the reorder is exact for the valid rows.
"""

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality
from models.tt_dit.utils.test import ring_params

TEXT_LEN = 512
IMAGE_LEN = 16384  # 256 x 256 latent patches at 2048 x 2048
NUM_HEADS = 48
NUM_KV_HEADS = 12
HEAD_DIM = 128

Q_CHUNK_SIZE = 128
K_CHUNK_SIZE = 512

PCC_MIN = 0.9999
RELATIVE_RMSE_MAX = 0.01


def _qk_like(heads: int, seq_len: int, norm_weight: torch.Tensor) -> torch.Tensor:
    # Like the reference QKNorm output: unit RMS over head_dim times a learned per-channel weight.
    x = torch.randn(1, heads, seq_len, HEAD_DIM)
    return F.rms_norm(x, (HEAD_DIM,), weight=norm_weight, eps=1e-5)


def _reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_mask: torch.Tensor, query_rows: torch.Tensor
) -> torch.Tensor:
    """fp32 SDPA with a key-only padding mask, returned for query_rows only.

    The reference model masks with mask[q] & mask[k] (`_mask`); padded query rows are then fully
    masked and give NaN in torch's math backend. Their outputs are never read, so a key-only mask
    is equivalent on the valid rows and stays finite.
    """
    q = q[:, :, query_rows]
    group = NUM_HEADS // NUM_KV_HEADS
    attn_mask = key_mask.reshape(1, 1, 1, -1)
    out = torch.empty(1, NUM_HEADS, q.shape[2], HEAD_DIM)
    # One kv head and a block of query rows at a time bounds the materialized scores to ~1 GB.
    rows_per_block = 4096
    for kv_head in range(NUM_KV_HEADS):
        heads = slice(kv_head * group, (kv_head + 1) * group)
        for start in range(0, q.shape[2], rows_per_block):
            rows = slice(start, start + rows_per_block)
            out[:, heads, rows] = F.scaled_dot_product_attention(
                q[:, heads, rows],
                k[:, kv_head : kv_head + 1],
                v[:, kv_head : kv_head + 1],
                attn_mask=attn_mask,
                enable_gqa=True,
            )
    return out


def _metrics(expected: torch.Tensor, actual: torch.Tensor) -> tuple[float, float]:
    # Same definitions as assert_quality: PCC, and RMSE of the difference over the reference's std.
    a = expected.flatten().double()
    b = actual.flatten().double()
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    rmse_std = (a - b).square().mean().sqrt().item() / a.std().item()
    return pcc, rmse_std


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology"),
    [pytest.param((4, 8), 1, 0, 2, ring_params, ttnn.Topology.Ring, id="bh_galaxy_sp8tp4")],
    indirect=["mesh_device", "device_params"],
)
def test_attention_krea2(
    mesh_device: ttnn.MeshDevice, sp_axis: int, tp_axis: int, num_links: int, topology: ttnn.Topology
) -> None:
    torch.manual_seed(0)
    seq_len = TEXT_LEN + IMAGE_LEN
    sp_factor = tuple(mesh_device.shape)[sp_axis]
    tp_factor = tuple(mesh_device.shape)[tp_axis]
    assert seq_len % (ttnn.TILE_SIZE * sp_factor) == 0
    assert NUM_KV_HEADS % tp_factor == 0

    ccl_manager = CCLManager(mesh_device, num_links=num_links, topology=topology)

    # Ring SDPA reserves the last core row for the K/V all-gather (as transformer_ideogram4.py).
    grid = mesh_device.compute_with_storage_grid_size()
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y - 1),
        q_chunk_size=Q_CHUNK_SIZE,
        k_chunk_size=K_CHUNK_SIZE,
        exp_approx_mode=False,
        min_blocked_pack_tiles=2,
    )
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
    )
    mesh_axes = [None, tp_axis, sp_axis, None]

    norm_weight = 1.0 + 0.2 * torch.randn(HEAD_DIM)
    # Inputs in the reference's token order [text (valid then padding) | image], rounded to bf16 so
    # the comparison measures the op and not the input cast.
    q = _qk_like(NUM_HEADS, seq_len, norm_weight).bfloat16().float()
    k = _qk_like(NUM_KV_HEADS, seq_len, norm_weight).bfloat16().float()
    v = torch.randn(1, NUM_KV_HEADS, seq_len, HEAD_DIM).bfloat16().float()

    results = {}
    for case, valid_text_len in [("pad300", 300), ("nopad", TEXT_LEN)]:
        text_valid = torch.arange(valid_text_len)
        text_pad = torch.arange(valid_text_len, TEXT_LEN)
        image = torch.arange(TEXT_LEN, seq_len)
        valid = torch.cat([text_valid, image])
        device_order = torch.cat([valid, text_pad])
        logical_n = len(valid)

        key_mask = torch.ones(seq_len, dtype=torch.bool)
        key_mask[text_pad] = False

        # Padding values far from the valid ones, so a key leak past logical_n shows in the metrics.
        v_case = v.clone()
        v_case[:, :, text_pad] = 10.0 * v_case[:, :, text_pad] + 5.0

        tt_q = tensor.from_torch(q[:, :, device_order], device=mesh_device, mesh_axes=mesh_axes)
        tt_k = tensor.from_torch(k[:, :, device_order], device=mesh_device, mesh_axes=mesh_axes)
        tt_v = tensor.from_torch(v_case[:, :, device_order], device=mesh_device, mesh_axes=mesh_axes)

        # GQA is refused with joint tensors, so the joint inputs stay None: text is in the main sequence.
        tt_out, _joint_out, _lse = ttnn.transformer.ring_joint_scaled_dot_product_attention(
            tt_q,
            tt_k,
            tt_v,
            persistent_output_buffer_k=ccl_manager.get_ag_ping_pong_buffer(tt_k.shape, 2, sp_axis),
            persistent_output_buffer_v=ccl_manager.get_ag_ping_pong_buffer(tt_v.shape, 2, sp_axis),
            joint_strategy="rear",
            logical_n=logical_n,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
            dim=2,
            multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
            num_links=ccl_manager.num_links,
            cluster_axis=sp_axis,
            mesh_device=mesh_device,
            topology=ccl_manager.topology,
            subdevice_id=ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(0, grid.y - 1),
        )
        tt_out = tensor.to_torch(tt_out, mesh_axes=mesh_axes)[:, :, :logical_n].float()

        logger.info(f"{case}: CPU reference over {logical_n} valid rows")
        expected = _reference(q, k, v_case, key_mask, valid)

        pcc, rmse_std = _metrics(expected, tt_out)
        print(f"METRIC case={case} pcc={pcc:.6f} rmse_std={rmse_std:.6f} logical_n={logical_n}")  # noqa: T201
        results[case] = (expected, tt_out)

    for case, (expected, actual) in results.items():
        logger.info(f"checking {case}")
        assert_quality(expected, actual, pcc=PCC_MIN, relative_rmse=RELATIVE_RMSE_MAX)
