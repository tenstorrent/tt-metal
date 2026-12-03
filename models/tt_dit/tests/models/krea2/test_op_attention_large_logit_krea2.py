# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ring SDPA with near-constant keys, as in Krea-2 DiT block 0, vs fp32 torch SDPA on the same bf16 q/k/v.

In Krea-2, half of the kv heads have keys close to one shared vector (|mean| ~600, spread 0.3-10) and queries
of norm ~600, so raw scores reach ~3.5e5 while the softmax depends on differences of a few units. Ring SDPA
reads the fp32 scores and running max as TF32 when it subtracts the max and merges ring steps, which loses
those heads ("raw" case, logged). The model subtracts a key vector shared by all keys first
(KreaTransformerBlock._center_keys); softmax is unchanged, the scores shrink to the spread within a row, and the
op meets the bf16 bar ("centered" case, asserted). Inputs are synthetic, at the model's shape: 48 q / 12 kv heads,
head dim 128, [512 text (32 valid) | 16384 image] tokens, SP 8 x TP 4.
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
VALID_TEXT_LEN = 32
IMAGE_LEN = 16384
SEQ_LEN = TEXT_LEN + IMAGE_LEN
NUM_HEADS = 48
NUM_KV_HEADS = 12
HEAD_DIM = 128
GROUP = NUM_HEADS // NUM_KV_HEADS

PCC_MIN = 0.9999
RELATIVE_RMSE_MAX = 0.01

# Measured at block 0 on the real step-1 input (stage 2, job 252047): |key mean| 545-598, key spread 0.3-10,
# query norm up to ~600, raw scores up to 3.57e5.
KEY_MEAN_NORM = 594.0
QUERY_NORM = 600.0
LOGIT_STD = 4.0  # spread of the scaled logits within a row
LARGE_KV_HEADS = (0, 5, 7, 10)


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    q = F.rms_norm(torch.randn(1, NUM_HEADS, SEQ_LEN, HEAD_DIM), (HEAD_DIM,))
    k = F.rms_norm(torch.randn(1, NUM_KV_HEADS, SEQ_LEN, HEAD_DIM), (HEAD_DIM,))
    v = torch.randn(1, NUM_KV_HEADS, SEQ_LEN, HEAD_DIM)
    for h in LARGE_KV_HEADS:
        # Keys: a shared vector on two channels plus a small spread; queries: norm ~600, partly along it.
        mean = torch.zeros(HEAD_DIM)
        mean[:2] = KEY_MEAN_NORM / 2**0.5
        # q.(k - mean) has std QUERY_NORM * spread; scaled by 1/sqrt(HEAD_DIM) that is LOGIT_STD.
        spread = LOGIT_STD * HEAD_DIM**0.5 / QUERY_NORM
        k[:, h] = mean + spread * torch.randn(SEQ_LEN, HEAD_DIM)
        heads = slice(h * GROUP, (h + 1) * GROUP)
        direction = F.normalize(torch.randn(1, GROUP, SEQ_LEN, HEAD_DIM) + 10 * F.normalize(mean, dim=0), dim=-1)
        q[:, heads] = QUERY_NORM * direction
    return q.bfloat16().float(), k.bfloat16().float(), v.bfloat16().float()


def _reference(q, k, v, key_mask, rows) -> torch.Tensor:
    out = torch.empty(1, NUM_HEADS, len(rows), HEAD_DIM)
    for h in range(NUM_KV_HEADS):
        heads = slice(h * GROUP, (h + 1) * GROUP)
        for start in range(0, len(rows), 4096):
            r = rows[start : start + 4096]
            out[:, heads, start : start + len(r)] = F.scaled_dot_product_attention(
                q[:, heads][:, :, r], k[:, h : h + 1], v[:, h : h + 1], attn_mask=key_mask.reshape(1, 1, 1, -1)
            )
    return out


def _metrics(expected, actual):
    a, b = expected.flatten().double(), actual.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item(), ((a - b).square().mean().sqrt() / a.std()).item()


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology"),
    [pytest.param((4, 8), 1, 0, 2, ring_params, ttnn.Topology.Ring, id="bh_galaxy_sp8tp4")],
    indirect=["mesh_device", "device_params"],
)
def test_attention_large_logit_krea2(mesh_device, sp_axis, tp_axis, num_links, topology) -> None:
    ccl_manager = CCLManager(mesh_device, num_links=num_links, topology=topology)
    grid = mesh_device.compute_with_storage_grid_size()
    # Same configs as KreaTransformerBlock.
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y - 1),
        q_chunk_size=128,
        k_chunk_size=512,
        exp_approx_mode=False,
        min_blocked_pack_tiles=2,
    )
    mesh_axes = [None, tp_axis, sp_axis, None]

    q, k, v = _inputs()
    valid = torch.cat([torch.arange(VALID_TEXT_LEN), torch.arange(TEXT_LEN, SEQ_LEN)])
    pad = torch.arange(VALID_TEXT_LEN, TEXT_LEN)
    order = torch.cat([valid, pad])
    key_mask = torch.zeros(SEQ_LEN, dtype=torch.bool)
    key_mask[valid] = True
    raw_scores = (q[:, :GROUP, TEXT_LEN : TEXT_LEN + 256] @ k[:, :1].transpose(-1, -2)).abs().max().item()
    logger.info(f"raw score |max| over a head-0 sample: {raw_scores:.3g}")

    logger.info("CPU reference (fp32 math on the bf16 inputs)")
    expected = _reference(q, k, v, key_mask, valid)

    # The model's centering: one vector per kv head, the mean of the first tile of keys on each SP device.
    sp = tuple(mesh_device.shape)[sp_axis]
    shard = SEQ_LEN // sp
    first_rows = torch.cat([order[i * shard : i * shard + ttnn.TILE_SIZE] for i in range(sp)])
    k_centered = (k - k[:, :, first_rows].mean(2, keepdim=True).bfloat16().float()).bfloat16().float()

    results = {}
    for case, keys in (("raw", k), ("centered", k_centered)):
        tt_q, tt_k, tt_v = (tensor.from_torch(x[:, :, order], device=mesh_device, mesh_axes=mesh_axes) for x in (q, keys, v))
        tt_out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
            tt_q,
            tt_k,
            tt_v,
            persistent_output_buffer_k=ccl_manager.get_ag_ping_pong_buffer(tt_k.shape, 2, sp_axis),
            persistent_output_buffer_v=ccl_manager.get_ag_ping_pong_buffer(tt_v.shape, 2, sp_axis),
            joint_strategy="rear",
            logical_n=len(valid),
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
        actual = tensor.to_torch(tt_out, mesh_axes=mesh_axes)[:, :, : len(valid)].float()
        pcc, rmse_std = _metrics(expected, actual)
        large = [h * GROUP + g for h in LARGE_KV_HEADS for g in range(GROUP)]
        lpcc, lrmse = _metrics(expected[:, large], actual[:, large])
        logger.info(
            f"METRIC case={case} pcc={pcc:.6f} rmse_std={rmse_std:.5f} large_heads_pcc={lpcc:.6f} "
            f"large_heads_rmse_std={lrmse:.5f}"
        )
        results[case] = (expected, actual)

    assert_quality(*results["centered"], pcc=PCC_MIN, relative_rmse=RELATIVE_RMSE_MAX)
