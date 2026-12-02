# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Krea-2 DiT attention on ring SDPA vs an fp32 CPU reference, at 2048x2048 on a BH Galaxy.

The reference (krea-2 mmdit.py, SingleStreamDiT) runs GQA attention (48 q / 12 kv heads,
head_dim 128) over [512 text | 16384 image] tokens, with the padded text tokens masked out as
keys. Ring SDPA takes no mask, so the device sees the tokens reordered to
[valid text | image | text padding] and masks the tail with logical_n. Positions are explicit
(RoPE is applied before attention), so the reorder is exact for the valid rows.

Logged-only controls separate the op's error from bf16's: torch SDPA in bf16 on CPU (what any
bf16 implementation gets), and single-chip ttnn SDPA at the full and at shorter lengths.
"""

from dataclasses import dataclass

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
SEQ_LEN = TEXT_LEN + IMAGE_LEN
NUM_HEADS = 48
NUM_KV_HEADS = 12
HEAD_DIM = 128

Q_CHUNK_SIZE = 128
K_CHUNK_SIZE = 512

PCC_MIN = 0.9999
RELATIVE_RMSE_MAX = 0.01

# fp32 accumulation keeps the ring LSE in fp32 between ring iterations (bf16 LSE gave a ~3% floor).
FP32_DEST_ACC = True

# Sequence lengths for the single-chip SDPA control, to see whether the error grows with N.
SINGLE_CHIP_LENGTHS = [2048, 4096, SEQ_LEN]


@dataclass(frozen=True)
class Case:
    name: str
    valid_text_len: int  # text tokens kept; the rest of TEXT_LEN is padding
    q_scale: float  # at 1 the logits have std ~1 (near-uniform attention), at 3 std ~3


RING_CASES = [
    Case("pad300_qscale1", 300, 1.0),
    Case("nopad_qscale1", TEXT_LEN, 1.0),
    Case("nopad_qscale3", TEXT_LEN, 3.0),
]
CONTROL_CASE = RING_CASES[1]


def _qk_like(heads: int, seq_len: int, norm_weight: torch.Tensor) -> torch.Tensor:
    # Like the reference QKNorm output: unit RMS over head_dim times a learned per-channel weight.
    x = torch.randn(1, heads, seq_len, HEAD_DIM)
    return F.rms_norm(x, (HEAD_DIM,), weight=norm_weight, eps=1e-5)


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_mask: torch.Tensor,
    query_rows: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """torch SDPA with a key-only padding mask, returned in fp32 for query_rows only.

    The reference model masks with mask[q] & mask[k] (`_mask`); padded query rows are then fully
    masked and give NaN in torch's math backend. Their outputs are never read, so a key-only mask
    is equivalent on the valid rows and stays finite.
    """
    q, k, v = q[:, :, query_rows].to(dtype), k.to(dtype), v.to(dtype)
    num_kv_heads = k.shape[1]
    group = q.shape[1] // num_kv_heads
    attn_mask = key_mask.reshape(1, 1, 1, -1)
    out = torch.empty(1, q.shape[1], q.shape[2], HEAD_DIM)
    # One kv head and a block of query rows at a time bounds the materialized scores to ~1 GB.
    rows_per_block = 4096
    for kv_head in range(num_kv_heads):
        heads = slice(kv_head * group, (kv_head + 1) * group)
        for start in range(0, q.shape[2], rows_per_block):
            rows = slice(start, start + rows_per_block)
            out[:, heads, rows] = F.scaled_dot_product_attention(
                q[:, heads, rows],
                k[:, kv_head : kv_head + 1],
                v[:, kv_head : kv_head + 1],
                attn_mask=attn_mask,
                enable_gqa=True,
            ).float()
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
# HiFi2 measured 1.4% RMSE/std (2.25% at q_scale 3), over the bar (job 249769).
@pytest.mark.parametrize("math_fidelity", [ttnn.MathFidelity.HiFi4], ids=["hifi4"])
def test_attention_krea2(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    topology: ttnn.Topology,
    math_fidelity: ttnn.MathFidelity,
) -> None:
    torch.manual_seed(0)
    sp_factor = tuple(mesh_device.shape)[sp_axis]
    tp_factor = tuple(mesh_device.shape)[tp_axis]
    assert SEQ_LEN % (ttnn.TILE_SIZE * sp_factor) == 0
    assert NUM_KV_HEADS % tp_factor == 0

    ccl_manager = CCLManager(mesh_device, num_links=num_links, topology=topology)
    grid = mesh_device.compute_with_storage_grid_size()
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=FP32_DEST_ACC,
    )
    ring_program_config = ttnn.SDPAProgramConfig(
        # Ring SDPA reserves the last core row for the K/V all-gather (as transformer_ideogram4.py).
        compute_with_storage_grid_size=(grid.x, grid.y - 1),
        q_chunk_size=Q_CHUNK_SIZE,
        k_chunk_size=K_CHUNK_SIZE,
        exp_approx_mode=False,
        min_blocked_pack_tiles=2,
    )
    sdpa_program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        q_chunk_size=Q_CHUNK_SIZE,
        k_chunk_size=K_CHUNK_SIZE,
        exp_approx_mode=False,
        min_blocked_pack_tiles=2,
    )
    ring_mesh_axes = [None, tp_axis, sp_axis, None]
    # Heads split over TP, sequence whole on every chip: each chip runs plain SDPA on 12 q / 3 kv heads.
    single_chip_mesh_axes = [None, tp_axis, None, None]

    # Inputs in the reference's token order [text (valid then padding) | image].
    norm_weight = 1.0 + 0.2 * torch.randn(HEAD_DIM)
    q_unscaled = _qk_like(NUM_HEADS, SEQ_LEN, norm_weight)
    k = _qk_like(NUM_KV_HEADS, SEQ_LEN, norm_weight).bfloat16().float()
    v_all = torch.randn(1, NUM_KV_HEADS, SEQ_LEN, HEAD_DIM).bfloat16().float()

    def case_inputs(case: Case):
        # Rounded to bf16 so the comparison measures the op and not the input cast.
        q = (case.q_scale * q_unscaled).bfloat16().float()
        text_pad = torch.arange(case.valid_text_len, TEXT_LEN)
        # Padding values far from the valid ones, so a key leak past logical_n shows in the metrics.
        v = v_all.clone()
        v[:, :, text_pad] = 10.0 * v[:, :, text_pad] + 5.0
        valid = torch.cat([torch.arange(case.valid_text_len), torch.arange(TEXT_LEN, SEQ_LEN)])
        key_mask = torch.zeros(SEQ_LEN, dtype=torch.bool)
        key_mask[valid] = True
        return q, v, key_mask, valid, text_pad

    def report(variant: str, case: Case, n: int, expected: torch.Tensor, actual: torch.Tensor, note: str = ""):
        pcc, rmse_std = _metrics(expected, actual)
        print(  # noqa: T201
            f"METRIC variant={variant} fidelity={math_fidelity.name} case={case.name} n={n} q_scale={case.q_scale:g} "
            f"pcc={pcc:.6f} rmse_std={rmse_std:.6f}{note}"
        )
        measured.append((variant, case.name, n, pcc, rmse_std))

    measured = []
    asserted = {}

    # Ring SDPA, the model's path. Only these are asserted.
    for case in RING_CASES:
        q, v, key_mask, valid, text_pad = case_inputs(case)
        logical_n = len(valid)
        device_order = torch.cat([valid, text_pad])
        tt_q, tt_k, tt_v = (
            tensor.from_torch(x[:, :, device_order], device=mesh_device, mesh_axes=ring_mesh_axes) for x in (q, k, v)
        )
        # GQA is refused with joint tensors, so the joint inputs stay None: text is in the main sequence.
        tt_out, _joint_out, _lse = ttnn.transformer.ring_joint_scaled_dot_product_attention(
            tt_q,
            tt_k,
            tt_v,
            persistent_output_buffer_k=ccl_manager.get_ag_ping_pong_buffer(tt_k.shape, 2, sp_axis),
            persistent_output_buffer_v=ccl_manager.get_ag_ping_pong_buffer(tt_v.shape, 2, sp_axis),
            joint_strategy="rear",
            logical_n=logical_n,
            program_config=ring_program_config,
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
        actual = tensor.to_torch(tt_out, mesh_axes=ring_mesh_axes)[:, :, :logical_n].float()
        logger.info(f"{case.name}: CPU reference over {logical_n} valid rows")
        expected = _reference(q, k, v, key_mask, valid)
        report("ring", case, logical_n, expected, actual)
        asserted[case.name] = (expected, actual)

    # Controls over the first n tokens of the unpadded cases, against the fp32 reference: torch SDPA
    # in bf16 on CPU (one kv head, q heads 0-3, keeps the CPU time short), and plain single-chip
    # ttnn SDPA. The q_scale 3 case runs at the full length only.
    group = NUM_HEADS // NUM_KV_HEADS
    controls = [(CONTROL_CASE, SINGLE_CHIP_LENGTHS), (RING_CASES[2], [SEQ_LEN])]
    for control_case, lengths in controls:
        q, v, key_mask, valid, _ = case_inputs(control_case)
        for n in lengths:
            if n == SEQ_LEN:
                expected = asserted[control_case.name][0]
            else:
                expected = _reference(q[:, :, :n], k[:, :, :n], v[:, :, :n], key_mask[:n], torch.arange(n))
            cpu_bf16 = _reference(
                q[:, :group, :n], k[:, :1, :n], v[:, :1, :n], key_mask[:n], torch.arange(n), dtype=torch.bfloat16
            )
            report("cpu_bf16", control_case, n, expected[:, :group], cpu_bf16, note=" heads=0-3")

            tt_q, tt_k, tt_v = (
                tensor.from_torch(x[:, :, :n], device=mesh_device, mesh_axes=single_chip_mesh_axes)
                for x in (q, k, v)
            )
            tt_out = ttnn.transformer.scaled_dot_product_attention(
                tt_q,
                tt_k,
                tt_v,
                is_causal=False,
                program_config=sdpa_program_config,
                compute_kernel_config=compute_kernel_config,
            )
            actual = tensor.to_torch(tt_out, mesh_axes=single_chip_mesh_axes).float()
            report("single_chip_sdpa", control_case, n, expected, actual)

    for variant, case_name, n, pcc, rmse_std in measured:
        logger.info(f"{variant} {case_name} n={n}: PCC {pcc:.6f}, RMSE/std {rmse_std:.4%}")
    for case_name, (expected, actual) in asserted.items():
        logger.info(f"checking ring {case_name}")
        assert_quality(expected, actual, pcc=PCC_MIN, relative_rmse=RELATIVE_RMSE_MAX)
