# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Stage 2c unit tests for Mol-1 TTDistogramHead, TTDiffusionConditioning,
TTDiffusionTransformerBlock, and TTDiffusionTransformer.

Validates exact FP32 accuracy against upstream ``molence/Mol-1`` PyTorch CPU
references with ``strict=True`` state-dict loading at strict FP32 spec bars
(``PCC >= 0.99999``, ``RMSE/std <= 0.5%``) and records warm device timings.
"""

from __future__ import annotations

import time
from typing import Callable

import pytest
import torch

import ttnn
from models.experimental.mol1.modules.diffusion_conditioning import TTDiffusionConditioning
from models.experimental.mol1.modules.diffusion_transformer import (
    TTDiffusionTransformer,
    TTDiffusionTransformerBlock,
)
from models.experimental.mol1.modules.distogram import TTDistogramHead
from models.experimental.mol1.tests.modules.conftest import (
    ensure_mol1_src_on_path,
    from_ttnn,
    randomize_module_params,
    to_ttnn,
)
from models.experimental.mol1.tests.utils import check_accuracy


def _import_upstream_classes():
    ensure_mol1_src_on_path()
    from mol.model.modules.diffusion import DiffusionConditioning
    from mol.model.modules.head import DistogramHead
    from mol.model.modules.transformer import DiffusionTransformer, DiffusionTransformerBlock

    return DistogramHead, DiffusionConditioning, DiffusionTransformerBlock, DiffusionTransformer


def _make_relp_feature(relpe_module, n_tokens: int, seed: int) -> torch.Tensor:
    """Generate realistic one-hot ``[N, N, 139]`` relative position features via upstream ``generate_relp``."""
    gen = torch.Generator().manual_seed(seed)
    n_chain1 = max(1, n_tokens // 2)
    asym_id = torch.cat(
        [
            torch.zeros(n_chain1, dtype=torch.long),
            torch.ones(n_tokens - n_chain1, dtype=torch.long),
        ]
    )
    residue_index = torch.cat(
        [
            torch.arange(n_chain1, dtype=torch.long),
            torch.arange(n_tokens - n_chain1, dtype=torch.long),
        ]
    )
    entity_id = asym_id.clone()
    sym_id = torch.zeros(n_tokens, dtype=torch.long)
    token_index = torch.arange(n_tokens, dtype=torch.long)
    # Add occasional multi-atom tokens sharing residue_index to exercise rel_token path
    if n_tokens >= 10:
        idx = torch.randint(0, n_tokens - 1, (min(8, n_tokens // 4),), generator=gen)
        residue_index[idx + 1] = residue_index[idx]
    feat_dict = {
        "asym_id": asym_id,
        "residue_index": residue_index,
        "entity_id": entity_id,
        "token_index": token_index,
        "sym_id": sym_id,
    }
    return relpe_module.generate_relp(feat_dict)["relp"].to(torch.float32).contiguous()


def _deallocate_result(res) -> None:
    if res is None:
        return
    if hasattr(res, "deallocate") and not isinstance(res, ttnn.Tensor):
        res.deallocate()
    elif isinstance(res, ttnn.Tensor):
        ttnn.deallocate(res)
    elif isinstance(res, (tuple, list)):
        for item in res:
            _deallocate_result(item)


def _time_warm(
    fn: Callable,
    mesh_device: ttnn.MeshDevice,
    label: str,
    *,
    n_warmup: int = 1,
    n_iters: int = 3,
    deallocate_fn: Callable | None = None,
) -> float:
    """Run warm-cache device timing and print ``[TIMING] ... ms``; returns median ms."""
    cleanup = _deallocate_result if deallocate_fn is None else deallocate_fn
    for _ in range(n_warmup):
        out = fn()
        ttnn.synchronize_device(mesh_device)
        cleanup(out)

    times_ms: list[float] = []
    for _ in range(n_iters):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(mesh_device)
        t1 = time.perf_counter()
        cleanup(out)
        times_ms.append((t1 - t0) * 1e3)

    times_sorted = sorted(times_ms)
    median_ms = times_sorted[len(times_sorted) // 2]
    mean_ms = sum(times_ms) / len(times_ms)
    print(
        f"[TIMING] {label}: median={median_ms:.2f} ms "
        f"(mean={mean_ms:.2f} ms, min={times_sorted[0]:.2f} ms, iters={n_iters})",
        flush=True,
    )
    return median_ms


# ---------------------------------------------------------------------------
# 1. TTDistogramHead (c_z=448, no_bins=64, FP32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_tokens,batch_dim",
    [
        (245, None),
        (245, 1),
        (644, None),
    ],
    ids=["N245_3d", "N245_4d", "N644_3d"],
)
def test_distogram_head_fp32(mesh_1x1, n_tokens: int, batch_dim: int | None):
    DistogramHead, _, _, _ = _import_upstream_classes()
    c_z, no_bins = 448, 64
    dtype = ttnn.float32

    ref = DistogramHead(c_z=c_z, no_bins=no_bins)
    randomize_module_params(ref, seed=100 + n_tokens)

    tt_mod = TTDistogramHead(c_z=c_z, no_bins=no_bins, mesh_device=mesh_1x1, dtype=dtype)
    tt_mod.load_torch_state_dict(ref.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(200 + n_tokens)
    z_shape = (n_tokens, n_tokens, c_z) if batch_dim is None else (batch_dim, n_tokens, n_tokens, c_z)
    z_cpu = torch.randn(z_shape, generator=gen, dtype=torch.float32)

    with torch.no_grad():
        ref_out = ref(z_cpu)

    z_tt = to_ttnn(z_cpu, mesh_1x1, dtype)
    out_tt = None
    try:
        out_tt = tt_mod(z_tt)
        out_cpu = from_ttnn(out_tt)
        assert tuple(out_cpu.shape) == tuple(ref_out.shape)
        # Verify exact symmetry of output logits
        sym_diff = (out_cpu - out_cpu.transpose(-2, -3)).abs().max().item()
        assert sym_diff <= 1e-6, f"Distogram output is not symmetric: max_diff={sym_diff}"
        check_accuracy(
            ref_out,
            out_cpu,
            dtype=dtype,
            name=f"TTDistogramHead(N={n_tokens}, shape={z_shape})",
        )
        ttnn.deallocate(out_tt)
        out_tt = None

        _time_warm(
            lambda: tt_mod(z_tt),
            mesh_1x1,
            f"TTDistogramHead(N={n_tokens}, shape={z_shape}, FP32)",
        )
    finally:
        if out_tt is not None:
            ttnn.deallocate(out_tt)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()


# ---------------------------------------------------------------------------
# 2. TTDiffusionConditioning (c_z=448, c_s=384, c_s_inputs=449, c_noise=256)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_tokens,row_chunk_size",
    [
        (245, None),
        (245, 64),
        (644, 128),
    ],
    ids=["N245_full", "N245_chunk64", "N644_chunk128"],
)
def test_diffusion_conditioning_prepare_cache_fp32(mesh_1x1, n_tokens: int, row_chunk_size: int | None):
    _, DiffusionConditioning, _, _ = _import_upstream_classes()
    c_z, c_s, c_s_inputs, c_noise = 448, 384, 449, 256
    dtype = ttnn.float32

    ref = DiffusionConditioning(
        sigma_data=16.0,
        c_z=c_z,
        c_s=c_s,
        c_s_inputs=c_s_inputs,
        c_noise_embedding=c_noise,
    )
    randomize_module_params(ref, seed=300 + n_tokens)

    tt_mod = TTDiffusionConditioning(
        sigma_data=16.0,
        c_z=c_z,
        c_s=c_s,
        c_s_inputs=c_s_inputs,
        c_noise_embedding=c_noise,
        mesh_device=mesh_1x1,
        dtype=dtype,
    )
    tt_mod.load_torch_state_dict(ref.state_dict(), strict=True)

    relp_cpu = _make_relp_feature(ref.relpe, n_tokens, seed=310 + n_tokens)
    gen = torch.Generator().manual_seed(320 + n_tokens)
    z_trunk_cpu = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32)

    with torch.no_grad():
        ref_pair_z = ref.prepare_cache(relp_cpu, z_trunk_cpu, row_chunk_size=row_chunk_size)

    relp_tt = to_ttnn(relp_cpu, mesh_1x1, dtype)
    z_trunk_tt = to_ttnn(z_trunk_cpu, mesh_1x1, dtype)
    pair_z_tt = None
    try:
        pair_z_tt = tt_mod.prepare_cache(relp_tt, z_trunk_tt, row_chunk_size=row_chunk_size)
        pair_z_cpu = from_ttnn(pair_z_tt)
        assert tuple(pair_z_cpu.shape) == tuple(ref_pair_z.shape)
        check_accuracy(
            ref_pair_z,
            pair_z_cpu,
            dtype=dtype,
            name=f"TTDiffusionConditioning.prepare_cache(N={n_tokens}, chunk={row_chunk_size})",
        )
        ttnn.deallocate(pair_z_tt)
        pair_z_tt = None

        _time_warm(
            lambda: tt_mod.prepare_cache(relp_tt, z_trunk_tt, row_chunk_size=row_chunk_size),
            mesh_1x1,
            f"TTDiffusionConditioning.prepare_cache(N={n_tokens}, chunk={row_chunk_size}, FP32)",
        )
    finally:
        if pair_z_tt is not None:
            ttnn.deallocate(pair_z_tt)
        ttnn.deallocate(relp_tt)
        ttnn.deallocate(z_trunk_tt)
        tt_mod.deallocate_weights()


@pytest.mark.parametrize(
    "n_tokens,n_sample,use_cached_pair,row_chunk_size,use_conditioning",
    [
        (245, 1, True, None, True),
        (245, 4, True, None, True),
        (245, 4, False, 64, True),
        (245, 1, False, 64, False),
        (644, 1, True, None, True),
        (644, 4, True, None, True),
        (644, 1, False, 128, True),
    ],
    ids=[
        "N245_S1_cached",
        "N245_S4_cached",
        "N245_S4_uncached_chunk64",
        "N245_S1_nocond",
        "N644_S1_cached",
        "N644_S4_cached",
        "N644_S1_uncached_chunk128",
    ],
)
def test_diffusion_conditioning_forward_fp32(
    mesh_1x1,
    n_tokens: int,
    n_sample: int,
    use_cached_pair: bool,
    row_chunk_size: int | None,
    use_conditioning: bool,
):
    _, DiffusionConditioning, _, _ = _import_upstream_classes()
    c_z, c_s, c_s_inputs, c_noise = 448, 384, 449, 256
    dtype = ttnn.float32

    ref = DiffusionConditioning(
        sigma_data=16.0,
        c_z=c_z,
        c_s=c_s,
        c_s_inputs=c_s_inputs,
        c_noise_embedding=c_noise,
    )
    randomize_module_params(ref, seed=400 + n_tokens + n_sample)

    tt_mod = TTDiffusionConditioning(
        sigma_data=16.0,
        c_z=c_z,
        c_s=c_s,
        c_s_inputs=c_s_inputs,
        c_noise_embedding=c_noise,
        mesh_device=mesh_1x1,
        dtype=dtype,
    )
    tt_mod.load_torch_state_dict(ref.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(450 + n_tokens + n_sample)
    if n_sample == 1:
        t_hat_cpu = torch.tensor([16.0], dtype=torch.float32)
    else:
        t_hat_cpu = torch.tensor([0.005, 1.2, 16.0, 120.0][:n_sample], dtype=torch.float32)

    s_inputs_cpu = torch.randn((n_tokens, c_s_inputs), generator=gen, dtype=torch.float32)
    s_trunk_cpu = torch.randn((n_tokens, c_s), generator=gen, dtype=torch.float32)

    if use_cached_pair:
        relp_cpu = None
        z_trunk_cpu = None
        pair_z_in_cpu = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32)
    else:
        relp_cpu = _make_relp_feature(ref.relpe, n_tokens, seed=460 + n_tokens)
        z_trunk_cpu = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32)
        pair_z_in_cpu = None

    with torch.no_grad():
        ref_s, ref_z = ref(
            t_hat_noise_level=t_hat_cpu,
            relp_feature=relp_cpu,
            s_inputs=s_inputs_cpu,
            s_trunk=s_trunk_cpu,
            z_trunk=z_trunk_cpu,
            pair_z=pair_z_in_cpu,
            use_conditioning=use_conditioning,
        )

    t_hat_tt = to_ttnn(t_hat_cpu, mesh_1x1, dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
    s_inputs_tt = to_ttnn(s_inputs_cpu, mesh_1x1, dtype)
    s_trunk_tt = to_ttnn(s_trunk_cpu, mesh_1x1, dtype)
    relp_tt = to_ttnn(relp_cpu, mesh_1x1, dtype) if relp_cpu is not None else None
    z_trunk_tt = to_ttnn(z_trunk_cpu, mesh_1x1, dtype) if z_trunk_cpu is not None else None
    pair_z_in_tt = to_ttnn(pair_z_in_cpu, mesh_1x1, dtype) if pair_z_in_cpu is not None else None

    out_s_tt = None
    out_z_tt = None
    try:
        out_s_tt, out_z_tt = tt_mod(
            t_hat_noise_level=t_hat_tt,
            relp_feature=relp_tt,
            s_inputs=s_inputs_tt,
            s_trunk=s_trunk_tt,
            z_trunk=z_trunk_tt,
            pair_z=pair_z_in_tt,
            use_conditioning=use_conditioning,
            row_chunk_size=row_chunk_size,
        )
        out_s_cpu = from_ttnn(out_s_tt)
        assert tuple(out_s_cpu.shape) == tuple(ref_s.shape)
        check_accuracy(
            ref_s,
            out_s_cpu,
            dtype=dtype,
            name=(
                f"TTDiffusionConditioning.forward[s](N={n_tokens}, S={n_sample}, "
                f"cached={use_cached_pair}, cond={use_conditioning})"
            ),
        )
        if not use_cached_pair:
            out_z_cpu = from_ttnn(out_z_tt)
            assert tuple(out_z_cpu.shape) == tuple(ref_z.shape)
            check_accuracy(
                ref_z,
                out_z_cpu,
                dtype=dtype,
                name=(
                    f"TTDiffusionConditioning.forward[pair_z](N={n_tokens}, S={n_sample}, "
                    f"chunk={row_chunk_size}, cond={use_conditioning})"
                ),
            )
            ttnn.deallocate(out_z_tt)
            out_z_tt = None
        else:
            # Verify cached pair_z was returned untouched
            assert out_z_tt is pair_z_in_tt
            out_z_tt = None

        ttnn.deallocate(out_s_tt)
        out_s_tt = None

        # Warm timing (only deallocate newly created tensors, never cached pair_z_in_tt)
        def _cleanup_fwd(res):
            s_res, z_res = res
            ttnn.deallocate(s_res)
            if not use_cached_pair:
                ttnn.deallocate(z_res)

        if use_conditioning:
            _time_warm(
                lambda: tt_mod(
                    t_hat_noise_level=t_hat_tt,
                    relp_feature=relp_tt,
                    s_inputs=s_inputs_tt,
                    s_trunk=s_trunk_tt,
                    z_trunk=z_trunk_tt,
                    pair_z=pair_z_in_tt,
                    use_conditioning=use_conditioning,
                    row_chunk_size=row_chunk_size,
                ),
                mesh_1x1,
                (
                    f"TTDiffusionConditioning.forward(N={n_tokens}, S={n_sample}, "
                    f"cached={use_cached_pair}, chunk={row_chunk_size}, FP32)"
                ),
                deallocate_fn=_cleanup_fwd,
            )
    finally:
        if out_s_tt is not None:
            ttnn.deallocate(out_s_tt)
        if out_z_tt is not None and out_z_tt is not pair_z_in_tt:
            ttnn.deallocate(out_z_tt)
        ttnn.deallocate(t_hat_tt)
        ttnn.deallocate(s_inputs_tt)
        ttnn.deallocate(s_trunk_tt)
        if relp_tt is not None:
            ttnn.deallocate(relp_tt)
        if z_trunk_tt is not None:
            ttnn.deallocate(z_trunk_tt)
        if pair_z_in_tt is not None:
            ttnn.deallocate(pair_z_in_tt)
        tt_mod.deallocate_weights()


# ---------------------------------------------------------------------------
# 3. TTDiffusionTransformerBlock (c_a=768, c_s=384, c_z=448, n_heads=16, FP32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_tokens,n_sample,use_pair_bias",
    [
        (245, 4, False),
        (245, 4, True),
        (245, 1, True),
        (644, 1, True),
        (644, 4, True),
    ],
    ids=[
        "N245_S4_raw_z",
        "N245_S4_pair_bias",
        "N245_S1_pair_bias",
        "N644_S1_pair_bias",
        "N644_S4_pair_bias",
    ],
)
def test_diffusion_transformer_block_fp32(mesh_1x1, n_tokens: int, n_sample: int, use_pair_bias: bool):
    _, _, DiffusionTransformerBlock, _ = _import_upstream_classes()
    c_a, c_s, c_z, n_heads = 768, 384, 448, 16
    dtype = ttnn.float32

    ref = DiffusionTransformerBlock(c_a=c_a, c_s=c_s, c_z=c_z, n_heads=n_heads)
    randomize_module_params(ref, seed=500 + n_tokens + n_sample)

    tt_mod = TTDiffusionTransformerBlock(
        c_a=c_a,
        c_s=c_s,
        c_z=c_z,
        n_heads=n_heads,
        mesh_device=mesh_1x1,
        dtype=dtype,
    )
    tt_mod.load_torch_state_dict(ref.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(550 + n_tokens + n_sample)
    a_cpu = torch.randn((n_sample, n_tokens, c_a), generator=gen, dtype=torch.float32)
    s_cpu = torch.randn((n_sample, n_tokens, c_s), generator=gen, dtype=torch.float32)
    z_cpu = torch.randn((1, n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32)

    with torch.no_grad():
        ref_pb = ref.attention_pair_bias.project_pair_bias(z_cpu) if use_pair_bias else None
        ref_out, _, _ = ref(a_cpu, s_cpu, z_cpu, pair_bias=ref_pb)

    a_tt = to_ttnn(a_cpu, mesh_1x1, dtype)
    s_tt = to_ttnn(s_cpu, mesh_1x1, dtype)
    z_tt = to_ttnn(z_cpu, mesh_1x1, dtype)
    pb_tt = None
    out_tt = None
    try:
        if use_pair_bias:
            pb_tt = tt_mod.attention_pair_bias.project_pair_bias(z_tt)
            pb_cpu = from_ttnn(pb_tt)
            assert tuple(pb_cpu.shape) == tuple(ref_pb.shape)
            check_accuracy(
                ref_pb,
                pb_cpu,
                dtype=dtype,
                name=f"TTDiffusionTransformerBlock.project_pair_bias(N={n_tokens})",
            )
            out_tt = tt_mod(a_tt, s_tt, pair_bias=pb_tt)
        else:
            out_tt = tt_mod(a_tt, s_tt, z=z_tt)

        out_cpu = from_ttnn(out_tt)
        assert tuple(out_cpu.shape) == tuple(ref_out.shape)
        check_accuracy(
            ref_out,
            out_cpu,
            dtype=dtype,
            name=f"TTDiffusionTransformerBlock(N={n_tokens}, S={n_sample}, pair_bias={use_pair_bias})",
        )
        ttnn.deallocate(out_tt)
        out_tt = None

        if use_pair_bias:
            _time_warm(
                lambda: tt_mod(a_tt, s_tt, pair_bias=pb_tt),
                mesh_1x1,
                f"TTDiffusionTransformerBlock(N={n_tokens}, S={n_sample}, pair_bias=True, FP32)",
            )
        else:
            _time_warm(
                lambda: tt_mod(a_tt, s_tt, z=z_tt),
                mesh_1x1,
                f"TTDiffusionTransformerBlock(N={n_tokens}, S={n_sample}, raw_z=True, FP32)",
            )
    finally:
        if out_tt is not None:
            ttnn.deallocate(out_tt)
        if pb_tt is not None:
            ttnn.deallocate(pb_tt)
        ttnn.deallocate(a_tt)
        ttnn.deallocate(s_tt)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()


# ---------------------------------------------------------------------------
# 4. TTDiffusionTransformer (n_blocks=4 multi-block accuracy + 24x200 timing)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_tokens,n_sample",
    [
        (245, 1),
        (245, 4),
        (644, 1),
        (644, 4),
    ],
    ids=["N245_S1", "N245_S4", "N644_S1", "N644_S4"],
)
def test_diffusion_transformer_multiblock_fp32(mesh_1x1, n_tokens: int, n_sample: int):
    _, _, _, DiffusionTransformer = _import_upstream_classes()
    c_a, c_s, c_z, n_heads, n_blocks = 768, 384, 448, 16, 4
    dtype = ttnn.float32

    ref = DiffusionTransformer(
        c_a=c_a,
        c_s=c_s,
        c_z=c_z,
        n_blocks=n_blocks,
        n_heads=n_heads,
    )
    randomize_module_params(ref, seed=600 + n_tokens + n_sample)

    tt_mod = TTDiffusionTransformer(
        c_a=c_a,
        c_s=c_s,
        c_z=c_z,
        n_blocks=n_blocks,
        n_heads=n_heads,
        mesh_device=mesh_1x1,
        dtype=dtype,
    )
    tt_mod.load_torch_state_dict(ref.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(650 + n_tokens + n_sample)
    a_cpu = torch.randn((n_sample, n_tokens, c_a), generator=gen, dtype=torch.float32)
    s_cpu = torch.randn((n_sample, n_tokens, c_s), generator=gen, dtype=torch.float32)
    z_cpu = torch.randn((1, n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32)

    with torch.no_grad():
        ref_pbs = ref.prepare_pair_biases(z_cpu)
        ref_out = ref(a_cpu, s_cpu, z_cpu, projected_pair_biases=ref_pbs)

    a_tt = to_ttnn(a_cpu, mesh_1x1, dtype)
    s_tt = to_ttnn(s_cpu, mesh_1x1, dtype)
    z_tt = to_ttnn(z_cpu, mesh_1x1, dtype)
    tt_pbs = None
    out_tt = None
    try:
        tt_pbs = tt_mod.prepare_pair_biases(z_tt)
        assert len(tt_pbs.blocks) == n_blocks
        # Spot-check first and last block projected pair bias accuracy
        for blk_idx in (0, n_blocks - 1):
            pb_cpu = from_ttnn(tt_pbs.blocks[blk_idx])
            check_accuracy(
                ref_pbs.blocks[blk_idx],
                pb_cpu,
                dtype=dtype,
                name=f"TTDiffusionTransformer.prepare_pair_biases[b{blk_idx}](N={n_tokens})",
            )

        out_tt = tt_mod(a_tt, s_tt, projected_pair_biases=tt_pbs)
        out_cpu = from_ttnn(out_tt)
        assert tuple(out_cpu.shape) == tuple(ref_out.shape)
        check_accuracy(
            ref_out,
            out_cpu,
            dtype=dtype,
            name=f"TTDiffusionTransformer(n_blocks={n_blocks}, N={n_tokens}, S={n_sample})",
        )
        ttnn.deallocate(out_tt)
        out_tt = None

        prep_ms = _time_warm(
            lambda: tt_mod.prepare_pair_biases(z_tt),
            mesh_1x1,
            f"TTDiffusionTransformer.prepare_pair_biases(n_blocks={n_blocks}, N={n_tokens}, FP32)",
        )
        fwd_ms = _time_warm(
            lambda: tt_mod(a_tt, s_tt, projected_pair_biases=tt_pbs),
            mesh_1x1,
            f"TTDiffusionTransformer.forward(n_blocks={n_blocks}, N={n_tokens}, S={n_sample}, FP32)",
        )
        per_block_ms = fwd_ms / n_blocks
        est_24blk_step_ms = per_block_ms * 24.0
        est_200steps_s = (est_24blk_step_ms * 200.0) / 1e3
        print(
            f"[TIMING] TTDiffusionTransformer_ESTIMATE(N={n_tokens}, S={n_sample}): "
            f"per_block={per_block_ms:.2f} ms, 24blk_1step={est_24blk_step_ms:.2f} ms, "
            f"24blk_200steps={est_200steps_s:.2f} s, prep_24blk={prep_ms * 6.0:.2f} ms",
            flush=True,
        )
    finally:
        if out_tt is not None:
            ttnn.deallocate(out_tt)
        if tt_pbs is not None:
            tt_pbs.deallocate()
        ttnn.deallocate(a_tt)
        ttnn.deallocate(s_tt)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()
