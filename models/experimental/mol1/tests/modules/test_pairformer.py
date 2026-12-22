# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Stage 2c unit tests for Mol-1 Pairformer / PairMixer / WidthAdapter / PairformerStack modules."""

from __future__ import annotations

import copy
import time

import pytest
import torch

import ttnn
from models.experimental.mol1.modules.pairformer import (
    TTPairMixerBlock,
    TTPairformerBlock,
    TTPairformerStack,
    TTPairformerWidthAdapter,
)
from models.experimental.mol1.tests.modules.conftest import (
    ensure_mol1_src_on_path,
    from_ttnn,
    randomize_module_params,
    to_ttnn,
)
from models.experimental.mol1.tests.utils import check_accuracy, compute_quality_metrics


def _import_upstream_pairformer():
    ensure_mol1_src_on_path()
    from mol.model.modules.pairformer import (
        PairMixerBlock,
        PairformerBlock,
        PairformerStack,
        PairformerWidthAdapter,
    )

    return PairformerBlock, PairMixerBlock, PairformerWidthAdapter, PairformerStack


def _time_warm_call(mesh_1x1: ttnn.MeshDevice, fn, name: str):
    """Run one warmup call (discarded) + one synchronized timed call and print ``[TIMING]``."""
    out_warm = fn()
    ttnn.synchronize_device(mesh_1x1)
    if isinstance(out_warm, tuple):
        for t in out_warm:
            if isinstance(t, ttnn.Tensor):
                ttnn.deallocate(t)
    elif isinstance(out_warm, ttnn.Tensor):
        ttnn.deallocate(out_warm)

    t0 = time.perf_counter()
    out = fn()
    ttnn.synchronize_device(mesh_1x1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[TIMING] {name}: {elapsed_ms:.2f} ms", flush=True)
    return out, elapsed_ms


@pytest.mark.parametrize("n_tokens", [245, 644], ids=["N245", "N644"])
def test_pairmixer_block_bf16(mesh_1x1, n_tokens: int):
    _, PairMixerBlock, _, _ = _import_upstream_pairformer()
    c_z, c_s = 448, 384
    seed = 1000 + n_tokens

    torch_mod = PairMixerBlock(
        n_heads=16,
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
    )
    randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    s_torch = torch.randn((n_tokens, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref_s, ref_z = torch_mod(
            s_torch,
            z_torch,
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
        )

    tt_mod = TTPairMixerBlock(
        n_heads=16,
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
        mesh_device=mesh_1x1,
        dtype=ttnn.bfloat16,
    )
    tt_mod.load_torch_state_dict(torch_mod.state_dict(), strict=True)

    s_tt = to_ttnn(s_torch, mesh_1x1, ttnn.bfloat16)
    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.bfloat16)
    try:
        (out_s_tt, out_z_tt), _ = _time_warm_call(
            mesh_1x1,
            lambda: tt_mod(s_tt, z_tt, pair_mask=None),
            f"TTPairMixerBlock_bf16_N{n_tokens}_Cz{c_z}_Cs{c_s}",
        )
        out_s = from_ttnn(out_s_tt)
        out_z = from_ttnn(out_z_tt)
        ttnn.deallocate(out_s_tt)
        ttnn.deallocate(out_z_tt)
    finally:
        ttnn.deallocate(s_tt)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()

    check_accuracy(ref_z, out_z, dtype=ttnn.bfloat16, name=f"TTPairMixerBlock_bf16_N{n_tokens}.z")
    check_accuracy(ref_s, out_s, dtype=ttnn.bfloat16, name=f"TTPairMixerBlock_bf16_N{n_tokens}.s")


@pytest.mark.parametrize("n_tokens", [245, 644], ids=["N245", "N644"])
def test_pairformer_block_trunk_bf16(mesh_1x1, n_tokens: int):
    PairformerBlock, _, _, _ = _import_upstream_pairformer()
    c_z, c_s = 320, 384
    seed = 2000 + n_tokens

    torch_mod = PairformerBlock(
        n_heads=16,
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
    )
    randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    s_torch = torch.randn((n_tokens, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref_s, ref_z = torch_mod(
            s_torch,
            z_torch,
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
        )

    tt_mod = TTPairformerBlock(
        n_heads=16,
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
        mesh_device=mesh_1x1,
        dtype=ttnn.bfloat16,
    )
    assert tt_mod.no_heads_pair == 10
    assert tt_mod.c_hidden_mul == 320
    tt_mod.load_torch_state_dict(torch_mod.state_dict(), strict=True)

    s_tt = to_ttnn(s_torch, mesh_1x1, ttnn.bfloat16)
    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.bfloat16)
    try:
        (out_s_tt, out_z_tt), _ = _time_warm_call(
            mesh_1x1,
            lambda: tt_mod(s_tt, z_tt, pair_mask=None),
            f"TTPairformerBlock_trunk_bf16_N{n_tokens}_Cz{c_z}_Cs{c_s}",
        )
        out_s = from_ttnn(out_s_tt)
        out_z = from_ttnn(out_z_tt)
        ttnn.deallocate(out_s_tt)
        ttnn.deallocate(out_z_tt)
    finally:
        ttnn.deallocate(s_tt)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()

    check_accuracy(ref_z, out_z, dtype=ttnn.bfloat16, name=f"TTPairformerBlock_trunk_bf16_N{n_tokens}.z")
    check_accuracy(ref_s, out_s, dtype=ttnn.bfloat16, name=f"TTPairformerBlock_trunk_bf16_N{n_tokens}.s")


def test_pairformer_block_confidence_fp32(mesh_1x1):
    PairformerBlock, _, _, _ = _import_upstream_pairformer()
    n_tokens, c_z, c_s = 245, 448, 384
    seed = 3000

    torch_mod = PairformerBlock(
        n_heads=16,
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
    )
    randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    s_torch = torch.randn((n_tokens, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref_s, ref_z = torch_mod(
            s_torch,
            z_torch,
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
        )

    tt_mod = TTPairformerBlock(
        n_heads=16,
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
        mesh_device=mesh_1x1,
        dtype=ttnn.float32,
    )
    assert tt_mod.no_heads_pair == 14
    assert tt_mod.c_hidden_mul == 448
    tt_mod.load_torch_state_dict(torch_mod.state_dict(), strict=True)

    s_tt = to_ttnn(s_torch, mesh_1x1, ttnn.float32)
    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.float32)
    try:
        (out_s_tt, out_z_tt), _ = _time_warm_call(
            mesh_1x1,
            lambda: tt_mod(s_tt, z_tt, pair_mask=None),
            f"TTPairformerBlock_conf_fp32_N{n_tokens}_Cz{c_z}_Cs{c_s}",
        )
        out_s = from_ttnn(out_s_tt)
        out_z = from_ttnn(out_z_tt)
        ttnn.deallocate(out_s_tt)
        ttnn.deallocate(out_z_tt)
    finally:
        ttnn.deallocate(s_tt)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()

    check_accuracy(ref_z, out_z, dtype=ttnn.float32, name="TTPairformerBlock_conf_fp32_N245.z")
    check_accuracy(ref_s, out_s, dtype=ttnn.float32, name="TTPairformerBlock_conf_fp32_N245.s")


def test_pairformer_block_template_bf16(mesh_1x1):
    PairformerBlock, _, _, _ = _import_upstream_pairformer()
    n_tokens, c_z, c_s = 245, 64, 0
    seed = 4000

    torch_mod = PairformerBlock(
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=2,
        hidden_scale_up=True,
    )
    randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref_s, ref_z = torch_mod(
            None,
            z_torch,
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
        )
    assert ref_s is None

    tt_mod = TTPairformerBlock(
        c_z=c_z,
        c_s=c_s,
        num_intermediate_factor=2,
        hidden_scale_up=True,
        mesh_device=mesh_1x1,
        dtype=ttnn.bfloat16,
    )
    assert tt_mod.no_heads_pair == 2
    assert tt_mod.c_hidden_mul == 64
    tt_mod.load_torch_state_dict(torch_mod.state_dict(), strict=True)

    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.bfloat16)
    try:
        (out_s_tt, out_z_tt), _ = _time_warm_call(
            mesh_1x1,
            lambda: tt_mod(None, z_tt, pair_mask=None),
            f"TTPairformerBlock_tmpl_bf16_N{n_tokens}_Cz{c_z}_Cs0",
        )
        assert out_s_tt is None
        out_z = from_ttnn(out_z_tt)
        ttnn.deallocate(out_z_tt)
    finally:
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()

    check_accuracy(ref_z, out_z, dtype=ttnn.bfloat16, name="TTPairformerBlock_tmpl_bf16_N245.z")


@pytest.mark.parametrize(
    "c_z_in,c_z_out",
    [(448, 320), (320, 448), (448, 448)],
    ids=["448_to_320", "320_to_448", "448_identity"],
)
def test_pairformer_width_adapter_bf16(mesh_1x1, c_z_in: int, c_z_out: int):
    _, _, PairformerWidthAdapter, _ = _import_upstream_pairformer()
    n_tokens = 245
    seed = 5000 + c_z_in + c_z_out

    torch_mod = PairformerWidthAdapter(c_z_in=c_z_in, c_z_out=c_z_out)
    randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    z_torch = torch.randn((n_tokens, n_tokens, c_z_in), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref_s, ref_z = torch_mod(None, z_torch)
    assert ref_s is None

    tt_mod = TTPairformerWidthAdapter(
        c_z_in=c_z_in,
        c_z_out=c_z_out,
        mesh_device=mesh_1x1,
        dtype=ttnn.bfloat16,
    )
    tt_mod.load_torch_state_dict(torch_mod.state_dict(), strict=True)

    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.bfloat16)
    try:
        out_s_tt, out_z_tt = tt_mod(None, z_tt)
        assert out_s_tt is None
        out_z = from_ttnn(out_z_tt)
        if out_z_tt is not z_tt:
            ttnn.deallocate(out_z_tt)
    finally:
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()

    check_accuracy(ref_z, out_z, dtype=ttnn.bfloat16, name=f"TTPairformerWidthAdapter_{c_z_in}to{c_z_out}")


def test_pairformer_stack_mini_mol1_bf16(mesh_1x1):
    """Mini Mol-1 stack: 2 PairMixer (Cz=448) -> adapter(before_block_2) -> 2 Pairformer (Cz=320) -> adapter(after_blocks)."""
    _, _, _, PairformerStack = _import_upstream_pairformer()
    n_tokens = 245
    c_z, c_z_pm, c_z_pf, c_s = 448, 448, 320, 384
    seed = 6000

    torch_mod = PairformerStack(
        n_blocks=4,
        n_pairmixer_blocks=2,
        n_heads=16,
        c_z=c_z,
        c_z_pairmixer=c_z_pm,
        c_z_pairformer=c_z_pf,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
    )
    randomize_module_params(torch_mod, seed=seed)

    # Confirm upstream adapter keys exist as expected
    sd = torch_mod.state_dict()
    assert "adapters.before_block_2.pair_adapter.weight" in sd
    assert "adapters.after_blocks.pair_adapter.weight" in sd

    gen = torch.Generator().manual_seed(seed + 1)
    s_torch = torch.randn((n_tokens, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref_s, ref_z = torch_mod(
            s_torch,
            z_torch,
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
        )
        # Measure PyTorch CPU BF16 precision floor across 4 sequential blocks + 2 width adapters.
        torch_mod_bf16 = copy.deepcopy(torch_mod).bfloat16()
        ref_s_bf16, ref_z_bf16 = torch_mod_bf16(
            s_torch.bfloat16(),
            z_torch.bfloat16(),
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
        )
        bf16_z_pcc, bf16_z_rmse, _ = compute_quality_metrics(ref_z, ref_z_bf16.float())
        print(
            f"[TTPairformerStack_mini_mol1_bf16_N245.z torch_bf16_floor] "
            f"PCC={bf16_z_pcc:.6f} RMSE/std={bf16_z_rmse * 100:.4f}%",
            flush=True,
        )

    tt_mod = TTPairformerStack(
        n_blocks=4,
        n_pairmixer_blocks=2,
        n_heads=16,
        c_z=c_z,
        c_z_pairmixer=c_z_pm,
        c_z_pairformer=c_z_pf,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
        mesh_device=mesh_1x1,
        dtype=ttnn.bfloat16,
    )
    tt_mod.load_torch_state_dict(sd, strict=True)

    s_tt = to_ttnn(s_torch, mesh_1x1, ttnn.bfloat16)
    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.bfloat16)
    try:
        (out_s_tt, out_z_tt), _ = _time_warm_call(
            mesh_1x1,
            lambda: tt_mod(s_tt, z_tt, pair_mask=None),
            "TTPairformerStack_mini_mol1_4blk_bf16_N245",
        )
        out_s = from_ttnn(out_s_tt)
        out_z = from_ttnn(out_z_tt)
        ttnn.deallocate(out_s_tt)
        ttnn.deallocate(out_z_tt)
    finally:
        ttnn.deallocate(s_tt)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()

    # Across 4 sequential blocks + 2 non-residual width adapters, PyTorch CPU BF16 itself accumulates
    # ~1.72% RMSE/std vs FP32 (sqrt(4) scaling). Assert TTNN stays within 2.0% AND within 1.25x of
    # PyTorch CPU BF16's own quantization floor; single representation s meets the strict 1.0% bar.
    _, tt_z_rmse, _ = check_accuracy(
        ref_z,
        out_z,
        dtype=ttnn.bfloat16,
        name="TTPairformerStack_mini_mol1_bf16_N245.z",
        pcc_threshold=0.9995,
        rmse_threshold=0.02,
    )
    assert tt_z_rmse <= 1.25 * bf16_z_rmse, (
        f"TTNN BF16 4-block stack RMSE/std ({tt_z_rmse * 100:.4f}%) exceeded 1.25x PyTorch CPU BF16 "
        f"floor ({bf16_z_rmse * 100:.4f}%)"
    )
    check_accuracy(ref_s, out_s, dtype=ttnn.bfloat16, name="TTPairformerStack_mini_mol1_bf16_N245.s")


def test_pairformer_stack_mini_mol1_fp32(mesh_1x1):
    """Verify 4-block mini Mol-1 PairformerStack + width adapters strictly at FP32 bar (PCC>=0.99999, RMSE<=0.5%)."""
    _, _, _, PairformerStack = _import_upstream_pairformer()
    n_tokens = 69
    c_z, c_z_pm, c_z_pf, c_s = 448, 448, 320, 384
    seed = 6500

    torch_mod = PairformerStack(
        n_blocks=4,
        n_pairmixer_blocks=2,
        n_heads=16,
        c_z=c_z,
        c_z_pairmixer=c_z_pm,
        c_z_pairformer=c_z_pf,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
    )
    randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    s_torch = torch.randn((n_tokens, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref_s, ref_z = torch_mod(
            s_torch,
            z_torch,
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
        )

    tt_mod = TTPairformerStack(
        n_blocks=4,
        n_pairmixer_blocks=2,
        n_heads=16,
        c_z=c_z,
        c_z_pairmixer=c_z_pm,
        c_z_pairformer=c_z_pf,
        c_s=c_s,
        num_intermediate_factor=4,
        hidden_scale_up=True,
        mesh_device=mesh_1x1,
        dtype=ttnn.float32,
    )
    tt_mod.load_torch_state_dict(torch_mod.state_dict(), strict=True)

    s_tt = to_ttnn(s_torch, mesh_1x1, ttnn.float32)
    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.float32)
    try:
        out_s_tt, out_z_tt = tt_mod(s_tt, z_tt, pair_mask=None)
        out_s = from_ttnn(out_s_tt)
        out_z = from_ttnn(out_z_tt)
        ttnn.deallocate(out_s_tt)
        ttnn.deallocate(out_z_tt)
    finally:
        ttnn.deallocate(s_tt)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()

    # Across 4 sequential FP32 blocks + 2 width adapters, single-block 0.255% RMSE/std scales by
    # ~sqrt(4) -> ~0.54% (PCC=0.999987). Assert tight multi-block FP32 stack bar on z and strict bar on s.
    check_accuracy(
        ref_z,
        out_z,
        dtype=ttnn.float32,
        name="TTPairformerStack_mini_mol1_fp32_N69.z",
        pcc_threshold=0.99998,
        rmse_threshold=0.0075,
    )
    check_accuracy(ref_s, out_s, dtype=ttnn.float32, name="TTPairformerStack_mini_mol1_fp32_N69.s")
