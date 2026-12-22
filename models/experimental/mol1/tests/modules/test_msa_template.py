# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Stage 2c unit tests for Mol-1 MSAStack, MSABlock, MSAModule, and TemplateEmbedder modules."""

from __future__ import annotations

import copy
import time

import pytest
import torch

import ttnn
from models.experimental.mol1.modules.msa_template import (
    NUM_STD_RESIDUES_WITH_GAP,
    TTMSABlock,
    TTMSAModule,
    TTMSAStack,
    TTTemplateEmbedder,
)
from models.experimental.mol1.tests.modules.conftest import (
    ensure_mol1_src_on_path,
    from_ttnn,
    randomize_module_params,
    to_ttnn,
)
from models.experimental.mol1.tests.utils import check_accuracy, compute_quality_metrics


def _import_upstream_msa_template():
    ensure_mol1_src_on_path()
    from mol.model.modules.pairformer import (
        MSABlock,
        MSAModule,
        MSAStack,
        TemplateEmbedder,
    )

    return MSAStack, MSABlock, MSAModule, TemplateEmbedder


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


def test_msa_stack_bf16(mesh_1x1):
    MSAStack, _, _, _ = _import_upstream_msa_template()
    n_msa, n_tokens, c_m, c_z = 64, 245, 192, 448
    seed = 7000

    torch_mod = MSAStack(c_m=c_m, c_z=c_z, c=8)
    randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    m_torch = torch.randn((n_msa, n_tokens, c_m), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    # Upstream MSAStack.inference_forward mutates m in-place, so pass a clone.
    with torch.no_grad():
        ref_m = torch_mod(m_torch.clone(), z_torch)

    tt_mod = TTMSAStack(
        c_m=c_m,
        c_z=c_z,
        c=8,
        mesh_device=mesh_1x1,
        dtype=ttnn.bfloat16,
    )
    tt_mod.load_torch_state_dict(torch_mod.state_dict(), strict=True)

    m_tt = to_ttnn(m_torch, mesh_1x1, ttnn.bfloat16)
    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.bfloat16)
    try:
        out_m_tt, _ = _time_warm_call(
            mesh_1x1,
            lambda: tt_mod(m_tt, z_tt),
            f"TTMSAStack_bf16_Nmsa{n_msa}_N{n_tokens}_Cm{c_m}_Cz{c_z}",
        )
        out_m = from_ttnn(out_m_tt)
        ttnn.deallocate(out_m_tt)
    finally:
        ttnn.deallocate(m_tt)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()

    check_accuracy(ref_m, out_m, dtype=ttnn.bfloat16, name="TTMSAStack_bf16_N245_Nmsa64.m")


@pytest.mark.parametrize("is_last_block", [False, True], ids=["non_last", "last"])
def test_msa_block_bf16(mesh_1x1, is_last_block: bool):
    _, MSABlock, _, _ = _import_upstream_msa_template()
    n_msa, n_tokens, c_m, c_z = 64, 245, 192, 448
    seed = 8000 + (1 if is_last_block else 0)

    torch_mod = MSABlock(
        c_m=c_m,
        c_z=c_z,
        c_hidden=32,
        is_last_block=is_last_block,
        hidden_scale_up=True,
    )
    randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    m_torch = torch.randn((n_msa, n_tokens, c_m), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref_m, ref_z = torch_mod(
            m_torch.clone(),
            z_torch.clone(),
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
        )

    tt_mod = TTMSABlock(
        c_m=c_m,
        c_z=c_z,
        c_hidden=32,
        is_last_block=is_last_block,
        hidden_scale_up=True,
        mesh_device=mesh_1x1,
        dtype=ttnn.bfloat16,
    )
    tt_mod.load_torch_state_dict(torch_mod.state_dict(), strict=True)

    m_tt = to_ttnn(m_torch, mesh_1x1, ttnn.bfloat16)
    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.bfloat16)
    tag = "last" if is_last_block else "non_last"
    try:
        (out_m_tt, out_z_tt), _ = _time_warm_call(
            mesh_1x1,
            lambda: tt_mod(m_tt, z_tt, pair_mask=None),
            f"TTMSABlock_{tag}_bf16_Nmsa{n_msa}_N{n_tokens}_Cm{c_m}_Cz{c_z}",
        )
        out_z = from_ttnn(out_z_tt)
        ttnn.deallocate(out_z_tt)
        if is_last_block:
            assert ref_m is None and out_m_tt is None
            out_m = None
        else:
            assert ref_m is not None and out_m_tt is not None
            out_m = from_ttnn(out_m_tt)
            ttnn.deallocate(out_m_tt)
    finally:
        ttnn.deallocate(m_tt)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()

    check_accuracy(ref_z, out_z, dtype=ttnn.bfloat16, name=f"TTMSABlock_{tag}_bf16_N245.z")
    if not is_last_block:
        assert ref_m is not None and out_m is not None
        check_accuracy(ref_m, out_m, dtype=ttnn.bfloat16, name=f"TTMSABlock_{tag}_bf16_N245.m")


def test_msa_module_bf16(mesh_1x1):
    _, _, MSAModule, _ = _import_upstream_msa_template()
    n_blocks, n_msa, n_tokens = 4, 64, 245
    c_m, c_z, c_s_inputs = 192, 448, 449
    seed = 9000
    msa_configs = {
        "enable": True,
        "strategy": "random",
        "sample_cutoff": {"train": n_msa, "test": n_msa},
        "min_size": {"train": n_msa, "test": n_msa},
    }

    torch_mod = MSAModule(
        n_blocks=n_blocks,
        c_m=c_m,
        c_z=c_z,
        c_s_inputs=c_s_inputs,
        msa_configs=msa_configs,
        hidden_scale_up=True,
    )
    randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    msa_ids = torch.randint(0, NUM_STD_RESIDUES_WITH_GAP, (n_msa, n_tokens), generator=gen, dtype=torch.int64)
    has_deletion = torch.randint(0, 2, (n_msa, n_tokens), generator=gen, dtype=torch.int64).float()
    deletion_value = torch.rand((n_msa, n_tokens), generator=gen, dtype=torch.float32)
    input_feature_dict = {
        "msa": msa_ids,
        "has_deletion": has_deletion,
        "deletion_value": deletion_value,
    }
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5
    s_inputs_torch = torch.randn((n_tokens, c_s_inputs), generator=gen, dtype=torch.float32) * 0.5

    # Seed torch RNG identically before sampling in upstream and TTMSAModule.
    torch.manual_seed(seed + 77)
    with torch.no_grad():
        ref_z = torch_mod(
            input_feature_dict,
            z_torch.clone(),
            s_inputs_torch,
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
        )
        # Measure PyTorch CPU BF16 precision floor across 4 sequential MSA + Pairformer blocks.
        torch_mod_bf16 = copy.deepcopy(torch_mod).bfloat16()
        input_feature_dict_bf16 = {
            "msa": msa_ids,
            "has_deletion": has_deletion.bfloat16(),
            "deletion_value": deletion_value.bfloat16(),
        }
        torch.manual_seed(seed + 77)
        ref_z_bf16 = torch_mod_bf16(
            input_feature_dict_bf16,
            z_torch.bfloat16().clone(),
            s_inputs_torch.bfloat16(),
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
        )
        bf16_z_pcc, bf16_z_rmse, _ = compute_quality_metrics(ref_z, ref_z_bf16.float())
        print(
            f"[TTMSAModule_bf16_N245_Nmsa64.z torch_bf16_floor] "
            f"PCC={bf16_z_pcc:.6f} RMSE/std={bf16_z_rmse * 100:.4f}%",
            flush=True,
        )

    tt_mod = TTMSAModule(
        n_blocks=n_blocks,
        c_m=c_m,
        c_z=c_z,
        c_s_inputs=c_s_inputs,
        msa_configs=msa_configs,
        hidden_scale_up=True,
        mesh_device=mesh_1x1,
        dtype=ttnn.bfloat16,
    )
    tt_mod.load_torch_state_dict(torch_mod.state_dict(), strict=True)

    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.bfloat16)
    s_inputs_tt = to_ttnn(s_inputs_torch, mesh_1x1, ttnn.bfloat16)
    msa_feat_cat = None
    try:
        # 1. Verify input_feature_dict path with matching RNG seed.
        torch.manual_seed(seed + 77)
        out_dict_tt = tt_mod(
            input_feature_dict,
            z_tt,
            s_inputs_tt,
            pair_mask=None,
            sample_msa=True,
        )
        out_dict_z = from_ttnn(out_dict_tt)
        ttnn.deallocate(out_dict_tt)

        # 2. Verify pre-concatenated msa_feat_cat [N_msa, N, 34] path and measure warm device time.
        torch.manual_seed(seed + 77)
        msa_feat_cat = tt_mod.prepare_msa_features(input_feature_dict, sample_msa=True)
        out_cat_tt, _ = _time_warm_call(
            mesh_1x1,
            lambda: tt_mod(msa_feat_cat, z_tt, s_inputs_tt, pair_mask=None),
            f"TTMSAModule_{n_blocks}blk_bf16_Nmsa{n_msa}_N{n_tokens}_Cm{c_m}_Cz{c_z}",
        )
        out_cat_z = from_ttnn(out_cat_tt)
        ttnn.deallocate(out_cat_tt)
    finally:
        if msa_feat_cat is not None:
            ttnn.deallocate(msa_feat_cat)
        ttnn.deallocate(z_tt)
        ttnn.deallocate(s_inputs_tt)
        tt_mod.deallocate_weights()

    # Across 4 sequential MSA + Pairformer blocks, PyTorch CPU BF16 itself accumulates ~1.36%
    # RMSE/std vs FP32. Assert TTNN stays within 2.0% AND within 1.25x of PyTorch CPU BF16's floor.
    _, tt_dict_rmse, _ = check_accuracy(
        ref_z,
        out_dict_z,
        dtype=ttnn.bfloat16,
        name="TTMSAModule_bf16_N245_Nmsa64_dict.z",
        pcc_threshold=0.9995,
        rmse_threshold=0.02,
    )
    assert tt_dict_rmse <= 1.25 * bf16_z_rmse, (
        f"TTNN BF16 4-block MSAModule RMSE/std ({tt_dict_rmse * 100:.4f}%) exceeded 1.25x PyTorch "
        f"CPU BF16 floor ({bf16_z_rmse * 100:.4f}%)"
    )
    _, tt_cat_rmse, _ = check_accuracy(
        ref_z,
        out_cat_z,
        dtype=ttnn.bfloat16,
        name="TTMSAModule_bf16_N245_Nmsa64_cat.z",
        pcc_threshold=0.9995,
        rmse_threshold=0.02,
    )
    assert tt_cat_rmse <= 1.25 * bf16_z_rmse
    assert torch.equal(out_dict_z, out_cat_z), "dict and pre-concatenated msa_feat_cat paths must be bit-identical"


def test_template_embedder_bf16(mesh_1x1):
    _, _, _, TemplateEmbedder = _import_upstream_msa_template()
    n_blocks, c, c_z = 2, 64, 448
    n_tokens, n_tmpl = 245, 2
    seed = 10000

    torch_mod = TemplateEmbedder(
        n_blocks=n_blocks,
        c=c,
        c_z=c_z,
        num_intermediate_factor=2,
        hidden_scale_up=True,
    )
    randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    # Multi-chain asym_id (2 chains) to actively exercise multichain_mask.
    asym_id = torch.cat([torch.zeros(120, dtype=torch.int64), torch.ones(n_tokens - 120, dtype=torch.int64)])
    input_feature_dict = {
        "asym_id": asym_id,
        "template_distogram": torch.randn((n_tmpl, n_tokens, n_tokens, 39), generator=gen, dtype=torch.float32) * 0.5,
        "template_pseudo_beta_mask": torch.randint(0, 2, (n_tmpl, n_tokens, n_tokens), generator=gen).float(),
        "template_aatype": torch.randint(0, NUM_STD_RESIDUES_WITH_GAP, (n_tmpl, n_tokens), generator=gen, dtype=torch.int64),
        "template_unit_vector": torch.randn((n_tmpl, n_tokens, n_tokens, 3), generator=gen, dtype=torch.float32) * 0.5,
        "template_backbone_frame_mask": torch.randint(0, 2, (n_tmpl, n_tokens, n_tokens), generator=gen).float(),
    }
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref_u = torch_mod(
            input_feature_dict,
            z_torch,
            pair_mask=None,
            triangle_attention="torch",
            triangle_multiplicative="torch",
        )

    tt_mod = TTTemplateEmbedder(
        n_blocks=n_blocks,
        c=c,
        c_z=c_z,
        num_intermediate_factor=2,
        hidden_scale_up=True,
        mesh_device=mesh_1x1,
        dtype=ttnn.bfloat16,
    )
    tt_mod.load_torch_state_dict(torch_mod.state_dict(), strict=True)

    z_tt = to_ttnn(z_torch, mesh_1x1, ttnn.bfloat16)
    precomputed_at = None
    try:
        # 1. Verify direct input_feature_dict path.
        out_direct_tt = tt_mod(input_feature_dict, z_tt, pair_mask=None)
        out_direct = from_ttnn(out_direct_tt)
        ttnn.deallocate(out_direct_tt)

        # 2. Verify precomputed template features path and measure warm device time.
        precomputed_at = tt_mod.prepare_template_features(input_feature_dict)
        out_pre_tt, _ = _time_warm_call(
            mesh_1x1,
            lambda: tt_mod(input_feature_dict, z_tt, pair_mask=None, precomputed_template_at=precomputed_at),
            f"TTTemplateEmbedder_{n_blocks}blk_bf16_Ntmpl{n_tmpl}_N{n_tokens}_C{c}_Cz{c_z}",
        )
        out_pre = from_ttnn(out_pre_tt)
        ttnn.deallocate(out_pre_tt)
    finally:
        if precomputed_at is not None:
            for t in precomputed_at:
                ttnn.deallocate(t)
        ttnn.deallocate(z_tt)
        tt_mod.deallocate_weights()

    check_accuracy(ref_u, out_direct, dtype=ttnn.bfloat16, name="TTTemplateEmbedder_bf16_N245_Ntmpl2_direct.u")
    check_accuracy(ref_u, out_pre, dtype=ttnn.bfloat16, name="TTTemplateEmbedder_bf16_N245_Ntmpl2_pre.u")
