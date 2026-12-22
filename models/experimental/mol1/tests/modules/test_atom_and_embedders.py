# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Mol-1 Stage 2c Atom, InputFeatureEmbedder, Embedders, and TrunkRecyclingInit modules.

Compares TTNN implementations directly against upstream ``molence/Mol-1`` PyTorch CPU reference
with ``strict=True`` state-dict loading, strict spec accuracy bars (BF16: PCC>=0.9999, RMSE<=1.0%;
FP32: PCC>=0.99999, RMSE<=0.5%), and warm device latency measurements.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import pytest
import torch
import torch.nn as nn

import ttnn
from models.experimental.mol1.modules.atom import (
    TTAtomAttentionDecoder,
    TTAtomAttentionEncoder,
    TTAtomTransformer,
    TTInputFeatureEmbedder,
    prepare_atom_index_cache,
    release_atom_index_cache,
)
from models.experimental.mol1.modules.embedders import (
    TTFourierEmbedding,
    TTRelativePositionEncoding,
    TTTrunkRecyclingInit,
)
from models.experimental.mol1.tests.modules.conftest import (
    from_ttnn,
    randomize_module_params,
    to_ttnn,
)
from models.experimental.mol1.tests.utils import check_accuracy, ensure_mol1_src_on_path

# Ensure upstream molence/Mol-1 is importable
ensure_mol1_src_on_path()

from mol.model.modules.embedders import (  # noqa: E402
    FourierEmbedding,
    InputFeatureEmbedder,
    RelativePositionEncoding,
)
from mol.model.modules.primitives import LinearNoBias  # noqa: E402
from mol.model.modules.transformer import (  # noqa: E402
    AtomAttentionDecoder,
    AtomAttentionEncoder,
    AtomTransformer,
    rearrange_qk_to_dense_trunk,
)
from mol.model.triangular.layers import LayerNorm  # noqa: E402


def _update_input_feature_dict(input_feature_dict: dict[str, Any]) -> dict[str, Any]:
    """Exact copy of upstream ``mol.model.mol.update_input_feature_dict`` (avoids optional ml_collections import)."""
    with torch.no_grad():
        q_trunked_list, k_trunked_list, pad_info = rearrange_qk_to_dense_trunk(
            q=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
            k=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
            dim_q=[-2, -1],
            dim_k=[-2, -1],
            n_queries=32,
            n_keys=128,
            compute_mask=True,
        )
        d_lm = q_trunked_list[0][..., None, :] - k_trunked_list[0][..., None, :, :]
        v_lm = (
            q_trunked_list[1][..., None].int() == k_trunked_list[1][..., None, :].int()
        ).unsqueeze(dim=-1)
        input_feature_dict["d_lm"] = d_lm
        input_feature_dict["v_lm"] = v_lm
        input_feature_dict["pad_info"] = pad_info
        return input_feature_dict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dealloc_tree(obj: Any) -> None:
    if isinstance(obj, ttnn.Tensor):
        try:
            if obj.is_allocated():
                ttnn.deallocate(obj)
        except Exception:
            pass
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            _dealloc_tree(x)


def _measure_warm_ms(
    mesh_device: ttnn.MeshDevice,
    fn: Callable[[], Any],
    *,
    name: str,
    dtype: ttnn.DataType,
    warmup: int = 1,
    iters: int = 3,
) -> float:
    for _ in range(warmup):
        out = fn()
        ttnn.synchronize_device(mesh_device)
        _dealloc_tree(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        ttnn.synchronize_device(mesh_device)
        _dealloc_tree(out)
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"[TIMING] {name} dtype={dtype} warm_ms={ms:.2f} ms", flush=True)
    return ms


def _make_realistic_atom_token_map(
    n_token: int,
    n_atom: int,
    *,
    max_atoms_per_token: int = 24,
    seed: int = 42,
) -> torch.Tensor:
    """Generate realistic protein-like ``atom_to_token_idx`` [n_atom] with uneven atom counts per token."""
    assert n_token <= n_atom <= n_token * max_atoms_per_token
    gen = torch.Generator().manual_seed(seed)
    counts = torch.ones(n_token, dtype=torch.int64)
    remaining = n_atom - n_token
    raw = torch.randint(0, min(15, max_atoms_per_token), (n_token,), generator=gen, dtype=torch.int64)
    if raw.sum().item() > 0:
        scaled = (raw.float() * (remaining / float(raw.sum().item()))).to(torch.int64)
        scaled = torch.clamp(scaled, max=max_atoms_per_token - 1)
    else:
        scaled = torch.zeros(n_token, dtype=torch.int64)
    counts += scaled
    diff = n_atom - int(counts.sum().item())
    order = torch.randperm(n_token, generator=gen)
    ptr = 0
    while diff > 0:
        t = int(order[ptr % n_token].item())
        if counts[t] < max_atoms_per_token:
            counts[t] += 1
            diff -= 1
        ptr += 1
    while diff < 0:
        t = int(order[ptr % n_token].item())
        if counts[t] > 1:
            counts[t] -= 1
            diff += 1
        ptr += 1
    assert int(counts.sum().item()) == n_atom
    return torch.repeat_interleave(torch.arange(n_token, dtype=torch.int64), counts)


def _make_atom_input_features_cpu(
    n_token: int = 245,
    n_atom: int = 2507,
    *,
    seed: int = 123,
) -> dict[str, Any]:
    """Build realistic CPU ``input_feature_dict`` with exact upstream ``d_lm, v_lm, pad_info``."""
    gen = torch.Generator().manual_seed(seed)
    atom_to_token_idx = _make_realistic_atom_token_map(n_token, n_atom, seed=seed)

    ref_pos = torch.randn((n_atom, 3), generator=gen, dtype=torch.float32) * 2.0
    ref_charge = torch.randint(-1, 2, (n_atom,), generator=gen, dtype=torch.int64).float()
    ref_mask = torch.ones((n_atom,), dtype=torch.float32)
    ref_mask[::47] = 0.0  # exercise both valid=1 and masked=0 atoms

    elem_idx = torch.randint(0, 128, (n_atom,), generator=gen, dtype=torch.int64)
    ref_element = torch.nn.functional.one_hot(elem_idx, num_classes=128).float()

    char_idx = torch.randint(0, 64, (n_atom, 4), generator=gen, dtype=torch.int64)
    ref_atom_name_chars = torch.nn.functional.one_hot(char_idx, num_classes=64).float()

    # ref_space_uid groups atoms belonging to the same residue/conformer
    ref_space_uid = atom_to_token_idx.clone()

    # Token-level features for InputFeatureEmbedder
    restype_idx = torch.randint(0, 32, (n_token,), generator=gen, dtype=torch.int64)
    restype = torch.nn.functional.one_hot(restype_idx, num_classes=32).float()
    profile = torch.softmax(torch.randn((n_token, 32), generator=gen, dtype=torch.float32), dim=-1)
    deletion_mean = torch.rand((n_token,), generator=gen, dtype=torch.float32)

    feat: dict[str, Any] = {
        "atom_to_token_idx": atom_to_token_idx,
        "ref_pos": ref_pos,
        "ref_charge": ref_charge,
        "ref_mask": ref_mask,
        "ref_element": ref_element,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": ref_space_uid,
        "restype": restype,
        "profile": profile,
        "deletion_mean": deletion_mean,
    }
    return _update_input_feature_dict(feat)


def _upload_atom_features(
    feat_cpu: dict[str, Any],
    mesh_device: ttnn.MeshDevice,
    dtype: ttnn.DataType,
) -> dict[str, Any]:
    return {
        "atom_to_token_idx": feat_cpu["atom_to_token_idx"],
        "ref_pos": to_ttnn(feat_cpu["ref_pos"], mesh_device, dtype),
        "ref_charge": to_ttnn(feat_cpu["ref_charge"].unsqueeze(-1), mesh_device, dtype),
        "ref_mask": to_ttnn(feat_cpu["ref_mask"].unsqueeze(-1), mesh_device, dtype),
        "ref_element": to_ttnn(feat_cpu["ref_element"], mesh_device, dtype),
        "ref_atom_name_chars": to_ttnn(
            feat_cpu["ref_atom_name_chars"].reshape(-1, 4 * 64), mesh_device, dtype
        ),
        "d_lm": to_ttnn(feat_cpu["d_lm"], mesh_device, dtype),
        "v_lm": to_ttnn(feat_cpu["v_lm"].float(), mesh_device, dtype),
        "pad_info": feat_cpu["pad_info"],
        "restype": to_ttnn(feat_cpu["restype"], mesh_device, dtype),
        "profile": to_ttnn(feat_cpu["profile"], mesh_device, dtype),
        "deletion_mean": to_ttnn(feat_cpu["deletion_mean"].unsqueeze(-1), mesh_device, dtype),
    }


def _dealloc_atom_features(feat_tt: dict[str, Any]) -> None:
    for v in feat_tt.values():
        if isinstance(v, ttnn.Tensor):
            _dealloc_tree(v)


class _RefTrunkRecyclingInit(nn.Module):
    """Exact CPU reference matching ``mol/model/mol.py:145-165, 259-275, 293, 336``."""

    def __init__(self, c_s: int = 384, c_z: int = 448, c_s_inputs: int = 449) -> None:
        super().__init__()
        self.linear_no_bias_sinit = LinearNoBias(in_features=c_s_inputs, out_features=c_s)
        self.linear_no_bias_zinit1 = LinearNoBias(in_features=c_s, out_features=c_z)
        self.linear_no_bias_zinit2 = LinearNoBias(in_features=c_s, out_features=c_z)
        self.linear_no_bias_token_bond = LinearNoBias(in_features=1, out_features=c_z)
        self.linear_no_bias_z_cycle = LinearNoBias(in_features=c_z, out_features=c_z)
        self.linear_no_bias_s = LinearNoBias(in_features=c_s, out_features=c_s)
        self.layernorm_z_cycle = LayerNorm(c_z)
        self.layernorm_s = LayerNorm(c_s)

    def init_representations(
        self,
        s_inputs: torch.Tensor,
        relp_embed: torch.Tensor,
        token_bonds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_init = self.linear_no_bias_sinit(s_inputs)
        z_init = (
            self.linear_no_bias_zinit1(s_init)[..., None, :]
            + self.linear_no_bias_zinit2(s_init)[..., None, :, :]
        )
        z_init = z_init + relp_embed
        z_init = z_init + self.linear_no_bias_token_bond(token_bonds.unsqueeze(dim=-1))
        return s_init, z_init

    def recycle_z(self, z_init: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        return z_init + self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z_prev))

    def recycle_s(self, s_init: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        return s_init + self.linear_no_bias_s(self.layernorm_s(s_prev))


# ---------------------------------------------------------------------------
# 1. TTRelativePositionEncoding (N=245, c_z=448, BF16 & FP32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_relative_position_encoding(mesh_1x1, dtype):
    n_token, c_z = 245, 448
    ref_mod = RelativePositionEncoding(r_max=32, s_max=2, c_z=c_z)
    randomize_module_params(ref_mod, seed=101)

    tt_mod = TTRelativePositionEncoding(r_max=32, s_max=2, c_z=c_z, mesh_device=mesh_1x1, dtype=dtype)
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    # Generate realistic multi-chain relative position features via upstream generate_relp
    asym_id = torch.cat([torch.ones(120, dtype=torch.long), torch.full((n_token - 120,), 2, dtype=torch.long)])
    residue_index = torch.cat([torch.arange(120, dtype=torch.long), torch.arange(n_token - 120, dtype=torch.long)])
    entity_id = asym_id.clone()
    token_index = torch.arange(n_token, dtype=torch.long)
    sym_id = torch.zeros(n_token, dtype=torch.long)
    relp_cpu = ref_mod.generate_relp(
        {
            "asym_id": asym_id,
            "residue_index": residue_index,
            "entity_id": entity_id,
            "token_index": token_index,
            "sym_id": sym_id,
        }
    )["relp"]

    with torch.no_grad():
        ref_out = ref_mod(relp_cpu)

    relp_tt = to_ttnn(relp_cpu, mesh_1x1, dtype)
    out_tt = tt_mod(relp_tt)
    actual = from_ttnn(out_tt)
    _dealloc_tree(out_tt)

    check_accuracy(ref_out, actual, dtype=dtype, name=f"TTRelativePositionEncoding_N{n_token}_cz{c_z}")
    _measure_warm_ms(
        mesh_1x1,
        lambda: tt_mod(relp_tt),
        name=f"TTRelativePositionEncoding_N{n_token}_cz{c_z}",
        dtype=dtype,
    )

    _dealloc_tree(relp_tt)
    tt_mod.deallocate_weights()


# ---------------------------------------------------------------------------
# 2. TTFourierEmbedding (c=256, N_sample=5, FP32)
# ---------------------------------------------------------------------------


def test_fourier_embedding_fp32(mesh_1x1):
    c, n_sample = 256, 5
    dtype = ttnn.float32
    ref_mod = FourierEmbedding(c=c, seed=42)
    ref_mod.eval()

    tt_mod = TTFourierEmbedding(c=c, mesh_device=mesh_1x1, dtype=dtype)
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    # Realistic c_noise = log(t_hat / sigma_data) / 4 across 5 samples
    t_hat = torch.tensor([160.0, 42.5, 8.2, 1.1, 0.04], dtype=torch.float32)
    c_noise_cpu = torch.log(t_hat / 16.0) / 4.0

    with torch.no_grad():
        ref_out = ref_mod(c_noise_cpu)

    c_noise_tt = to_ttnn(c_noise_cpu.unsqueeze(-1), mesh_1x1, dtype)
    out_tt = tt_mod(c_noise_tt)
    actual = from_ttnn(out_tt)
    _dealloc_tree(out_tt)

    check_accuracy(ref_out, actual, dtype=dtype, name=f"TTFourierEmbedding_c{c}_S{n_sample}")
    _measure_warm_ms(
        mesh_1x1,
        lambda: tt_mod(c_noise_tt),
        name=f"TTFourierEmbedding_c{c}_S{n_sample}",
        dtype=dtype,
    )

    _dealloc_tree(c_noise_tt)
    tt_mod.deallocate_weights()


# ---------------------------------------------------------------------------
# 3. TTTrunkRecyclingInit (N=245, c_s=384, c_z=448, c_s_inputs=449, BF16)
# ---------------------------------------------------------------------------


def test_trunk_recycling_init_bf16(mesh_1x1):
    n_token, c_s, c_z, c_s_inputs = 245, 384, 448, 449
    dtype = ttnn.bfloat16

    ref_mod = _RefTrunkRecyclingInit(c_s=c_s, c_z=c_z, c_s_inputs=c_s_inputs)
    randomize_module_params(ref_mod, seed=103)

    tt_mod = TTTrunkRecyclingInit(
        c_s=c_s, c_z=c_z, c_s_inputs=c_s_inputs, mesh_device=mesh_1x1, dtype=dtype
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(203)
    s_inputs_cpu = torch.randn((n_token, c_s_inputs), generator=gen, dtype=torch.float32)
    relp_embed_cpu = torch.randn((n_token, n_token, c_z), generator=gen, dtype=torch.float32)
    token_bonds_cpu = (torch.rand((n_token, n_token), generator=gen, dtype=torch.float32) < 0.02).float()
    s_prev_cpu = torch.randn((n_token, c_s), generator=gen, dtype=torch.float32)
    z_prev_cpu = torch.randn((n_token, n_token, c_z), generator=gen, dtype=torch.float32)

    with torch.no_grad():
        s_init_ref, z_init_ref = ref_mod.init_representations(s_inputs_cpu, relp_embed_cpu, token_bonds_cpu)
        s_rec_ref = ref_mod.recycle_s(s_init_ref, s_prev_cpu)
        z_rec_ref = ref_mod.recycle_z(z_init_ref, z_prev_cpu)

    s_inputs_tt = to_ttnn(s_inputs_cpu, mesh_1x1, dtype)
    relp_tt = to_ttnn(relp_embed_cpu, mesh_1x1, dtype)
    token_bonds_tt = to_ttnn(token_bonds_cpu.unsqueeze(-1), mesh_1x1, dtype)
    s_prev_tt = to_ttnn(s_prev_cpu, mesh_1x1, dtype)
    z_prev_tt = to_ttnn(z_prev_cpu, mesh_1x1, dtype)

    # Check init_representations
    s_init_tt, z_init_tt = tt_mod.init_representations(s_inputs_tt, relp_tt, token_bonds_tt)
    check_accuracy(s_init_ref, from_ttnn(s_init_tt), dtype=dtype, name="TTTrunkRecyclingInit_s_init")
    check_accuracy(z_init_ref, from_ttnn(z_init_tt), dtype=dtype, name="TTTrunkRecyclingInit_z_init")

    # Check 1 recycle step (recycle_s + recycle_z)
    s_rec_tt = tt_mod.recycle_s(s_init_tt, s_prev_tt)
    z_rec_tt = tt_mod.recycle_z(z_init_tt, z_prev_tt)
    check_accuracy(s_rec_ref, from_ttnn(s_rec_tt), dtype=dtype, name="TTTrunkRecyclingInit_recycle_s")
    check_accuracy(z_rec_ref, from_ttnn(z_rec_tt), dtype=dtype, name="TTTrunkRecyclingInit_recycle_z")
    _dealloc_tree((s_rec_tt, z_rec_tt))

    _measure_warm_ms(
        mesh_1x1,
        lambda: tt_mod.init_representations(s_inputs_tt, relp_tt, token_bonds_tt),
        name="TTTrunkRecyclingInit_init_representations",
        dtype=dtype,
    )
    _measure_warm_ms(
        mesh_1x1,
        lambda: (tt_mod.recycle_s(s_init_tt, s_prev_tt), tt_mod.recycle_z(z_init_tt, z_prev_tt)),
        name="TTTrunkRecyclingInit_recycle_step",
        dtype=dtype,
    )

    _dealloc_tree((s_init_tt, z_init_tt, s_inputs_tt, relp_tt, token_bonds_tt, s_prev_tt, z_prev_tt))
    tt_mod.deallocate_weights()


# ---------------------------------------------------------------------------
# 4. TTAtomTransformer (3 blocks, c_atom=128, c_atompair=16, H=4, N_atom=2507)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_atom_transformer(mesh_1x1, dtype):
    n_atom, c_atom, c_atompair, n_blocks, n_heads = 2507, 128, 16, 3, 4
    n_queries, n_keys = 32, 128
    n_trunks = (n_atom + n_queries - 1) // n_queries  # 79

    ref_mod = AtomTransformer(
        c_atom=c_atom,
        c_atompair=c_atompair,
        n_blocks=n_blocks,
        n_heads=n_heads,
        n_queries=n_queries,
        n_keys=n_keys,
    )
    randomize_module_params(ref_mod, seed=104)

    tt_mod = TTAtomTransformer(
        c_atom=c_atom,
        c_atompair=c_atompair,
        n_blocks=n_blocks,
        n_heads=n_heads,
        n_queries=n_queries,
        n_keys=n_keys,
        mesh_device=mesh_1x1,
        dtype=dtype,
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    gen = torch.Generator().manual_seed(204)
    q_cpu = torch.randn((n_atom, c_atom), generator=gen, dtype=torch.float32)
    c_cpu = torch.randn((n_atom, c_atom), generator=gen, dtype=torch.float32)
    p_cpu = torch.randn((n_trunks, n_queries, n_keys, c_atompair), generator=gen, dtype=torch.float32)

    with torch.no_grad():
        ref_out = ref_mod(q_cpu, c_cpu, p_cpu)

    q_tt = to_ttnn(q_cpu, mesh_1x1, dtype)
    c_tt = to_ttnn(c_cpu, mesh_1x1, dtype)
    p_tt = to_ttnn(p_cpu, mesh_1x1, dtype)

    out_tt = tt_mod(q_tt, c_tt, p_tt)
    actual = from_ttnn(out_tt)
    _dealloc_tree(out_tt)

    check_accuracy(ref_out, actual, dtype=dtype, name=f"TTAtomTransformer_3blk_Natom{n_atom}")
    _measure_warm_ms(
        mesh_1x1,
        lambda: tt_mod(q_tt, c_tt, p_tt),
        name=f"TTAtomTransformer_3blk_Natom{n_atom}",
        dtype=dtype,
    )

    _dealloc_tree((q_tt, c_tt, p_tt))
    tt_mod.deallocate_weights()


# ---------------------------------------------------------------------------
# 5a. TTAtomAttentionEncoder (has_coords=False, BF16, c_token=384, N=245, N_atom=2507)
# ---------------------------------------------------------------------------


def test_atom_attention_encoder_no_coords_bf16(mesh_1x1):
    n_token, n_atom = 245, 2507
    c_token, c_atom, c_atompair = 384, 128, 16
    dtype = ttnn.bfloat16

    ref_mod = AtomAttentionEncoder(
        has_coords=False,
        c_token=c_token,
        c_atom=c_atom,
        c_atompair=c_atompair,
        n_blocks=3,
        n_heads=4,
        n_queries=32,
        n_keys=128,
    )
    randomize_module_params(ref_mod, seed=105)

    tt_mod = TTAtomAttentionEncoder(
        has_coords=False,
        c_token=c_token,
        c_atom=c_atom,
        c_atompair=c_atompair,
        n_blocks=3,
        n_heads=4,
        n_queries=32,
        n_keys=128,
        mesh_device=mesh_1x1,
        dtype=dtype,
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    feat_cpu = _make_atom_input_features_cpu(n_token=n_token, n_atom=n_atom, seed=205)
    with torch.no_grad():
        a_ref, q_ref, c_ref, p_ref = ref_mod(
            feat_cpu["atom_to_token_idx"],
            feat_cpu["ref_pos"],
            feat_cpu["ref_charge"],
            feat_cpu["ref_mask"],
            feat_cpu["ref_atom_name_chars"],
            feat_cpu["ref_element"],
            feat_cpu["d_lm"],
            feat_cpu["v_lm"],
            feat_cpu["pad_info"],
        )

    feat_tt = _upload_atom_features(feat_cpu, mesh_1x1, dtype)
    idx_cache = prepare_atom_index_cache(
        feat_cpu["atom_to_token_idx"],
        n_token=n_token,
        c_token=c_token,
        mesh_device=mesh_1x1,
        dtype=dtype,
        include_pair_gather=False,
    )

    a_tt, q_tt, c_tt, p_tt = tt_mod(
        feat_tt["atom_to_token_idx"],
        feat_tt["ref_pos"],
        feat_tt["ref_charge"],
        feat_tt["ref_mask"],
        feat_tt["ref_atom_name_chars"],
        feat_tt["ref_element"],
        feat_tt["d_lm"],
        feat_tt["v_lm"],
        feat_tt["pad_info"],
        n_token=n_token,
        index_cache=idx_cache,
    )

    check_accuracy(c_ref, from_ttnn(c_tt), dtype=dtype, name="TTAtomAttentionEncoder_no_coords_c_l")
    check_accuracy(p_ref, from_ttnn(p_tt), dtype=dtype, name="TTAtomAttentionEncoder_no_coords_p_lm")
    check_accuracy(q_ref, from_ttnn(q_tt), dtype=dtype, name="TTAtomAttentionEncoder_no_coords_q_l")
    check_accuracy(a_ref, from_ttnn(a_tt), dtype=dtype, name="TTAtomAttentionEncoder_no_coords_a")
    _dealloc_tree((a_tt, q_tt, c_tt, p_tt))

    _measure_warm_ms(
        mesh_1x1,
        lambda: tt_mod(
            feat_tt["atom_to_token_idx"],
            feat_tt["ref_pos"],
            feat_tt["ref_charge"],
            feat_tt["ref_mask"],
            feat_tt["ref_atom_name_chars"],
            feat_tt["ref_element"],
            feat_tt["d_lm"],
            feat_tt["v_lm"],
            feat_tt["pad_info"],
            n_token=n_token,
            index_cache=idx_cache,
        ),
        name="TTAtomAttentionEncoder_no_coords_N245_Natom2507",
        dtype=dtype,
    )

    release_atom_index_cache(idx_cache)
    _dealloc_atom_features(feat_tt)
    tt_mod.deallocate_weights()


# ---------------------------------------------------------------------------
# 5b. TTAtomAttentionEncoder (has_coords=True, FP32, c_token=768, N=245, N_atom=2507)
#     Tests BOTH uncached forward AND prepare_cache + cached forward!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_sample", [1, 2], ids=["S1", "S2"])
def test_atom_attention_encoder_has_coords_fp32(mesh_1x1, n_sample):
    n_token, n_atom = 245, 2507
    c_token, c_atom, c_atompair, c_s, c_z = 768, 128, 16, 384, 448
    dtype = ttnn.float32

    ref_mod = AtomAttentionEncoder(
        has_coords=True,
        c_token=c_token,
        c_atom=c_atom,
        c_atompair=c_atompair,
        c_s=c_s,
        c_z=c_z,
        n_blocks=3,
        n_heads=4,
        n_queries=32,
        n_keys=128,
    )
    randomize_module_params(ref_mod, seed=106 + n_sample)

    tt_mod = TTAtomAttentionEncoder(
        has_coords=True,
        c_token=c_token,
        c_atom=c_atom,
        c_atompair=c_atompair,
        c_s=c_s,
        c_z=c_z,
        n_blocks=3,
        n_heads=4,
        n_queries=32,
        n_keys=128,
        mesh_device=mesh_1x1,
        dtype=dtype,
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    feat_cpu = _make_atom_input_features_cpu(n_token=n_token, n_atom=n_atom, seed=206)
    gen = torch.Generator().manual_seed(306 + n_sample)
    r_l_cpu = torch.randn((n_sample, n_atom, 3), generator=gen, dtype=torch.float32) * 5.0
    # Match DiffusionModule.f_forward: s_trunk [1, N_token, c_s], z_pair [1, N_token, N_token, c_z]
    s_cpu = torch.randn((1, n_token, c_s), generator=gen, dtype=torch.float32)
    z_cpu = torch.randn((1, n_token, n_token, c_z), generator=gen, dtype=torch.float32)

    with torch.no_grad():
        # Reference prepare_cache (as called in mol.py with raw z [N_token, N_token, c_z])
        p_cache_ref, c_cache_ref = ref_mod.prepare_cache(
            ref_pos=feat_cpu["ref_pos"],
            ref_charge=feat_cpu["ref_charge"],
            ref_mask=feat_cpu["ref_mask"],
            ref_element=feat_cpu["ref_element"],
            ref_atom_name_chars=feat_cpu["ref_atom_name_chars"],
            atom_to_token_idx=feat_cpu["atom_to_token_idx"],
            d_lm=feat_cpu["d_lm"],
            v_lm=feat_cpu["v_lm"],
            pad_info=feat_cpu["pad_info"],
            r_l=True,
            z=z_cpu.squeeze(0),
        )
        # Reference forward with cached p_lm, c_l
        a_ref_cached, q_ref_cached, c_ref_cached, p_ref_cached = ref_mod(
            feat_cpu["atom_to_token_idx"],
            feat_cpu["ref_pos"],
            feat_cpu["ref_charge"],
            feat_cpu["ref_mask"],
            feat_cpu["ref_atom_name_chars"],
            feat_cpu["ref_element"],
            feat_cpu["d_lm"],
            feat_cpu["v_lm"],
            feat_cpu["pad_info"],
            r_l=r_l_cpu,
            s=s_cpu,
            z=z_cpu,
            p_lm=p_cache_ref,
            c_l=c_cache_ref,
        )
        # Reference uncached forward
        a_ref_uncached, q_ref_uncached, c_ref_uncached, p_ref_uncached = ref_mod(
            feat_cpu["atom_to_token_idx"],
            feat_cpu["ref_pos"],
            feat_cpu["ref_charge"],
            feat_cpu["ref_mask"],
            feat_cpu["ref_atom_name_chars"],
            feat_cpu["ref_element"],
            feat_cpu["d_lm"],
            feat_cpu["v_lm"],
            feat_cpu["pad_info"],
            r_l=r_l_cpu,
            s=s_cpu,
            z=z_cpu,
        )

    feat_tt = _upload_atom_features(feat_cpu, mesh_1x1, dtype)
    r_l_tt = to_ttnn(r_l_cpu, mesh_1x1, dtype)
    s_tt = to_ttnn(s_cpu, mesh_1x1, dtype)
    z_tt = to_ttnn(z_cpu, mesh_1x1, dtype)
    z_3d_tt = to_ttnn(z_cpu.squeeze(0), mesh_1x1, dtype)

    idx_cache = prepare_atom_index_cache(
        feat_cpu["atom_to_token_idx"],
        n_token=n_token,
        c_token=c_token,
        mesh_device=mesh_1x1,
        dtype=dtype,
        batch_dims=(n_sample,),
        include_pair_gather=True,
    )

    # 1. Test prepare_cache + cached forward
    p_cache_tt, c_cache_tt = tt_mod.prepare_cache(
        ref_pos=feat_tt["ref_pos"],
        ref_charge=feat_tt["ref_charge"],
        ref_mask=feat_tt["ref_mask"],
        ref_element=feat_tt["ref_element"],
        ref_atom_name_chars=feat_tt["ref_atom_name_chars"],
        atom_to_token_idx=feat_tt["atom_to_token_idx"],
        d_lm=feat_tt["d_lm"],
        v_lm=feat_tt["v_lm"],
        pad_info=feat_tt["pad_info"],
        r_l=True,
        z=z_3d_tt,
        index_cache=idx_cache,
    )
    check_accuracy(p_cache_ref, from_ttnn(p_cache_tt), dtype=dtype, name=f"TTAtomEnc_S{n_sample}_cache_p_lm")
    check_accuracy(c_cache_ref, from_ttnn(c_cache_tt), dtype=dtype, name=f"TTAtomEnc_S{n_sample}_cache_c_l")

    a_tt, q_tt, c_tt, p_tt = tt_mod(
        feat_tt["atom_to_token_idx"],
        r_l=r_l_tt,
        s=s_tt,
        z=z_tt,
        p_lm=p_cache_tt,
        c_l=c_cache_tt,
        index_cache=idx_cache,
    )
    check_accuracy(a_ref_cached, from_ttnn(a_tt), dtype=dtype, name=f"TTAtomEnc_S{n_sample}_cached_a")
    check_accuracy(q_ref_cached, from_ttnn(q_tt), dtype=dtype, name=f"TTAtomEnc_S{n_sample}_cached_q_l")
    check_accuracy(c_ref_cached, from_ttnn(c_tt), dtype=dtype, name=f"TTAtomEnc_S{n_sample}_cached_c_l")
    check_accuracy(p_ref_cached, from_ttnn(p_tt), dtype=dtype, name=f"TTAtomEnc_S{n_sample}_cached_p_lm")
    _dealloc_tree((a_tt, q_tt, c_tt, p_tt))

    # 2. Test uncached forward (verifies prepare_cache internal path with 4D z)
    a_u_tt, q_u_tt, c_u_tt, p_u_tt = tt_mod(
        feat_tt["atom_to_token_idx"],
        feat_tt["ref_pos"],
        feat_tt["ref_charge"],
        feat_tt["ref_mask"],
        feat_tt["ref_atom_name_chars"],
        feat_tt["ref_element"],
        feat_tt["d_lm"],
        feat_tt["v_lm"],
        feat_tt["pad_info"],
        r_l=r_l_tt,
        s=s_tt,
        z=z_tt,
        index_cache=idx_cache,
    )
    check_accuracy(a_ref_uncached, from_ttnn(a_u_tt), dtype=dtype, name=f"TTAtomEnc_S{n_sample}_uncached_a")
    check_accuracy(q_ref_uncached, from_ttnn(q_u_tt), dtype=dtype, name=f"TTAtomEnc_S{n_sample}_uncached_q_l")
    check_accuracy(c_ref_uncached, from_ttnn(c_u_tt), dtype=dtype, name=f"TTAtomEnc_S{n_sample}_uncached_c_l")
    check_accuracy(p_ref_uncached, from_ttnn(p_u_tt), dtype=dtype, name=f"TTAtomEnc_S{n_sample}_uncached_p_lm")
    _dealloc_tree((a_u_tt, q_u_tt, c_u_tt, p_u_tt))

    # Warm timing of denoising-step hot path (with cached p_lm, c_l)
    _measure_warm_ms(
        mesh_1x1,
        lambda: tt_mod(
            feat_tt["atom_to_token_idx"],
            r_l=r_l_tt,
            s=s_tt,
            z=z_tt,
            p_lm=p_cache_tt,
            c_l=c_cache_tt,
            index_cache=idx_cache,
        ),
        name=f"TTAtomAttentionEncoder_has_coords_cached_S{n_sample}",
        dtype=dtype,
    )

    _dealloc_tree((p_cache_tt, c_cache_tt, r_l_tt, s_tt, z_tt, z_3d_tt))
    release_atom_index_cache(idx_cache)
    _dealloc_atom_features(feat_tt)
    tt_mod.deallocate_weights()


# ---------------------------------------------------------------------------
# 6. TTAtomAttentionDecoder (FP32, c_token=768, c_atom=128, c_atompair=16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_sample", [1, 2], ids=["S1", "S2"])
def test_atom_attention_decoder_fp32(mesh_1x1, n_sample):
    n_token, n_atom = 245, 2507
    c_token, c_atom, c_atompair = 768, 128, 16
    n_queries, n_keys = 32, 128
    n_trunks = (n_atom + n_queries - 1) // n_queries
    dtype = ttnn.float32

    ref_mod = AtomAttentionDecoder(
        n_blocks=3,
        n_heads=4,
        c_token=c_token,
        c_atom=c_atom,
        c_atompair=c_atompair,
        n_queries=n_queries,
        n_keys=n_keys,
    )
    randomize_module_params(ref_mod, seed=107 + n_sample)

    tt_mod = TTAtomAttentionDecoder(
        n_blocks=3,
        n_heads=4,
        c_token=c_token,
        c_atom=c_atom,
        c_atompair=c_atompair,
        n_queries=n_queries,
        n_keys=n_keys,
        mesh_device=mesh_1x1,
        dtype=dtype,
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    atom_to_token_idx = _make_realistic_atom_token_map(n_token, n_atom, seed=207)
    gen = torch.Generator().manual_seed(307 + n_sample)
    a_cpu = torch.randn((n_sample, n_token, c_token), generator=gen, dtype=torch.float32)
    q_skip_cpu = torch.randn((n_sample, n_atom, c_atom), generator=gen, dtype=torch.float32)
    c_skip_cpu = torch.randn((1, n_atom, c_atom), generator=gen, dtype=torch.float32)
    p_skip_cpu = torch.randn((1, n_trunks, n_queries, n_keys, c_atompair), generator=gen, dtype=torch.float32)

    with torch.no_grad():
        r_ref = ref_mod(atom_to_token_idx, a_cpu, q_skip_cpu, c_skip_cpu, p_skip_cpu)

    a_tt = to_ttnn(a_cpu, mesh_1x1, dtype)
    q_skip_tt = to_ttnn(q_skip_cpu, mesh_1x1, dtype)
    c_skip_tt = to_ttnn(c_skip_cpu, mesh_1x1, dtype)
    p_skip_tt = to_ttnn(p_skip_cpu, mesh_1x1, dtype)
    idx_cache = prepare_atom_index_cache(
        atom_to_token_idx,
        n_token=n_token,
        c_token=c_token,
        mesh_device=mesh_1x1,
        dtype=dtype,
        batch_dims=(n_sample,),
        include_pair_gather=False,
    )

    r_tt = tt_mod(
        atom_to_token_idx,
        a_tt,
        q_skip_tt,
        c_skip_tt,
        p_skip_tt,
        index_cache=idx_cache,
    )
    actual = from_ttnn(r_tt)
    _dealloc_tree(r_tt)

    check_accuracy(r_ref, actual, dtype=dtype, name=f"TTAtomAttentionDecoder_S{n_sample}_Natom{n_atom}")
    _measure_warm_ms(
        mesh_1x1,
        lambda: tt_mod(
            atom_to_token_idx,
            a_tt,
            q_skip_tt,
            c_skip_tt,
            p_skip_tt,
            index_cache=idx_cache,
        ),
        name=f"TTAtomAttentionDecoder_S{n_sample}_Natom{n_atom}",
        dtype=dtype,
    )

    _dealloc_tree((a_tt, q_skip_tt, c_skip_tt, p_skip_tt))
    release_atom_index_cache(idx_cache)
    tt_mod.deallocate_weights()


# ---------------------------------------------------------------------------
# 7. TTInputFeatureEmbedder (BF16, N=245, N_atom=2507, output [245, 449])
# ---------------------------------------------------------------------------


def test_input_feature_embedder_bf16(mesh_1x1):
    n_token, n_atom = 245, 2507
    c_atom, c_atompair, c_token = 128, 16, 384
    dtype = ttnn.bfloat16

    ref_mod = InputFeatureEmbedder(c_atom=c_atom, c_atompair=c_atompair, c_token=c_token)
    randomize_module_params(ref_mod, seed=108)

    tt_mod = TTInputFeatureEmbedder(
        c_atom=c_atom,
        c_atompair=c_atompair,
        c_token=c_token,
        mesh_device=mesh_1x1,
        dtype=dtype,
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    feat_cpu = _make_atom_input_features_cpu(n_token=n_token, n_atom=n_atom, seed=208)
    with torch.no_grad():
        s_inputs_ref = ref_mod(feat_cpu)
    assert tuple(s_inputs_ref.shape) == (n_token, 449)

    feat_tt = _upload_atom_features(feat_cpu, mesh_1x1, dtype)
    idx_cache = prepare_atom_index_cache(
        feat_cpu["atom_to_token_idx"],
        n_token=n_token,
        c_token=c_token,
        mesh_device=mesh_1x1,
        dtype=dtype,
        include_pair_gather=False,
    )

    s_inputs_tt = tt_mod(feat_tt, index_cache=idx_cache)
    actual = from_ttnn(s_inputs_tt)
    _dealloc_tree(s_inputs_tt)

    assert tuple(actual.shape) == (n_token, 449)
    check_accuracy(s_inputs_ref, actual, dtype=dtype, name="TTInputFeatureEmbedder_N245_Natom2507")
    _measure_warm_ms(
        mesh_1x1,
        lambda: tt_mod(feat_tt, index_cache=idx_cache),
        name="TTInputFeatureEmbedder_N245_Natom2507",
        dtype=dtype,
    )

    release_atom_index_cache(idx_cache)
    _dealloc_atom_features(feat_tt)
    tt_mod.deallocate_weights()
