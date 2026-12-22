# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Stage 2c unit tests for composite TTDiffusionModule (AF3 Algorithm 20, FP32)."""

from __future__ import annotations

import time

import pytest
import torch

import ttnn
from models.experimental.mol1.modules.atom import (
    prepare_atom_index_cache,
    release_atom_index_cache,
)
from models.experimental.mol1.modules.diffusion import TTDiffusionModule
from models.experimental.mol1.tests.modules.conftest import (
    ensure_mol1_src_on_path,
    from_ttnn,
    randomize_module_params,
    to_ttnn,
)
from models.experimental.mol1.tests.utils import check_accuracy


def _make_diffusion_inputs(n_token: int, n_atom: int, n_sample: int, seed: int = 700):
    ensure_mol1_src_on_path()
    from mol.model.modules.transformer import rearrange_qk_to_dense_trunk

    gen = torch.Generator().manual_seed(seed)
    base = torch.arange(n_token, dtype=torch.int64)
    extra = torch.randint(0, n_token, (n_atom - n_token,), generator=gen, dtype=torch.int64)
    atom_to_token_idx = torch.sort(torch.cat([base, extra], dim=0)).values

    ref_pos = torch.randn((n_atom, 3), generator=gen, dtype=torch.float32) * 3.0
    ref_charge = torch.randn((n_atom,), generator=gen, dtype=torch.float32) * 0.5
    ref_mask = torch.ones((n_atom,), dtype=torch.float32)
    ref_element = torch.zeros((n_atom, 128), dtype=torch.float32)
    elem_idx = torch.randint(0, 128, (n_atom,), generator=gen)
    ref_element[torch.arange(n_atom), elem_idx] = 1.0
    ref_atom_name_chars = torch.zeros((n_atom, 4, 64), dtype=torch.float32)
    for k in range(4):
        ch_idx = torch.randint(0, 64, (n_atom,), generator=gen)
        ref_atom_name_chars[torch.arange(n_atom), k, ch_idx] = 1.0
    ref_space_uid = torch.randint(0, max(1, n_token // 10), (n_atom,), generator=gen, dtype=torch.int64)
    relp = torch.randn((n_token, n_token, 139), generator=gen, dtype=torch.float32) * 0.2

    with torch.no_grad():
        q_trunked_list, k_trunked_list, pad_info = rearrange_qk_to_dense_trunk(
            q=[ref_pos, ref_space_uid],
            k=[ref_pos, ref_space_uid],
            dim_q=[-2, -1],
            dim_k=[-2, -1],
            n_queries=32,
            n_keys=128,
            compute_mask=True,
        )
        d_lm = q_trunked_list[0][..., None, :] - k_trunked_list[0][..., None, :, :]
        v_lm = (q_trunked_list[1][..., None].int() == k_trunked_list[1][..., None, :].int()).unsqueeze(dim=-1)

    feat = {
        "atom_to_token_idx": atom_to_token_idx,
        "ref_pos": ref_pos,
        "ref_charge": ref_charge,
        "ref_mask": ref_mask,
        "ref_element": ref_element,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": ref_space_uid,
        "relp": relp,
        "d_lm": d_lm,
        "v_lm": v_lm,
        "pad_info": pad_info,
    }

    s_inputs = torch.randn((n_token, 449), generator=gen, dtype=torch.float32) * 0.5
    s_trunk = torch.randn((n_token, 384), generator=gen, dtype=torch.float32) * 0.5
    z_trunk = torch.randn((n_token, n_token, 448), generator=gen, dtype=torch.float32) * 0.5
    x_noisy = torch.randn((n_sample, n_atom, 3), generator=gen, dtype=torch.float32) * 10.0
    t_hat = torch.linspace(1.5, 8.0, n_sample, dtype=torch.float32)
    return feat, s_inputs, s_trunk, z_trunk, x_noisy, t_hat


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "transformer_n_blocks,n_token,n_atom,n_sample",
    [
        pytest.param(1, 245, 2507, 1, id="N245_1blk_S1_fp32"),
        pytest.param(4, 245, 2507, 1, id="N245_4blk_S1_fp32"),
    ],
)
def test_diffusion_module_fp32(mesh_1x1, transformer_n_blocks, n_token, n_atom, n_sample):
    ensure_mol1_src_on_path()
    from mol.model.modules.diffusion import DiffusionModule

    ref_mod = DiffusionModule(
        sigma_data=16.0,
        c_atom=128,
        c_atompair=16,
        c_token=768,
        c_s=384,
        c_z=448,
        c_s_inputs=449,
        atom_encoder={"n_blocks": 3, "n_heads": 4},
        transformer={"n_blocks": transformer_n_blocks, "n_heads": 16, "drop_path_rate": 0.0},
        atom_decoder={"n_blocks": 3, "n_heads": 4},
    )
    randomize_module_params(ref_mod, seed=750 + transformer_n_blocks)

    tt_mod = TTDiffusionModule(
        sigma_data=16.0,
        c_atom=128,
        c_atompair=16,
        c_token=768,
        c_s=384,
        c_z=448,
        c_s_inputs=449,
        atom_encoder_n_blocks=3,
        atom_encoder_n_heads=4,
        transformer_n_blocks=transformer_n_blocks,
        transformer_n_heads=16,
        atom_decoder_n_blocks=3,
        atom_decoder_n_heads=4,
        mesh_device=mesh_1x1,
        dtype=ttnn.float32,
    )
    tt_mod.load_torch_state_dict(ref_mod.state_dict(), strict=True)

    feat, s_inputs, s_trunk, z_trunk, x_noisy, t_hat = _make_diffusion_inputs(
        n_token, n_atom, n_sample, seed=760 + transformer_n_blocks
    )

    with torch.no_grad():
        ref_pair_z = ref_mod.diffusion_conditioning.prepare_cache(feat["relp"], z_trunk)
        ref_pb = ref_mod.prepare_projected_pair_biases(ref_pair_z, enable_efficient_fusion=False)
        ref_p_lm, ref_c_l = ref_mod.atom_attention_encoder.prepare_cache(
            ref_pos=feat["ref_pos"],
            ref_charge=feat["ref_charge"],
            ref_mask=feat["ref_mask"],
            ref_element=feat["ref_element"],
            ref_atom_name_chars=feat["ref_atom_name_chars"],
            atom_to_token_idx=feat["atom_to_token_idx"],
            d_lm=feat["d_lm"],
            v_lm=feat["v_lm"],
            pad_info=feat["pad_info"],
            r_l=True,
            z=ref_pair_z.unsqueeze(0),
        )
        ref_out = ref_mod(
            x_noisy=x_noisy,
            t_hat_noise_level=t_hat,
            input_feature_dict=feat,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_z=ref_pair_z,
            p_lm=ref_p_lm,
            c_l=ref_c_l,
            projected_pair_biases=ref_pb,
        )

    # Upload inputs & precompute request-constant caches once
    relp_tt = to_ttnn(feat["relp"], mesh_1x1, ttnn.float32)
    s_inputs_tt = to_ttnn(s_inputs, mesh_1x1, ttnn.float32)
    s_trunk_tt = to_ttnn(s_trunk, mesh_1x1, ttnn.float32)
    z_trunk_tt = to_ttnn(z_trunk, mesh_1x1, ttnn.float32)
    x_noisy_tt = to_ttnn(x_noisy, mesh_1x1, ttnn.float32)
    ref_pos_tt = to_ttnn(feat["ref_pos"], mesh_1x1, ttnn.float32)
    ref_charge_tt = to_ttnn(feat["ref_charge"].unsqueeze(-1), mesh_1x1, ttnn.float32)
    ref_mask_tt = to_ttnn(feat["ref_mask"].unsqueeze(-1), mesh_1x1, ttnn.float32)
    ref_element_tt = to_ttnn(feat["ref_element"], mesh_1x1, ttnn.float32)
    ref_atom_name_tt = to_ttnn(feat["ref_atom_name_chars"].reshape(n_atom, 4 * 64), mesh_1x1, ttnn.float32)
    d_lm_tt = to_ttnn(feat["d_lm"], mesh_1x1, ttnn.float32)
    v_lm_tt = to_ttnn(feat["v_lm"].float(), mesh_1x1, ttnn.float32)

    idx_cache = prepare_atom_index_cache(
        atom_to_token_idx=feat["atom_to_token_idx"],
        n_token=n_token,
        c_token=768,
        mesh_device=mesh_1x1,
        dtype=ttnn.float32,
        batch_dims=(n_sample,),
        include_pair_gather=True,
    )

    caches = tt_mod.prepare_caches(
        relp_feature=relp_tt,
        z_trunk=z_trunk_tt,
        ref_pos=ref_pos_tt,
        ref_charge=ref_charge_tt,
        ref_mask=ref_mask_tt,
        ref_element=ref_element_tt,
        ref_atom_name_chars=ref_atom_name_tt,
        atom_to_token_idx=feat["atom_to_token_idx"],
        d_lm=d_lm_tt,
        v_lm=v_lm_tt,
        pad_info=feat["pad_info"],
        index_cache=idx_cache,
    )
    ttnn.synchronize_device(mesh_1x1)

    # Warmup / accuracy step
    out_tt = tt_mod(
        x_noisy=x_noisy_tt,
        t_hat_noise_level=t_hat,
        relp_feature=relp_tt,
        s_inputs=s_inputs_tt,
        s_trunk=s_trunk_tt,
        z_trunk=z_trunk_tt,
        atom_to_token_idx=feat["atom_to_token_idx"],
        pair_z=caches["pair_z"],
        p_lm=caches["p_lm"],
        c_l=caches["c_l"],
        projected_pair_biases=caches["projected_pair_biases"],
        index_cache=idx_cache,
    )
    ttnn.synchronize_device(mesh_1x1)
    actual = from_ttnn(out_tt)
    ttnn.deallocate(out_tt)

    # Timed warm denoising step
    t0 = time.perf_counter()
    out2 = tt_mod(
        x_noisy=x_noisy_tt,
        t_hat_noise_level=t_hat,
        relp_feature=relp_tt,
        s_inputs=s_inputs_tt,
        s_trunk=s_trunk_tt,
        z_trunk=z_trunk_tt,
        atom_to_token_idx=feat["atom_to_token_idx"],
        pair_z=caches["pair_z"],
        p_lm=caches["p_lm"],
        c_l=caches["c_l"],
        projected_pair_biases=caches["projected_pair_biases"],
        index_cache=idx_cache,
    )
    ttnn.synchronize_device(mesh_1x1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[TIMING] TTDiffusionModule(trans_blks={transformer_n_blocks}, N={n_token}, N_atom={n_atom}, S={n_sample}, FP32): "
        f"{elapsed_ms:.2f} ms/step",
        flush=True,
    )
    ttnn.deallocate(out2)

    caches["projected_pair_biases"].deallocate()
    for t in (
        caches["pair_z"],
        caches["p_lm"],
        caches["c_l"],
        relp_tt,
        s_inputs_tt,
        s_trunk_tt,
        z_trunk_tt,
        x_noisy_tt,
        ref_pos_tt,
        ref_charge_tt,
        ref_mask_tt,
        ref_element_tt,
        ref_atom_name_tt,
        d_lm_tt,
        v_lm_tt,
    ):
        ttnn.deallocate(t)
    release_atom_index_cache(idx_cache)
    tt_mod.deallocate_weights()

    check_accuracy(
        ref_out,
        actual,
        dtype=ttnn.float32,
        name=f"TTDiffusionModule_{transformer_n_blocks}blk_N{n_token}_S{n_sample}",
    )
