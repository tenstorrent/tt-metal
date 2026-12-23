# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end Mol-1 (mol-1-base) pipeline verification tests for Blackhole QuietBox (2x2 & 1x1).

Validates against upstream ``molence/Mol-1`` PyTorch reference on real featurized biomolecular
complexes from ``examples/`` with real ``mol-1-base.pt`` (576.79M) weights and identical
MSA subsampling + diffusion noise draws:
  - CI workload: ``7r6r`` (N=245, protein + dsDNA, full 20 recycles / 200 diffusion steps / 5 samples)
    under the <15 min test budget on Blackhole QuietBox (2x2 DP with 1x1 fallback).
  - Accuracy gates (per ``spec.yaml``):
      * trunk_cycle_20:        s_pcc >= 0.995, z_pcc >= 0.995
      * diffusion_single_step: coord_pcc >= 0.999
      * end_to_end_fixed_noise: all_atom_rmsd <= 1.0 A, lddt >= 0.95,
                                plddt_mae <= 2.0, |d_ptm| <= 0.02, |d_iptm| <= 0.02
  - Opt-in full-size workloads (``MOL1_RUN_FULL_SIZE=1``):
      * ``9fm7`` (N=644, homodimer + 2 ligands + templates)
      * ``7wux`` (N=1160, multi-chain protein + ligands + ions)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
import torch

import ttnn
from models.experimental.mol1.config import Mol1Config, Mol1ParallelConfig
from models.experimental.mol1.features import DiffusionNoisePack, write_cif_structure
from models.experimental.mol1.metrics import evaluate_mol1_parity
from models.experimental.mol1.parallel import close_mol1_mesh_device, open_mol1_mesh_device
from models.experimental.mol1.pipeline import Mol1Pipeline, create_pipeline
from models.experimental.mol1.tests.utils import compute_quality_metrics

# Spec accuracy thresholds (spec.yaml eb885b32b7)
TRUNK_S_PCC_MIN = 0.995
TRUNK_Z_PCC_MIN = 0.995
DIFF_STEP_COORD_PCC_MIN = 0.999
E2E_RMSD_MAX_ANGSTROM = 1.0
E2E_LDDT_MIN = 0.95
E2E_PLDDT_MAE_MAX = 2.0
E2E_PTM_ABS_DIFF_MAX = 0.02
E2E_IPTM_ABS_DIFF_MAX = 0.02


def _find_weights_path() -> Path | None:
    p = os.environ.get("MOL1_WEIGHTS_PATH", "").strip()
    if p and Path(p).is_file():
        return Path(p)
    return None


def _find_fixtures_dir() -> Path | None:
    p = os.environ.get("MOL1_FIXTURES_DIR", "").strip()
    if p and Path(p).is_dir():
        return Path(p)
    return None


def _load_fixture_bundle(fixtures_dir: Path, name: str) -> dict[str, Any]:
    path = fixtures_dir / f"{name}_features.pt"
    if not path.is_file():
        pytest.skip(f"Fixture not found: {path}")
    return torch.load(str(path), map_location="cpu", weights_only=False)


def _open_quietbox_or_single() -> tuple[ttnn.MeshDevice, Mol1ParallelConfig]:
    num_dev = int(ttnn.get_num_devices())
    trace_region_size = int(os.environ.get("MOL1_TRACE_REGION_SIZE", str(128 * 1024 * 1024)))
    if num_dev >= 4:
        mesh = open_mol1_mesh_device(trace_region_size=trace_region_size)
        mshape = (int(mesh.shape[0]), int(mesh.shape[1]))
        return mesh, Mol1ParallelConfig(mesh_shape=mshape, pair_row_parallel=4, sample_dp=4)
    mesh = open_mol1_mesh_device((1, 1), enable_fabric=False, trace_region_size=trace_region_size)
    return mesh, Mol1ParallelConfig.single_device()


@pytest.mark.timeout(900)
def test_pipeline_7r6r_end_to_end_quietbox():
    """Full Mol-1 E2E test on real 7r6r (N=245, 20 recycles, 200 diff steps, 5 samples, seed 101)."""
    weights_path = _find_weights_path()
    fixtures_dir = _find_fixtures_dir()
    if weights_path is None:
        pytest.skip("MOL1_WEIGHTS_PATH not set or mol-1-base.pt missing")
    if fixtures_dir is None:
        pytest.skip("MOL1_FIXTURES_DIR not set or fixtures missing")

    feat_bundle = _load_fixture_bundle(fixtures_dir, "7r6r")
    noise_path = fixtures_dir / "7r6r_noise_pack.pt"
    ref_fp32_path = fixtures_dir / "7r6r_ref_fp32.pt"
    ref_bf16_path = fixtures_dir / "7r6r_ref_bf16trunk.pt"
    ref_path = ref_fp32_path if ref_fp32_path.is_file() else ref_bf16_path
    if not noise_path.is_file() or not ref_path.is_file():
        pytest.skip(f"Missing 7r6r noise/reference fixtures in {fixtures_dir}")

    input_feature_dict = feat_bundle["input_feature_dict"]
    atom_metadata = feat_bundle.get("atom_metadata")
    noise_raw = torch.load(str(noise_path), map_location="cpu", weights_only=False)
    ref_out = torch.load(str(ref_path), map_location="cpu", weights_only=False)
    ref_label = ref_path.name
    ref_alt = (
        torch.load(str(ref_bf16_path), map_location="cpu", weights_only=False)
        if (ref_path == ref_fp32_path and ref_bf16_path.is_file())
        else None
    )

    noise_pack = DiffusionNoisePack(
        x_init=noise_raw["x_init"],
        rot_matrices=noise_raw["rot_matrices"],
        trans_vectors=noise_raw["trans_vectors"],
        step_noise=noise_raw["step_noise"],
    )
    msa_indices_per_cycle = noise_raw["msa_indices_per_cycle"]

    t_wall_start = time.perf_counter()
    mesh, pcfg = _open_quietbox_or_single()
    try:
        t_load0 = time.perf_counter()
        pipeline = create_pipeline(
            mesh_device=mesh,
            checkpoint_path=weights_path,
            parallel_config=pcfg,
            strict=True,
        )
        load_s = time.perf_counter() - t_load0

        # Track cycle 1 trunk tensors and step 0 diffusion parity
        cycle_snapshots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        step0_snapshot: dict[str, torch.Tensor] = {}

        def _on_cycle(cycle_no: int, s_tt: ttnn.Tensor, z_tt: ttnn.Tensor) -> None:
            if cycle_no in (0, 19):
                if mesh.get_num_devices() == 1:
                    s_cpu = ttnn.to_torch(s_tt).float()
                    z_cpu = ttnn.to_torch(z_tt).float()
                else:
                    s_cpu = ttnn.to_torch(ttnn.get_device_tensors(s_tt)[0]).float()
                    z_cpu = ttnn.to_torch(ttnn.get_device_tensors(z_tt)[0]).float()
                cycle_snapshots[cycle_no] = (s_cpu, z_cpu)

        def _on_step(step_i: int, x_noisy: torch.Tensor, t_hat: torch.Tensor, x_denoised: torch.Tensor) -> None:
            if step_i == 0:
                step0_snapshot["x_noisy"] = x_noisy.detach().cpu().float()
                step0_snapshot["t_hat"] = t_hat.detach().cpu().float()
                step0_snapshot["x_denoised"] = x_denoised.detach().cpu().float()

        # 1. Exact single-step diffusion parity check from IDENTICAL reference trunk & noisy coords
        diff_step_pcc = None
        diff_step_rmse = None
        if (
            "diff_step0_x_noisy" in ref_out
            and "diff_step0_x_denoised" in ref_out
            and "s_inputs" in ref_out
            and "s_trunk" in ref_out
            and "z_trunk" in ref_out
        ):
            feat_prep = pipeline.prepare_input_features(input_feature_dict)
            ref_si_tt = ttnn.from_torch(
                ref_out["s_inputs"].float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh
            )
            ref_s_tt = ttnn.from_torch(
                ref_out["s_trunk"].float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh
            )
            ref_z_tt = ttnn.from_torch(
                ref_out["z_trunk"].float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh
            )
            from models.experimental.mol1.modules import prepare_atom_index_cache, release_atom_index_cache
            from models.experimental.mol1.modules.diffusion import release_diffusion_caches
            from models.experimental.mol1.pipeline import _to_device_tile, _to_host_first_chip

            n_tok = int(feat_prep["residue_index"].shape[-1])
            diff_dtype = pipeline.config.diffusion_dtype
            idx_cache = prepare_atom_index_cache(
                feat_prep["atom_to_token_idx"],
                n_token=n_tok,
                c_token=pipeline.config.c_token_diffusion,
                mesh_device=mesh,
                dtype=diff_dtype,
                batch_dims=(1,),
                include_pair_gather=True,
            )
            n_atom_p = int(feat_prep["ref_pos"].shape[-2])
            relp_tt = _to_device_tile(feat_prep["relp"], mesh, diff_dtype)
            rp_tt = _to_device_tile(feat_prep["ref_pos"].reshape(n_atom_p, 3), mesh, ttnn.float32)
            rc_tt = _to_device_tile(feat_prep["ref_charge"].reshape(n_atom_p, 1), mesh, ttnn.float32)
            rm_tt = _to_device_tile(feat_prep["ref_mask"].reshape(n_atom_p, 1), mesh, diff_dtype)
            re_tt = _to_device_tile(feat_prep["ref_element"].reshape(n_atom_p, 128), mesh, diff_dtype)
            ra_tt = _to_device_tile(feat_prep["ref_atom_name_chars"].reshape(n_atom_p, 256), mesh, diff_dtype)
            dlm_tt = _to_device_tile(feat_prep["d_lm"], mesh, ttnn.float32)
            vlm_tt = _to_device_tile(feat_prep["v_lm"], mesh, ttnn.float32)
            try:
                caches = pipeline.diffusion_module.prepare_caches(
                    relp_feature=relp_tt,
                    z_trunk=ref_z_tt,
                    ref_pos=rp_tt,
                    ref_charge=rc_tt,
                    ref_mask=rm_tt,
                    ref_element=re_tt,
                    ref_atom_name_chars=ra_tt,
                    atom_to_token_idx=feat_prep["atom_to_token_idx"],
                    d_lm=dlm_tt,
                    v_lm=vlm_tt,
                    s_inputs=ref_si_tt,
                    s_trunk=ref_s_tt,
                    index_cache=idx_cache,
                )
                x0_noisy = ref_out["diff_step0_x_noisy"][0:1].float()
                t0_hat = ref_out["diff_step0_t_hat"][0:1].float()
                x0_noisy_tt = _to_device_tile(x0_noisy, mesh, ttnn.float32)
                x0_den_tt = pipeline.diffusion_module(
                    x_noisy=x0_noisy_tt,
                    t_hat_noise_level=t0_hat,
                    relp_feature=relp_tt,
                    s_inputs=ref_si_tt,
                    s_trunk=ref_s_tt,
                    z_trunk=ref_z_tt,
                    atom_to_token_idx=feat_prep["atom_to_token_idx"],
                    pair_z=caches["pair_z"],
                    single_proj=caches.get("single_proj"),
                    p_lm=caches["p_lm"],
                    c_l=caches["c_l"],
                    c_l_combined=caches.get("c_l_combined"),
                    p_lm_out=caches.get("p_lm_out"),
                    projected_pair_biases=caches["projected_pair_biases"],
                    atom_encoder_pair_biases=caches.get("atom_encoder_pair_biases"),
                    atom_decoder_pair_biases=caches.get("atom_decoder_pair_biases"),
                    atom_encoder_cond_cache=caches.get("atom_encoder_cond_cache"),
                    atom_decoder_cond_cache=caches.get("atom_decoder_cond_cache"),
                    index_cache=idx_cache,
                )
                x0_den_cpu = _to_host_first_chip(x0_den_tt, mesh)
                ttnn.deallocate(x0_noisy_tt)
                ttnn.deallocate(x0_den_tt)
                release_diffusion_caches(caches)
            finally:
                for t in (ref_si_tt, ref_s_tt, ref_z_tt, relp_tt, rp_tt, rc_tt, rm_tt, re_tt, ra_tt, dlm_tt, vlm_tt):
                    ttnn.deallocate(t)
                release_atom_index_cache(idx_cache)

            ref_x0_den = ref_out["diff_step0_x_denoised"][0:1].float()
            diff_step_pcc, diff_step_rmse, diff_step_max = compute_quality_metrics(ref_x0_den, x0_den_cpu)
            print(
                f"[E2E_7r6r] diffusion_single_step (identical ref trunk & x_noisy): "
                f"PCC={diff_step_pcc:.6f} (bar>={DIFF_STEP_COORD_PCC_MIN}) "
                f"RMSE/std={diff_step_rmse * 100:.4f}% max_abs={diff_step_max:.4e}",
                flush=True,
            )

        # 2. Full End-to-End Inference (20 cycles, 200 diffusion steps, 5 samples, fixed RNG)
        tt_out = pipeline(
            input_feature_dict,
            N_cycle=20,
            N_step=200,
            N_sample=5,
            seed=101,
            msa_indices_per_cycle=msa_indices_per_cycle,
            sample_msa=False,
            noise_pack=noise_pack,
            return_trunk_tensors=True,
            cycle_hook=_on_cycle,
            step_hook=_on_step,
            log_progress=True,
        )
        pipeline.deallocate_weights()
    finally:
        close_mol1_mesh_device(mesh)

    wall_total_s = time.perf_counter() - t_wall_start
    print(f"[E2E_7r6r] Wall total (incl. device open + model load {load_s:.1f}s): {wall_total_s:.2f}s", flush=True)

    # 3. Evaluate all spec.yaml accuracy metrics
    parity = evaluate_mol1_parity(tt_out, ref_out, input_feature_dict)

    # Also log cycle 1 trunk parity if available
    if 0 in cycle_snapshots and "s_cycle1" in ref_out and "z_cycle1" in ref_out:
        c1_s_pcc, c1_s_rmse, _ = compute_quality_metrics(ref_out["s_cycle1"], cycle_snapshots[0][0])
        c1_z_pcc, c1_z_rmse, _ = compute_quality_metrics(ref_out["z_cycle1"], cycle_snapshots[0][1])
        parity["cycle1_s_pcc"] = c1_s_pcc
        parity["cycle1_z_pcc"] = c1_z_pcc
        print(
            f"[E2E_7r6r] trunk_cycle_1: s_pcc={c1_s_pcc:.6f} (RMSE={c1_s_rmse*100:.3f}%) | "
            f"z_pcc={c1_z_pcc:.6f} (RMSE={c1_z_rmse*100:.3f}%)",
            flush=True,
        )

    if diff_step_pcc is not None:
        parity["diffusion_single_step_coord_pcc"] = diff_step_pcc
        parity["diffusion_single_step_rmse"] = diff_step_rmse

    # Print full parity summary
    print(f"[E2E_7r6r] Primary upstream reference: {ref_label}", flush=True)
    print(
        f"[E2E_7r6r] trunk_cycle_20: s_pcc={parity['s_pcc']:.6f} (bar>={TRUNK_S_PCC_MIN}) | "
        f"z_pcc={parity['z_pcc']:.6f} (bar>={TRUNK_Z_PCC_MIN})",
        flush=True,
    )
    print(
        f"[E2E_7r6r] end_to_end_fixed_noise (5 samples): "
        f"RMSD mean={parity['all_atom_rmsd_mean_angstrom']:.4f} A (max={parity['all_atom_rmsd_max_angstrom']:.4f} A, bar<={E2E_RMSD_MAX_ANGSTROM}) | "
        f"LDDT mean={parity['lddt_mean']:.4f} (min={parity['lddt_min']:.4f}, bar>={E2E_LDDT_MIN}) | "
        f"pLDDT MAE={parity['plddt_mae']:.4f} (bar<={E2E_PLDDT_MAE_MAX}) | "
        f"|d_pTM|={parity['ptm_abs_diff']:.5f} (bar<={E2E_PTM_ABS_DIFF_MAX}) | "
        f"|d_ipTM|={parity['iptm_abs_diff']:.5f} (bar<={E2E_IPTM_ABS_DIFF_MAX})",
        flush=True,
    )
    if ref_alt is not None:
        pt_bf16_vs_fp32 = evaluate_mol1_parity(ref_alt, ref_out, input_feature_dict)
        print(
            f"[E2E_7r6r] PyTorch_BF16_autocast vs PyTorch_FP32 baseline: "
            f"s_pcc={pt_bf16_vs_fp32['s_pcc']:.6f} z_pcc={pt_bf16_vs_fp32['z_pcc']:.6f} | "
            f"RMSD={pt_bf16_vs_fp32['all_atom_rmsd_mean_angstrom']:.4f} A | "
            f"LDDT={pt_bf16_vs_fp32['lddt_mean']:.4f} | pLDDT MAE={pt_bf16_vs_fp32['plddt_mae']:.4f} | "
            f"|d_pTM|={pt_bf16_vs_fp32['ptm_abs_diff']:.5f} | |d_ipTM|={pt_bf16_vs_fp32['iptm_abs_diff']:.5f}",
            flush=True,
        )

    # Save sample structures & JSON report if requested
    out_dir_env = os.environ.get("MOL1_E2E_OUT_DIR", "").strip()
    if out_dir_env:
        out_dir = Path(out_dir_env)
        out_dir.mkdir(parents=True, exist_ok=True)
        if atom_metadata is not None:
            for s_idx in range(int(tt_out["coordinate"].shape[0])):
                b_fac = tt_out["full_data"]["atom_plddt"][s_idx] * 100.0
                write_cif_structure(
                    out_dir / f"7r6r_tt_sample_{s_idx}.cif",
                    tt_out["coordinate"][s_idx],
                    atom_metadata,
                    b_factors=b_fac,
                    entry_id=f"7r6r_tt_s{s_idx}",
                )
            ref_bfac = ref_out["full_data"]["atom_plddt"][0] * 100.0 if "full_data" in ref_out else None
            write_cif_structure(
                out_dir / "7r6r_ref_sample_0.cif",
                ref_out["coordinate"][0],
                atom_metadata,
                b_factors=ref_bfac,
                entry_id="7r6r_ref_s0",
            )
        report = {
            "workload": "7r6r",
            "n_token": int(input_feature_dict["residue_index"].shape[-1]),
            "n_atom": int(input_feature_dict["atom_to_token_idx"].numel()),
            "n_cycle": 20,
            "n_step": 200,
            "n_sample": 5,
            "seed": 101,
            "mesh_shape": list(pcfg.mesh_shape),
            "load_time_s": load_s,
            "wall_total_s": wall_total_s,
            "timings": tt_out["timings"],
            "parity": {
                k: (v.tolist() if isinstance(v, torch.Tensor) else v)
                for k, v in parity.items()
            },
            "tt_summary_confidence": [
                {
                    "sample": i,
                    "plddt": float(sc["plddt"]),
                    "ptm": float(sc["ptm"]),
                    "iptm": float(sc["iptm"]),
                    "gpde": float(sc["gpde"]),
                    "ranking_score": float(sc["ranking_score"]),
                }
                for i, sc in enumerate(tt_out["summary_confidence"])
            ],
            "ref_summary_confidence": [
                {
                    "sample": i,
                    "plddt": float(sc["plddt"]),
                    "ptm": float(sc["ptm"]),
                    "iptm": float(sc["iptm"]),
                    "gpde": float(sc["gpde"]),
                    "ranking_score": float(sc["ranking_score"]),
                }
                for i, sc in enumerate(ref_out["summary_confidence"])
            ],
        }
        (out_dir / "7r6r_e2e_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 4. Assert all Stage 3 / spec.yaml pass criteria
    assert wall_total_s < 900.0, f"Pipeline test exceeded 15-min budget: {wall_total_s:.1f}s"
    assert parity["s_pcc"] >= TRUNK_S_PCC_MIN, f"trunk_cycle_20 s_pcc {parity['s_pcc']:.6f} < {TRUNK_S_PCC_MIN}"
    assert parity["z_pcc"] >= TRUNK_Z_PCC_MIN, f"trunk_cycle_20 z_pcc {parity['z_pcc']:.6f} < {TRUNK_Z_PCC_MIN}"
    if diff_step_pcc is not None:
        assert diff_step_pcc >= DIFF_STEP_COORD_PCC_MIN, (
            f"diffusion_single_step coord_pcc {diff_step_pcc:.6f} < {DIFF_STEP_COORD_PCC_MIN}"
        )
    assert parity["all_atom_rmsd_mean_angstrom"] <= E2E_RMSD_MAX_ANGSTROM, (
        f"all_atom_rmsd {parity['all_atom_rmsd_mean_angstrom']:.4f} A > {E2E_RMSD_MAX_ANGSTROM} A"
    )
    assert parity["lddt_mean"] >= E2E_LDDT_MIN, f"lddt {parity['lddt_mean']:.4f} < {E2E_LDDT_MIN}"
    assert parity["plddt_mae"] <= E2E_PLDDT_MAE_MAX, f"plddt_mae {parity['plddt_mae']:.4f} > {E2E_PLDDT_MAE_MAX}"
    assert parity["ptm_abs_diff"] <= E2E_PTM_ABS_DIFF_MAX, (
        f"ptm_abs_diff {parity['ptm_abs_diff']:.5f} > {E2E_PTM_ABS_DIFF_MAX}"
    )
    assert parity["iptm_abs_diff"] <= E2E_IPTM_ABS_DIFF_MAX, (
        f"iptm_abs_diff {parity['iptm_abs_diff']:.5f} > {E2E_IPTM_ABS_DIFF_MAX}"
    )


@pytest.mark.timeout(600)
def test_pipeline_7r6r_single_chip_1x1_smoke():
    """Verify clean 1x1 single-chip fallback on real 7r6r (1 cycle, 2 diff steps, 1 sample) with real weights."""
    weights_path = _find_weights_path()
    fixtures_dir = _find_fixtures_dir()
    if weights_path is None or fixtures_dir is None:
        pytest.skip("MOL1_WEIGHTS_PATH or MOL1_FIXTURES_DIR not set")

    feat_bundle = _load_fixture_bundle(fixtures_dir, "7r6r")
    noise_raw = torch.load(str(fixtures_dir / "7r6r_noise_pack.pt"), map_location="cpu", weights_only=False)
    ref_p = fixtures_dir / "7r6r_ref_fp32.pt"
    if not ref_p.is_file():
        ref_p = fixtures_dir / "7r6r_ref_bf16trunk.pt"
    ref_out = torch.load(str(ref_p), map_location="cpu", weights_only=False)

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        pipeline = create_pipeline(
            mesh_device=mesh,
            checkpoint_path=weights_path,
            parallel_config=Mol1ParallelConfig.single_device(),
            strict=True,
        )
        out = pipeline(
            feat_bundle["input_feature_dict"],
            N_cycle=1,
            N_step=2,
            N_sample=1,
            seed=101,
            msa_indices_per_cycle=noise_raw["msa_indices_per_cycle"][:1],
            sample_msa=False,
            return_trunk_tensors=True,
            log_progress=True,
        )
        pipeline.deallocate_weights()
    finally:
        close_mol1_mesh_device(mesh)

    assert not torch.isnan(out["coordinate"]).any() and not torch.isinf(out["coordinate"]).any()
    if "s_cycle1" in ref_out and "z_cycle1" in ref_out:
        s_pcc, _, _ = compute_quality_metrics(ref_out["s_cycle1"], out["s_trunk"])
        z_pcc, _, _ = compute_quality_metrics(ref_out["z_cycle1"], out["z_trunk"])
        print(f"[SMOKE_1x1_7r6r] cycle1 s_pcc={s_pcc:.6f} z_pcc={z_pcc:.6f}", flush=True)
        assert s_pcc >= TRUNK_S_PCC_MIN
        assert z_pcc >= TRUNK_Z_PCC_MIN


@pytest.mark.timeout(600)
def test_pipeline_9fm7_template_1pass_smoke():
    """Verify real 9fm7 (N=644, homodimer + 2 ligands + templates) runs cleanly for 1 trunk pass + 1 diff step."""
    weights_path = _find_weights_path()
    fixtures_dir = _find_fixtures_dir()
    if weights_path is None or fixtures_dir is None:
        pytest.skip("MOL1_WEIGHTS_PATH or MOL1_FIXTURES_DIR not set")

    feat_path = fixtures_dir / "9fm7_features.pt"
    if not feat_path.is_file():
        pytest.skip(f"9fm7 fixture not found: {feat_path}")

    feat_bundle = torch.load(str(feat_path), map_location="cpu", weights_only=False)
    feat = feat_bundle["input_feature_dict"]
    mesh, pcfg = _open_quietbox_or_single()
    try:
        pipeline = create_pipeline(
            mesh_device=mesh,
            checkpoint_path=weights_path,
            parallel_config=pcfg,
            strict=True,
        )
        # Cap MSA rows to 256 for fast 1-pass template/shape smoke check
        msa_n = int(feat["msa"].shape[-2])
        idx_0 = torch.arange(min(256, msa_n), dtype=torch.long)
        out = pipeline(
            feat,
            N_cycle=1,
            N_step=1,
            N_sample=1,
            seed=101,
            msa_indices_per_cycle=[idx_0],
            sample_msa=False,
            log_progress=True,
        )
        pipeline.deallocate_weights()
    finally:
        close_mol1_mesh_device(mesh)

    assert not torch.isnan(out["coordinate"]).any() and not torch.isinf(out["coordinate"]).any()
    print(
        f"[SMOKE_9fm7_N644] 1-pass OK: trunk={out['timings']['trunk_total_s']:.2f}s, "
        f"diff_1step={out['timings']['diffusion_total_s']:.2f}s, "
        f"conf_1sample={out['timings']['confidence_total_s']:.2f}s",
        flush=True,
    )


@pytest.mark.skipif(
    not os.environ.get("MOL1_RUN_FULL_SIZE"),
    reason="Opt-in full-size benchmark test; set MOL1_RUN_FULL_SIZE=1 to run 9fm7 (N=644) / 7wux (N=1160) full inference",
)
@pytest.mark.parametrize("workload", ["9fm7", "7wux"])
@pytest.mark.timeout(7200)
def test_pipeline_full_size_optin(workload: str):
    """Opt-in full production run (20 cycles, 200 diffusion steps, 5 samples) for 9fm7 (N=644) or 7wux (N=1160)."""
    weights_path = _find_weights_path()
    fixtures_dir = _find_fixtures_dir()
    if weights_path is None or fixtures_dir is None:
        pytest.skip("MOL1_WEIGHTS_PATH or MOL1_FIXTURES_DIR not set")

    feat_bundle = _load_fixture_bundle(fixtures_dir, workload)
    mesh, pcfg = _open_quietbox_or_single()
    try:
        pipeline = create_pipeline(
            mesh_device=mesh,
            checkpoint_path=weights_path,
            parallel_config=pcfg,
            strict=True,
        )
        out = pipeline(
            feat_bundle["input_feature_dict"],
            N_cycle=20,
            N_step=200,
            N_sample=5,
            seed=101,
            log_progress=True,
        )
        pipeline.deallocate_weights()
    finally:
        close_mol1_mesh_device(mesh)

    assert not torch.isnan(out["coordinate"]).any() and not torch.isinf(out["coordinate"]).any()
    print(
        f"[FULL_SIZE_{workload}] E2E time={out['timings']['e2e_total_s']:.2f}s, "
        f"best pLDDT={max(float(s['plddt']) for s in out['summary_confidence']):.2f}",
        flush=True,
    )
