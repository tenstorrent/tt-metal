# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end Mol-1 (mol-1-base) TTNN inference pipeline for Blackhole QuietBox (2x2 & 1x1).

Implements Algorithm 1 of AF3 / upstream ``molence/Mol-1`` (``mol/model/mol.py``):
  1. Host-decoupled preprocessing (``generate_relp``, ``update_input_feature_dict``)
  2. Trunk (BF16 lossless): ``TTInputFeatureEmbedder`` + ``TTRelativePositionEncoding`` +
     ``TTTrunkRecyclingInit`` + 20 recycling cycles of (``TTTemplateEmbedder``,
     ``TTMSAModule``, 48-block ``TTPairformerStack`` [8 PairMixer + 40 Pairformer])
  3. Diffusion sampling (FP32 lossless, 4-chip DP on 2x2 QuietBox):
     ``TTDiffusionModule`` with cached ``pair_z``, ``projected_pair_biases``, ``p_lm``, ``c_l``,
     and 200-step predictor-corrector EDM loop (``InferenceNoiseScheduler`` +
     ``centre_random_augmentation``) across ``N_sample`` samples
  4. ``TTDistogramHead`` (FP32) + ``compute_contact_prob``
  5. ``TTConfidenceHead`` (4-block FP32, 4-chip DP on 2x2 QuietBox) +
     ``compute_summary_confidence`` (pLDDT, pTM, ipTM, gPDE, ranking_score)
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

import torch
from loguru import logger

import ttnn
from models.experimental.mol1.config import Mol1Config, Mol1ParallelConfig, resolve_mol1_config
from models.experimental.mol1.features import (
    DiffusionNoisePack,
    InferenceNoiseScheduler,
    centre_random_augmentation,
    generate_relp,
    load_mol1_checkpoint_state_dict,
    update_input_feature_dict,
)
from models.experimental.mol1.metrics import (
    compute_contact_prob,
    compute_summary_confidence,
)
from models.experimental.mol1.modules import (
    TTConfidenceHead,
    TTDiffusionModule,
    TTDistogramHead,
    TTInputFeatureEmbedder,
    TTMSAModule,
    TTPairformerStack,
    TTRelativePositionEncoding,
    TTTemplateEmbedder,
    TTTrunkRecyclingInit,
    ensure_mesh_device,
    prepare_atom_index_cache,
    prepare_atom_to_token_idx,
    release_atom_index_cache,
)
from models.experimental.mol1.modules.diffusion import (
    compute_sample_scales_cpu,
    release_diffusion_caches,
)
from models.experimental.mol1.ops.common import default_bf16_high_precision, safe_deallocate
from models.experimental.mol1.ops.confidence_ops import build_slot_bucket_plan
from models.experimental.mol1.parallel import Mol1CCLHelper, is_trunk_parallel_enabled
from models.tt_dit.utils.substate import pop_substate


def _to_host_tile(
    t: torch.Tensor,
    dtype: ttnn.DataType,
    *,
    mesh_mapper: Optional[Any] = None,
) -> ttnn.Tensor:
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "layout": ttnn.TILE_LAYOUT,
    }
    if mesh_mapper is not None:
        kwargs["mesh_mapper"] = mesh_mapper
    return ttnn.from_torch(t.detach().cpu().to(dtype=torch_dtype).contiguous(), **kwargs)


def _mesh_trace_region_bytes(mesh_device: ttnn.MeshDevice) -> int:
    try:
        view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.TRACE)
        return int(view.total_bytes_per_bank * view.num_banks)
    except Exception:
        return 0


def _to_device_tile(
    t: torch.Tensor,
    mesh_device: ttnn.MeshDevice,
    dtype: ttnn.DataType,
    *,
    mesh_mapper: Optional[Any] = None,
) -> ttnn.Tensor:
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "layout": ttnn.TILE_LAYOUT,
        "device": mesh_device,
    }
    if mesh_mapper is not None:
        kwargs["mesh_mapper"] = mesh_mapper
    return ttnn.from_torch(t.detach().cpu().to(dtype=torch_dtype).contiguous(), **kwargs)


def _to_host_first_chip(t: ttnn.Tensor, mesh_device: ttnn.MeshDevice) -> torch.Tensor:
    """Read a replicated tensor back to host CPU float32 from chip 0 (works on 1x1 and 2x2)."""
    if mesh_device.get_num_devices() == 1:
        return ttnn.to_torch(t).float()
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def _release_projected_pair_biases(ppb: Any) -> None:
    if ppb is None:
        return
    if hasattr(ppb, "deallocate"):
        try:
            ppb.deallocate()
            return
        except Exception:
            pass
    biases = getattr(ppb, "blocks", None) or getattr(ppb, "biases", None)
    if biases is not None:
        for b in biases:
            if isinstance(b, ttnn.Tensor):
                try:
                    if b.is_allocated():
                        ttnn.deallocate(b)
                except Exception:
                    pass


def _release_slot_plan(slot_plan: Optional[dict[str, Any]]) -> None:
    if not slot_plan:
        return
    for key in ("perm_idx_ttnn", "inv_perm_idx_ttnn", "token_perm_idx_ttnn"):
        t = slot_plan.get(key)
        if isinstance(t, ttnn.Tensor):
            try:
                if t.is_allocated():
                    ttnn.deallocate(t)
            except Exception:
                pass


class Mol1Pipeline:
    """End-to-end TTNN pipeline for Mol-1 (``mol-1-base``, 576.79M parameters).

    Supports both single-chip (``1x1``) and 4-chip Blackhole QuietBox (``2x2``)
    execution. On ``2x2``, all 576.79M weights (~1.5 GB total) are replicated across
    the 4 chips, enabling zero-collective, bit-exact 4-chip Data Parallelism across
    diffusion samples (``N_sample=5``) and confidence-head samples.
    """

    # Top-level module prefixes in upstream ``mol-1-base.pt`` (order matches architecture).
    _COMPONENT_PREFIXES: tuple[str, ...] = (
        "input_embedder",
        "relative_position_encoding",
        "template_embedder",
        "msa_module",
        "pairformer_stack",
        "diffusion_module",
        "distogram_head",
        "confidence_head",
    )

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        config: Optional[Mol1Config] = None,
        parallel_config: Optional[Mol1ParallelConfig] = None,
        high_precision: Optional[bool] = None,
        precision_mode: Optional[str] = None,
    ) -> None:
        ensure_mesh_device(mesh_device)
        self.mesh_device = mesh_device
        self.config = resolve_mol1_config(config=config, precision_mode=precision_mode)
        if parallel_config is None:
            num_dev = int(mesh_device.get_num_devices())
            parallel_config = (
                Mol1ParallelConfig.quietbox_2x2() if num_dev == 4 else Mol1ParallelConfig.single_device()
            )
        self.parallel_config = parallel_config
        self.num_devices = int(mesh_device.get_num_devices())
        self.high_precision = default_bf16_high_precision() if high_precision is None else bool(high_precision)
        self.weights_loaded = False
        self._ccl: Optional[Mol1CCLHelper] = None

        cfg = self.config
        self.noise_scheduler = InferenceNoiseScheduler(
            s_max=160.0,
            s_min=4e-4,
            rho=7.0,
            sigma_data=cfg.sigma_data,
        )

        # Trunk modules (lossless BF16 HiFi3 by default, or opt-in low_precision via Mol1Config.low_precision();
        # FP32 internal geometry/residuals/single-track always stay HiFi4)
        self.input_embedder = TTInputFeatureEmbedder(
            c_atom=cfg.c_atom,
            c_atompair=cfg.c_atompair,
            c_token=cfg.c_token_trunk,
            n_blocks=cfg.atom_encoder_n_blocks,
            n_heads=cfg.atom_encoder_n_heads,
            n_queries=cfg.n_queries_local,
            n_keys=cfg.n_keys_local,
            mesh_device=mesh_device,
            dtype=cfg.trunk_dtype,
            high_precision=self.high_precision,
        )
        self.relative_position_encoding = TTRelativePositionEncoding(
            r_max=cfg.r_max,
            s_max=cfg.s_max,
            c_z=cfg.c_z,
            mesh_device=mesh_device,
            dtype=cfg.trunk_dtype,
            high_precision=self.high_precision,
        )
        self.template_embedder = TTTemplateEmbedder(
            n_blocks=cfg.template_n_blocks,
            c=cfg.template_c,
            c_z=cfg.c_z,
            num_intermediate_factor=cfg.template_num_intermediate_factor,
            hidden_scale_up=cfg.hidden_scale_up,
            mesh_device=mesh_device,
            dtype=cfg.trunk_dtype,
            high_precision=self.high_precision,
            op_precision=cfg.trunk_precision,
        )
        self.msa_module = TTMSAModule(
            n_blocks=cfg.msa_n_blocks,
            c_m=cfg.msa_c_m,
            c_z=cfg.c_z,
            c_s_inputs=cfg.c_s_inputs,
            msa_chunk_size=cfg.msa_chunk_size,
            hidden_scale_up=cfg.hidden_scale_up,
            mesh_device=mesh_device,
            dtype=cfg.trunk_dtype,
            high_precision=self.high_precision,
            op_precision=cfg.trunk_precision,
        )
        self.pairformer_stack = TTPairformerStack(
            n_blocks=cfg.pairformer_n_blocks,
            n_heads=cfg.pairformer_n_heads,
            c_z=cfg.c_z,
            c_s=cfg.c_s,
            num_intermediate_factor=cfg.pairformer_num_intermediate_factor,
            hidden_scale_up=cfg.hidden_scale_up,
            n_pairmixer_blocks=cfg.pairformer_n_pairmixer_blocks,
            c_z_pairmixer=cfg.c_z_pairmixer,
            c_z_pairformer=cfg.c_z_pairformer,
            mesh_device=mesh_device,
            dtype=cfg.trunk_dtype,
            single_dtype=cfg.trunk_single_dtype,
            high_precision=self.high_precision,
            op_precision=cfg.trunk_precision,
        )
        self.trunk_recycling_init = TTTrunkRecyclingInit(
            c_s=cfg.c_s,
            c_z=cfg.c_z,
            c_s_inputs=cfg.c_s_inputs,
            mesh_device=mesh_device,
            dtype=cfg.trunk_residual_dtype,
            high_precision=True,
        )

        # Diffusion, Distogram, and ConfidenceHead (lossless FP32 HiFi4 by default; opt-in BF16/BFP8 in low_precision)
        diff_hp = True if cfg.diffusion_dtype == ttnn.float32 else self.high_precision
        conf_hp = True if cfg.confidence_dtype == ttnn.float32 else self.high_precision
        self.diffusion_module = TTDiffusionModule(
            sigma_data=cfg.sigma_data,
            c_atom=cfg.c_atom,
            c_atompair=cfg.c_atompair,
            c_token=cfg.c_token_diffusion,
            c_s=cfg.c_s,
            c_z=cfg.c_z,
            c_s_inputs=cfg.c_s_inputs,
            atom_encoder_n_blocks=cfg.atom_encoder_n_blocks,
            atom_encoder_n_heads=cfg.atom_encoder_n_heads,
            transformer_n_blocks=cfg.diffusion_transformer_n_blocks,
            transformer_n_heads=cfg.diffusion_transformer_n_heads,
            atom_decoder_n_blocks=cfg.atom_decoder_n_blocks,
            atom_decoder_n_heads=cfg.atom_decoder_n_heads,
            n_queries=cfg.n_queries_local,
            n_keys=cfg.n_keys_local,
            mesh_device=mesh_device,
            dtype=cfg.diffusion_dtype,
            high_precision=diff_hp,
            op_precision=cfg.diffusion_precision,
            residual_dtype=cfg.diffusion_residual_dtype,
        )
        self.distogram_head = TTDistogramHead(
            c_z=cfg.c_z,
            no_bins=cfg.no_bins,
            mesh_device=mesh_device,
            dtype=cfg.distogram_dtype,
            high_precision=True,
        )
        self.confidence_head = TTConfidenceHead(
            n_blocks=cfg.confidence_n_blocks,
            c_s=cfg.c_s,
            c_z=cfg.c_z,
            c_s_inputs=cfg.c_s_inputs,
            b_pae=cfg.confidence_b_pae,
            b_pde=cfg.confidence_b_pde,
            b_plddt=cfg.confidence_b_plddt,
            b_resolved=cfg.confidence_b_resolved,
            max_atoms_per_token=cfg.max_atoms_per_token,
            distance_bin_start=cfg.distance_bin_start,
            distance_bin_end=cfg.distance_bin_end,
            distance_bin_step=cfg.distance_bin_step,
            hidden_scale_up=cfg.hidden_scale_up,
            mesh_device=mesh_device,
            dtype=cfg.confidence_dtype,
            single_dtype=cfg.confidence_single_dtype,
            high_precision=conf_hp,
            op_precision=cfg.confidence_precision,
        )

    def _named_components(self) -> list[tuple[str, Any]]:
        return [
            ("input_embedder", self.input_embedder),
            ("relative_position_encoding", self.relative_position_encoding),
            ("template_embedder", self.template_embedder),
            ("msa_module", self.msa_module),
            ("pairformer_stack", self.pairformer_stack),
            ("diffusion_module", self.diffusion_module),
            ("distogram_head", self.distogram_head),
            ("confidence_head", self.confidence_head),
            ("trunk_recycling_init", self.trunk_recycling_init),
        ]

    def _cache_key(self, checkpoint_path: Path) -> str:
        st = checkpoint_path.stat()
        cfg = self.config
        tw = cfg.trunk_precision.weight_dtype if cfg.trunk_precision is not None else None
        dw = cfg.diffusion_precision.weight_dtype if cfg.diffusion_precision is not None else None
        cw = cfg.confidence_precision.weight_dtype if cfg.confidence_precision is not None else None
        key_src = (
            f"{checkpoint_path.name}:{st.st_size}:{int(st.st_mtime)}:"
            f"mesh={tuple(self.mesh_device.shape)}:"
            f"mode={cfg.precision_mode}:"
            f"trunk={cfg.trunk_dtype}:tw={tw}:trunk_resid={cfg.trunk_residual_dtype}:"
            f"trunk_single={cfg.trunk_single_dtype}:"
            f"diff={cfg.diffusion_dtype}:dw={dw}:diff_resid={cfg.diffusion_residual_dtype}:"
            f"conf={cfg.confidence_dtype}:cw={cw}:conf_single={cfg.confidence_single_dtype}:"
            f"hp={self.high_precision}:fmt=v4_prec_modes"
        )
        return hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:16]

    def load_weights(
        self,
        checkpoint_path: str | Path,
        *,
        cache_dir: Optional[str | Path] = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Load ``mol-1-base.pt`` strictly across all 9 TTNN components, with optional disk caching."""
        t0 = time.perf_counter()
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Mol-1 checkpoint not found: {ckpt_path}")

        cache_subdir: Optional[Path] = None
        if cache_dir is None:
            env_cache = os.environ.get("MOL1_WEIGHT_CACHE_DIR", "").strip()
            if env_cache:
                cache_dir = env_cache
        if cache_dir is not None:
            cache_subdir = Path(cache_dir) / f"mol1_{self._cache_key(ckpt_path)}"
            marker = cache_subdir / ".complete.json"
            if marker.is_file():
                try:
                    for name, mod in self._named_components():
                        mod.load(cache_subdir / name)
                    ttnn.synchronize_device(self.mesh_device)
                    elapsed = time.perf_counter() - t0
                    self.weights_loaded = True
                    meta = json.loads(marker.read_text(encoding="utf-8"))
                    logger.info(f"[Mol1Pipeline] Loaded cached TTNN weights from {cache_subdir} in {elapsed:.2f}s")
                    return {
                        "source": "disk_cache",
                        "cache_dir": str(cache_subdir),
                        "load_time_s": elapsed,
                        **meta,
                    }
                except Exception as exc:
                    logger.warning(f"[Mol1Pipeline] Cache load failed ({exc}); falling back to checkpoint load")

        state = load_mol1_checkpoint_state_dict(ckpt_path)
        total_keys = len(state)
        total_params = sum(int(v.numel()) for v in state.values())

        accounted_keys = 0
        accounted_params = 0
        for prefix in self._COMPONENT_PREFIXES:
            mod = getattr(self, prefix)
            sub = pop_substate(state, prefix)
            accounted_keys += len(sub)
            accounted_params += sum(int(v.numel()) for v in sub.values())
            mod.load_torch_state_dict(sub, strict=strict)

        # Remaining top-level keys belong strictly to TTTrunkRecyclingInit
        rec_keys = len(state)
        rec_params = sum(int(v.numel()) for v in state.values())
        self.trunk_recycling_init.load_torch_state_dict(state, strict=strict)
        accounted_keys += rec_keys
        accounted_params += rec_params

        if strict:
            assert accounted_keys == total_keys, f"Key count mismatch: {accounted_keys} vs {total_keys}"
            assert accounted_params == total_params, f"Param count mismatch: {accounted_params} vs {total_params}"

        ttnn.synchronize_device(self.mesh_device)
        load_elapsed = time.perf_counter() - t0
        self.weights_loaded = True
        logger.info(
            f"[Mol1Pipeline] Loaded {total_keys} tensors ({total_params / 1e6:.2f}M params) "
            f"strict={strict} onto mesh {tuple(self.mesh_device.shape)} in {load_elapsed:.2f}s"
        )

        # Save TTNN weight cache if requested
        cache_save_s = 0.0
        if cache_subdir is not None:
            t_save = time.perf_counter()
            try:
                cache_subdir.mkdir(parents=True, exist_ok=True)
                for name, mod in self._named_components():
                    comp_dir = cache_subdir / name
                    comp_dir.mkdir(parents=True, exist_ok=True)
                    mod.save(comp_dir)
                marker = cache_subdir / ".complete.json"
                marker.write_text(
                    json.dumps({"total_keys": total_keys, "total_params": total_params}),
                    encoding="utf-8",
                )
                cache_save_s = time.perf_counter() - t_save
                logger.info(f"[Mol1Pipeline] Saved TTNN weight cache to {cache_subdir} in {cache_save_s:.2f}s")
            except Exception as exc:
                logger.warning(f"[Mol1Pipeline] Non-fatal weight cache save failure: {exc}")

        return {
            "source": "checkpoint",
            "checkpoint": str(ckpt_path),
            "total_keys": total_keys,
            "total_params": total_params,
            "load_time_s": load_elapsed,
            "cache_save_s": cache_save_s,
        }

    def _get_trunk_ccl(self) -> Optional[Mol1CCLHelper]:
        """Return ``Mol1CCLHelper`` when 4-chip trunk parallelism is active, else ``None``."""
        if not is_trunk_parallel_enabled(self.mesh_device):
            return None
        if self._ccl is None:
            self._ccl = Mol1CCLHelper(self.mesh_device)
        return self._ccl

    def deallocate_weights(self) -> None:
        """Deallocate all model weights and cached CCL scratch buffers on device."""
        for _, mod in self._named_components():
            try:
                mod.deallocate_weights()
            except Exception:
                pass
        if self._ccl is not None:
            try:
                self._ccl.clear_caches()
            except Exception:
                pass
        self.weights_loaded = False

    def prepare_input_features(self, input_feature_dict: dict[str, Any]) -> dict[str, Any]:
        """Return a shallow copy of ``input_feature_dict`` with ``relp``, ``d_lm``, ``v_lm``, ``pad_info`` populated."""
        feat = dict(input_feature_dict)
        if "relp" not in feat:
            generate_relp(feat, r_max=self.config.r_max, s_max=self.config.s_max)
        if "d_lm" not in feat or "v_lm" not in feat or "pad_info" not in feat:
            update_input_feature_dict(
                feat,
                n_queries=self.config.n_queries_local,
                n_keys=self.config.n_keys_local,
            )
        return feat

    def run_trunk(
        self,
        input_feature_dict: dict[str, Any],
        *,
        N_cycle: int = 20,
        msa_indices_per_cycle: Optional[list[torch.Tensor]] = None,
        sample_msa: bool = True,
        chunk_size: Optional[int] = None,
        pairmixer_transition_chunk_size: Optional[int] = None,
        pairformer_transition_chunk_size: Optional[int] = None,
        msa_pair_transition_chunk_size: Optional[int] = None,
        cycle_hook: Optional[Callable[[int, ttnn.Tensor, ttnn.Tensor], None]] = None,
        log_progress: bool = True,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, dict[str, Any]]:
        """Run the Mol-1 trunk (embedders + ``N_cycle`` recycling passes) on device.

        Returns ``(s_inputs [N, 449], s [N, 384], z [N, N, 448], timing_info)`` in ``trunk_dtype`` (BF16).
        """
        t_start = time.perf_counter()
        mesh = self.mesh_device
        dtype = self.config.trunk_dtype
        n_tok = int(input_feature_dict["residue_index"].shape[-1])
        atom_to_token_idx = input_feature_dict["atom_to_token_idx"]

        # 1. InputFeatureEmbedder (atom local encoder + concat [a, restype, profile, deletion_mean])
        emb_index_cache = prepare_atom_index_cache(
            atom_to_token_idx,
            n_token=n_tok,
            c_token=self.config.c_token_trunk,
            n_queries=self.config.n_queries_local,
            n_keys=self.config.n_keys_local,
            mesh_device=mesh,
            dtype=dtype,
            include_pair_gather=False,
        )
        n_atom = int(input_feature_dict["ref_pos"].shape[-2])
        emb_inputs_tt: dict[str, Any] = {
            "atom_to_token_idx": atom_to_token_idx,
            "ref_pos": _to_device_tile(input_feature_dict["ref_pos"].reshape(n_atom, 3), mesh, ttnn.float32),
            "ref_charge": _to_device_tile(input_feature_dict["ref_charge"].reshape(n_atom, 1), mesh, ttnn.float32),
            "ref_mask": _to_device_tile(input_feature_dict["ref_mask"].reshape(n_atom, 1), mesh, dtype),
            "ref_element": _to_device_tile(input_feature_dict["ref_element"].reshape(n_atom, 128), mesh, dtype),
            "ref_atom_name_chars": _to_device_tile(
                input_feature_dict["ref_atom_name_chars"].reshape(n_atom, 256), mesh, dtype
            ),
            "d_lm": _to_device_tile(input_feature_dict["d_lm"], mesh, ttnn.float32),
            "v_lm": _to_device_tile(input_feature_dict["v_lm"], mesh, ttnn.float32),
            "restype": _to_device_tile(input_feature_dict["restype"].reshape(n_tok, 32), mesh, dtype),
            "profile": _to_device_tile(input_feature_dict["profile"].reshape(n_tok, 32), mesh, dtype),
            "deletion_mean": _to_device_tile(input_feature_dict["deletion_mean"].reshape(n_tok, 1), mesh, dtype),
        }
        try:
            s_inputs = self.input_embedder(emb_inputs_tt, index_cache=emb_index_cache)
        finally:
            for k, v in emb_inputs_tt.items():
                if isinstance(v, ttnn.Tensor):
                    ttnn.deallocate(v)
            release_atom_index_cache(emb_index_cache)

        # 2. Initial s_init, z_init = f(s_inputs, relp, token_bonds) in trunk_residual_dtype (FP32)
        resid_dtype = self.config.trunk_residual_dtype
        if s_inputs.dtype != resid_dtype:
            s_inputs_resid = ttnn.typecast(s_inputs, resid_dtype)
            ttnn.deallocate(s_inputs)
            s_inputs = s_inputs_resid

        relp_tt = _to_device_tile(input_feature_dict["relp"], mesh, dtype)
        relp_embed = self.relative_position_encoding(relp_tt)
        ttnn.deallocate(relp_tt)
        if relp_embed.dtype != resid_dtype:
            relp_embed_resid = ttnn.typecast(relp_embed, resid_dtype)
            ttnn.deallocate(relp_embed)
            relp_embed = relp_embed_resid

        tb_cpu = input_feature_dict["token_bonds"].to(torch.float32)
        if tb_cpu.ndim == 2:
            tb_cpu = tb_cpu.unsqueeze(-1)
        tb_tt = _to_device_tile(tb_cpu, mesh, resid_dtype)
        s_init, z_init = self.trunk_recycling_init.init_representations(s_inputs, relp_embed, tb_tt)
        ttnn.deallocate(relp_embed)
        ttnn.deallocate(tb_tt)

        ccl = self._get_trunk_ccl()
        if ccl is not None:
            n_pad = ccl.pad_len(n_tok)
            if getattr(ccl, "_last_n_pad", None) not in (None, n_pad):
                ccl.clear_caches()
            ccl._last_n_pad = n_pad
            z_init_shard = ccl.scatter_from_replicated(z_init, n_pad)
            ttnn.deallocate(z_init)
            z_init = z_init_shard

        # 3. Precompute template pair features once across all recycling cycles (if templates exist)
        precomputed_templates: Optional[list[ttnn.Tensor] | dict[str, Any]] = None
        has_templates = (
            self.template_embedder.n_blocks > 0
            and "template_aatype" in input_feature_dict
            and int(input_feature_dict["template_aatype"].shape[0]) > 0
        )
        if has_templates:
            precomputed_templates = self.template_embedder.prepare_template_features(
                input_feature_dict, ccl=ccl
            )

        # 4. Initialize s = 0, z = 0 and run N_cycle recycling iterations
        s_cur = ttnn.zeros_like(s_init)
        z_cur = ttnn.zeros_like(z_init)
        has_msa = "msa" in input_feature_dict and input_feature_dict["msa"].dim() >= 2

        ttnn.synchronize_device(mesh)
        t_init_done = time.perf_counter()
        cycle_times: list[float] = []

        try:
            for cycle_no in range(N_cycle):
                t_c0 = time.perf_counter()

                # z = z_init + linear_no_bias_z_cycle(layernorm_z_cycle(z))
                z_rec = self.trunk_recycling_init.recycle_z(z_init, z_cur)
                ttnn.deallocate(z_cur)
                z_cur = z_rec

                # TemplateEmbedder
                if precomputed_templates is not None:
                    tmpl_u = self.template_embedder(
                        input_feature_dict,
                        z_cur,
                        precomputed_template_at=precomputed_templates,
                        n_valid=n_tok,
                        chunk_size=chunk_size,
                        ccl=ccl,
                    )
                    if isinstance(tmpl_u, ttnn.Tensor):
                        z_next = ttnn.add(z_cur, tmpl_u)
                        ttnn.deallocate(tmpl_u)
                        ttnn.deallocate(z_cur)
                        z_cur = z_next

                # MSAModule (supports deterministic msa_indices_per_cycle for fixed-RNG parity)
                if has_msa:
                    if msa_indices_per_cycle is not None:
                        idx = msa_indices_per_cycle[cycle_no].to(torch.long)
                        cycle_msa_dict = {
                            "msa": torch.index_select(input_feature_dict["msa"], dim=-2, index=idx),
                            "has_deletion": torch.index_select(input_feature_dict["has_deletion"], dim=-2, index=idx),
                            "deletion_value": torch.index_select(
                                input_feature_dict["deletion_value"], dim=-2, index=idx
                            ),
                        }
                        z_next = self.msa_module(
                            cycle_msa_dict,
                            z_cur,
                            s_inputs,
                            n_valid=n_tok,
                            chunk_size=chunk_size,
                            pair_transition_chunk_size=msa_pair_transition_chunk_size,
                            sample_msa=False,
                            ccl=ccl,
                        )
                    else:
                        z_next = self.msa_module(
                            input_feature_dict,
                            z_cur,
                            s_inputs,
                            n_valid=n_tok,
                            chunk_size=chunk_size,
                            pair_transition_chunk_size=msa_pair_transition_chunk_size,
                            sample_msa=sample_msa,
                            ccl=ccl,
                        )
                    if z_next is not z_cur:
                        ttnn.deallocate(z_cur)
                    z_cur = z_next

                # s = s_init + linear_no_bias_s(layernorm_s(s))
                s_rec = self.trunk_recycling_init.recycle_s(s_init, s_cur)
                ttnn.deallocate(s_cur)
                s_cur = s_rec

                # PairformerStack (8 PairMixer + 40 Pairformer)
                s_next, z_next = self.pairformer_stack(
                    s_cur,
                    z_cur,
                    pair_mask=None,
                    n_valid=n_tok,
                    chunk_size=chunk_size,
                    pairmixer_transition_chunk_size=pairmixer_transition_chunk_size,
                    pairformer_transition_chunk_size=pairformer_transition_chunk_size,
                    ccl=ccl,
                )
                if s_next is not s_cur:
                    ttnn.deallocate(s_cur)
                if z_next is not z_cur:
                    ttnn.deallocate(z_cur)
                s_cur = s_next
                z_cur = z_next

                ttnn.synchronize_device(mesh)
                dt_c = time.perf_counter() - t_c0
                cycle_times.append(dt_c)
                if log_progress:
                    mode_tag = f"sharded-{ccl.num_devices}chip" if ccl is not None else "replicated"
                    print(
                        f"[Mol1Pipeline] Trunk cycle {cycle_no + 1}/{N_cycle} (N={n_tok}, {mode_tag}): {dt_c:.2f}s",
                        flush=True,
                    )
                if cycle_hook is not None:
                    if ccl is not None:
                        z_hook = ccl.gather_to_replicated(z_cur, n_tok)
                        try:
                            cycle_hook(cycle_no, s_cur, z_hook)
                        finally:
                            ttnn.deallocate(z_hook)
                    else:
                        cycle_hook(cycle_no, s_cur, z_cur)

            if ccl is not None:
                z_full = ccl.gather_to_replicated(z_cur, n_tok)
                ttnn.deallocate(z_cur)
                z_cur = z_full
        finally:
            ttnn.deallocate(s_init)
            ttnn.deallocate(z_init)
            TTTemplateEmbedder.release_template_features(precomputed_templates)

        timing_info = {
            "init_s": t_init_done - t_start,
            "cycle_times_s": cycle_times,
            "trunk_total_s": time.perf_counter() - t_start,
            "trunk_parallel_devices": ccl.num_devices if ccl is not None else 1,
        }
        return s_inputs, s_cur, z_cur, timing_info

    def run_diffusion(
        self,
        input_feature_dict: dict[str, Any],
        s_inputs_f32: ttnn.Tensor,
        s_trunk_f32: ttnn.Tensor,
        z_trunk_f32: ttnn.Tensor,
        *,
        N_sample: int = 5,
        N_step: int = 200,
        gamma0: float = 0.8,
        gamma_min: float = 1.0,
        noise_scale_lambda: float = 1.003,
        step_scale_eta: float = 1.5,
        noise_pack: Optional[DiffusionNoisePack] = None,
        seed: Optional[int] = None,
        pair_row_chunk_size: Optional[int] = None,
        step_hook: Optional[Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], None]] = None,
        log_every: int = 25,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run AF3 Algorithm 18 diffusion sampling in lossless FP32 with 4-chip QuietBox DP.

        On a 4-chip ``2x2`` QuietBox, samples are processed in DP waves of 4 (1 sample per chip,
        zero collectives, bit-exact). Returns ``(coords_cpu [N_sample, N_atom, 3], timing_info)``.
        """
        t_start = time.perf_counter()
        mesh = self.mesh_device
        dtype = self.config.diffusion_dtype
        n_tok = int(input_feature_dict["residue_index"].shape[-1])
        atom_to_token_idx = input_feature_dict["atom_to_token_idx"]
        n_atom = int(atom_to_token_idx.numel())

        # Prepare deterministic noise pack if seed was given and no noise_pack provided
        if noise_pack is None and seed is not None:
            noise_pack = DiffusionNoisePack.from_seed(
                n_step=N_step,
                n_sample=N_sample,
                n_atom=n_atom,
                seed=seed,
            )

        # 1. Precompute request-constant diffusion caches once across all steps & samples
        # Each chip processes 1 sample at a time (DP across chips on 2x2; serial on 1x1).
        diff_index_cache = prepare_atom_index_cache(
            atom_to_token_idx,
            n_token=n_tok,
            c_token=self.config.c_token_diffusion,
            n_queries=self.config.n_queries_local,
            n_keys=self.config.n_keys_local,
            mesh_device=mesh,
            dtype=dtype,
            batch_dims=(1,),
            include_pair_gather=True,
        )
        relp_tt = _to_device_tile(input_feature_dict["relp"], mesh, dtype)
        ref_pos_tt = _to_device_tile(input_feature_dict["ref_pos"].reshape(n_atom, 3), mesh, ttnn.float32)
        ref_charge_tt = _to_device_tile(input_feature_dict["ref_charge"].reshape(n_atom, 1), mesh, ttnn.float32)
        ref_mask_tt = _to_device_tile(input_feature_dict["ref_mask"].reshape(n_atom, 1), mesh, dtype)
        ref_element_tt = _to_device_tile(input_feature_dict["ref_element"].reshape(n_atom, 128), mesh, dtype)
        ref_atom_name_tt = _to_device_tile(input_feature_dict["ref_atom_name_chars"].reshape(n_atom, 256), mesh, dtype)
        d_lm_tt = _to_device_tile(input_feature_dict["d_lm"], mesh, ttnn.float32)
        v_lm_tt = _to_device_tile(input_feature_dict["v_lm"], mesh, ttnn.float32)

        caches = self.diffusion_module.prepare_caches(
            relp_feature=relp_tt,
            z_trunk=z_trunk_f32,
            ref_pos=ref_pos_tt,
            ref_charge=ref_charge_tt,
            ref_mask=ref_mask_tt,
            ref_element=ref_element_tt,
            ref_atom_name_chars=ref_atom_name_tt,
            atom_to_token_idx=atom_to_token_idx,
            d_lm=d_lm_tt,
            v_lm=v_lm_tt,
            s_inputs=s_inputs_f32,
            s_trunk=s_trunk_f32,
            index_cache=diff_index_cache,
            pair_row_chunk_size=pair_row_chunk_size,
        )
        # Raw atom reference features are now baked into caches["p_lm"] and caches["c_l"]
        for t in (ref_pos_tt, ref_charge_tt, ref_mask_tt, ref_element_tt, ref_atom_name_tt, d_lm_tt, v_lm_tt):
            ttnn.deallocate(t)

        ttnn.synchronize_device(mesh)
        t_cache_done = time.perf_counter()

        noise_schedule = self.noise_scheduler(N_step=N_step, device=torch.device("cpu"), dtype=torch.float32)
        dp_size = self.num_devices
        shard0 = ttnn.ShardTensorToMesh(mesh, dim=0) if dp_size > 1 else None
        repl_mapper = ttnn.ReplicateTensorToMesh(mesh) if dp_size > 1 else None
        concat0 = ttnn.ConcatMeshToTensor(mesh, dim=0) if dp_size > 1 else None

        trace_env = os.environ.get("MOL1_TRACE_DIFFUSION", "1").strip() != "0"
        trace_bytes = _mesh_trace_region_bytes(mesh)
        use_trace = trace_env and (trace_bytes > 0) and (N_step >= 2)
        if trace_env and N_step >= 2 and trace_bytes == 0:
            logger.info("[Mol1Pipeline] Diffusion trace disabled: mesh opened with trace_region_size=0")

        # Persistent device input buffers + captured trace handle (shared across ALL DP waves since
        # per-chip shape is always [1, N_atom, 3]).
        x_noisy_buf: Optional[ttnn.Tensor] = None
        t_hat_buf: Optional[ttnn.Tensor] = None
        c_in_buf: Optional[ttnn.Tensor] = None
        c_skip_buf: Optional[ttnn.Tensor] = None
        c_out_buf: Optional[ttnn.Tensor] = None
        x_denoised_traced: Optional[ttnn.Tensor] = None
        trace_id: Optional[Any] = None

        step_static_kwargs: dict[str, Any] = {
            "relp_feature": relp_tt,
            "s_inputs": s_inputs_f32,
            "s_trunk": s_trunk_f32,
            "z_trunk": z_trunk_f32,
            "atom_to_token_idx": atom_to_token_idx,
            "pair_z": caches["pair_z"],
            "single_proj": caches.get("single_proj"),
            "p_lm": caches["p_lm"],
            "c_l": caches["c_l"],
            "c_l_combined": caches.get("c_l_combined"),
            "p_lm_out": caches.get("p_lm_out"),
            "projected_pair_biases": caches["projected_pair_biases"],
            "atom_encoder_pair_biases": caches.get("atom_encoder_pair_biases"),
            "atom_decoder_pair_biases": caches.get("atom_decoder_pair_biases"),
            "atom_encoder_cond_cache": caches.get("atom_encoder_cond_cache"),
            "atom_decoder_cond_cache": caches.get("atom_decoder_cond_cache"),
            "index_cache": diff_index_cache,
            "pair_row_chunk_size": pair_row_chunk_size,
        }

        def _prepare_wave_x_cpu(x_noisy_wave: torch.Tensor, wave_n_cur: int) -> torch.Tensor:
            if dp_size > 1 and wave_n_cur < dp_size:
                pad_n = dp_size - wave_n_cur
                return torch.cat([x_noisy_wave, x_noisy_wave[-1:].expand(pad_n, -1, -1)], dim=0).contiguous()
            return x_noisy_wave.contiguous()

        # Outer EDM coordinates & noise-level scaling always stay FP32 even in low_precision BF16 diffusion.
        coord_dtype = ttnn.float32

        def _update_step_buffers(x_in_cpu: torch.Tensor, t_hat_1: torch.Tensor) -> None:
            nonlocal x_noisy_buf, t_hat_buf, c_in_buf, c_skip_buf, c_out_buf
            c_in_cpu, c_skip_cpu, c_out_cpu = compute_sample_scales_cpu(t_hat_1, self.config.sigma_data)
            if x_noisy_buf is None:
                x_noisy_buf = _to_device_tile(x_in_cpu, mesh, coord_dtype, mesh_mapper=shard0)
                t_hat_buf = _to_device_tile(t_hat_1, mesh, coord_dtype, mesh_mapper=repl_mapper)
                c_in_buf = _to_device_tile(c_in_cpu, mesh, coord_dtype, mesh_mapper=repl_mapper)
                c_skip_buf = _to_device_tile(c_skip_cpu, mesh, coord_dtype, mesh_mapper=repl_mapper)
                c_out_buf = _to_device_tile(c_out_cpu, mesh, coord_dtype, mesh_mapper=repl_mapper)
            else:
                ttnn.copy_host_to_device_tensor(_to_host_tile(x_in_cpu, coord_dtype, mesh_mapper=shard0), x_noisy_buf)
                ttnn.copy_host_to_device_tensor(_to_host_tile(t_hat_1, coord_dtype, mesh_mapper=repl_mapper), t_hat_buf)
                ttnn.copy_host_to_device_tensor(_to_host_tile(c_in_cpu, coord_dtype, mesh_mapper=repl_mapper), c_in_buf)
                ttnn.copy_host_to_device_tensor(_to_host_tile(c_skip_cpu, coord_dtype, mesh_mapper=repl_mapper), c_skip_buf)
                ttnn.copy_host_to_device_tensor(_to_host_tile(c_out_cpu, coord_dtype, mesh_mapper=repl_mapper), c_out_buf)

        def _read_denoised(out_tt: ttnn.Tensor, wave_n_cur: int) -> torch.Tensor:
            if dp_size > 1 and wave_n_cur > 1:
                return ttnn.to_torch(out_tt, mesh_composer=concat0).float()[:wave_n_cur]
            return _to_host_first_chip(out_tt, mesh)

        all_sample_coords: list[torch.Tensor] = []
        step_times: list[float] = []
        global_step_idx = 0

        try:
            for wave_start in range(0, N_sample, dp_size):
                wave_end = min(wave_start + dp_size, N_sample)
                wave_n = wave_end - wave_start

                # Initial noise: [wave_n, N_atom, 3]
                if noise_pack is not None:
                    x_l = noise_schedule[0] * noise_pack.x_init[wave_start:wave_end].to(torch.float32)
                else:
                    x_l = noise_schedule[0] * torch.randn((wave_n, n_atom, 3), dtype=torch.float32)

                t_wave_start = time.perf_counter()
                for step_i in range(N_step):
                    t_s0 = time.perf_counter()
                    c_tau_last = noise_schedule[step_i]
                    c_tau = noise_schedule[step_i + 1]

                    # Algorithm 19: centre + random SO(3) rotation + translation
                    rot_m = noise_pack.rot_matrices[step_i, wave_start:wave_end] if noise_pack is not None else None
                    trans_v = noise_pack.trans_vectors[step_i, wave_start:wave_end] if noise_pack is not None else None
                    x_l = centre_random_augmentation(
                        x_input_coords=x_l,
                        N_sample=1,
                        rot_matrix=rot_m.unsqueeze(-3) if rot_m is not None else None,
                        trans_vector=trans_v.unsqueeze(-2) if trans_v is not None else None,
                    ).squeeze(dim=-3).to(torch.float32)

                    # Predictor-corrector noise injection
                    gamma = float(gamma0) if float(c_tau.item()) > float(gamma_min) else 0.0
                    t_hat_scalar = c_tau_last * (gamma + 1.0)
                    delta_noise_level = torch.sqrt(t_hat_scalar**2 - c_tau_last**2)

                    if noise_pack is not None:
                        eps_noise = noise_pack.step_noise[step_i, wave_start:wave_end].to(torch.float32)
                    else:
                        eps_noise = torch.randn_like(x_l, dtype=torch.float32)
                    x_noisy = x_l + float(noise_scale_lambda) * delta_noise_level * eps_noise

                    # Denoise on device: 4-chip DP on 2x2 (with optional TTNN trace capture)
                    t_hat_1 = t_hat_scalar.reshape(1).to(torch.float32)
                    if use_trace:
                        x_in_cpu = _prepare_wave_x_cpu(x_noisy, wave_n)
                        _update_step_buffers(x_in_cpu, t_hat_1)
                        if global_step_idx == 0:
                            # Warmup / compile step (untraced) — populates all lazy caches before capture
                            x_den_warm = self.diffusion_module.forward_step_device(
                                x_noisy=x_noisy_buf,
                                t_hat_noise_level=t_hat_buf,
                                c_in=c_in_buf,
                                c_skip=c_skip_buf,
                                c_out=c_out_buf,
                                **step_static_kwargs,
                            )
                            x_denoised = _read_denoised(x_den_warm, wave_n)
                            ttnn.deallocate(x_den_warm)
                        elif trace_id is None:
                            # Capture trace once on step 1, then execute & replay across all remaining steps & waves
                            ttnn.synchronize_device(mesh)
                            trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
                            x_denoised_traced = self.diffusion_module.forward_step_device(
                                x_noisy=x_noisy_buf,
                                t_hat_noise_level=t_hat_buf,
                                c_in=c_in_buf,
                                c_skip=c_skip_buf,
                                c_out=c_out_buf,
                                **step_static_kwargs,
                            )
                            ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
                            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
                            x_denoised = _read_denoised(x_denoised_traced, wave_n)
                        else:
                            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
                            x_denoised = _read_denoised(x_denoised_traced, wave_n)
                    else:
                        if dp_size > 1 and wave_n > 1:
                            x_in_cpu = _prepare_wave_x_cpu(x_noisy, wave_n)
                            x_noisy_tt = _to_device_tile(x_in_cpu, mesh, coord_dtype, mesh_mapper=shard0)
                            x_denoised_tt = self.diffusion_module(
                                x_noisy=x_noisy_tt,
                                t_hat_noise_level=t_hat_1,
                                **step_static_kwargs,
                            )
                            x_denoised = ttnn.to_torch(x_denoised_tt, mesh_composer=concat0).float()[:wave_n]
                            ttnn.deallocate(x_noisy_tt)
                            ttnn.deallocate(x_denoised_tt)
                        else:
                            x_noisy_tt = _to_device_tile(x_noisy, mesh, coord_dtype)
                            x_denoised_tt = self.diffusion_module(
                                x_noisy=x_noisy_tt,
                                t_hat_noise_level=t_hat_1,
                                **step_static_kwargs,
                            )
                            x_denoised = _to_host_first_chip(x_denoised_tt, mesh)
                            ttnn.deallocate(x_noisy_tt)
                            ttnn.deallocate(x_denoised_tt)

                    global_step_idx += 1

                    if step_hook is not None and wave_start == 0:
                        step_hook(step_i, x_noisy, t_hat_scalar.expand(wave_n), x_denoised)

                    # Euler update (exact upstream formula, generator.py:246-250)
                    delta = (x_noisy - x_denoised) / t_hat_scalar
                    dt = c_tau - t_hat_scalar
                    x_l = x_noisy + float(step_scale_eta) * dt * delta

                    step_times.append(time.perf_counter() - t_s0)
                    if log_every > 0 and ((step_i + 1) % log_every == 0 or step_i == 0 or step_i + 1 == N_step):
                        elapsed_wave = time.perf_counter() - t_wave_start
                        ms_per_step = (elapsed_wave / (step_i + 1)) * 1000.0
                        mode_tag = "traced" if trace_id is not None else "untraced"
                        print(
                            f"[Mol1Pipeline] Diffusion wave [{wave_start}:{wave_end}]/{N_sample} "
                            f"step {step_i + 1}/{N_step} ({mode_tag}): avg {ms_per_step:.1f} ms/step (elapsed {elapsed_wave:.1f}s)",
                            flush=True,
                        )

                all_sample_coords.append(x_l)
        finally:
            if trace_id is not None:
                try:
                    ttnn.synchronize_device(mesh)
                    ttnn.release_trace(mesh, trace_id)
                except Exception:
                    pass
            for buf in (x_denoised_traced, x_noisy_buf, t_hat_buf, c_in_buf, c_skip_buf, c_out_buf):
                if isinstance(buf, ttnn.Tensor):
                    try:
                        if buf.is_allocated():
                            ttnn.deallocate(buf)
                    except Exception:
                        pass
            ttnn.deallocate(relp_tt)
            release_diffusion_caches(caches)
            release_atom_index_cache(diff_index_cache)

        coords_all = torch.cat(all_sample_coords, dim=0)
        warm_steps = step_times[2:] if len(step_times) > 2 else step_times
        timing_info = {
            "cache_prep_s": t_cache_done - t_start,
            "mean_wave_step_ms": (sum(step_times) / max(1, len(step_times))) * 1000.0,
            "steady_state_step_ms": (sum(warm_steps) / max(1, len(warm_steps))) * 1000.0,
            "diffusion_total_s": time.perf_counter() - t_start,
            "dp_size": dp_size,
            "traced": trace_id is not None,
        }
        return coords_all, timing_info

    def run_confidence(
        self,
        input_feature_dict: dict[str, Any],
        s_inputs_f32: ttnn.Tensor,
        s_trunk_f32: ttnn.Tensor,
        z_trunk_f32: ttnn.Tensor,
        pred_coords: torch.Tensor,
        *,
        chunk_size: Optional[int] = None,
        pair_transition_chunk_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Run 4-block FP32 ``TTConfidenceHead`` across ``N_sample`` structures using 4-chip QuietBox DP."""
        t_start = time.perf_counter()
        mesh = self.mesh_device
        rep_mask = input_feature_dict["distogram_rep_atom_mask"].bool()
        atom_to_token_idx = input_feature_dict["atom_to_token_idx"]
        atom_to_tokatom_idx = input_feature_dict["atom_to_tokatom_idx"]

        # Release trunk CCL ping-pong buffers before FP32 ConfidenceHead at large N so all 577M
        # pipeline weights + FP32 N=1218 ConfidenceHead fit comfortably inside 32 GB DRAM.
        if self._ccl is not None and int(z_trunk_f32.shape[-3]) > 640:
            self._ccl.clear_caches()

        rep_coords_all = pred_coords[:, rep_mask, :].to(torch.float32).contiguous()  # [N_sample, N_tok, 3]
        n_sample = int(rep_coords_all.shape[0])

        a2t_tt = prepare_atom_to_token_idx(atom_to_token_idx, mesh)
        slot_plan = build_slot_bucket_plan(
            atom_to_tokatom_idx,
            max_atoms_per_token=self.config.max_atoms_per_token,
            device=mesh,
            atom_to_token_idx=atom_to_token_idx,
        )
        dp_size = self.num_devices
        shard0 = ttnn.ShardTensorToMesh(mesh, dim=0) if dp_size > 1 else None
        concat0 = ttnn.ConcatMeshToTensor(mesh, dim=0) if dp_size > 1 else None

        # Precompute shared trunk inputs (s_trunk_norm, z_base) ONCE across all DP waves.
        s_trunk_norm, z_base = self.confidence_head.prepare_trunk_inputs(
            s_inputs_f32, s_trunk_f32, z_trunk_f32
        )

        plddts, paes, pdes, resolveds = [], [], [], []
        try:
            for wave_start in range(0, n_sample, dp_size):
                wave_end = min(wave_start + dp_size, n_sample)
                wave_n = wave_end - wave_start
                wave_rep = rep_coords_all[wave_start:wave_end]

                if dp_size > 1 and wave_n > 1:
                    if wave_n < dp_size:
                        pad_n = dp_size - wave_n
                        wave_in = torch.cat([wave_rep, wave_rep[-1:].expand(pad_n, -1, -1)], dim=0)
                    else:
                        wave_in = wave_rep
                    rep_tt = ttnn.from_torch(
                        wave_in.contiguous(),
                        dtype=ttnn.float32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=mesh,
                        mesh_mapper=shard0,
                    )
                    o_plddt, o_pae, o_pde, o_res = self.confidence_head(
                        s_inputs=s_inputs_f32,
                        s_trunk=s_trunk_f32,
                        z_trunk=z_trunk_f32,
                        x_pred_rep_coords=rep_tt,
                        atom_to_token_idx_ttnn=a2t_tt,
                        slot_plan=slot_plan,
                        chunk_size=chunk_size,
                        pair_transition_chunk_size=pair_transition_chunk_size,
                        s_trunk_norm=s_trunk_norm,
                        z_base=z_base,
                    )
                    plddts.append(ttnn.to_torch(o_plddt, mesh_composer=concat0).float()[:wave_n])
                    paes.append(ttnn.to_torch(o_pae, mesh_composer=concat0).float()[:wave_n])
                    pdes.append(ttnn.to_torch(o_pde, mesh_composer=concat0).float()[:wave_n])
                    resolveds.append(ttnn.to_torch(o_res, mesh_composer=concat0).float()[:wave_n])
                else:
                    rep_tt = ttnn.from_torch(
                        wave_rep.contiguous(),
                        dtype=ttnn.float32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=mesh,
                    )
                    o_plddt, o_pae, o_pde, o_res = self.confidence_head(
                        s_inputs=s_inputs_f32,
                        s_trunk=s_trunk_f32,
                        z_trunk=z_trunk_f32,
                        x_pred_rep_coords=rep_tt,
                        atom_to_token_idx_ttnn=a2t_tt,
                        slot_plan=slot_plan,
                        chunk_size=chunk_size,
                        pair_transition_chunk_size=pair_transition_chunk_size,
                        s_trunk_norm=s_trunk_norm,
                        z_base=z_base,
                    )
                    plddts.append(_to_host_first_chip(o_plddt, mesh))
                    paes.append(_to_host_first_chip(o_pae, mesh))
                    pdes.append(_to_host_first_chip(o_pde, mesh))
                    resolveds.append(_to_host_first_chip(o_res, mesh))

                for t in (rep_tt, o_plddt, o_pae, o_pde, o_res):
                    ttnn.deallocate(t)
        finally:
            ttnn.deallocate(s_trunk_norm)
            ttnn.deallocate(z_base)
            ttnn.deallocate(a2t_tt)
            _release_slot_plan(slot_plan)

        timing_info = {"confidence_total_s": time.perf_counter() - t_start, "dp_size": dp_size}
        return (
            torch.cat(plddts, dim=0),
            torch.cat(paes, dim=0),
            torch.cat(pdes, dim=0),
            torch.cat(resolveds, dim=0),
            timing_info,
        )

    def __call__(
        self,
        input_feature_dict: dict[str, Any],
        *,
        N_cycle: int = 20,
        N_step: int = 200,
        N_sample: int = 5,
        seed: Optional[int] = 101,
        msa_indices_per_cycle: Optional[list[torch.Tensor]] = None,
        sample_msa: bool = True,
        noise_pack: Optional[DiffusionNoisePack] = None,
        return_trunk_tensors: bool = False,
        cycle_hook: Optional[Callable[[int, ttnn.Tensor, ttnn.Tensor], None]] = None,
        step_hook: Optional[Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], None]] = None,
        chunk_size: Optional[int] = None,
        pair_row_chunk_size: Optional[int] = None,
        log_progress: bool = True,
    ) -> dict[str, Any]:
        """Run full Mol-1 end-to-end structure prediction pipeline."""
        if not self.weights_loaded:
            raise RuntimeError("Call pipeline.load_weights(checkpoint_path) before running inference.")

        t_e2e_start = time.perf_counter()
        feat = self.prepare_input_features(input_feature_dict)

        # 1. Trunk (BF16)
        s_inputs_bf16, s_bf16, z_bf16, trunk_timing = self.run_trunk(
            feat,
            N_cycle=N_cycle,
            msa_indices_per_cycle=msa_indices_per_cycle,
            sample_msa=sample_msa,
            chunk_size=chunk_size,
            cycle_hook=cycle_hook,
            log_progress=log_progress,
        )

        # Promote trunk outputs to FP32 for lossless Diffusion, Distogram, and ConfidenceHead
        s_inputs_f32 = (
            ttnn.typecast(s_inputs_bf16, ttnn.float32) if s_inputs_bf16.dtype != ttnn.float32 else s_inputs_bf16
        )
        s_f32 = ttnn.typecast(s_bf16, ttnn.float32) if s_bf16.dtype != ttnn.float32 else s_bf16
        z_f32 = ttnn.typecast(z_bf16, ttnn.float32) if z_bf16.dtype != ttnn.float32 else z_bf16
        if s_inputs_f32 is not s_inputs_bf16:
            ttnn.deallocate(s_inputs_bf16)
        if s_f32 is not s_bf16:
            ttnn.deallocate(s_bf16)
        if z_f32 is not z_bf16:
            ttnn.deallocate(z_bf16)

        trunk_cpu: dict[str, torch.Tensor] = {}
        if return_trunk_tensors:
            trunk_cpu["s_inputs"] = _to_host_first_chip(s_inputs_f32, self.mesh_device)
            trunk_cpu["s_trunk"] = _to_host_first_chip(s_f32, self.mesh_device)
            trunk_cpu["z_trunk"] = _to_host_first_chip(z_f32, self.mesh_device)

        try:
            # 2. Diffusion sampling (FP32, 4-chip DP on 2x2)
            coords, diff_timing = self.run_diffusion(
                feat,
                s_inputs_f32,
                s_f32,
                z_f32,
                N_sample=N_sample,
                N_step=N_step,
                noise_pack=noise_pack,
                seed=seed,
                pair_row_chunk_size=pair_row_chunk_size,
                step_hook=step_hook,
                log_every=25 if log_progress else 0,
            )

            # 3. DistogramHead (FP32) + contact probabilities
            t_dist0 = time.perf_counter()
            disto_tt = self.distogram_head(z_f32)
            disto_logits = _to_host_first_chip(disto_tt, self.mesh_device)
            ttnn.deallocate(disto_tt)
            contact_probs = compute_contact_prob(disto_logits)
            disto_s = time.perf_counter() - t_dist0

            # 4. ConfidenceHead (4-block FP32, 4-chip DP on 2x2)
            plddt_logits, pae_logits, pde_logits, resolved_logits, conf_timing = self.run_confidence(
                feat,
                s_inputs_f32,
                s_f32,
                z_f32,
                coords,
                chunk_size=chunk_size,
            )
        finally:
            ttnn.deallocate(s_inputs_f32)
            ttnn.deallocate(s_f32)
            ttnn.deallocate(z_f32)

        # 5. Summary confidence & post-processing (pLDDT, pTM, ipTM, gPDE, clash, ranking_score)
        t_post0 = time.perf_counter()
        summary_confidence, full_data = compute_summary_confidence(
            pae_logits=pae_logits,
            plddt_logits=plddt_logits,
            pde_logits=pde_logits,
            contact_probs=contact_probs,
            token_asym_id=feat["asym_id"],
            token_has_frame=feat["has_frame"],
            atom_coordinate=coords,
            atom_to_token_idx=feat["atom_to_token_idx"],
            atom_is_polymer=1 - feat["is_ligand"],
            N_recycle=N_cycle,
        )
        post_s = time.perf_counter() - t_post0
        total_s = time.perf_counter() - t_e2e_start

        if log_progress:
            best_idx = max(range(len(summary_confidence)), key=lambda i: float(summary_confidence[i]["ranking_score"]))
            best = summary_confidence[best_idx]
            print(
                f"[Mol1Pipeline] E2E DONE in {total_s:.2f}s "
                f"(trunk={trunk_timing['trunk_total_s']:.1f}s, diff={diff_timing['diffusion_total_s']:.1f}s, "
                f"disto={disto_s:.2f}s, conf={conf_timing['confidence_total_s']:.1f}s, post={post_s:.2f}s) | "
                f"best sample #{best_idx}: pLDDT={float(best['plddt']):.2f}, "
                f"pTM={float(best['ptm']):.4f}, ipTM={float(best['iptm']):.4f}, "
                f"ranking={float(best['ranking_score']):.4f}",
                flush=True,
            )

        out: dict[str, Any] = {
            "coordinate": coords,
            "distogram_logits": disto_logits,
            "contact_probs": contact_probs,
            "plddt": plddt_logits,
            "pae": pae_logits,
            "pde": pde_logits,
            "resolved": resolved_logits,
            "summary_confidence": summary_confidence,
            "full_data": full_data,
            "timings": {
                **trunk_timing,
                **diff_timing,
                "distogram_s": disto_s,
                **conf_timing,
                "postprocess_s": post_s,
                "e2e_total_s": total_s,
            },
        }
        out.update(trunk_cpu)
        return out


def create_pipeline(
    mesh_device: ttnn.MeshDevice,
    *,
    checkpoint_path: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    config: Optional[Mol1Config] = None,
    parallel_config: Optional[Mol1ParallelConfig] = None,
    high_precision: Optional[bool] = None,
    precision_mode: Optional[str] = None,
    strict: bool = True,
) -> Mol1Pipeline:
    """Factory function to construct and optionally load a ``Mol1Pipeline``."""
    pipeline = Mol1Pipeline(
        mesh_device=mesh_device,
        config=config,
        parallel_config=parallel_config,
        high_precision=high_precision,
        precision_mode=precision_mode,
    )
    if checkpoint_path is not None:
        pipeline.load_weights(checkpoint_path, cache_dir=cache_dir, strict=strict)
    return pipeline


__all__ = [
    "Mol1Pipeline",
    "create_pipeline",
]
