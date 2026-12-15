# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Hy4-preview (tencent/Hy4-preview, ``hy_v4``) prefill adapter: GLM-5.3 plus the Hy4 deltas.

Hy4's attention and MoE have GLM-5.3's dimensions, so this subclasses ``GLM53Adapter`` and inherits
its KV layout unchanged: the scaled-FP8 MLA KVPE cache on every layer, plus the block-cyclic,
TP-deduplicated index-key cache sized to the FULL-indexer layer count. Hy4 has 21 full layers, read
from its explicit ``indexer_types`` by ``full_indexer_rank``. What it changes:

  * config: ``Hy4Config`` / ``hy4_hf_config`` (``reference/hy4_config.py``), built by hand because
    ``hy_v4`` is not AutoConfig-loadable on our transformers pin. When the checkpoint's config.json is
    readable it is validated against the constants and supplies the per-layer maps.
  * weights: ``TtHy4Runtime`` rebuilds a missing weight cache through the Hy4 checkpoint reader
    (``tt/runners/hy4_checkpoint.py``: fused experts, MXFP8 scales, ``linear_gate`` -> ``g_proj``,
    ``learnable_sink_param`` -> ``attn_sink``).
  * mesh layout: TP32 / DP1 (``tp32``, the SC1 placement of #65884: hidden over the 4-chip mesh axis 1, heads and
    sequence over the 8-chip axis 0, residual ``[S / 8, 6144 / 4]``), selected by default. The shared prefill
    stack cannot run it yet, so it fails at runner start naming the blocking issues; GLM-5.3's SP 8 x TP 4
    stays as the explicitly selected DEV / NUMERICS layout (``PREFILL_HY4_LAYOUT=glm_prefill_sp8_tp4``) on the same
    8x4 mesh. See ``tt/hy4/layout.py``. The weight cache is keyed by mesh and layout.
  * deltas the stack does not implement yet are refused unless a bring-up override is set (below).
  * RoPE: the checkpoint pairs RoPE dims interleaved, as ttMLA / TtIndexer rope; the reader only moves the indexer's
    rope block to the front (``hy4_checkpoint.indexer_to_device_frame``). Goldens are interleaved too, so the KVPE pe
    half compares directly (``kv_pe_interleave = False``).
  * KV stripe: the caches are allocated as GLM-5.3's, but on a 32-chip mesh the prefill chunk must write
    128-token blocks (chunk 4096), the layout decode reads (``tt/hy4/kv_cache.py``, #65886).
  * KV rounding: the scaled-FP8 KVPE latent is truncated by default, as GLM-5.3's (what every serving result so far
    was taken with: decode appends truncating and folds latent_scale 1.0430 into its weights). ``HY4_KV_FP8_ROUNDING
    =nearest`` opts in to round-to-nearest (ties away from zero), what decode's own append writes with
    ``append="nearest"``; the serving decode model then appends that way, with no scalar (``kvpe_fp8_rounding``;
    fused/model/prefill_decode_model.py append_form). The same for tencent/Hy4.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference.hy4.paths import HY4_PREFILL_TRACE_DEFAULT
from models.demos.deepseek_v3_d_p.reference.hy4_config import (
    Hy4Config,
    Hy4TP32Config,
    hy4_hf_config,
    load_hy4_config_json,
)
from models.demos.deepseek_v3_d_p.tt.hy4.layout import HY4_L1_SMALL_SIZE, resolve_layout
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import mesh_cache_key

# Bring-up override: run with the deltas below MISSING (GLM-5.3 numerics for those parts). For smoke runs
# and for checks that do not depend on them; KV PCC past the first layer will not match HF hy_v4.
ALLOW_PENDING_DELTAS_ENV = "PREFILL_HY4_ALLOW_PENDING_DELTAS"

# Rounding of the scaled-FP8 KVPE latent: "truncate" (default, GLM-5.3's) or "nearest" (opt-in, until a 78-layer
# serving run with decode measures it). The 78-layer CPU study at
# 4K (last-token logits PCC vs BF16 KV): truncating 0.99858, round-to-nearest 0.99960, BFP8 0.99951.
KV_FP8_ROUNDING_ENV = "HY4_KV_FP8_ROUNDING"

# Hy4 deltas the prefill stack does not implement yet: config attribute -> (what, owning issue). An issue
# that implements one deletes its entry here.
# (iHC, #65891, is implemented: tt/hy4/ihc.py, TtPrefillBlock / TtPrefillTransformer with ENABLE_IHC.)
PENDING_DELTAS: dict = {}


def pending_deltas(hf_config) -> list[str]:
    """Descriptions of the Hy4 deltas ``hf_config`` turns on that the TT prefill stack cannot run yet."""
    return [f"{what} ({issue})" for attr, (what, issue) in PENDING_DELTAS.items() if getattr(hf_config, attr, False)]


class Hy4Adapter(GLM53Adapter):
    # --- identity & runner defaults ---
    name = "hy4_preview"
    model_config = Hy4Config
    # BF16 release. The MXFP8 release (tencent/Hy4-preview-FP8) reads through the same path.
    hf_model_default = "/mnt/tt-data/Hy4-Preview"
    ttnn_cache_default = "/mnt/tt-data/Hy4-Preview-Cache/prefill"
    # Golden traces come from #65919 (HF hy_v4); PREFILL_TRACE_DIR points the producer at one. The default is the
    # golden generator's own (reference/hy4/paths.py: the 32K interleaved-RoPE trace under HY4_GOLDEN_ROOT).
    prefill_trace_default = HY4_PREFILL_TRACE_DEFAULT
    # MTP: Hy4's layer is model.mtp_layers.0, read by hy4_checkpoint.load_hy4_mtp_state_dict (TtHy4Runtime); it has no
    # iHC and is seeded by norm(hc_head(streams)).
    supports_mtp = True
    # More CCL programs than GLM-5.3 on the tp32 layout; see HY4_L1_SMALL_SIZE (tt/hy4/layout.py).
    l1_small_size = HY4_L1_SMALL_SIZE
    # iHC: the residual a pipeline stage hands the next is the 4 packed fp32 streams.
    pipeline_activation_streams = Hy4Config.HC_MULT
    pipeline_activation_dtype = "float32"

    # --- test metadata ---
    hf_repo_id = "tencent/Hy4-preview"
    env_var = "HY4_HF_MODEL"
    mla_ref_cache_env = "HY4_MLA_REF_CACHE"
    ref_cache_env = "TT_HY4_PREFILL_HOST_REF_CACHE"
    ttnn_cache_env = "TT_HY4_PREFILL_TTNN_CACHE"
    # No HF hy_v4 reference is wired into the pytest fixtures yet (#65919 / #65893).
    supports_pretrained = False
    pretrained_mla_layer = None
    mla_trace_defaults = ()
    test_prefill_trace_default = prefill_trace_default
    # GLM-5.3's thresholds until the sibling issues measure Hy4's (#65921 MLA, #65923 MoE).
    mla_pcc_threshold = 0.995
    moe_pcc_threshold = 0.971
    # The golden's k_pe is already in the device's interleaved RoPE pairing (the checkpoint's own; reference/hy4), so
    # the KVPE pe half compares directly: no half-split -> interleaved re-base (cache_half_pccs(pe_interleave=False)).
    kv_pe_interleave = False
    # ... and the producer's trunk KV check refuses a trace whose metadata does not declare that pairing
    # (frames.kvpe.pe_rope), e.g. the earlier half-split goldens.
    golden_pe_rope = "interleaved"

    def _checkpoint_dir(self) -> str:
        return os.environ.get("PREFILL_HF_MODEL") or os.environ.get(self.env_var, "") or self.hf_model_default

    def load_hf_config(self):
        """Hand-built ``hy_v4`` config. If the checkpoint's config.json is readable it is validated against
        ``Hy4Config`` (a mismatch raises) and supplies ``indexer_types``, the MTP count and the latent norms' eps
        (``checkpoint_values``); otherwise the constants do. The runner overwrites ``max_seq_len`` afterwards; seed
        the builder with it so the rope config agrees."""
        max_seq = int(os.environ.get("PREFILL_MAX_SEQ_LEN", 8192))
        cfg_json = Path(self._checkpoint_dir()) / "config.json"
        if cfg_json.is_file():
            cfg = hy4_hf_config(max_seq=max_seq, config_dict=load_hy4_config_json(cfg_json))
            logger.info(
                f"Hy4: built the hy_v4 config from {cfg_json} (validated against Hy4Config): "
                f"num_nextn_predict_layers {cfg.num_nextn_predict_layers}, latent norms' eps "
                f"{cfg.mla_low_rank_norm_eps}"
            )
            return cfg
        logger.warning(f"Hy4: no config.json at {cfg_json}; using the Hy4Config constants")
        return hy4_hf_config(max_seq=max_seq)

    @property
    def config_builder(self) -> Callable:
        return hy4_hf_config

    # --- mesh layout (TP32 / DP1 by default; tt/hy4/layout.py) ---
    def _resolve_layout(self, sp: int, tp: int, sp_axis: int):
        return resolve_layout(sp, tp, sp_axis, Hy4Config.NUM_ATTENTION_HEADS)

    def weight_cache_path(self, mesh_shape: tuple, sp_axis: int = 0) -> Optional[Path]:
        """``$PREFILL_TTNN_CACHE/{name}_{arch}_{N}dev/{rows}x{cols}[_sp1]{layout suffix}``. The runner calls this
        before it opens the mesh, so an unrunnable layout (``tp32`` today) fails here, at startup."""
        layout = self._resolve_layout(mesh_shape[sp_axis], mesh_shape[1 - sp_axis], sp_axis)
        root = os.environ.get("PREFILL_TTNN_CACHE", self.ttnn_cache_default)
        if not root:
            return None
        key = mesh_cache_key(mesh_shape, sp_axis)
        if layout is not None:
            key = layout.cache_key(key)
        path = Path(root) / f"{self.name}_{'bh' if is_blackhole() else 'wh'}_{ttnn.get_num_devices()}dev" / key
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _check_layout(self, params) -> None:
        layout = self._resolve_layout(params.sp_factor, params.tp_factor, params.sp_axis)
        heads = (
            layout.heads_per_chip(Hy4Config.NUM_ATTENTION_HEADS)
            if layout is not None
            else Hy4Config.NUM_ATTENTION_HEADS // params.tp_factor
        )
        if layout is None:
            logger.info(
                f"Hy4: test mesh SP={params.sp_factor} x TP={params.tp_factor} ({heads} heads per chip), no layout"
            )
        elif layout.role == "dev":
            logger.warning(f"Hy4: layout {layout.name} ({layout.note}); the Hy4 layout is TP32 / DP1 (#65884)")
        else:
            logger.info(f"Hy4: layout {layout.name} ({layout.note})")

    # --- pending deltas ---
    def _check_pending_deltas(self, hf_config) -> None:
        pending = pending_deltas(hf_config)
        if not pending:
            return
        if os.environ.get(ALLOW_PENDING_DELTAS_ENV, "0") != "1":
            raise NotImplementedError(
                "Hy4-preview prefill cannot run these deltas yet: "
                + "; ".join(pending)
                + f". Set {ALLOW_PENDING_DELTAS_ENV}=1 to run without them (bring-up only: KV after the first layer "
                "will not match HF hy_v4)."
            )
        logger.warning(
            f"Hy4: {ALLOW_PENDING_DELTAS_ENV}=1, running WITHOUT: " + "; ".join(pending) + ". Outputs are not Hy4's."
        )

    def kv_stripe(self, params):
        """The context-parallel KV stripe (#65886, ``tt/hy4/kv_cache.py``): 128-token blocks block-cyclic over the
        mesh. On a 32-chip mesh it refuses a chunk size that would write any other block."""
        from models.demos.deepseek_v3_d_p.tt.hy4.kv_cache import hy4_stripe

        # (cache_chunk: a stack of fewer rows a pass that keeps the caches in the stripe of cache_chunk)
        return hy4_stripe(params.mesh_shape, params.sp_axis, getattr(params, "cache_chunk", 0) or params.chunk_size)

    @property
    def kvpe_fp8_rounding(self):
        """Truncation for the scaled-FP8 KVPE latent (GLM-5.3's, what serving runs today), unless
        ``HY4_KV_FP8_ROUNDING=nearest`` asks for round-to-nearest (decode's ``append="nearest"`` rows, bit for bit)."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvFp8Rounding

        value = os.environ.get(KV_FP8_ROUNDING_ENV, "").strip().lower() or MlaKvFp8Rounding.TRUNCATE.value
        try:
            return MlaKvFp8Rounding(value)
        except ValueError:
            raise ValueError(
                f"{KV_FP8_ROUNDING_ENV}={value!r}: expected one of {[m.value for m in MlaKvFp8Rounding]}"
            ) from None

    @staticmethod
    def _check_mtp_levels(hf_config, params) -> None:
        """Refuse MTP levels on a checkpoint without an MTP layer, before anything takes DRAM. ``mtp_levels`` counts
        prediction levels (a serving choice) and ``num_nextn_predict_layers`` weight modules (MTPConfig): levels
        above a non-zero module count run over the same weights and stay the stack's to accept, as before."""
        levels = int(getattr(params, "mtp_levels", 0) or 0)
        have = int(hf_config.num_nextn_predict_layers)
        if levels > 0 and have == 0:
            raise ValueError(
                f"Hy4: mtp_levels={levels} but this checkpoint has no MTP layer (num_nextn_predict_layers 0): "
                "mtp_levels must be 0"
            )

    def allocate_kv_cache(self, *, mesh_device, hf_config, params):
        self._check_mtp_levels(hf_config, params)
        self._check_layout(params)
        self._check_pending_deltas(hf_config)  # before the cache takes DRAM, not after
        stripe = self.kv_stripe(params)
        logger.info(
            f"Hy4: KV cache context-parallel, {stripe.block}-token blocks over {stripe.num_chips} chips "
            f"(SP {stripe.sp} on axis {stripe.sp_axis} x TP {stripe.tp}), period {stripe.period}; "
            f"KVPE latent e4m3 rounding {self.kvpe_fp8_rounding.value}"
        )
        return super().allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def model_config_for(self, params) -> type:
        """The model-constants class for this mesh: ``Hy4TP32Config`` (2D-TP shared expert and dense FFN, #65890) on a
        layout that asks for it (tp32), ``Hy4Config`` otherwise (the dev layout and test meshes)."""
        layout = self._resolve_layout(params.sp_factor, params.tp_factor, params.sp_axis)
        return Hy4TP32Config if layout is not None and layout.ffn_2d_tp else Hy4Config

    def apply_layout_to_config(self, hf_config, params) -> None:
        """The layout's model-config switches: ``mla_2d_tp`` on tp32 (ttMLA2DTP + TtIndexer2D, #65885 / #65887). A
        test mesh with no layout keeps the config as it is."""
        layout = self._resolve_layout(params.sp_factor, params.tp_factor, params.sp_axis)
        if layout is not None:
            layout.apply_to_config(hf_config)

    def build_runtime(self, *, mesh_device, hf_config, params):
        self._check_mtp_levels(hf_config, params)
        self._check_layout(params)
        self._check_pending_deltas(hf_config)
        self.apply_layout_to_config(hf_config, params)
        # Shadows the class attribute for this adapter instance only; the runtime config reads it.
        self.model_config = self.model_config_for(params)
        return super().build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def _runtime_cls(self) -> type:
        from models.demos.deepseek_v3_d_p.tt.hy4.runtime import TtHy4Runtime

        return TtHy4Runtime
