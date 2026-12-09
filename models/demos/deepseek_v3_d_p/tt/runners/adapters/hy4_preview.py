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

The same adapter runs tencent/Hy4 (``hy_v4_vl``, #68944): the checkpoint's config.json decides
(``reference/hy4_identity.py``). For Hy4 the config is its ``text_config`` read against ``Hy4VLTextConfig`` (no MTP layer,
low-rank norm eps 1e-5, index key norm eps 1e-5), the weight cache lives under ``hy4_{arch}_{N}dev`` instead of
``hy4_preview_{arch}_{N}dev``, and the MTP level is refused. Every weight-cache directory carries the stamp of the
checkpoint it was built from (``checkpoint.stamp.json``) and is refused for another checkpoint.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference import hy4_identity as hy4_id
from models.demos.deepseek_v3_d_p.reference.hy4.paths import HY4_PREFILL_TRACE_DEFAULT
from models.demos.deepseek_v3_d_p.reference.hy4_config import (
    Hy4Config,
    Hy4TP32Config,
    hy4_hf_config,
    hy4_hf_config_from_json,
    load_hy4_config_json,
)
from models.demos.deepseek_v3_d_p.tt.hy4.layout import HY4_L1_SMALL_SIZE, resolve_layout
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import mesh_cache_key

# Bring-up override: run with the deltas below MISSING (GLM-5.3 numerics for those parts). For smoke runs
# and for checks that do not depend on them; KV PCC past the first layer will not match HF hy_v4.
ALLOW_PENDING_DELTAS_ENV = "PREFILL_HY4_ALLOW_PENDING_DELTAS"

# Hy4 deltas the prefill stack does not implement yet: config attribute -> (what, owning issue). An issue
# that implements one deletes its entry here.
# (iHC, #65891, is implemented: tt/hy4/ihc.py, TtPrefillBlock / TtPrefillTransformer with ENABLE_IHC.)
PENDING_DELTAS: dict = {}

# The stamp file of a weight-cache directory: the checkpoint it was built from (reference/hy4_identity.py).
CACHE_STAMP_FILE = "checkpoint.stamp.json"


def model_classes(family: str) -> tuple:
    """(constants on a test / dev layout, constants on tp32) of a checkpoint family."""
    if family == hy4_id.FAMILY_HY4:
        from models.demos.deepseek_v3_d_p.reference.hy4_vl_config import Hy4VLTextConfig, Hy4VLTP32Config

        return Hy4VLTextConfig, Hy4VLTP32Config
    return Hy4Config, Hy4TP32Config


def check_cache_stamp(path: Path, want: Optional[dict]) -> None:
    """The weight-cache directory ``path`` against the run's checkpoint stamp ``want``: stamped -> must match; no stamp
    and files in it -> converted before the stamp, i.e. from the preview (refused for Hy4); empty -> stamped now."""
    if want is None:
        return  # (no readable checkpoint: the constants alone; nothing to compare)
    stamp_file = path / CACHE_STAMP_FILE
    have = hy4_id.read_stamp_file(stamp_file)
    if have is None and not any(p.name != CACHE_STAMP_FILE for p in path.iterdir()):
        hy4_id.write_stamp_file(stamp_file, want)
        return
    hy4_id.check_checkpoint_stamp(have, want, f"weight cache {path}")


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
    # MTP: Hy4-preview's layer is model.mtp_layers.0, read by hy4_checkpoint.load_hy4_mtp_state_dict (TtHy4Runtime); it
    # has no iHC and is seeded by norm(hc_head(streams)). Hy4 has none: ``supports_mtp`` (below) is False for it.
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
        # (both variables set: they must name one checkpoint; hy4_identity.run_checkpoint_dir raises otherwise)
        return hy4_id.run_checkpoint_dir(default=self.hf_model_default)

    def checkpoint_family(self) -> str:
        """``hy4`` (tencent/Hy4) or ``hy4_preview`` from the checkpoint's config.json, after checking that config
        against the checkpoint's tensor names (a config of one checkpoint over the other's weights raises). No
        readable config.json: the preview, as before."""
        d = Path(self._checkpoint_dir())
        if not (d / "config.json").is_file():
            return hy4_id.FAMILY_PREVIEW
        return hy4_id.check_config_matches_weights(d)

    def checkpoint_stamp(self) -> Optional[dict]:
        d = Path(self._checkpoint_dir())
        return hy4_id.checkpoint_stamp(d) if (d / "config.json").is_file() else None

    @property
    def supports_mtp(self) -> bool:
        """The preview has an MTP layer (model.mtp_layers.0); Hy4 has none (num_nextn_predict_layers 0)."""
        return self.checkpoint_family() != hy4_id.FAMILY_HY4

    def load_hf_config(self):
        """Hand-built ``hy_v4`` config. If the checkpoint's config.json is readable it is validated against the
        constants of its checkpoint (``Hy4Config`` for Hy4-preview's ``hy_v4``; ``Hy4VLTextConfig`` for Hy4's
        ``hy_v4_vl``, whose ``text_config`` is the backbone) and supplies ``indexer_types``; otherwise the preview's
        constants do. The runner overwrites ``max_seq_len`` afterwards; seed the builder with it so the rope config
        agrees."""
        max_seq = int(os.environ.get("PREFILL_MAX_SEQ_LEN", 8192))
        cfg_json = Path(self._checkpoint_dir()) / "config.json"
        if cfg_json.is_file():
            family = self.checkpoint_family()
            logger.info(f"Hy4: building the hy_v4 config from {cfg_json} ({family}, validated against its constants)")
            return hy4_hf_config_from_json(load_hy4_config_json(cfg_json), max_seq=max_seq)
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
        # (the checkpoint family names the directory: hy4_preview_* as before for the preview, hy4_* for Hy4)
        family = self.checkpoint_family()
        path = Path(root) / f"{family}_{'bh' if is_blackhole() else 'wh'}_{ttnn.get_num_devices()}dev" / key
        path.mkdir(parents=True, exist_ok=True)
        check_cache_stamp(path, self.checkpoint_stamp())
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

    def allocate_kv_cache(self, *, mesh_device, hf_config, params):
        self._check_layout(params)
        self._check_pending_deltas(hf_config)  # before the cache takes DRAM, not after
        stripe = self.kv_stripe(params)
        logger.info(
            f"Hy4: KV cache context-parallel, {stripe.block}-token blocks over {stripe.num_chips} chips "
            f"(SP {stripe.sp} on axis {stripe.sp_axis} x TP {stripe.tp}), period {stripe.period}"
        )
        return super().allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def model_config_for(self, params) -> type:
        """The model-constants class for this mesh: ``Hy4TP32Config`` (2D-TP shared expert and dense FFN, #65890) on a
        layout that asks for it (tp32), ``Hy4Config`` otherwise (the dev layout and test meshes)."""
        layout = self._resolve_layout(params.sp_factor, params.tp_factor, params.sp_axis)
        base, tp32 = model_classes(self.checkpoint_family())
        return tp32 if layout is not None and layout.ffn_2d_tp else base

    def apply_layout_to_config(self, hf_config, params) -> None:
        """The layout's model-config switches: ``mla_2d_tp`` on tp32 (ttMLA2DTP + TtIndexer2D, #65885 / #65887). A
        test mesh with no layout keeps the config as it is."""
        layout = self._resolve_layout(params.sp_factor, params.tp_factor, params.sp_axis)
        if layout is not None:
            layout.apply_to_config(hf_config)

    def _check_family(self, hf_config, params) -> None:
        """The config the runtime is built from and the checkpoint it reads must be of one family, and Hy4 has no
        MTP level."""
        family = self.checkpoint_family()
        cfg_family = getattr(hf_config, "model_family", hy4_id.FAMILY_PREVIEW)
        if cfg_family != family:
            raise hy4_id.CheckpointMismatch(
                f"the config is {cfg_family}'s but the checkpoint at {self._checkpoint_dir()} is {family}'s"
            )
        if family == hy4_id.FAMILY_HY4 and getattr(params, "mtp_levels", 0):
            raise ValueError("Hy4 (tencent/Hy4) has no MTP layer (num_nextn_predict_layers 0): mtp_levels must be 0")

    def build_runtime(self, *, mesh_device, hf_config, params):
        self._check_layout(params)
        self._check_pending_deltas(hf_config)
        self._check_family(hf_config, params)
        self.apply_layout_to_config(hf_config, params)
        # Shadows the class attribute for this adapter instance only; the runtime config reads it.
        self.model_config = self.model_config_for(params)
        return super().build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def _runtime_cls(self) -> type:
        from models.demos.deepseek_v3_d_p.tt.hy4.runtime import TtHy4Runtime

        return TtHy4Runtime
