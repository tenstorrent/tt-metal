# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Kimi-K3.1 prefill adapter: Kimi-K3 with its 24 full-attention layers turned into DSA layers.

K3.1 is selected through K3's own stack (``TtKimiK3Runtime`` / ``TtKimiK3Transformer`` /
``TtKimiK3Block``, KDA, AttnRes, latent MoE), so it subclasses ``KimiK3Adapter`` and inherits its
runtime build, layer schedule, pipeline split points and migration-table layout; a K3 fix therefore
reaches K3.1 too. The model difference is carried by ``KimiK31Config`` / ``kimi_k3_1_hf_config`` (the
``index_*`` DSA fields), not by code here.

K3's block drives the DSA indexer K3.1's config makes ``ttMLA`` build (the transformer threads the
sparse kvpe format and the index cache), and K3's shared ``allocate_kv_cache`` gives K3.1 its
scaled-FP8 kvpe and bf8 indexer key cache.

What this class overrides is identity and artifacts: K3.1's weights are all retrained, so nothing
recorded against the K3 checkpoint (TTNN cache, golden traces, DFlash drafter, MLA reference) is valid
for it. Its own drafter is DFlash2 (MLA), attached with ``PREFILL_DFLASH=1 DFLASH_HF_MODEL=<checkpoint>``.
Every DSA layer owns its indexer, so no top-k selection crosses a pipeline split and
``passes_indexer_indices`` keeps the base default (False).

Select it with ``PREFILL_MODEL=kimi_k3_1``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Callable

from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config
from models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3 import KimiK3Adapter


@lru_cache(maxsize=1)
def _expert_chips() -> dict[int, list[int]]:
    """Layer -> the chip of each expert, from kimi_k3_1_expert_chips.txt: a layer a line, one hex digit an expert."""
    lines = Path(__file__).with_name("kimi_k3_1_expert_chips.txt").read_text().splitlines()
    rows = (line.split() for line in lines if line and not line.startswith("#"))
    return {int(layer): [int(c, 16) for c in chips] for layer, chips in rows}


class KimiK31Adapter(KimiK3Adapter):
    # --- identity & runner defaults ---
    name = "kimi_k3_1"
    model_config = KimiK31Config
    # Only printed by the runner: the config is hand-built (``config_builder``).
    hf_model_default = "/mnt/weka/model-weights/llm/moonshotai/Kimi-K3.1-Pro-dequantized"
    ttnn_cache_default = "/mnt/weka/model-cache/scratch/moonshotai/Kimi-K3.1-Cache/Kimi-K3.1-Cache-prefill"
    # The 8192-token vLLM trace of K3.1 (kimi_k31_pro_10k_v2: all 93 decoder outputs, KV and indexer
    # keys of all 24 DSA layers), rewritten into K3's per-stream layout by a one-shot converter outside the repo
    # (the golden's metadata.json `converted_from` names its source and version).
    # Under scratch/ because stable/, where K3's golden sits, is writable by storage-wg only. `_conv2`: converter
    # version 2, whose decoder_output is K3's running sum (the version-1 directory holds the tracer's FFN output).
    prefill_trace_default = "/mnt/weka/model-cache/scratch/moonshotai/Kimi-K3.1-Cache/golden/kimi_k31_pro_10k_v2_conv2"
    # Explicit: __init_subclass__ fills it only when None, and K3's is already set, so it would be inherited.
    test_prefill_trace_default = prefill_trace_default
    # The trace holds no KDA state snapshots.
    kda_golden_default = None
    mla_trace_defaults = ()

    # RadixArk/Kimi-K3.1-Dflash2-Preview (DFlash2, MLA): five draft layers reading six taps, 7/23/51/67/83/91, of
    # K3.1's attn_res stream -- the read `TtKimiK3Block` hands `attn_input_tap` (tap t at layer t+1's attention
    # input, `TtKimiK3Runtime._dflash_tap_layer`). The runtime picks the MLA drafter from the checkpoint's
    # config.json and publishes its one 576-wide latent cache as table config "dflash_latent", after the four
    # model configs, on layers 93..97.
    #
    # Require an explicit DFLASH_HF_MODEL with PREFILL_DFLASH=1. The DFlash2 manifest supplies it.
    # Inheriting K3's DSpark checkpoint would silently load a drafter trained against a different model.
    supports_dflash = True
    # Packed forwards (K3's supports_packed_forward, inherited). Each DSA layer runs its own indexer per chunk
    # (index-key write and top-k against that chunk's slot and prefix) inside TtKimiK3Block.forward_packed. No
    # top-k crosses a layer or a pipeline boundary (passes_indexer_indices is False), so PP4 needs no
    # supports_packed_forward_indexer_indices.
    # Traced, with each chunk's layers acked over D2H: driven through the runner on two pipeline ranks by
    # kimi_k3_1_packed.json (run_multirank_pcc.sh kimi_k3_1 sc1 --variant packed).
    supports_packed_forward_trace = True
    supports_packed_forward_d2h_acks = True
    # Images spliced under that trace too: the runtime stages each forward's rows into persistent buffers before the
    # replay (kimi_k3/media_splice.KimiMediaSplice), packed or at one chunk per forward. prefill_runner.py also
    # requires PREFILL_LAYER_ACK_D2H=1 for it. K3 (no runner-driven packed trace) does not set it.
    supports_traced_media = True
    # The DSA layers' sparse-MLA CCLs need more than K3's L1_SMALL (see KimiK31Config.L1_SMALL_SIZE).
    l1_small_size = KimiK31Config.L1_SMALL_SIZE

    def moe_block_checkpoint(self) -> Path:
        """$KIMI_K31_HF_MODEL (env_var), else the prefill runner's $PREFILL_HF_MODEL, else hf_model_default."""
        return Path(os.environ.get(self.env_var) or os.environ.get("PREFILL_HF_MODEL") or self.hf_model_default)

    def moe_block_routed_cache(self, mesh_shape: tuple, sp_axis: int = 0):
        """None: K3.1's callers give its TtMoe cache as cache_path."""
        return None

    def moe_block_expert_chips(self, layer_idx: int, sp: int, tp: int):
        """With TT_PREFILL_BALANCED_EXPERTS=1, the placement in kimi_k3_1_expert_chips.txt, which spreads the experts
        that are picked most over the 16 chips of a 4x4 stage (scripts/fit_expert_placement.py). A layer the file does
        not list, and any other stage size, keeps the cache's placement."""
        if os.environ.get("TT_PREFILL_BALANCED_EXPERTS", "0") != "1" or (sp, tp) != (4, 4):
            return None
        return _expert_chips().get(layer_idx)

    dflash_model_default = ""
    # Latent golden [5, 8192, 576] fp32 built from the CI trace's real attn_res taps (vllm-d06690a4-10240tok,
    # paired with kimi_k31_pro_10k_v2_conv2) via mla_latent.context_latents against Kimi-K3.1-Dflash2-Preview.
    dflash_golden_default = (
        "/mnt/weka/model-cache/scratch/moonshotai/Kimi-K3.1-Cache/golden/kimi_k31_dflash2_preview_10k_v2"
    )

    # --- test metadata ---
    hf_repo_id = "moonshotai/Kimi-K3.1-Pro"
    env_var = "KIMI_K31_HF_MODEL"
    mla_ref_cache_env = "KIMI_K31_MLA_REF_CACHE"
    ref_cache_env = "TT_KIMI_K31_PREFILL_HOST_REF_CACHE"
    ttnn_cache_env = "TT_KIMI_K31_PREFILL_TTNN_CACHE"
    # Real-weight tests are not wired yet. None, not K3's: conftest's pretrained fixtures would otherwise
    # read K3's repo-local checkpoint, or download the whole multi-TB K3.1 one.
    supports_pretrained = False
    pretrained_mla_layer = None
    default_local_path = None

    @property
    def default_sparse_kv_cache_format(self):
        """Scaled-FP8 kvpe, as GLM-5.3: the DSA layers read it with sparse_sdpa, which cannot read bf8."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

        return MlaKvCacheFormat.SCALED_FP8

    @property
    def config_builder(self) -> Callable:
        from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import kimi_k3_1_hf_config

        return kimi_k3_1_hf_config

    @property
    def reference_attention_cls(self):
        """None: K3's MLA reference has no indexer, and K3.1 is scored against vLLM traces, not a CPU reference."""
        return None
