# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""``MiniMaxM4PrefillAdapter``: the MiniMax-M4 plug-in for the model-agnostic prefill runner.

Glue only (see models/demos/common/prefill/docs/ADDING_A_PREFILL_MODEL.md): where the config and weights come from,
how the caches are allocated (tt/chunked.py) and how the runtime is built (tt/runtime.py).

M4 has no public weights. The model is built from the shared synthetic contract (m4ref, seed M4_SEED, default 51),
the same weights decode uses, with the routed experts served from the node-local expert bank
(tt/expert_bank.py). The config is the in-tree configs/MiniMax-M4/config.json (PREFILL_HF_MODEL / M4_CONFIG override).
M4_WEIGHTS=real (or HF_MODEL) selects the real checkpoint through reference/weights_source.py (the weights seam).

Import-safety: the device / reference stack is imported lazily inside the methods.

Env:
  M4_CONFIG / PREFILL_HF_MODEL  config.json (file or its dir)
  M4_SEED                       synthetic weight seed (default 51)
  PREFILL_TTNN_CACHE            tilized weight cache root (default node-local /tmp/handrews-m4-prefill/wcache)
  EXPERT_DTYPE                  bf4 (default) | bf8 routed experts
  M4_LATENT_DTYPE               fp8 (default) | bf16 latent cache
  M4_EXPERT_BANK                1 (default): routed experts from the node-local expert bank (built if missing, ~84 GB
                                per MoE layer) | 0: drawn on demand from m4ref (very slow: > 45 min per MoE layer)
  M4_EXPERT_BANK_ROOT           bank directory (default node-local /tmp/handrews-m4-prefill/expert_bank). Prebuild it
                                before the runner opens the mesh: python -m models.demos.minimax_m4.tt.expert_bank
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from models.demos.common.prefill.adapter import PrefillModelAdapter, PrefillRunParams

# In-tree config (models/demos/minimax_m4/configs/MiniMax-M4). RELEASE-DAY: the checkpoint dir via PREFILL_HF_MODEL.
DEFAULT_CONFIG = str(Path(__file__).resolve().parents[3] / "configs" / "MiniMax-M4" / "config.json")
DEFAULT_CACHE = "/tmp/handrews-m4-prefill/wcache"
# Bump when the on-device weight values change for the same source weights (folds, dtypes, layouts), so a cache
# written by older code is never reused. w2 (2026-12-14): shared expert bfp8 (was bf16), decode's shared folds.
WEIGHT_LAYOUT_VERSION = "w2"


def weight_cache_key(sp: int, tp: int) -> str:
    """Cache directory name: the weights' identity + the layout version + the mesh shape. Real / checkpoint mode
    keys on the checkpoint directory name and keymap format version (HF_MODEL); synthetic on the seed."""
    from models.demos.minimax_m4.reference.weights_source import REAL, real_weights_path, weights_mode

    if weights_mode() == REAL:
        from models.demos.minimax_m4.reference.m4ref.keymap_dequant import FORMAT_VERSION

        src = f"{real_weights_path().name}_fv{FORMAT_VERSION}"
    else:
        src = f"seed{os.environ.get('M4_SEED', '51')}"
    return f"minimax_m4_{src}_{WEIGHT_LAYOUT_VERSION}_{sp}x{tp}"


# DeepSeek MoE fabric payload: the same profile the M4 layer / ring tests open the mesh with.
_FABRIC_PAYLOAD = None


def _config_path() -> str:
    p = os.environ.get("M4_CONFIG") or os.environ.get("PREFILL_HF_MODEL") or DEFAULT_CONFIG
    return str(Path(p) / "config.json") if Path(p).is_dir() else p


def _m4config():
    from models.demos.minimax_m4.reference.m4ref import M4Config

    return M4Config.load(_config_path())


def model_dims() -> SimpleNamespace:
    import json

    raw = json.load(open(_config_path()))
    raw = raw.get("text_config", raw)
    return SimpleNamespace(
        EMB_SIZE=raw["hidden_size"],
        FABRIC_PAYLOAD_SIZE=raw["hidden_size"],
        NUM_LAYERS=raw["num_hidden_layers"],
        LOOKAHEAD=raw.get("sparse_attention_config", raw).get("sparse_index_lookahead", 2),
        VOCAB_SIZE=raw["vocab_size"],
    )


class MiniMaxM4PrefillAdapter(PrefillModelAdapter):
    name = "minimax_m4"
    model_config = None  # set in __init__ (reads the config file; kept off the import path)
    hf_model_default = DEFAULT_CONFIG
    ttnn_cache_default = DEFAULT_CACHE
    prefill_trace_default = ""  # no golden trace: synthetic weights, checks run against m4ref
    default_gate_mode = "DEVICE_FP32"
    # The D2D activation is the full hidden on every chip of the (SP, 1) stage.
    pipeline_activation_emb_tp_sharded = False
    supports_packed_forward = False

    def __init__(self):
        super().__init__()
        self.model_config = model_dims()

    def fabric_payload_size(self) -> int:
        from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
        from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload

        return moe_fabric_payload(DeepSeekV3Config)

    def pipeline_activation_planes(self, boundary_layer_idx: int) -> int:
        """Layer l's index query reads layer (l-2)'s pre-FFN rows, so a boundary before b also carries the pre-FFN of
        max(0, b-2) .. b-1 (runtime.activation_planes; kept import-light here)."""
        return 1 + min(boundary_layer_idx, self.model_config.LOOKAHEAD)

    def load_hf_config(self):
        """M4Config as an HF-like namespace (the runner sets max_seq_len on it)."""
        cfg = _m4config()
        return SimpleNamespace(
            m4=cfg,
            hidden_size=cfg.hidden,
            num_hidden_layers=self.model_config.NUM_LAYERS,
            vocab_size=cfg.vocab,
            head_dim=cfg.head_dim,
        )

    def weight_cache_path(self, mesh_shape: tuple, sp_axis: int = 0) -> Optional[Path]:
        if sp_axis != 0:
            raise ValueError("MiniMax-M4 prefill runs SP on mesh axis 0 only")
        sp, tp = mesh_shape
        root = Path(os.environ.get("PREFILL_TTNN_CACHE") or self.ttnn_cache_default)
        path = root / weight_cache_key(sp, tp)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _runtime_config(self, params: PrefillRunParams):
        import ttnn
        from models.demos.minimax_m4.tt.runtime import M4RuntimeConfig

        latent = {"fp8": ttnn.fp8_e4m3, "bf16": ttnn.bfloat16}[os.environ.get("M4_LATENT_DTYPE", "fp8")]
        return M4RuntimeConfig(
            num_layers=params.num_layers,
            first_layer_idx=params.first_layer_idx,
            is_first_rank=params.is_first_rank,
            is_last_rank=params.is_last_rank,
            chunk_size=params.chunk_size,
            max_seq_len=params.max_seq_len,
            num_users=params.num_users,
            mesh_shape=tuple(params.mesh_shape),
            sp_axis=params.sp_axis,
            tp_axis=params.tp_axis,
            num_links=params.num_links,
            use_trace=params.use_trace,
            forward_chunks=params.forward_chunks,
            latent_dtype=latent,
        )

    def allocate_kv_cache(self, *, mesh_device, hf_config, params: PrefillRunParams):
        from models.demos.minimax_m4.tt.runtime import allocate_runtime_caches

        return allocate_runtime_caches(mesh_device, hf_config.m4, self._runtime_config(params))

    def read_slot_kv_and_check_pcc(self, table, device_map, slot_id, real_len, trace_dir):
        """Producer KV check through the chunk table vs m4ref goldens (runners/kv_validation.py)."""
        from models.demos.minimax_m4.tt.runners.kv_validation import read_slot_kv_and_check_pcc

        return read_slot_kv_and_check_pcc(table, device_map, slot_id, real_len, trace_dir)

    def build_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams):
        import ttnn
        from models.demos.minimax_m4.tt.expert_bank import BankedSyntheticM4Weights
        from models.demos.minimax_m4.tt.runtime import TtM4PrefillRuntime

        cfg = hf_config.m4
        seed = int(os.environ.get("M4_SEED", "51"))
        layers = range(params.first_layer_idx, params.first_layer_idx + params.num_layers)
        from models.demos.minimax_m4.reference.weights_source import REAL, load_weights, weights_mode

        if weights_mode() == REAL:  # the weights seam (RealM4Weights; release day)
            weights = load_weights(cfg)
        elif os.environ.get("M4_EXPERT_BANK", "1") == "1":
            # Node-local bank (~84 GB per MoE layer, built once, in parallel): fast, needs the disk.
            root = os.environ.get("M4_EXPERT_BANK_ROOT")  # e.g. /dev/shm/... on a node whose /tmp is too small
            kw = {"root": root} if root else {}
            # M4_EXPERT_BANK_STREAM=1: an external per-host builder (expert_bank --stream) owns the bank; ranks open
            # each layer lazily (waiting on .done) and release it once the layer's wcache is written.
            kw["stream"] = os.environ.get("M4_EXPERT_BANK_STREAM", "0") == "1"
            weights = BankedSyntheticM4Weights(cfg, seed=seed, layers=list(layers), **kw)
        else:  # experts drawn on demand from m4ref (slower build; for nodes without room for the bank)
            from models.demos.minimax_m4.reference.m4ref import SyntheticM4Weights

            weights = SyntheticM4Weights(cfg, seed)
        expert = ttnn.bfloat4_b if os.environ.get("EXPERT_DTYPE", "bf4") == "bf4" else ttnn.bfloat8_b
        return TtM4PrefillRuntime(
            mesh_device,
            cfg,
            weights,
            self._runtime_config(params),
            weight_cache_path=params.weight_cache_path,
            expert_weight_dtype=expert,
        )
