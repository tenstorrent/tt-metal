# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``Qwen3VLPrefillAdapter``: Qwen3-VL-8B as a tt-d-gen prefill runner model.

Plugs into ``models/demos/common/prefill/runners/prefill_runner.py`` (``PREFILL_MODEL=qwen3_vl_8b``, manifest
``manifests/qwen3_vl_8b.json``) on one (1, 4) column. The adapter is a factory + descriptor; the runtime
(``runtime.py``) runs chunks; ``kv_table.py`` defines the published caches (16 K / V configs + the slot record).

Env: ``PREFILL_HF_MODEL`` / ``HF_MODEL`` (checkpoint dir), ``TT_CACHE_PATH`` (weight cache root, as ``ModelArgs`` reads
it), ``QWEN3_VL_PREFILL_PRECISION`` (accuracy | performance, default accuracy), ``QWEN3_VL_PREFILL_WARM`` (prefill
lengths compiled at start-up, comma-separated), ``PREFILL_MEDIA_STORE_*`` (the media embedding store the media service
writes image values into; ``models.common.multimedia_store.config``; unset: text only).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from models.demos.common.prefill.adapter import PrefillModelAdapter, PrefillRunParams


def _model_path() -> str:
    path = os.environ.get("PREFILL_HF_MODEL") or os.environ.get("HF_MODEL")
    if not path:
        raise RuntimeError("qwen3_vl_8b prefill: set PREFILL_HF_MODEL (or HF_MODEL) to the checkpoint directory")
    return path


class Qwen3VLPrefillAdapter(PrefillModelAdapter):
    name = "qwen3_vl_8b"
    model_config = SimpleNamespace(NUM_LAYERS=36, EMB_SIZE=4096, FABRIC_PAYLOAD_SIZE=4096, NUM_KEY_VALUE_HEADS=8)
    hf_model_default = ""
    ttnn_cache_default = ""
    prefill_trace_default = ""
    default_gate_mode = "DEVICE_FP32"  # unused (dense)
    supports_pretrained = False
    supports_media = True
    media_reader = None  # injected by tests; else opened from PREFILL_MEDIA_STORE_* in build_runtime

    @property
    def hf_model_path(self) -> str:
        return _model_path()

    def load_hf_config(self):
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(_model_path())
        return getattr(cfg, "text_config", cfg)

    def weight_cache_path(self, mesh_shape: tuple, sp_axis: int = 0) -> Optional[Path]:
        if sp_axis != 0:
            raise ValueError(f"qwen3_vl_8b prefill runs SP=1 on one (1, 4) column; sp_axis {sp_axis} is not supported")
        root = os.environ.get("TT_CACHE_PATH")
        return Path(root) if root else None

    def cache_kind(self, config_id: int) -> str:
        from models.demos.qwen3_vl.tt.runners.kv_table import cache_kind

        return cache_kind(config_id)

    def allocate_kv_cache(self, *, mesh_device, hf_config, params: PrefillRunParams):
        from models.demos.qwen3_vl.tt.runners import kv_table

        assert params.is_first_rank and params.is_last_rank, "the Qwen3-VL prefill is one rank (one (1, 4) column)"
        n_kv = int(getattr(hf_config, "num_key_value_heads", 8))
        tp = int(params.mesh_shape[1])
        assert tuple(params.mesh_shape) == (1, kv_table.TP) and n_kv == kv_table.NUM_KV_HEADS, (params.mesh_shape, n_kv)
        return kv_table.allocate(
            mesh_device,
            num_layers=int(getattr(hf_config, "num_hidden_layers", self.model_config.NUM_LAYERS)),
            num_users=params.num_users,
            max_seq_len=params.max_seq_len,
            head_dim=int(getattr(hf_config, "head_dim", 128)),
            kv_heads_per_chip=n_kv // tp,
        )

    def build_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams):
        from loguru import logger

        from models.demos.qwen3_vl.tt.prefill import Qwen3VLPrefill
        from models.demos.qwen3_vl.tt.runners.runtime import (
            RuntimeConfig,
            TtQwen3VLPrefillRuntime,
            warm_lengths_from_env,
        )

        assert params.chunk_size == params.max_seq_len, "one chunk per request (chunk_size == max_seq_len)"
        os.environ["HF_MODEL"] = _model_path()  # ModelArgs reads the checkpoint from HF_MODEL
        prefill = Qwen3VLPrefill(
            mesh_device,
            max_seq_len=params.max_seq_len,
            precision=os.environ.get("QWEN3_VL_PREFILL_PRECISION", "accuracy"),
            log=logger.info,
        )
        rc = RuntimeConfig(
            chunk_size=params.chunk_size,
            max_seq_len=params.max_seq_len,
            num_users=params.num_users,
            num_layers=int(getattr(hf_config, "num_hidden_layers", self.model_config.NUM_LAYERS)),
        )
        reader = self.media_reader
        if reader is None:
            from models.common.multimedia_store.config import MediaEmbeddingStoreConfig

            store = MediaEmbeddingStoreConfig.from_env()
            if store is not None:
                from models.common.multimedia_store.mooncake_store import MooncakeEmbeddingReader

                reader = self.media_reader = MooncakeEmbeddingReader.open(store)
        return TtQwen3VLPrefillRuntime(
            mesh_device=mesh_device,
            prefill=prefill,
            config=rc,
            warm_lengths=warm_lengths_from_env(),
            media_reader=reader,
        )
