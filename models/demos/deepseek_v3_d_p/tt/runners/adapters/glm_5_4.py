# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""GLM-5.4 prefill adapter: GLM-5.3 with layers 27-54 (0-indexed 26-53) run twice (``reference/glm_5_4_config.py``).

* GLM-5.4 defaults to BF16. Set GLM54_HF_MODEL to select MXFP8 and its matching cache, or PREFILL_TTNN_CACHE
  to override the cache root. For the legacy benchmark with synthetic gates, point PREFILL_HF_MODEL at GLM-5.3.
* Placement: the runner splits the 106 layer passes (``pipeline_schedule``), not the 78 layers. With four ranks the
  split is G0 = L1-26, G1 = L27-54 pass 1 + gate 1, G2 = L27-54 pass 2 + gate 2 (its own copy of the loop weights,
  read from the same cache files, and of pass 1's KVPE), G3 = L55-78 (+ MTP). A rank holds whole loop passes. G1
  sends G2 the loop handoff (``tt/loop_handoff.py``) after the activation.
* Loop pass 2 uses separate 128-row histories and one shared two-chunk workspace.
* Media (``supports_media``, traced ``supports_traced_media``): the first rank splices image rows from the media
  embedding store over the token embeddings (``TtGlm54Transformer.forward``). The rows are GLM-5.4's vision tower's
  (``glm53_flash/multimodal/media.py``).
* The SC1 and SC4 shared-window trunks can export MLA, index and window caches in pass order.
  Keep the runtime with its cache. Rebuilding it loses window history unless a snapshot
  is restored. A rewind past overwritten rows also requires a snapshot at the new start.
  Packed forwards remain unsupported.
"""

from __future__ import annotations

import json
import os
from functools import cached_property
from itertools import groupby
from pathlib import Path

from loguru import logger

from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config, glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches

# The placements that visit the loop's stages twice (tt/glm54/visits.md), by PREFILL_VISIT_PLAN: the first layers of the
# stages after the first, and each visit's round after its chunk's admission. A chunk is admitted every two rounds, so a
# loop stage alternates between its passes. The return through host memory has one round to arrive.
VISIT_INTERVAL = 2
VISIT_PLANS = {
    "glm54_pp8": dict(cuts=(13, 26, 33, 40, 47, 54, 66), starts=(0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)),
}


class GLM54Adapter(GLM53Adapter):
    # --- identity & runner defaults ---
    name = "glm_5_4"
    model_config = GLM54Config
    # The original performance baseline uses GLM-5.3's reader and cache.
    weight_cache_model = "glm_5_3"
    builds_missing_weight_cache = False
    # The loop runs per chunk: TtGlm54Transformer runs no packed forward.
    supports_packed_forward = False
    supports_packed_forward_trace = False
    supports_packed_forward_d2h_acks = False
    supports_packed_forward_indexer_indices = False
    supports_packed_forward_mtp = False
    supports_media = True
    supports_traced_media = True
    supports_rope_offset = True

    def __init__(self):
        self._release_path = os.environ.get("GLM54_HF_MODEL")
        override = self._release_path or os.environ.get("PREFILL_HF_MODEL")
        config = {}
        if override:
            config_path = Path(override) / "config.json"
            if config_path.is_file():
                config = json.loads(config_path.read_text())
            if config.get("model_type") == "glm_loop":
                self._release_path = override
        elif not os.environ.get("GLM53_HF_MODEL"):
            self._release_path = "/mnt/weka/model-weights/llm/zai-org/GLM-5.4-BF16"
        if self._release_path:
            self.weight_cache_model = self.name
            self.hf_model_default = self._release_path
            self.env_var = "GLM54_HF_MODEL"
            # A release accuracy run supplies its own trace via PREFILL_TRACE_DIR.
            self.prefill_trace_default = ""
            self.test_prefill_trace_default = None
            self.ttnn_cache_env = "TT_GLM54_PREFILL_TTNN_CACHE"
            model = "GLM-5.4-BF16" if config.get("quantization_config") is None else "GLM-5.4"
            self.hf_repo_id = f"zai-org/{model}"
            cache = f"/mnt/weka/model-cache/scratch/zai-org/{model}-Cache/{model}-Cache-prefill"
            self.ttnn_cache_default = os.environ.get(self.ttnn_cache_env, cache)

    @property
    def hf_model_path(self) -> str:
        return self._release_path or super().hf_model_path

    @cached_property
    def _checkpoint(self):
        from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint

        return GLM54Checkpoint(self._release_path)

    def weight_cache_path(self, mesh_shape: tuple, sp_axis: int = 0) -> Path | None:
        if not self._release_path:
            return super().weight_cache_path(mesh_shape, sp_axis)

        cache = self._weight_cache_directory(mesh_shape, sp_axis)
        if cache is None or not (cache / "source.json").is_file():
            raise FileNotFoundError(
                f"No published GLM-5.4 cache at {cache}. Run prepare_glm_5_4_cache with this checkpoint and cache root."
            )
        self._checkpoint.assert_generation(json.loads((cache / "source.json").read_text()))
        return cache

    def moe_block_nonrouted_weights(self, layer_idx: int, hf_config=None) -> dict:
        if self._release_path:
            return self._checkpoint.nonrouted_weights(layer_idx)
        return super().moe_block_nonrouted_weights(layer_idx, hf_config)

    def load_hf_config(self):
        max_seq = int(os.environ.get("PREFILL_MAX_SEQ_LEN", 8192))
        return self.config_builder(max_seq=max_seq)

    def _release_hf_config(self, max_seq: int = 8192):
        import torch

        config = glm_5_4_hf_config(max_seq=max_seq)

        # The release applies parameter-free torch RMSNorm with its opmath dtype's default epsilon.
        text = self._checkpoint.config
        config.loop_gate_eps = torch.finfo(torch.float32).eps
        config.model_type = text["model_type"]
        config.loop_first_layer = text["loop_prelude_layers"]
        config.loop_last_layer = config.loop_first_layer + text["loop_layers"] - 1
        config.loop_count = text["loop_cycles"]
        config.loop_window_size = text["loop_swa_window"]
        config.mrope_section = tuple(text["rope_parameters"]["mrope_section"])
        config.indexer_types = list(text["indexer_types"])
        config.quantization_config = self._checkpoint.quantization_config
        return config

    @property
    def config_builder(self):
        return self._release_hf_config if self._release_path else glm_5_4_hf_config

    def pipeline_schedule(self):
        from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule

        return pass_schedule(self.config_builder())

    def visit_plan(self, name: str):
        from models.demos.common.prefill.runners.visit_plan import owner_visits, streamed
        from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule

        if name not in VISIT_PLANS:
            return None
        placement = VISIT_PLANS[name]
        config = glm_5_4_hf_config()
        plan = owner_visits(pass_schedule(config), config.indexer_types, placement["cuts"])
        return streamed(plan, VISIT_INTERVAL, placement["starts"])

    def validate_migration_placement(self, split: list[tuple[int, int]], layout, mesh_shape: tuple) -> None:
        """Check the whole split on every rank before opening devices or gathering cache addresses."""
        schedule = self.pipeline_schedule()
        # SC4 places the prelude, each whole loop pass and the coda on separate stages.
        sc4 = []
        for _, group in groupby(enumerate(schedule.passes), key=lambda item: item[1][1]):
            positions = list(group)
            sc4.append((positions[0][0], len(positions)))
        if not layout.is_single_host or tuple(mesh_shape) != (8, 4) or split not in ([(0, len(schedule))], sc4):
            raise ValueError("GLM-5.4 migration requires the complete SC1 or SC4 trunk on single-host 8x4 stages")

    def cache_kind(self, config_id: int) -> str:
        return "window" if config_id == 2 else super().cache_kind(config_id)

    def cache_layer_rows(self, config_id: int, num_layers: int) -> dict[int, int]:
        from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import migration_layers

        if config_id not in (0, 1, 2):
            return {}
        layers = migration_layers(self.load_hf_config())
        if num_layers != len(layers.mla) + len(layers.window):
            raise ValueError("GLM-5.4 migration requires the entire trunk")
        return {p: p for p in (layers.mla, layers.index, layers.window)[config_id]}

    def layer_position_range(self, layer_idx: int, real_len: int) -> tuple[int, int]:
        from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule

        config = self.load_hf_config()
        passes = pass_schedule(config).passes
        is_window = layer_idx < len(passes) and passes[layer_idx][1] == 2
        return 0, config.loop_window_size if is_window else real_len

    def layer_split_boundaries(self, num_layers: int) -> set:
        """Rank starts in pass positions: any but inside a loop pass."""
        schedule = self.pipeline_schedule()
        assert num_layers <= len(schedule), f"{num_layers} positions, GLM-5.4 runs {len(schedule)} layer passes"
        return schedule.valid_starts()

    def loop_gate_weights(self, hf_config) -> list:
        if self._release_path:
            import torch

            gates = []
            for cycle in range(hf_config.loop_count):
                prefix = f"loop_region_gate_1_{cycle}"
                gate = self._checkpoint.tensors({"proj_weight": prefix + ".weight", "proj_bias": prefix + ".bias"})
                gate["norm_weight"] = torch.ones_like(gate["proj_weight"][0])
                gates.append(gate)
            return gates

        from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED, synthetic_gates

        return synthetic_gates(hf_config.hidden_size, hf_config.loop_count, seed=GLM54_SYNTHETIC_SEED)

    def _new_runtime(self, *, mesh_device, hf_config, params, runtime_config):
        """TtGlm54Runtime over GLM-5.3's runtime config plus the stage's loop passes and the damp gates."""
        from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime, TtGlm54RuntimeConfig

        config = TtGlm54RuntimeConfig.extend(
            runtime_config,
            loop_passes=params.loop_passes,
            loop_gates=self.loop_gate_weights(hf_config),
            visit_plan=params.visit_plan,
        )
        reader = _open_media_reader(hf_config, params)
        try:
            return TtGlm54Runtime(
                mesh_device=mesh_device,
                hf_config=hf_config,
                state_dict={},
                config=config,
                media_embedding_reader=reader,
            )
        except BaseException:
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    logger.exception("[glm54] closing the media embedding reader after a failed build")
            raise

    def allocate_kv_cache(self, *, mesh_device, hf_config, params) -> MlaKvCaches:
        """GLM-5.3's caches, sized for the stage: a stage running the loop only in passes >= 2 (G2) has no indexer,
        so no index cache; its KVPE cache holds the loop layers' pass-1 KV copy (bank A), never migrated."""
        from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import runs_only_later_loop_passes, stage_config

        if runs_only_later_loop_passes(params.loop_passes):
            assert not (
                params.mtp_levels and params.is_last_rank
            ), "MTP runs after the coda, not on a loop pass-2 stage"
        return super().allocate_kv_cache(
            mesh_device=mesh_device, hf_config=stage_config(hf_config, params.loop_passes), params=params
        )

    def kv_cache_slot_rows(self, hf_config, params) -> tuple[int, bool]:
        """SC1 shares one Bank A across both passes. Check its alignment at export.
        A pass-2-only stage never publishes its local Bank A copy.
        """
        from models.demos.deepseek_v3_d_p.tt.glm54.transformer import stage_pass2_layers

        if not stage_pass2_layers(hf_config, params.first_layer_idx, params.num_layers, params.loop_passes):
            return super().kv_cache_slot_rows(hf_config, params)
        return params.max_seq_len, False


def _open_media_reader(hf_config, params):
    """The first rank's media embedding reader, or None when this run takes no media: with PREFILL_MEDIA_MAX_REFS > 0
    on the first rank, the Mooncake reader when PREFILL_MEDIA_STORE_MASTER is set, else the stub reader with
    PREFILL_MEDIA_STUB_EMBEDDINGS=1, else refuse (as KimiK3Adapter's)."""
    if not (params.is_first_rank and params.media_max_refs):
        return None
    from models.common.multimedia_store.config import MediaEmbeddingStoreConfig

    media_store_config = MediaEmbeddingStoreConfig.from_env()
    if media_store_config is not None:  # imports Mooncake only when the store is on
        from models.common.multimedia_store.mooncake_store import MooncakeEmbeddingReader

        return MooncakeEmbeddingReader.open(media_store_config)
    if os.environ.get("PREFILL_MEDIA_STUB_EMBEDDINGS") == "1":
        from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader
        from models.demos.glm53_flash.multimodal import format as media_format

        return StubEmbeddingReader(media_format, hf_config.hidden_size, token_grid=True)
    raise ValueError(
        "PREFILL_MEDIA_MAX_REFS > 0 needs the media embedding store (PREFILL_MEDIA_STORE_MASTER) "
        "or PREFILL_MEDIA_STUB_EMBEDDINGS=1"
    )
