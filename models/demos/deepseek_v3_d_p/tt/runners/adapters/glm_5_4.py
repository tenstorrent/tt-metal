# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""GLM-5.4 prefill adapter: GLM-5.3 with layers 27-54 (0-indexed 26-53) run twice (``reference/glm_5_4_config.py``).

* Weights: set GLM54_HF_MODEL to the released MXFP8 checkpoint (or point PREFILL_HF_MODEL at it) to load the
  published loop gates and GLM-5.4 prefill cache. With the legacy GLM-5.3 checkpoint, performance runs still use
  its TTNN cache and the seeded synthetic gates. Both caches are prepared offline.
* Placement: the runner splits the 106 layer passes (``pipeline_schedule``), not the 78 layers. With four ranks the
  split is G0 = L1-26, G1 = L27-54 pass 1 + gate 1, G2 = L27-54 pass 2 + gate 2 (its own copy of the loop weights,
  read from the same cache files, and of pass 1's KVPE), G3 = L55-78 (+ MTP). A rank holds whole loop passes. G1
  sends G2 the loop handoff (``tt/loop_handoff.py``) after the activation.
* Loop pass 2 uses separate 128-row histories and one shared two-chunk workspace.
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

from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config, glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches


class GLM54Adapter(GLM53Adapter):
    # --- identity & runner defaults ---
    name = "glm_5_4"
    model_config = GLM54Config
    # The original performance baseline uses GLM-5.3's reader and cache.
    weight_cache_model = "glm_5_3"
    builds_missing_weight_cache = False
    # GLM-5.3's budget plus the damp gate's two collectives (its norm's stats all_gather and its own all_gather of the
    # normed input), each an all_gather multicast program at two 16 B/bank semaphores; both gates share the programs.
    # On the MoE block, one runtime holding every GLM-5.4 layer role (dense, MoE block, both gates, pass 2) compiles
    # and runs in it on one 8x4 mesh (test_glm54_stack_free_running_on_device, 2026-12-09).
    l1_small_size = GLM53Adapter.l1_small_size + 2 * 2 * 16
    # The loop runs per chunk: TtGlm54Transformer runs no packed forward.
    supports_packed_forward = False
    supports_packed_forward_trace = False
    supports_packed_forward_d2h_acks = False
    supports_packed_forward_indexer_indices = False
    supports_packed_forward_mtp = False

    def __init__(self):
        # GLM-5.3 remains the explicit synthetic-weight baseline for the existing benchmark.
        self._release_path = os.environ.get("GLM54_HF_MODEL")
        generic_path = os.environ.get("PREFILL_HF_MODEL")
        if not self._release_path and generic_path:
            config = Path(generic_path) / "config.json"
            if config.is_file() and json.loads(config.read_text()).get("model_type") == "glm_loop":
                self._release_path = generic_path
        if self._release_path:
            self.weight_cache_model = self.name
            self.hf_model_default = self._release_path
            self.env_var = "GLM54_HF_MODEL"
            # A release accuracy run supplies its own trace via PREFILL_TRACE_DIR.
            self.prefill_trace_default = ""
            self.test_prefill_trace_default = None
            self.hf_repo_id = "zai-org/GLM-5.4"
            self.ttnn_cache_env = "TT_GLM54_PREFILL_TTNN_CACHE"
            self.ttnn_cache_default = os.environ.get(
                self.ttnn_cache_env, "/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-Cache/GLM-5.4-Cache-prefill"
            )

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
        config.indexer_types = list(text["indexer_types"])
        config.quantization_config = self._checkpoint.quantization_config
        return config

    @property
    def config_builder(self):
        return self._release_hf_config if self._release_path else glm_5_4_hf_config

    def pipeline_schedule(self):
        from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule

        return pass_schedule(self.config_builder())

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
        return 0, config.loop_window_size if pass_schedule(config).passes[layer_idx][1] == 2 else real_len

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
            runtime_config, loop_passes=params.loop_passes, loop_gates=self.loop_gate_weights(hf_config)
        )
        return TtGlm54Runtime(mesh_device=mesh_device, hf_config=hf_config, state_dict={}, config=config)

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
