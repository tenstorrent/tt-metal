# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""GLM-5.4 prefill adapter: GLM-5.3 with layers 27-54 (0-indexed 26-53) run twice (``reference/glm_5_4_config.py``).

* GLM-5.4 defaults to the BF16 release and its shared cache. Set GLM54_HF_MODEL (or PREFILL_HF_MODEL) to
  select another checkpoint. MXFP8 uses its own shared cache. Set PREFILL_TTNN_CACHE to override the cache
  root. An explicit GLM-5.3 checkpoint uses the legacy benchmark with seeded synthetic gates.
* Placement: the runner splits the 106 layer passes (``pipeline_schedule``), not the 78 layers. With four ranks the
  split is G0 = L1-26, G1 = L27-54 pass 1 + gate 1, G2 = L27-54 pass 2 + gate 2 (its own copy of the loop weights,
  read from the same cache files, and of pass 1's KVPE), G3 = L55-78 (+ MTP). A rank holds whole loop passes. G1
  sends G2 the loop handoff (``tt/loop_handoff.py``) after the activation.
* Caches: a stage running loop pass 2 (one rank, or G2) keeps pass 2's window in a ring past each slot's pass-1
  positions (``kv_cache_slot_rows``, ``tt.mla.two_bank``).
* Not supported yet: a packed forward (the loop runs per chunk) and KV migration (the decode handoff of a looped model
  is deferred, Q2.3; ``prefill_runner`` builds no chunk table for a looped model).
"""

from __future__ import annotations

import json
import os
from functools import cached_property
from pathlib import Path

from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config, glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches

BF16_CHECKPOINT = "/mnt/weka/model-weights/llm/zai-org/GLM-5.4-BF16"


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
        # Explicit GLM-5.3 benchmarks keep the inherited reader and cache.
        self._release_path = os.environ.get("GLM54_HF_MODEL")
        override = self._release_path or os.environ.get("PREFILL_HF_MODEL")
        config = {}
        if override:
            path = Path(override) / "config.json"
            if path.is_file():
                config = json.loads(path.read_text())
                if config.get("model_type") == "glm_loop":
                    self._release_path = override
        elif not os.environ.get("GLM53_HF_MODEL"):
            self._release_path = BF16_CHECKPOINT
        if self._release_path:
            self.weight_cache_model = self.name
            self.hf_model_default = self._release_path
            self.env_var = "GLM54_HF_MODEL"
            # A release accuracy run supplies its own trace via PREFILL_TRACE_DIR.
            self.prefill_trace_default = ""
            self.test_prefill_trace_default = None
            self.ttnn_cache_env = "TT_GLM54_PREFILL_TTNN_CACHE"
            if config.get("quantization_config") is None:
                self.hf_repo_id = "zai-org/GLM-5.4-BF16"
                cache = "/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-BF16-Cache/GLM-5.4-BF16-Cache-prefill"
            else:
                self.hf_repo_id = "zai-org/GLM-5.4"
                cache = "/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-Cache/GLM-5.4-Cache-prefill"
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
        config.indexer_types = list(text["indexer_types"])
        config.quantization_config = self._checkpoint.quantization_config
        return config

    @property
    def config_builder(self):
        return self._release_hf_config if self._release_path else glm_5_4_hf_config

    def pipeline_schedule(self):
        from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule

        return pass_schedule(self.config_builder())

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
        """The stage's slot length as its blocks address it (``stage_kv_cache_seq_len``, the model's own function): a
        stage that runs a loop layer in pass 2 (one rank, or G2) keeps pass 2's window in a ring past each slot's
        pass-1 positions (tt.mla.two_bank). Such a cache is never migrated (prefill_runner builds no chunk table for a
        looped model), so its slots need no bank alignment; any other stage's are GLM-5.3's."""
        from models.demos.deepseek_v3_d_p.tt.glm54.transformer import stage_kv_cache_seq_len

        rows = stage_kv_cache_seq_len(
            hf_config,
            params.first_layer_idx,
            params.num_layers,
            params.loop_passes,
            params.max_seq_len,
            params.chunk_size,
        )
        if rows == params.max_seq_len:
            return super().kv_cache_slot_rows(hf_config, params)
        return rows, False
