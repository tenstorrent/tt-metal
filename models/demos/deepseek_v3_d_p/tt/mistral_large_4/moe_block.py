# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""An ML4 MoE layer on the shared MoE block (MOE_IMPL=block): router, shared expert and routed experts in one call of
ttnn.experimental.moe_block (models/demos/deepseek_v3_d_p/tt/moe_block), on ffn_norm's output as it is.

    x [1, 1, S / 8, H / 4] bf16 TILE -> routed + shared [1, 1, S / 8, H / 4] bf16 TILE

The router is softmax -> top-4 -> renormalize, which equals the block's Softmax score (exp(logits), the top-k weights
their share of the top-k's sum). The routed experts come from this model's expert cache (experts.py: chip (r, c) holds
experts 32c + 4r + slot, [K, N] bfloat4_b), which is TtMoe's column-major placement, so the block's gather reads them
in place of TtMoe's tensorbins. The mesh needs the block's fabric (FABRIC_2D_TORUS_XY, packets of one 6144-wide bf16
row plus trailer) and an L1_SMALL carve-out for its persistent words.
"""

from pathlib import Path

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.mistral_large_4.layout import SP_AXIS
from models.demos.deepseek_v3_d_p.tt.mistral_large_4.experts import cache_complete
from models.demos.deepseek_v3_d_p.tt.mistral_large_4.settings import settings
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn


def _model_config(cfg):
    """The config class moe_impl.moe_block_dims reads, from the checkpoint's Config."""
    inter = int(cfg.raw["moe_intermediate_size"])
    return type(
        "MistralLarge4MoEConfig",
        (),
        dict(
            NUM_ROUTED_EXPERTS=cfg.n_experts,
            NUM_EXPERTS_PER_TOKEN=cfg.top_k,
            EMB_SIZE=cfg.hidden,
            MOE_INTERMEDIATE_SIZE=inter,
            SHARED_EXPERT_INTERMEDIATE_SIZE=inter * int(cfg.raw.get("n_shared_experts", 1)),
            SCORE_FUNC="softmax",
            ROUTE_SCALE=cfg.routed_scale,
            NUM_EXPERT_GROUPS=1,
        ),
    )


class _Adapter:
    """What TtMoEBlockFfn asks of a model's adapter: model_config and the layer's non-routed weights."""

    def __init__(self, cfg, layer_weights):
        self.model_config = _model_config(cfg)
        self._layer_weights = layer_weights  # (layer, keys) -> {key: host tensor}

    def moe_block_nonrouted_weights(self, layer_idx: int, hf_config=None) -> dict:
        w = self._layer_weights(layer_idx, ["gate", "shared_w1", "shared_w3", "shared_w2"])
        gate = w["gate"].float()
        return {
            "router_weight": gate,
            "router_bias": torch.zeros(gate.shape[0], dtype=torch.float32),  # (no score correction bias)
            "gate": w["shared_w1"].float(),
            "up": w["shared_w3"].float(),
            "down": w["shared_w2"].float(),
        }


class TtMoEBlockLayer(TtMoEBlockFfn):
    """One ML4 MoE layer on the MoE block. cache_dir: the layer's complete routed-expert cache (experts.py)."""

    def __init__(self, mesh, cfg, layer: int, layer_weights, cache_dir, checkpoint_id=None):
        assert cache_complete(cache_dir, checkpoint_id), (
            f"MOE_IMPL=block reads layer {layer}'s routed experts from a complete expert cache, not {cache_dir}: "
            "write it with MOE_IMPL=ttnn first"
        )
        self.expert_cache = Path(cache_dir)
        super().__init__(mesh, _Adapter(cfg, layer_weights), layer)

    def _sources(self, experts):
        """flat_gather's sources: per local expert, gate (w1), up (w3), down (w2), [1, 1, in, out] bfloat4_b a chip."""
        srcs = []
        for le in experts:
            for m in ("w1", "w3", "w2"):
                host = ttnn.load_tensor(str(self.expert_cache / f"slot{le}_{m}.tensorbin"))
                assert host.dtype == ttnn.bfloat4_b, f"flat_gather copies bfp4 faces, the cache holds {host.dtype}"
                t = ttnn.to_device(host, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
                srcs.append(ttnn.reshape(t, (1, 1, int(t.shape[-2]), int(t.shape[-1]))))
        return srcs

    def _routed(self, block, sources=None):
        return super()._routed(block, sources=self._sources)

    def __call__(self, x, start: int, end: int, meta=None):
        """The chunk at ``start``, rows at or past ``end`` padding (not routed or computed); with ``meta`` (ChunkMeta,
        the trace-safe path) the block reads start / end on the device every call."""
        if settings.get("MOE_BLOCK_PADDING") == "compute":
            return super().__call__(x)
        if meta is not None:
            return super().__call__(x, actual_isl=end - start, metadata=(meta.slot, meta.start, meta.end))
        if end - start == int(x.shape[-2]) * self.mesh.shape[SP_AXIS]:  # (every row real)
            return super().__call__(x)
        return super().__call__(x, actual_isl=end - start, actual_start=start)


class Passthrough:
    """The router / shared-expert step under MOE_IMPL=block: the block computes them (model.py returns its input)."""
