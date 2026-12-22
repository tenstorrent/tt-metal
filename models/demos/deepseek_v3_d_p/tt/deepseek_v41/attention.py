# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Local queries over a replicated sliding window on one 8 by 4 Galaxy."""

import ttnn

from .norm import TtLocalRmsNorm
from .output import TtV41Output
from .query import TtV41Query
from .window_kv import TtV41WindowKV


class Window:
    """One ring per slot per layer, with space for one pulled-back chunk.

    Input is a validated single-user record. The runner must never resume
    further than one chunk behind the previous end without replaying the prefix.
    Only the two local layers need indices here. Compressed layers already
    include the same window prefix in their selected pair indices.
    """

    def __init__(self, storage, layer):
        self.cache = storage.ring(layer)
        self.indices = None
        if layer < 2:
            self.indices = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 160, 128]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, storage.mesh, ttnn.DRAM_MEMORY_CONFIG
            )

    def __call__(self, kv, metadata):
        # The column varies fastest in the logical token numbering.
        row = ttnn.all_gather(kv, dim=2, cluster_axis=1)
        gathered = ttnn.all_gather(row, dim=2, cluster_axis=0)
        values = ttnn.to_layout(gathered, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.experimental.deepseek_prefill.update_flash_window(metadata, values, self.cache, self.indices)
        return self.cache, self.indices


class FlashAttention:
    """Flash sliding and compressed attention. All 64 heads run on each chip."""

    def __init__(self, mesh, checkpoint, layer, storage, *, pairs=None, owner=False):
        self.pairs, self.owner = pairs, owner
        if (layer >= 2) != (pairs is not None) or (owner and pairs is None):
            raise ValueError("Subsequent Flash blocks require compressed attention")
        prefix = f"layers.{layer}."
        names = [
            "attn_norm.weight",
            "attn.attn_sink",
            *(f"attn.{key}.weight" for key in ("wq_a", "q_norm", "wq_b", "wkv", "kv_norm", "wo_a", "wo_b")),
        ]
        state = checkpoint.load(*(prefix + k for k in names))
        norm, sink, a, q_norm, b, wkv, kv_norm, wo_a, wo_b = [state[prefix + k] for k in names]
        eps = 1e-20
        self.norm = TtLocalRmsNorm(mesh, weight=norm.bfloat16(), norm_eps=eps)
        self.query = TtV41Query(mesh, wq_a=a, q_norm=q_norm, wq_b=b, norm_eps=eps)
        self.kv = TtV41WindowKV(mesh, wkv=wkv, kv_norm=kv_norm, norm_eps=eps)
        self.output = TtV41Output(mesh, wo_a=wo_a, wo_b=wo_b, o_groups=8)
        self.window = Window(storage, layer)
        self.scale = 512**-0.5
        self.sink = ttnn.from_torch(
            sink.float().reshape(1, 1, 1, -1) / self.scale,
            dtype=ttnn.bfloat16,
            device=mesh,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )

    def __call__(self, x, rope, metadata, *, angles=None, positions=None):
        norm = self.norm(ttnn.typecast(x, ttnn.bfloat16))
        return self.normalized(norm, rope, metadata, angles=angles, positions=positions)

    def normalized(self, norm, rope, metadata, *, angles=None, positions=None):
        latent, q = self.query(norm, rope)
        kv = self.kv(norm, rope)
        table, indices = self.window(kv, metadata)
        if self.owner:
            self.pairs.update(norm, latent, rope, metadata, angles, positions)
        q = ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT)
        options = dict(
            kv_format=(
                ttnn.transformer.SparseKVFormat.BF16 if self.pairs is None else ttnn.transformer.SparseKVFormat.ROW_BFP4
            ),
            scale=self.scale,
            k_chunk_size=128,
            attention_sink=self.sink,
            compute_kernel_config=self.query.compute,
        )
        if self.pairs is None:
            result = ttnn.transformer.sparse_sdpa(q, table, indices, 512, **options)
        else:
            # Selected history IDs start after all slots of the window ring.
            result = ttnn.transformer.sparse_sdpa_two_source(
                q,
                table,
                self.pairs.history.active_kv,
                self.pairs.selected,
                512,
                # Compact dispatch groups repeated picks into reusable blocks.
                stage_history=self.pairs.history.scratch.dispatching,
                **options,
            )
        return self.output(ttnn.to_layout(result, ttnn.TILE_LAYOUT), rope)
