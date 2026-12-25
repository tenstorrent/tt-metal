# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Local queries over a replicated sliding window on one 8 by 4 Galaxy."""

import ttnn

from .output import TtV41Output
from .projection import projection_compute_config
from .query import TtV41Query
from .slot_storage import history_shard


class Window:
    """One ring per slot per layer, with space for one pulled-back chunk.

    Input is a validated single-user record. The runner must never resume
    further than one chunk behind the previous end without replaying the prefix.
    Only the two local layers need indices here. Compressed layers already
    include the same window prefix in their selected pair indices.
    """

    def __init__(self, storage, layer):
        self.cache = storage.ring(layer)
        self.transfer = storage.window_transfer
        self.indices = None
        if layer < 2:
            self.indices = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 160, 128]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, storage.mesh, ttnn.DRAM_MEMORY_CONFIG
            )

    def __call__(self, kv, metadata):
        # The row-major RoPE producer can feed the gather directly.
        use_direct = (
            tuple(metadata.shape) == (1, 1, 1, 3)
            and tuple(kv.shape) == (1, 1, 160, 512)
            and kv.layout == ttnn.ROW_MAJOR_LAYOUT
            and kv.dtype == ttnn.bfloat16
            and kv.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        )
        if use_direct:
            self.transfer.land(kv, metadata, self.cache, self.indices)
        else:
            values = self.transfer.gather(ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT))
            ttnn.experimental.deepseek_prefill.update_flash_window(metadata, values, self.cache, self.indices)
        return self.cache, self.indices


class DispatchedWindow:
    def __init__(self, storage, layer):
        self.transfer = storage.window_dispatch
        self.cache = self.transfer.ring
        self.shard = history_shard(storage.mesh, storage.slots, self.transfer.LOCAL_ROWS, 512, ttnn.bfloat16)
        self.indices = None
        if layer < 2:
            self.indices = ttnn.empty(
                (1, 1, 160, 128),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=storage.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

    def __call__(self, kv, metadata, plan=None):
        if plan is None:
            plan = self.transfer.plan(metadata)
        self.transfer.land(kv, metadata, self.shard, self.indices, plan)
        return self.cache, self.indices


class FlashAttention:
    """Flash sliding and compressed attention. All 64 heads run on each chip."""

    def __init__(self, mesh, checkpoint, layer, storage, *, pairs=None, owner=False):
        self.pairs, self.owner = pairs, owner
        if (layer >= 2) != (pairs is not None) or (owner and pairs is None):
            raise ValueError("Subsequent Flash blocks require compressed attention")
        prefix = f"layers.{layer}."
        names = [
            "attn.attn_sink",
            *(f"attn.{key}.weight" for key in ("wq_a", "q_norm", "wq_b", "wkv", "kv_norm", "wo_a", "wo_b")),
        ]
        state = checkpoint.load(*(prefix + k for k in names))
        sink, a, q_norm, b, wkv, kv_norm, wo_a, wo_b = [state[prefix + k] for k in names]
        eps = 1e-20
        self.query = TtV41Query(
            mesh, wq_a=a, q_norm=q_norm, wq_b=b, wkv=wkv, kv_norm=kv_norm, norm_eps=eps, index_owner=owner
        )
        self.output = TtV41Output(mesh, wo_a=wo_a, wo_b=wo_b, o_groups=8, local_rows=160)
        self.sdpa_compute = projection_compute_config(ttnn.MathFidelity.HiFi2)
        self.grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))})
        self.window = DispatchedWindow(storage, layer)
        self.sink = ttnn.from_torch(
            sink.float().reshape(1, 1, 1, -1),
            dtype=ttnn.bfloat16,
            device=mesh,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )

    def __call__(self, norm, rope, metadata, *, angles=None, positions=None, window_plan=None):
        latent, q, kv = self.query(norm, rope, row_major_output=True)
        table, indices = self.window(kv, metadata, window_plan)
        if self.owner:
            self.pairs.update(norm, latent, rope, metadata, angles, positions)
        options = dict(
            kv_format=(
                ttnn.transformer.SparseKVFormat.BF16 if self.pairs is None else ttnn.transformer.SparseKVFormat.ROW_BFP4
            ),
            scale=1.0,
            sub_core_grids=self.grid,
            k_chunk_size=128,
            attention_sink=self.sink,
            compute_kernel_config=self.sdpa_compute,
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
                stage_history=True,
                **options,
            )
        return self.output(result, rope)
