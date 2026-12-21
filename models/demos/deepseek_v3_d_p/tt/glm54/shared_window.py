# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 pass-2 storage. One serial writer per stage. The transformer owns
the history for its bound KV cache for the lifetime of that runtime. A nonzero
start requires history ending at that exact position. To rewind after the
window has wrapped, restore the corresponding prefix snapshot first.
No migration consumer may read an entry concurrently with an update.

Consecutive pass-2 layers share one SAVE_RESTORE transfer. On a 12x10 grid
it runs alongside SDPA, before any bank A pre-send.
"""

from dataclasses import dataclass

import ttnn
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_mla_kv_cache


@dataclass(frozen=True)
class WindowLayout:
    slots: int
    layers: int
    chunk: int
    chips: int = 32
    window: int = 128

    def __post_init__(self):
        if self.slots < 1 or self.layers < 1 or self.chips not in (16, 32) or self.window != 128:
            raise ValueError(f"Unsupported history geometry {self}")
        if self.chunk % (32 * self.chips) or self.chunk < self.window * self.chips:
            raise ValueError("Expected whole 32-row stripes at least as long as the history")

    @property
    def slot_stride(self) -> int:
        """Physical entries per slot. KVM slot copies require the same owner chip at both ends."""
        return -(-self.layers // self.chips) * self.chips

    @property
    def history_rows(self) -> int:
        return self.slots * (self.slot_stride // self.chips) * self.window

    def entry(self, slot, layer):
        if not (0 <= slot < self.slots and 0 <= layer < self.layers):
            raise IndexError((slot, layer))
        local, owner = divmod(slot * self.slot_stride + layer, self.chips)
        return owner, local * self.window


class SharedWindow:
    """Stage-owned history and mesh-owned serial workspace, initialized before capture."""

    def __init__(self, mla):
        config, mesh = mla.config, mla.mesh_device
        self.layout = layout = WindowLayout(
            mla.slot_num,
            config.loop_last_layer - config.loop_first_layer + 1,
            mla.active_seq_len,
            mesh.get_num_devices(),
            config.loop_window_size,
        )
        self.sp_axis = mla.sp_axis
        if mla.tp_shard_kv_axis is None:
            raise ValueError("Shared window requires TP-deduplicated KV")

        def allocate(rows):
            return init_mla_kv_cache(
                cache_format=mla.sparse_kv_cache_format,
                hf_config=config,
                mesh_device=mesh,
                seq_len=rows,
                mesh_shape=list(mesh.shape),
                sp_axis=self.sp_axis,
                num_kvpe_cache_layers=1,
                num_users=1,
                tp_axis=mla.tp_shard_kv_axis,
            ).storage

        self.history = allocate(layout.history_rows * layout.chips)
        key = ("glm54_workspace", self.sp_axis, layout.chunk, self.history.dtype, self.history.shape[-1])
        self.workspace = mla.tt_ccl.get_layer_shared(key, lambda: allocate(2 * layout.chunk))
        self.semaphore = mla.tt_ccl.get_window_history_semaphore()

        grid = mesh.compute_with_storage_grid_size()
        self.overlap = (grid.x, grid.y) == (12, 10)

    def save(self, metadata, layer: int, prepare_next: bool) -> None:
        mode = ttnn.experimental.WindowTransfer
        self.transfer(metadata, layer, mode.SAVE_RESTORE if prepare_next else mode.SAVE)

    def transfer(self, metadata, layer, mode):
        # The kernel uses layers as the slot stride. Never address a padding entry.
        next_layer = layer + int(mode == ttnn.experimental.WindowTransfer.SAVE_RESTORE)
        if layer < 0 or next_layer >= self.layout.layers:
            raise IndexError(next_layer)
        ttnn.experimental.transfer_sliding_window_kv_cache(
            self.workspace,
            self.history,
            *metadata[:3],
            mode=mode,
            layer=layer,
            layers=self.layout.slot_stride,
            slots=self.layout.slots,
            sp_axis=self.sp_axis,
            semaphore=self.semaphore,
        )

    def write(self, values, metadata, tp_axis):
        latent, rope = values if isinstance(values, tuple) else (values, None)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self.workspace,
            latent,
            metadata[0],
            metadata[1],
            valid_global=metadata[2],
            layer_idx=0,
            num_layers=1,
            cluster_axis=self.sp_axis,
            tp_axis=tp_axis,
            rope=rope,
        )


class StageWindow:
    """Allocate once from the first loop MLA's geometry, never across transformers."""

    def __init__(self) -> None:
        self.window: SharedWindow | None = None

    def __call__(self, mla) -> SharedWindow:
        if self.window is None:
            self.window = SharedWindow(mla)
        return self.window
