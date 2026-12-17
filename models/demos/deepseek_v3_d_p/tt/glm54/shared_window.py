# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 pass-2 storage. One serial writer per stage. A nonzero start
requires the previous chunk's history, including after restoring a prefix.
No migration consumer may read an entry concurrently with an update.

For gated comparisons, set TT_GLM54_EXPERIMENTAL_SHARED_WINDOW=1 before
building the model and keep it fixed through trace replay. The default
four-chunk ring and the fixed histories have different physical slot strides.
With shared storage, TT_GLM54_WINDOW_OVERLAP=1 and TT_GLM54_WINDOW_FUSE=1
independently schedule history alongside SDPA and pair consecutive transfers.
TT_GLM54_WINDOW_LOCAL_HISTORY=1 reserves each entry on every chip and
copies only the rows owned by that chip. Unset it for fixed-owner history.
TT_GLM54_WINDOW_THREE_WAY=1 lets a fused chip-local transfer run beside
bank A pre-send on a spare worker when overlap uses 160 query rows per chip.
TT_GLM54_WINDOW_SDPA_HISTORY=1 instead puts the spare worker in the SDPA
program on those boundaries. Leave THREE_WAY off for this experiment.
TT_GLM54_WINDOW_METRICS=1 prints allocator snapshots around capture.
"""

import os
from dataclasses import dataclass

import ttnn
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK,
    get_num_dram_banks,
    init_mla_kv_cache,
)


def local_history_enabled() -> bool:
    return os.getenv("TT_GLM54_WINDOW_LOCAL_HISTORY") == "1"


@dataclass(frozen=True)
class WindowLayout:
    slots: int
    layers: int
    chunk: int
    chips: int = 32
    window: int = 128
    local_history: bool = False

    def __post_init__(self):
        if self.slots < 1 or self.layers < 1 or self.chips != 32 or self.window != 128:
            raise ValueError(f"Unsupported history geometry {self}")
        if self.chunk % (32 * self.chips) or self.chunk < self.window * self.chips:
            raise ValueError("Expected whole 32-row stripes at least as long as the history")

    @property
    def history_rows(self):
        entries = self.slots * self.layers
        return (entries if self.local_history else -(-entries // self.chips)) * self.window

    def entry(self, slot, layer):
        if self.local_history:
            raise ValueError("Chip-local history has no single source for a slot and layer")
        if not (0 <= slot < self.slots and 0 <= layer < self.layers):
            raise IndexError((slot, layer))
        local, owner = divmod(slot * self.layers + layer, self.chips)
        return owner, local * self.window

    def shards(self, slot, layer, *, banks, address, stride):
        """Physical source descriptors in ring order, for inspection only.
        The logical owner is SP-major. Only the history can be exported.
        """
        owner, row = self.entry(slot, layer)
        size = NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
        for p in range(0, self.window, size):
            offset, bank = divmod((row + p) // size, banks)
            yield p, owner, bank, address + offset * size * stride, size * stride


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
            local_history=local_history_enabled(),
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
        self.semaphore = None if layout.local_history else mla.tt_ccl.get_window_history_semaphore()

        self.fuse = os.getenv("TT_GLM54_WINDOW_FUSE") == "1"
        grid = mesh.compute_with_storage_grid_size()
        self.overlap = os.getenv("TT_GLM54_WINDOW_OVERLAP") == "1" and (grid.x, grid.y) == (12, 10)

    @property
    def lookahead(self) -> bool:
        return self.fuse or self.overlap

    def save(self, metadata, layer: int, prepare_next: bool, *, local_core: ttnn.CoreCoord | None = None) -> None:
        mode = ttnn.experimental.WindowTransfer
        if prepare_next and self.fuse:
            self.transfer(metadata, layer, mode.SAVE_RESTORE, local_core=local_core)
        else:
            self.transfer(metadata, layer, mode.SAVE)
            if prepare_next:
                self.transfer(metadata, layer + 1, mode.RESTORE)

    def shards(self, slot, layer):
        return self.layout.shards(
            slot,
            layer,
            banks=get_num_dram_banks(self.history.device()),
            address=self.history.buffer_address(),
            stride=self.history.buffer_aligned_page_size(),
        )

    def transfer(self, metadata, layer, mode, *, local_core: ttnn.CoreCoord | None = None) -> None:
        ttnn.experimental.window_history_transfer(
            self.workspace,
            self.history,
            *metadata[:3],
            mode=mode,
            layer=layer,
            layers=self.layout.layers,
            slots=self.layout.slots,
            sp_axis=self.sp_axis,
            semaphore=self.semaphore,
            local_history=self.layout.local_history,
            local_core=local_core,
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
