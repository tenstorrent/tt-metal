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

import os
from dataclasses import dataclass

import ttnn
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK,
    get_num_dram_banks,
    init_mla_kv_cache,
)


@dataclass(frozen=True)
class WindowLayout:
    slots: int
    layers: int
    chunk: int
    chips: int = 32
    window: int = 128
    placement: str = "paired"

    def __post_init__(self):
        if self.placement not in ("paired", "replica", "direct", "sharded"):
            raise ValueError(self.placement)
        if self.slots < 1 or self.layers < 1 or self.chips not in (16, 32) or self.window != 128:
            raise ValueError(f"Unsupported history geometry {self}")
        if self.chunk % (32 * self.chips) or self.chunk < self.window * self.chips:
            raise ValueError("Expected whole 32-row stripes at least as long as the history")

    @property
    def slot_stride(self) -> int:
        """Physical entries per slot. KVM slot copies require the same owner chip at both ends."""
        if self.placement in ("replica", "sharded"):
            return self.layers
        return -(-self.layers // self.chips) * self.chips

    @property
    def history_rows(self) -> int:
        if self.placement == "replica":
            return self.slots * self.layers * self.window
        return -(-(self.slots * self.slot_stride) // self.chips) * self.window

    def entry(self, slot, layer):
        if not (0 <= slot < self.slots and 0 <= layer < self.layers):
            raise IndexError((slot, layer))
        if self.placement == "sharded":
            raise ValueError("A sharded window distributes its rows across the mesh")
        if self.placement == "replica":
            return 0, (slot * self.layers + layer) * self.window
        local, owner = divmod(slot * self.slot_stride + layer, self.chips)
        return owner, local * self.window

    def snapshot_rows(self, slot: int, layer: int, *, banks: int, address: int, stride: int):
        """One migration row per ring position. DRAM banks rotate every 32 rows."""
        size = NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
        for pos in range(self.window):
            if self.placement == "sharded":
                rows_per_chip = self.window // self.chips
                owner, lane = divmod(pos, rows_per_chip)
                page = (slot * self.slot_stride + layer) * rows_per_chip + lane
            else:
                owner, base = self.entry(slot, layer)
                page = base + pos
            stripe, row = divmod(page, size)
            offset, bank = divmod(stripe, banks)
            yield pos, owner, bank, address + (offset * size + row) * stride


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
            placement=os.getenv("TT_GLM54_HISTORY", "paired"),
        )
        self.gathered = None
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

    @property
    def direct(self):
        return self.layout.placement in ("direct", "sharded")

    def gather(self, values, cache):
        # Preserve the projected rows until after the TP-deduplicated workspace write.
        if isinstance(values, tuple):
            latent, rope = values
            rope_dram = ttnn.to_memory_config(rope, ttnn.DRAM_MEMORY_CONFIG)
            if self.history.dtype == ttnn.bfloat16:
                latent = ttnn.to_memory_config(latent, ttnn.DRAM_MEMORY_CONFIG)
            packed = cache.pack(latent, rope_dram)
        else:
            packed = values
        if self.gathered is None:
            shape = [1, 1, self.layout.chunk, packed.shape[-1]]
            self.gathered = ttnn.empty(
                shape,
                dtype=packed.dtype,
                layout=packed.layout,
                device=packed.device(),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        ttnn.experimental.high_bw_all_gather(
            packed, dim=2, cluster_axis=self.sp_axis, output_tensor=self.gathered, num_links=2
        )
        return packed

    def save(self, metadata, layer: int, prepare_next: bool) -> None:
        mode = ttnn.experimental.WindowTransfer
        if self.direct:
            self.transfer(
                metadata, layer, mode.SAVE_SHARDED if self.layout.placement == "sharded" else mode.SAVE_DIRECT
            )
        elif self.layout.placement == "replica":
            self.transfer(metadata, layer, mode.SAVE_REPLICA)
            if prepare_next:
                self.transfer(metadata, layer + 1, mode.RESTORE_REPLICA)
        else:
            self.transfer(metadata, layer, mode.SAVE_RESTORE if prepare_next else mode.SAVE)

    def populate_snapshot(self, table, config_id: int, layer_ids: tuple[int, ...], mesh_device) -> None:
        """Publish one aligned row per ring position, preserving the physical 32-row bank stripes."""
        cfg = table.config(config_id)
        if len(layer_ids) != self.layout.layers or cfg.num_slots != self.layout.slots:
            raise ValueError("Window allocation and migration table dimensions differ")
        groups = []
        for owner in range(self.layout.chips):
            sp, tp = divmod(owner, mesh_device.shape[1 - self.sp_axis])
            coord = (sp, tp) if self.sp_axis == 0 else (tp, sp)
            # The ordinary TP-deduplicated caches already registered the host for each chip.
            groups.append(table.add_device_group([mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))]))
        banks = get_num_dram_banks(mesh_device)
        base = self.history.buffer_address()
        stride = self.history.buffer_aligned_page_size()
        for slot in range(cfg.num_slots):
            for ordinal, layer in enumerate(layer_ids):
                for pos, owner, bank, addr in self.layout.snapshot_rows(
                    slot, ordinal, banks=banks, address=base, stride=stride
                ):
                    loc = ttnn.experimental.disaggregation.KvCacheLocation()
                    loc.device_group_index = groups[owner]
                    loc.noc_addr = (bank << 32) | addr
                    loc.size_bytes = stride
                    table.set(layer, pos, slot, loc, config_id)

    def transfer(self, metadata, layer, mode):
        # The kernel uses layers as the slot stride. Never address a padding entry.
        next_layer = layer + int(mode == ttnn.experimental.WindowTransfer.SAVE_RESTORE)
        if layer < 0 or next_layer >= self.layout.layers:
            raise IndexError(next_layer)
        ttnn.experimental.window_history_transfer(
            self.gathered if mode == ttnn.experimental.WindowTransfer.SAVE_REPLICA else self.workspace,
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
