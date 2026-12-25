# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 pass-2 storage. One serial writer per stage. The transformer owns
the saved KV for each layer and slot for the lifetime of that runtime. A nonzero
start requires saved KV for the 127 positions before it. To rewind further than
GLM54Config.max_loop_rewind() once the ring has wrapped, restore the
corresponding prefix snapshot first.
No migration consumer may read an entry concurrently with an update.

Consecutive pass-2 layers share one SAVE_RESTORE transfer. On a 12x10 grid
it runs alongside SDPA, before any bank A pre-send.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import ttnn
from models.demos.common.prefill.runners.kv_bank_alignment import NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
from models.demos.common.prefill.runners.stage_layout import chip_host_tag, host_name_of_tag
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_mla_kv_cache


@dataclass(frozen=True)
class SlidingWindowLayout:
    """``window``: positions a query attends. ``rows``: ring rows stored per slot and layer."""

    slots: int
    layers: int
    chunk: int
    chips: int = 32
    window: int = 128
    rows: int = GLM54Config.LOOP_WINDOW_ROWS

    def __post_init__(self):
        if self.slots < 1 or self.layers < 1 or self.chips not in (16, 32) or self.window != 128:
            raise ValueError(f"Unsupported sliding window cache geometry {self}")
        if self.chunk % (32 * self.chips) or self.chunk < self.window * self.chips:
            raise ValueError("Expected whole 32-row stripes at least as long as the window")
        if self.rows < self.window or self.rows % NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK:
            raise ValueError("Expected whole 32-row stripes of storage covering the window")

    @classmethod
    def from_config(cls, config, slots: int, chunk: int, chips: int) -> "SlidingWindowLayout":
        layers = config.loop_last_layer - config.loop_first_layer + 1
        return cls(slots, layers, chunk, chips, config.loop_window_size)

    @property
    def slot_stride(self) -> int:
        """Physical entries per slot. KVM slot copies require the same owner chip at both ends."""
        return -(-self.layers // self.chips) * self.chips

    @property
    def saved_rows(self) -> int:
        return self.slots * (self.slot_stride // self.chips) * self.rows

    def entry(self, slot, layer):
        if not (0 <= slot < self.slots and 0 <= layer < self.layers):
            raise IndexError((slot, layer))
        local, owner = divmod(slot * self.slot_stride + layer, self.chips)
        return owner, local * self.rows

    def snapshot_rows(
        self, slot: int, layer: int, *, banks: int, address: int, stride: int
    ) -> Iterator[tuple[int, int, int, int]]:
        """One migration row per ring position. DRAM banks rotate every 32 rows."""
        owner, base = self.entry(slot, layer)
        size = NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
        for pos in range(self.rows):
            stripe, row = divmod(base + pos, size)
            offset, bank = divmod(stripe, banks)
            yield pos, owner, bank, address + (offset * size + row) * stride

    def populate_snapshot(self, table, config_id: int, layer_ids: tuple[int, ...], stage: dict, sp_axis: int) -> None:
        """Publish one aligned row per ring position, preserving the physical 32-row bank stripes."""
        cfg = table.config(config_id)
        if len(layer_ids) != self.layers or cfg.num_slots != self.slots:
            raise ValueError("Window allocation and migration table dimensions differ")
        fnids = stage["fnids"]
        groups = []
        for owner in range(self.chips):
            sp, tp = divmod(owner, len(fnids[0]) if sp_axis == 0 else len(fnids))
            r, c = (sp, tp) if sp_axis == 0 else (tp, sp)
            fid = fnids[r][c]
            table.set_fabric_node_host(fid, host_name=host_name_of_tag(chip_host_tag(stage, r, c)))
            groups.append(table.add_device_group([fid]))
        stride = cfg.chunk_size_bytes
        for slot in range(cfg.num_slots):
            for ordinal, layer in enumerate(layer_ids):
                for pos, owner, bank, addr in self.snapshot_rows(
                    slot, ordinal, banks=stage["num_banks"], address=stage["base_addr"], stride=stride
                ):
                    loc = ttnn.experimental.disaggregation.KvCacheLocation()
                    loc.device_group_index = groups[owner]
                    loc.noc_addr = (bank << 32) | addr
                    loc.size_bytes = stride
                    table.set(layer, pos, slot, loc, config_id)


class SlidingWindowCache:
    """Each transformer saves its own KV. Serial layers share the active KV buffer on the mesh."""

    def __init__(self, mla):
        config, mesh = mla.config, mla.mesh_device
        self.layout = layout = SlidingWindowLayout.from_config(
            config, mla.slot_num, mla.active_seq_len, mesh.get_num_devices()
        )
        mesh_shape = list(mesh.shape)
        if len(mesh_shape) != 2 or (layout.chips == 16 and mesh_shape != [4, 4]):
            raise ValueError(f"Sliding window cache requires a 4x4 or 2D 32-chip mesh, got {mesh_shape}")
        self.sp_axis = mla.sp_axis
        if mla.tp_shard_kv_axis is None:
            raise ValueError("Sliding window cache requires TP-deduplicated KV")

        def allocate(rows):
            return init_mla_kv_cache(
                cache_format=mla.sparse_kv_cache_format,
                hf_config=config,
                mesh_device=mesh,
                seq_len=rows,
                mesh_shape=mesh_shape,
                sp_axis=self.sp_axis,
                num_kvpe_cache_layers=1,
                num_users=1,
                tp_axis=mla.tp_shard_kv_axis,
            ).storage

        self.saved_kv = allocate(layout.saved_rows * layout.chips)
        key = ("glm54_workspace", self.sp_axis, layout.chunk, self.saved_kv.dtype, self.saved_kv.shape[-1])
        self.active_kv = mla.tt_ccl.get_layer_shared(key, lambda: allocate(2 * layout.chunk))
        self.semaphore = mla.tt_ccl.get_sliding_window_semaphore()

        grid = mesh.compute_with_storage_grid_size()
        self.overlap = (grid.x, grid.y) == (12, 10)

    def restore(self, metadata, layer: int) -> None:
        self._transfer(metadata, layer, ttnn.experimental.WindowTransfer.RESTORE)

    def save(self, metadata, layer: int, prepare_next: bool = False) -> None:
        mode = ttnn.experimental.WindowTransfer
        self._transfer(metadata, layer, mode.SAVE_RESTORE if prepare_next else mode.SAVE)

    def _transfer(self, metadata, layer: int, mode: ttnn.experimental.WindowTransfer) -> None:
        # The kernel uses layers as the slot stride. Never address a padding entry.
        next_layer = layer + int(mode == ttnn.experimental.WindowTransfer.SAVE_RESTORE)
        if layer < 0 or next_layer >= self.layout.layers:
            raise IndexError(next_layer)
        ttnn.experimental.transfer_sliding_window_kv_cache(
            self.active_kv,
            self.saved_kv,
            *metadata[:3],
            mode=mode,
            layer=layer,
            layers=self.layout.slot_stride,
            slots=self.layout.slots,
            history_rows=self.layout.rows,
            sp_axis=self.sp_axis,
            semaphore=self.semaphore,
        )

    def write(self, values, metadata, tp_axis):
        latent, rope = values if isinstance(values, tuple) else (values, None)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self.active_kv,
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
