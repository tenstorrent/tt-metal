# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""One-stage GLM-5.4 prefill-to-prefill tables. All positions denote packed 32-row records."""

from dataclasses import dataclass

import ttnn
from models.demos.common.prefill.runners.migration import _host_tag_int
from models.demos.common.prefill.runners.pass_schedule import loop_ack_id
from models.demos.deepseek_v3_d_p.tt.mla.indexer import indexer_layer_is_reused
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import RING_PERIOD_CHUNKS, loop_pass2_layers, ring_rows
from models.demos.deepseek_v3_d_p.tt.runners.kv_chunk_table import _dram_chunk_size_bytes
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK as BLOCK
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import is_tp_deduped_kv_cache


@dataclass(frozen=True)
class Slab:
    base: int
    size: int  # bytes per record
    layers: int
    rows: int  # physical stride, including ring
    stripe: int  # consecutive rows per chip in one period of the block-cyclic layout

    def address(self, slot, layer, position, chips, banks):
        if not (0 <= layer < self.layers and 0 <= position < self.rows and position % BLOCK == 0):
            raise ValueError("invalid physical block")
        slab, within = divmod(position, self.stripe * chips)
        chip, offset = divmod(within, self.stripe)
        local = (slot * self.layers + layer) * (self.rows // chips) + slab * self.stripe + offset
        depth, bank = divmod(local // BLOCK, banks)
        address = self.base + depth * self.size
        if address + self.size > 1 << 32:
            raise ValueError("bank address overflow")
        return chip, (bank << 32) | address


@dataclass(frozen=True)
class Layout:
    layers: int
    loop: tuple
    index: tuple
    capacity: int
    chunk: int
    slots: int
    banks: int
    nodes: tuple
    kv: Slab
    keys: Slab
    compact: Slab | None = None
    window: int = 128

    def __post_init__(self):
        if not self.loop or self.window != 128 or self.chunk < self.window or self.capacity % self.chunk:
            raise ValueError("expected a 128-row loop window and whole cache slabs")
        if (
            self.capacity < self.chunk
            or not self.nodes
            or not self.index
            or any(i < 0 or i >= self.layers for i in (*self.loop, *self.index))
            or tuple(sorted(set(self.index))) != self.index
            or tuple(sorted(set(self.loop))) != self.loop
        ):
            raise ValueError("invalid layer coverage or capacity")
        stride = self.capacity + ring_rows(self.chunk)
        chips = len(self.nodes)
        if self.chunk % (chips * BLOCK) or self.slots < 1 or self.banks < 1:
            raise ValueError("cache requires whole 32-token records on every chip")
        for slab, count in ((self.kv, self.layers), (self.keys, len(self.index))):
            if (slab.layers, slab.rows, slab.stripe * chips) != (count, stride, self.chunk):
                raise ValueError("physical cache stride disagrees with GLM slot layout")
        if self.compact and (
            self.compact.layers != len(self.loop)
            or self.compact.size != self.kv.size
            or self.compact.rows != chips * BLOCK
            or self.compact.rows < self.window
            or self.compact.stripe != BLOCK
        ):
            raise ValueError("invalid compact staging buffer")

    @property
    def acks(self):
        return tuple(loop_ack_id(layer, 2, self.layers) for layer in self.loop)

    def live_blocks(self, end):
        """Yield (physical KVPE position, compact position), including a wrap at 2C."""
        if not 0 < end <= self.capacity or end % BLOCK:
            raise ValueError("handoff must be a nonempty 32-aligned prefix")
        period = RING_PERIOD_CHUNKS * self.chunk
        for p in range(max(0, end - self.window), end, BLOCK):
            yield self.capacity + period + p % period, p % self.window

    def table(self):
        dis = ttnn.experimental.disaggregation
        specs = (
            (self.kv, range(self.layers), range(self.layers), 0, self.capacity),
            (self.keys, self.index, range(len(self.index)), 0, self.capacity),
            (
                self.compact or self.kv,
                self.acks,
                range(len(self.loop)) if self.compact else self.loop,
                0 if self.compact else self.capacity,
                self.window if self.compact else ring_rows(self.chunk),
            ),
        )
        configs = {}
        for i, (slab, _, _, _, extent) in enumerate(specs):
            cfg = dis.KvChunkAddressTableConfig()
            cfg.num_slots = self.slots
            cfg.num_layers = max(self.acks) + 1
            cfg.chunk_n_tokens = BLOCK
            cfg.max_sequence_length = extent
            cfg.chunk_size_bytes = slab.size
            if i == 2:
                cfg.tensor_type = dis.KvChunkTensorType.Snapshot
            configs[f"{i:02}"] = cfg
        table = dis.KvChunkAddressTable(configs)
        groups = []
        for node in self.nodes:
            table.set_fabric_node_host(node, host_name=f"host-{_host_tag_int():08x}")
            groups.append(table.add_device_group([node]))
        for i, (slab, ids, physical, start, extent) in enumerate(specs):
            loc = dis.KvCacheLocation()
            loc.size_bytes = slab.size
            for ack, layer in zip(ids, physical, strict=True):
                for slot in range(self.slots):
                    for p in range(0, extent, BLOCK):
                        chip, loc.noc_addr = slab.address(slot, layer, start + p, len(groups), self.banks)
                        loc.device_group_index = groups[chip]
                        table.set(ack, p, slot, loc, i)
        return table


def device_layout(mesh, config, caches, *, capacity, chunk, slots, staging=None):
    if config.loop_count != 2 or caches.index is None:
        raise ValueError("expected two passes and persistent index keys")
    rows, cols = mesh.shape
    nodes = tuple(mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c)) for r in range(rows) for c in range(cols))

    def slab(tensor, stripe):
        if not is_tp_deduped_kv_cache(tensor, mesh.shape) or tensor.shape[0] % slots:
            raise ValueError("requires TP-sharded caches with fixed user slots")
        return Slab(
            int(tensor.buffer_address()),
            _dram_chunk_size_bytes(tensor),
            tensor.shape[0] // slots,
            tensor.shape[2] * len(nodes),
            stripe,
        )

    n = config.num_hidden_layers
    owners = tuple(i for i in range(n) if not indexer_layer_is_reused(config, i))
    return Layout(
        n,
        tuple(loop_pass2_layers(config)),
        owners,
        capacity,
        chunk,
        slots,
        mesh.dram_grid_size().x,
        nodes,
        slab(caches.kvpe.storage, chunk // len(nodes)),
        slab(caches.index, chunk // len(nodes)),
        slab(staging, BLOCK) if staging is not None else None,
        config.loop_window_size,
    )
