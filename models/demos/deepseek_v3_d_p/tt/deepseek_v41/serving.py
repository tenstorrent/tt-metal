# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Single-Galaxy engine-visible Flash cache. One DRAM page per exported record."""

import socket

import ttnn
from models.demos.common.prefill.adapter import KvCaches
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import SlotState
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.records import RECORDS

from .slot_storage import SlotStorage


def address_table(mesh, bases, banks, slots, max_seq_len, stage_layouts=None):
    """Map the five record sets to their interleaved DRAM pages on one Galaxy."""
    D = ttnn.experimental.disaggregation
    configs = {}
    for records in RECORDS:
        cfg = D.KvChunkAddressTableConfig()
        cfg.num_layers = 40
        cfg.max_sequence_length = 128 if records.snapshot else max_seq_len
        cfg.num_slots = slots
        cfg.chunk_n_tokens = 32
        cfg.chunk_size_bytes = records.page_bytes
        if records.snapshot:
            cfg.tensor_type = D.KvChunkTensorType.Snapshot
        configs[records.name] = cfg
    table = D.KvChunkAddressTable(configs)
    devices = [mesh.get_fabric_node_id(ttnn.MeshCoordinate(*divmod(i, 4))) for i in range(32)]
    host = socket.gethostname()
    if stage_layouts is not None:
        for layout, base in zip(stage_layouts, bases, strict=True):
            if len(layout) != 1:
                raise ValueError("Expected a single rank per configuration")
            st = layout[0]
            if (st["first_layer"], st["count"], st["base_addr"], st["num_banks"]) != (0, 40, base, banks):
                raise ValueError("Layout does not match the resident Flash cache")
        st = stage_layouts[0][0]
        host = f"host-{st['host_tag']:08x}"
        devices = [node for row in st["fnids"] for node in row]
    for device in devices:
        table.set_fabric_node_host(device, host_name=host)
    groups = {i: table.add_device_group([node]) for i, node in enumerate(devices)}
    groups[None] = table.add_device_group(devices)
    for cid, (base, records) in enumerate(zip(bases, RECORDS, strict=True)):
        if table.config_name(cid) != records.name:
            raise ValueError("Unexpected address table config order")
        for slot in range(slots):
            for layer in records.layers + records.aliases:
                for pos in range(0, configs[records.name].max_sequence_length, 32):
                    chip, page = records.locate(slot, layer, pos, max_seq_len)
                    loc = D.KvCacheLocation()
                    loc.noc_addr = ((page % banks) << 32) | (base + (page // banks) * records.page_bytes)
                    loc.size_bytes = records.page_bytes
                    loc.device_group_index = groups[chip]
                    table.set(layer, pos, slot, loc, cid)
    return table


class ServedCache(KvCaches):
    """Own exported records and private slot storage separately from stage scratch.

    Keep this object alive while any reader holds an address table. Publish
    before signalling completion. Never write the decoder window pages.
    """

    def __init__(self, mesh, slots, max_seq_len):
        self.state = SlotState(slots, max_seq_len)
        self.mesh = mesh
        self.slots = slots
        self.max_seq_len = max_seq_len
        self.storage = None
        self.buffers = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, slots * len(r.layers) * r.pages(max_seq_len), r.page_bytes]),
                ttnn.uint8,
                ttnn.ROW_MAJOR_LAYOUT,
                mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            for r in RECORDS
        ]

    def bind(self, mesh):
        if self.mesh is not mesh:
            raise ValueError("Serving storage and model must share a Galaxy")
        if self.storage is not None:
            raise RuntimeError("Flash cache already bound")
        self.storage = SlotStorage(mesh, self.slots, self.max_seq_len)
        return self.storage

    def address_table(self, stage_layouts=None):
        banks = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM).num_banks
        return address_table(
            self.mesh, [t.buffer_address() for t in self.buffers], banks, self.slots, self.max_seq_len, stage_layouts
        )

    def _write(self, cid, layer, metadata, src, scale=None):
        r = RECORDS[cid]
        ttnn.experimental.deepseek_prefill.publish_flash_cache(
            metadata, src, self.buffers[cid], self.max_seq_len, r.layers.index(layer), r.snapshot, scale
        )

    def window(self, layer, metadata, ring):
        if not 0 <= layer < 20:
            raise ValueError("Only the encoder updates window snapshots")
        self._write(0, layer, metadata, ring)

    def history(self, layer, metadata, kv, gathered_keys):
        """Publish the current compute chunk for either pair owners or the terminal head."""
        cid = 3 if layer == 20 else 1
        self._write(cid, layer, metadata, kv)
        e4m3, scale = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
            gathered_keys, memory_config=ttnn.DRAM_MEMORY_CONFIG, round_scale_to_power_of_two=False
        )
        self._write(cid + 1, layer, metadata, e4m3, scale)
        return e4m3, scale
