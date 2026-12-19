# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The served cache on the device: allocated once (by the prefill adapter's allocate_kv_cache, or by the device model
when it runs alone), zeroed, and never moved afterwards, so the KV address table built from it stays valid. Every
write is in place (update_padded_kv_cache for the DSA rows, ttnn.copy / typecast into the GDP slot tensors). Layout
and table geometry: tt/kv_layout.py.
"""

from __future__ import annotations

import socket

import torch

import ttnn
from models.demos.common.prefill.adapter import KvCaches

from .kv_layout import CONFIGS, CONV_HISTORY, CONV_PAGE, KV_NAMES, RECORD, SNAPSHOT, GdpGeometry, KvLayout

DRAM = ttnn.DRAM_MEMORY_CONFIG


def _mapper(mesh, dims):
    return ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=dims)


def _free_copy(t: ttnn.Tensor, src: ttnn.Tensor) -> None:
    """Free a reshape's result when it is a new buffer, not a view of ``src``."""
    if t.buffer_address() != src.buffer_address():
        ttnn.deallocate(t)


def gdp_to_host(geo: GdpGeometry, tensors: dict | None) -> tuple:
    """The reference layout (gdp_state [40, dv, dk], conv_state [28160, 3]; zeros when None) -> the device's global
    host tensors: gdp [40, dk, dv] (the op's key x value), conv [1, 3, TP x conv_w] (columns in chip order)."""
    if tensors is None:
        return torch.zeros(geo.nh_all, geo.dk, geo.dv), torch.zeros(1, CONV_HISTORY, geo.tp * geo.conv_w)
    gdp = tensors["gdp_state"].float().transpose(-1, -2)
    cs = tensors["conv_state"].float()  # [28160, 3], oldest first
    conv = torch.cat([cs[geo.channels(c)] for c in range(geo.tp)], 0).t().reshape(1, CONV_HISTORY, -1)
    return gdp.contiguous(), conv.contiguous()


class TtGdpState:
    """One sequence slot's GDP state on the device: gdp [nh, dk, dv] fp32 TILE, conv [1, 3, conv_w] bf16 ROW_MAJOR
    per chip (TP-sharded, replicated over the SP rows). A served slot also has its snapshot exports (gdp_x bf16 TILE,
    conv_x [conv_w / 64, 3 x 64] bf16 ROW_MAJOR, DRAM-interleaved, what the table publishes), rewritten whenever the
    state is."""

    def __init__(self, mesh, geo: GdpGeometry, gdp, conv, gdp_x=None, conv_x=None):
        self.mesh, self.geo = mesh, geo
        self.gdp, self.conv, self.gdp_x, self.conv_x = gdp, conv, gdp_x, conv_x

    @staticmethod
    def _host(mesh, geo, tensors, device):
        g, c = gdp_to_host(geo, tensors)
        kw = dict(device=mesh, memory_config=DRAM) if device else {}
        gdp = ttnn.from_torch(
            g, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=_mapper(mesh, (None, 0)), **kw
        )
        conv = ttnn.from_torch(
            c.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=_mapper(mesh, (None, 2)),
            **kw,
        )
        return gdp, conv

    @classmethod
    def from_torch(cls, mesh, geo: GdpGeometry, tensors: dict | None, exports: bool = False) -> "TtGdpState":
        gdp, conv = cls._host(mesh, geo, tensors, device=True)
        if not exports:
            return cls(mesh, geo, gdp, conv)
        gdp_x = ttnn.from_torch(
            torch.zeros(geo.nh_all, geo.dk, geo.dv, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=DRAM,
            mesh_mapper=_mapper(mesh, (None, 0)),
        )
        conv_x = ttnn.from_torch(
            torch.zeros(geo.tp * geo.conv_pages, CONV_HISTORY * CONV_PAGE, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=DRAM,
            mesh_mapper=_mapper(mesh, (None, 0)),
        )
        st = cls(mesh, geo, gdp, conv, gdp_x, conv_x)
        st.export()
        return st

    def load(self, tensors: dict | None) -> None:
        """Harness boundary: the reference-layout state (zeros when None), written in place."""
        gdp, conv = self._host(self.mesh, self.geo, tensors, device=False)
        ttnn.copy_host_to_device_tensor(gdp, self.gdp)
        ttnn.copy_host_to_device_tensor(conv, self.conv)
        self.export()

    def write(self, gdp: ttnn.Tensor, conv: ttnn.Tensor) -> None:
        """The state after a chunk, copied in place (the caller frees gdp / conv), then the snapshot exports."""
        ttnn.copy(gdp, self.gdp)
        ttnn.copy(conv, self.conv)
        self.export()

    def export(self) -> None:
        if self.gdp_x is None:
            return
        g = self.geo
        ttnn.typecast(self.gdp, ttnn.bfloat16, output_tensor=self.gdp_x)
        rows = ttnn.reshape(self.conv, (CONV_HISTORY, g.conv_pages, CONV_PAGE))
        pages = ttnn.permute(rows, (1, 0, 2), memory_config=DRAM)
        _free_copy(rows, self.conv)
        flat = ttnn.reshape(pages, (g.conv_pages, CONV_HISTORY * CONV_PAGE))
        ttnn.copy(flat, self.conv_x)
        _free_copy(flat, pages)
        ttnn.deallocate(pages)

    def to_torch(self) -> dict:
        """Reference layout from SP row 0's chips: gdp_state [40, 64, 128], conv_state [28160, 3] (fp32)."""
        geo, tp, shape = self.geo, self.geo.tp, tuple(self.mesh.shape)
        g = ttnn.to_torch(self.gdp, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=shape, dims=(1, 0)))
        g = g[:, : geo.dk, :].transpose(-1, -2).float()  # [40, SP x dk, dv]: SP row 0's copy
        h = ttnn.to_torch(self.conv, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=shape, dims=(0, 2)))
        h = h[0].float().reshape(CONV_HISTORY, tp, geo.conv_w)
        conv = torch.zeros(tp * geo.conv_w, CONV_HISTORY)
        for c in range(tp):
            conv[geo.channels(c)] = h[:, c].t()
        return {"gdp_state": g.contiguous(), "conv_state": conv}

    def export_to_torch(self) -> dict:
        """The snapshot exports (what the table publishes) in the reference layout, SP row 0's chips."""
        geo, tp, shape = self.geo, self.geo.tp, tuple(self.mesh.shape)
        g = ttnn.to_torch(self.gdp_x, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=shape, dims=(1, 0)))
        g = g[:, : geo.dk, :].transpose(-1, -2).float()
        h = ttnn.to_torch(
            self.conv_x, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=shape, dims=(1, 0))
        )
        h = h[:, : CONV_HISTORY * CONV_PAGE].float().reshape(tp, geo.conv_pages, CONV_HISTORY, CONV_PAGE)
        conv = torch.zeros(tp * geo.conv_w, CONV_HISTORY)
        for c in range(tp):
            conv[geo.channels(c)] = h[c].permute(0, 2, 1).reshape(geo.conv_w, CONV_HISTORY)
        return {"gdp_state": g.contiguous(), "conv_state": conv}

    def free(self) -> None:
        for t in (self.gdp, self.conv, self.gdp_x, self.conv_x):
            if t is not None:
                ttnn.deallocate(t)


class NemoChonkKvCaches(KvCaches):
    """The engine-owned cache: dsa[layer] = {key, value, index_key} ([slots, 1, rows, width] per chip),
    gdp[layer] = [TtGdpState per slot] (with exports)."""

    def __init__(self, layout: KvLayout, dsa: dict, gdp: dict):
        self.layout, self.dsa, self.gdp = layout, dsa, gdp

    def tensor(self, kind: str, layer: int, slot: int) -> ttnn.Tensor:
        """The tensor that holds config ``kind``'s records of (layer, slot)."""
        if kind == "gdp_state":
            return self.gdp[layer][slot].gdp_x
        if kind == "conv_state":
            return self.gdp[layer][slot].conv_x
        return self.dsa[layer][KV_NAMES[kind]]


def dsa_cache(mesh, host: torch.Tensor, dtype) -> ttnn.Tensor:
    """host [slots, 1, SP x rows, width] (SP row r's rows at [r rows, (r + 1) rows)) -> the ND-sharded cache."""
    from .indexer import cache_memory_config

    return ttnn.from_torch(
        host.to(torch.bfloat16) if dtype == ttnn.bfloat16 else host.float(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=cache_memory_config(mesh, host.shape[-1]),
        mesh_mapper=_mapper(mesh, (2, None)),
    )


def allocate(mesh, cfg: dict, layers, chunk: int, max_seq: int, slots: int) -> NemoChonkKvCaches:
    """Every served layer's cache, zeroed: DSA key / value bfp8 and index_key bf16 (the kv_dtype / index_key_dtype
    answers), GDP state fp32 / conv bf16 with their bf16 exports."""
    lay = KvLayout(cfg, tuple(mesh.shape), layers, chunk, max_seq, slots, mesh.dram_grid_size().x)
    dsa = {}
    for i in lay.dsa:
        zeros = {n: torch.zeros(slots, 1, lay.sp * lay.rows, w) for n, w in lay.width.items()}
        dsa[i] = {
            "key": dsa_cache(mesh, zeros["key"], ttnn.bfloat8_b),
            "value": dsa_cache(mesh, zeros["value"], ttnn.bfloat8_b),
            "index_key": dsa_cache(mesh, zeros["index_key"], ttnn.bfloat16),
        }
    gdp = {i: [TtGdpState.from_torch(mesh, lay.geo, None, exports=True) for _ in range(slots)] for i in lay.gdp}
    return NemoChonkKvCaches(lay, dsa, gdp)


def base_address(kv: NemoChonkKvCaches) -> int:
    """The table entry of (layer 0, position 0, slot 0, config 0)."""
    lay = kv.layout
    kind = CONFIGS[0]
    first = lay.layers[0]
    return int(kv.tensor(kind, first, 0).buffer_address()) if first in lay.config_layers(kind) else 0


def build_table(kv: NemoChonkKvCaches, mesh, path: str) -> str:
    """The KvChunkAddressTable of every record (tt/kv_layout.py), serialized to ``path``."""
    from models.demos.common.prefill.runners.migration import serialize_prebuilt_kv_chunk_table

    D = ttnn.experimental.disaggregation
    lay = kv.layout
    assert lay.layers == list(range(len(lay.layers))), f"the table's layer axis starts at 0, served {lay.layers}"
    configs = {}
    for cid, kind in enumerate(CONFIGS):
        c = D.KvChunkAddressTableConfig()
        c.num_layers = len(lay.layers)
        c.max_sequence_length = lay.extent(kind)
        c.num_slots = lay.slots
        c.chunk_n_tokens = RECORD
        c.chunk_size_bytes = lay.record_bytes(kind)
        if kind in SNAPSHOT:
            c.tensor_type = D.KvChunkTensorType.Snapshot
        configs[f"{cid:02d}"] = c
    table = D.KvChunkAddressTable(configs)
    host = socket.gethostname()
    fid = {(r, c): mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c)) for r in range(lay.sp) for c in range(lay.tp)}
    row_group = [table.add_device_group([fid[(r, c)] for c in range(lay.tp)]) for r in range(lay.sp)]
    col_group = [table.add_device_group([fid[(r, c)] for r in range(lay.sp)]) for c in range(lay.tp)]
    for f in fid.values():
        table.set_fabric_node_host(f, host_name=host)

    for cid, kind in enumerate(CONFIGS):
        size = lay.record_bytes(kind)
        config_id = table.config_id_of(f"{cid:02d}")
        for layer in lay.config_layers(kind):
            for slot in range(lay.slots):
                t = kv.tensor(kind, layer, slot)
                base = int(t.buffer_address())
                if kind in SNAPSHOT:
                    page = int(t.buffer_aligned_page_size())
                    assert page == size, f"{kind}: {page}-byte pages, {size}-byte segments"
                    for seg in range(lay.segments(kind)):
                        col, bank, idx = lay.snapshot_record(kind, seg)
                        loc = D.KvCacheLocation()
                        loc.noc_addr = (bank << 32) | (base + idx * page)
                        loc.size_bytes, loc.device_group_index = size, col_group[col]
                        table.set(layer, seg * RECORD, slot, loc, config_id)
                    continue
                for pos in range(0, lay.max_seq, RECORD):
                    row, bank, idx = lay.kv_record(slot, pos)
                    loc = D.KvCacheLocation()
                    loc.noc_addr = (bank << 32) | (base + idx * size)
                    loc.size_bytes, loc.device_group_index = size, row_group[row]
                    table.set(layer, pos, slot, loc, config_id)
    return serialize_prebuilt_kv_chunk_table(table=table, path=path)
