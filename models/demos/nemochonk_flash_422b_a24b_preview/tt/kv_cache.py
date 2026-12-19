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

from .kv_layout import (
    CONFIGS,
    CONV_HISTORY,
    CONV_PAGE,
    GDP_COPIES,
    KINDS,
    KV_NAMES,
    RECORD,
    SNAPSHOT,
    TILE,
    GdpGeometry,
    KvLayout,
    conv_from_records,
    untile_heads,
)

DRAM = ttnn.DRAM_MEMORY_CONFIG


def _mapper(mesh, dims):
    return ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=dims)


def _free_copy(t: ttnn.Tensor, src: ttnn.Tensor) -> None:
    """Free a reshape's result when it is a new buffer, not a view of ``src``."""
    if t.buffer_address() != src.buffer_address():
        ttnn.deallocate(t)


def _permuted(x: ttnn.Tensor, shape, dims) -> ttnn.Tensor:
    """permute ``dims`` of the row-major ``x`` viewed as ``shape`` (x is kept)."""
    r = ttnn.reshape(x, shape)
    out = ttnn.permute(r, dims, memory_config=DRAM)
    _free_copy(r, x)
    return out


def _conv_part(conv: ttnn.Tensor, lo: int, hi: int, nh: int, J: int, G: int) -> ttnn.Tensor:
    """Channels [lo, hi) of the chip's conv [1, 3, conv_w] (chip order (j, head, G x 64)) -> [nh, J x G, 3, 64]: per
    local head its J x G conv records (j, then 64-channel group), each [3, 64] oldest first."""
    part = ttnn.slice(conv, [0, 0, lo], [1, CONV_HISTORY, hi], memory_config=DRAM)
    x = _permuted(part, (CONV_HISTORY, J, nh, G * CONV_PAGE), (2, 1, 0, 3))  # [nh, J, 3, G x 64]
    ttnn.deallocate(part)
    if G > 1:
        y = _permuted(x, (nh * J, CONV_HISTORY, G, CONV_PAGE), (0, 2, 1, 3))  # [nh J, G, 3, 64]
        ttnn.deallocate(x)
        x = y
    out = ttnn.reshape(x, (nh, J * G, CONV_HISTORY, CONV_PAGE))
    if out.buffer_address() != x.buffer_address():
        ttnn.deallocate(x)
    return out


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
    per chip (TP-sharded, replicated over the SP rows). A served slot also has its snapshot exports, GDP_COPIES
    identical copies of each in decode's record layout (gdp_x [nh, 1, dv x dk] bf16: one head's S per page in TILE
    order; conv_x [nh x 11, 1, 3 x 64] bf16: one conv record per page, local head major; ROW_MAJOR, DRAM-interleaved,
    what the table publishes; tt/kv_layout.py), rewritten whenever the state is."""

    def __init__(self, mesh, geo: GdpGeometry, gdp, conv, gdp_x=(), conv_x=()):
        self.mesh, self.geo = mesh, geo
        self.gdp, self.conv, self.gdp_x, self.conv_x = gdp, conv, list(gdp_x), list(conv_x)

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

    @staticmethod
    def _export_tensor(mesh, rows: int, width: int) -> ttnn.Tensor:
        """A zero [rows, 1, width] bf16 ROW_MAJOR DRAM-interleaved tensor sharded over TP by rows: one page per row."""
        return ttnn.from_torch(
            torch.zeros(rows, 1, width, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=DRAM,
            mesh_mapper=_mapper(mesh, (None, 0)),
        )

    @classmethod
    def from_torch(cls, mesh, geo: GdpGeometry, tensors: dict | None, exports: bool = False) -> "TtGdpState":
        gdp, conv = cls._host(mesh, geo, tensors, device=True)
        if not exports:
            return cls(mesh, geo, gdp, conv)
        gdp_x = [cls._export_tensor(mesh, geo.nh_all, geo.dv * geo.dk) for _ in range(GDP_COPIES)]
        conv_x = [cls._export_tensor(mesh, geo.conv_groups, CONV_HISTORY * CONV_PAGE) for _ in range(GDP_COPIES)]
        assert geo.conv_pages == geo.nh * geo.records_per_head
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
        """The snapshot exports from the state, device ops only, each into every copy: S per head [dv, dk] bf16 in
        TILE order (8 tiles row-major, face order inside: decode's gdp_s record) and the conv tail per conv record
        (decode's gdp_conv record: [3, 64] of record_channels, oldest first)."""
        if not self.gdp_x:
            return
        g = self.geo
        st = ttnn.transpose(self.gdp, 1, 2, memory_config=DRAM)  # [nh, dv, dk] fp32
        sb = ttnn.typecast(st, ttnn.bfloat16, memory_config=DRAM)
        ttnn.deallocate(st)
        rm = ttnn.to_layout(sb, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(sb)
        # (h, i, fr, r, jk, fc, c) -> (h, i, fr, jk, fc, r, c) -> (h, i, jk, fr, fc, r, c): tile (i, jk), face (fr, fc)
        a = _permuted(rm, (g.nh * g.dv // 16, 16, g.dk // 16, 16), (0, 2, 1, 3))
        ttnn.deallocate(rm)
        t = _permuted(a, (g.nh * g.dv // TILE, 2, g.dk // TILE, 2 * 16 * 16), (0, 2, 1, 3))
        ttnn.deallocate(a)
        flat = ttnn.reshape(t, (g.nh, 1, g.dv * g.dk))
        for x in self.gdp_x:
            ttnn.copy(flat, x)
        _free_copy(flat, t)
        ttnn.deallocate(t)

        # chip order q (head, d) | k (j, head, d) | v (j, head, dv) -> per local head its 11 records
        q0, k0, v0 = 0, g.qw, g.qw + g.kw
        parts = [
            _conv_part(self.conv, q0, k0, g.nh, 1, g.dk // CONV_PAGE),
            _conv_part(self.conv, k0, v0, g.nh, g.nhh, g.dk // CONV_PAGE),
            _conv_part(self.conv, v0, g.conv_w, g.nh, g.nhh, g.dv // CONV_PAGE),
        ]
        recs = ttnn.concat(parts, dim=1, memory_config=DRAM)  # [nh, 11, 3, 64]
        for x in parts:
            ttnn.deallocate(x)
        flat = ttnn.reshape(recs, (g.conv_pages, 1, CONV_HISTORY * CONV_PAGE))
        for x in self.conv_x:
            ttnn.copy(flat, x)
        _free_copy(flat, recs)
        ttnn.deallocate(recs)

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

    def export_to_torch(self, copy: int = 0) -> dict:
        """Snapshot export ``copy`` (what the table publishes) decoded to the reference layout, SP row 0's chips."""
        geo, shape = self.geo, tuple(self.mesh.shape)
        comp = ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=shape, dims=(1, 0))
        g = ttnn.to_torch(self.gdp_x[copy], mesh_composer=comp)[:, 0]  # [40, dv x dk]: head g = column g / nh's page
        h = ttnn.to_torch(self.conv_x[copy], mesh_composer=comp)[:, 0]  # [440, 3 x 64]: record r
        return {
            "gdp_state": untile_heads(g, geo.dv, geo.dk).float().contiguous(),
            "conv_state": conv_from_records(geo, h).float(),
        }

    def free(self) -> None:
        for t in [self.gdp, self.conv, *self.gdp_x, *self.conv_x]:
            ttnn.deallocate(t)


class NemoChonkKvCaches(KvCaches):
    """The engine-owned cache: dsa[layer] = {key, value, index_key} ([slots, 1, rows, width] per chip),
    gdp[layer] = [TtGdpState per slot] (with exports)."""

    def __init__(self, layout: KvLayout, dsa: dict, gdp: dict):
        self.layout, self.dsa, self.gdp = layout, dsa, gdp

    def tensor(self, cid: int, layer: int, slot: int, copy: int = 0) -> ttnn.Tensor:
        """The tensor that holds config ``cid``'s records of (layer, slot) (a snapshot config: export ``copy``)."""
        kind = KINDS[cid]
        if kind == "gdp_state":
            return self.gdp[layer][slot].gdp_x[copy]
        if kind == "conv_state":
            return self.gdp[layer][slot].conv_x[copy]
        return self.dsa[layer][KV_NAMES[kind]]

    def config_base(self, cid: int, layer: int, slot: int = 0) -> int:
        """Config ``cid``'s base address in (layer, slot)'s tensor (a key / value tile column: + its 1088-byte offset
        inside each record)."""
        col = CONFIGS[cid][2]
        return int(self.tensor(cid, layer, slot).buffer_address()) + (col or 0) * self.layout.record_bytes(cid)


def dsa_cache(mesh, slots: int, rows: int, width: int, dtype) -> ttnn.Tensor:
    """A zero [slots, 1, rows, width] per-chip cache, ND-sharded [1, 1, 32, width] ROUND_ROBIN_1D, with the topology of
    ShardTensor2dMesh dims=(2, None) (SP row r holds rows [r rows, (r + 1) rows) of the global cache). Zeroed on the
    device (DeepSeek's init_kvpe_cache): a kv_extent-sized cache is far too large to pack on the host."""
    from models.demos.deepseek_v3_b1.micro_ops.dram_zero_fill.op import DRAMZeroFill

    from .indexer import cache_memory_config

    t = ttnn.allocate_tensor_on_device(
        ttnn.Shape([slots, 1, rows, width]), dtype, ttnn.TILE_LAYOUT, mesh, cache_memory_config(mesh, width)
    )
    DRAMZeroFill.op(t)
    shape = ttnn.MeshShape(*tuple(mesh.shape))
    coords = [ttnn.MeshCoordinate([c[i] for i in range(c.dims())]) for c in ttnn.MeshCoordinateRange(shape)]
    t.update_tensor_topology(ttnn.TensorTopology(shape, [ttnn.PlacementShard(2), ttnn.PlacementReplicate()], coords))
    return t


def allocate(mesh, cfg: dict, layers, chunk: int, max_seq: int, slots: int, extent=None) -> NemoChonkKvCaches:
    """Every served layer's cache, zeroed: DSA key / value bfp8 and index_key bf16 (the kv_dtype / index_key_dtype
    answers) with extent / SP rows per chip (extent: the table's Kv positions, default max_seq), GDP state fp32 /
    conv bf16 with their bf16 exports."""
    lay = KvLayout(cfg, tuple(mesh.shape), layers, chunk, max_seq, slots, mesh.dram_grid_size().x, extent)
    dtypes = {"key": ttnn.bfloat8_b, "value": ttnn.bfloat8_b, "index_key": ttnn.bfloat16}
    dsa = {i: {n: dsa_cache(mesh, slots, lay.rows, lay.width[n], dt) for n, dt in dtypes.items()} for i in lay.dsa}
    gdp = {i: [TtGdpState.from_torch(mesh, lay.geo, None, exports=True) for _ in range(slots)] for i in lay.gdp}
    return NemoChonkKvCaches(lay, dsa, gdp)


def base_address(kv: NemoChonkKvCaches) -> int:
    """The table entry of config 0 (00_k_b0) at its first covered layer, position 0, slot 0."""
    return kv.config_base(0, kv.layout.config_layers(0)[0])


def build_table(kv: NemoChonkKvCaches, mesh, path: str) -> str:
    """The KvChunkAddressTable of every record (tt/kv_layout.py), serialized to ``path``."""
    from models.demos.common.prefill.runners.migration import serialize_prebuilt_kv_chunk_table

    D = ttnn.experimental.disaggregation
    lay = kv.layout
    assert lay.layers == list(range(len(lay.layers))), f"the table's layer axis starts at 0, served {lay.layers}"
    configs = {}
    for cid, (name, kind, _) in enumerate(CONFIGS):
        c = D.KvChunkAddressTableConfig()
        c.num_layers = len(lay.layers)
        c.max_sequence_length = lay.extent(cid)
        c.num_slots = lay.slots
        c.chunk_n_tokens = lay.tokens(cid)
        c.chunk_size_bytes = lay.record_bytes(cid)
        if kind in SNAPSHOT:
            c.tensor_type = D.KvChunkTensorType.Snapshot
        configs[name] = c
    table = D.KvChunkAddressTable(configs)
    ids = [table.config_id_of(name) for name, _, _ in CONFIGS]
    assert ids == list(range(len(CONFIGS))), f"config ids {ids} not in table order"
    host = socket.gethostname()
    fid = {(r, c): mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c)) for r in range(lay.sp) for c in range(lay.tp)}
    row_group = [table.add_device_group([fid[(r, c)] for c in range(lay.tp)]) for r in range(lay.sp)]
    col_group = [table.add_device_group([fid[(r, c)] for r in range(lay.sp)]) for c in range(lay.tp)]
    for f in fid.values():
        table.set_fabric_node_host(f, host_name=host)

    def put(layer, pos, slot, cid, noc_addr, group):
        loc = D.KvCacheLocation()
        loc.noc_addr, loc.size_bytes, loc.device_group_index = noc_addr, lay.record_bytes(cid), group
        table.set(layer, pos, slot, loc, cid)

    # Snapshot configs: every segment of both decode copies (whole window)
    for cid in (c for c, k in enumerate(KINDS) if k in SNAPSHOT):
        step = lay.tokens(cid)
        for layer in lay.config_layers(cid):
            for slot in range(lay.slots):
                ts = [kv.tensor(cid, layer, slot, copy) for copy in range(GDP_COPIES)]
                pages = [int(t.buffer_aligned_page_size()) for t in ts]
                assert set(pages) == {lay.record_bytes(cid)}, f"{CONFIGS[cid][0]}: pages {pages}"
                bases = [int(t.buffer_address()) for t in ts]
                for seg in range(lay.segments(cid)):
                    copy, col, bank, idx = lay.snapshot_record(cid, seg)
                    put(layer, seg * step, slot, cid, (bank << 32) | (bases[copy] + idx * pages[copy]), col_group[col])

    # Kv configs: every 32-token record of the extent; key / value tile column j at the record + 1088 j
    kv_ids = [c for c, k in enumerate(KINDS) if k not in SNAPSHOT]
    for layer in lay.dsa:
        for slot in range(lay.slots):
            bases = {cid: kv.config_base(cid, layer, slot) for cid in kv_ids}
            runs = {cid: lay.run_bytes(KV_NAMES[KINDS[cid]]) for cid in kv_ids}
            for pos in range(0, lay.kv_extent, RECORD):
                row, bank, idx = lay.kv_record(slot, pos)
                for cid in kv_ids:
                    put(layer, pos, slot, cid, (bank << 32) | (bases[cid] + idx * runs[cid]), row_group[row])
    return serialize_prebuilt_kv_chunk_table(table=table, path=path)
