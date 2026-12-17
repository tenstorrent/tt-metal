# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""K2 integration: the stream experts (``cmm.py``: gate|up + down, custom_mm on short tiles, device-routed from moe_front's L1 routing shards,
the shared partial added in DEST by the down program) as the routed half of ``MoeBlock`` (``BlockOpts.stream``, default OFF).

``StreamExperts.__call__(x, shared, idx_l1, scores_l1)`` -> the persistent block partial ``[1,1,32,H]`` bf16 TILE DRAM: rows < ``rows`` = routed (x trim) + shared,
every other row = the shared row (the ``RoutedTail.out`` contract).  What replaces what: ``moe_compute`` + the combine-buffer tilize + the R1 tail (stock
path of ``MoeBlock.routed_fused``) AND moe_front's x_rows write (the stream reads the block input ``x`` TILE itself).

Rules it follows (V2 trace rules, D-177): every persistent tensor (weights, act, ids / scores scratch, identity tile, ``out``) is allocated in ``__init__``,
the Route is bound at the FIRST call (an eager call before the capture: the pre-capture canary / warm-up of the caller; binding after ``share_outputs`` has
aliased moe_front's shards onto the first layer's), and a call allocates nothing.  The routing shards are read by the kernels only while the call runs; nothing
else writes them between the gate|up and the down program (audit N5).  ONE Route / ``local_lo`` per device column: a multi-device mesh needs
``experts_tail.PER_DEVICE_LOCAL_LO`` (``ttnn/mesh_slices.py`` sets it), see ``cmm._launch`` (F3).
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stream as xs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cmm

SCRATCH = ("ids", "sc", "ident", "act")  # per-layer scratch that the layers of a model may share (``share_outputs``)


class StreamExperts:
    def __init__(
        self, mesh, geo: es.Geo, w0, w1=None, w2=None, rows: int = 8, trim: float = 1.0, readers: int = 2, share=None
    ):
        """``w0`` / ``w1`` ``[E, H, I]`` and ``w2`` ``[E, I, H]``: THIS chip's slice (``I`` = ``geo.inter``, bf16 / float: they are quantized to bfp4 here).
        ``w0`` may instead be a ``cache.StreamWeights`` (``w1`` / ``w2`` None): the bfp4 weights from the build cache, converted only on a miss.
        ``share`` (K-V, D-796, ``StreamExpertsTiles``): another ``StreamExperts`` of the same layer whose weight tensors, identity tile and ids / sc scratch this one reuses (``w0`` None):
        only the ops, ``act``, ``out`` and the Route are its own.
        """
        h, i, e = geo.hidden, geo.inter, geo.local_experts
        cached = share is None and hasattr(
            w0, "upload"
        )  # a cache.StreamWeights (this module never imports the cache: only the layer's stream path does)
        for n, w, shape in (
            () if cached or share is not None else (("w0", w0, (e, h, i)), ("w1", w1, (e, h, i)), ("w2", w2, (e, i, h)))
        ):
            assert tuple(w.shape) == shape, f"{n}: {tuple(w.shape)} != {shape}"
        self.mesh, self.geo, self.rows, self.trim = mesh, geo, rows, trim
        banks = mesh.dram_grid_size().x
        self.gu = cmm.GateUpStreamCmm(mesh, h, i, e, rows=rows, readers=readers, trim=trim)
        self.dn = cmm.DownStreamCmm(
            mesh, h, i, e, rows=rows, readers=readers, gu=self.gu
        )  # gu=: xd asserts it gets xg's Route object (G7)
        if share is not None:
            assert share.mesh is mesh and share.geo is geo, "share: the same mesh / geo (one layer)"
            self.w_gu, self.w_dn = share.w_gu, share.w_dn
        elif cached:
            self.w_gu, self.w_dn = w0.upload(mesh)
        else:
            self.w_gu = xs.to_stream_tensor(mesh, xs.gate_up_layout(w0, w1, banks))
            self.w_dn = xs.to_stream_tensor(mesh, xs.down_layout(w2, banks))
        self.ident = share.ident if share is not None else cmm.identity_tile(mesh)
        self.act = cmm.act_tensor(mesh, i, rows)
        self.out = cmm.block_out_tensor(mesh, h)  # persistent: never deallocate
        up = lambda t, dt: ttnn.from_torch(  # noqa: E731
            t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )  # fmt: skip
        if share is not None:  # scratch consumed inside one call: the tiles run one after the other
            self.ids, self.sc = share.ids, share.sc
        else:
            self.ids = up(
                torch.zeros(1, xs.IDS_PAGE_BYTES // 2, dtype=torch.int32), ttnn.uint16
            )  # unused with a Route (accessor shapes only)
            self.sc = up(torch.zeros(e, 32), ttnn.bfloat16)
        self.route = None

    @classmethod
    def from_stock(cls, mesh, experts: es.StockExperts, rows: int = 8, trim: float = 1.0, readers: int = 2):
        """From a ``StockExperts`` that holds the host weights (``experts.w0 / w1 / w2``, full width): this chip's slice of them."""
        assert (
            experts.w0 is not None
        ), "this StockExperts has no host weights (FileExperts): pass the slice to StreamExperts directly"
        w0, w1, w2 = es.slice_weights(experts.geo, experts.w0, experts.w1, experts.w2)
        return cls(mesh, experts.geo, w0[0], w1[0], w2[0], rows, trim, readers)

    def bind(self, idx_l1, scores_l1):
        """Route = moe_front's persistent L1 shards (same core, 16 B rows).  Idempotent: re-binds only when the shard tensors changed."""
        if self.route is None or self.route.idx is not idx_l1 or self.route.scores is not scores_l1:
            self.route = cmm.make_route(self.mesh, idx_l1, scores_l1, self.geo.local_lo)
        return self.route

    def __call__(self, x, shared, idx_l1, scores_l1):
        """x ``[1,1,32,H]`` bf16 TILE DRAM (the block input), shared ``[1,1,32,H]`` bf16 TILE DRAM (moe_front's shared partial)."""
        route = self.bind(idx_l1, scores_l1)
        self.gu(x, self.ids, self.sc, self.w_gu, self.ident, self.act, route=route)
        return self.dn(self.act, self.ids, self.w_dn, self.out, route=route, shared=shared)


TILE_ROWS = 32


class StreamExpertsTiles:
    """K-V (D-796, ``QWEN4_K7_ROWS``, default OFF): the routed experts of a 64-row (B = 8 K = 7) round as TWO 32-row K-M row-group calls (``tiles`` of them) that share ONE copy of the bfp4 weights.

    Tile t is a full ``StreamExperts`` (rows 32, its own ops / ``act`` / ``out`` / Route over tile t's front shards) built with ``share=`` the first one: no second weight upload (+0 GiB over the 32-row
    build), the weights are re-streamed from DRAM per tile (the "call twice" cost, C5 of ``km_c5_window.sh`` measures it).  Per tile the result is BIT-identical to the 32-row op on that tile: the
    ops, their sha-pinned compute kernels and the routing decode are the very same objects.  ``__call__`` takes / returns per-tile lists (``xs[t]`` = the block input tile t, ``[1,1,32,H]`` TILE).
    The weight-reuse 64-row LLK path (one unpack, two row blocks: K-M follow-up 3) would replace this class behind the same call.
    """

    def __init__(self, mesh, geo: es.Geo, w0, w1=None, w2=None, tiles: int = 2, trim: float = 1.0, readers: int = 2):
        if not 2 <= tiles <= 4:
            raise ValueError(f"StreamExpertsTiles: tiles must be 2..4 (64 / 96 / 128 rows), got {tiles}")
        self.tiles, self.rows = tiles, TILE_ROWS * tiles
        first = StreamExperts(mesh, geo, w0, w1, w2, rows=TILE_ROWS, trim=trim, readers=readers)
        self.parts = [first] + [
            StreamExperts(mesh, geo, None, rows=TILE_ROWS, trim=trim, readers=readers, share=first)
            for _ in range(tiles - 1)
        ]

    @classmethod
    def from_stock(cls, mesh, experts: es.StockExperts, tiles: int = 2, trim: float = 1.0, readers: int = 2):
        assert experts.w0 is not None, "this StockExperts has no host weights (FileExperts)"
        w0, w1, w2 = es.slice_weights(experts.geo, experts.w0, experts.w1, experts.w2)
        return cls(mesh, experts.geo, w0[0], w1[0], w2[0], tiles, trim, readers)

    @property
    def outs(self):
        return [p.out for p in self.parts]

    def __call__(self, xs, shareds, idx_l1s, scores_l1s):
        for n, v in (("xs", xs), ("shareds", shareds), ("idx_l1s", idx_l1s), ("scores_l1s", scores_l1s)):
            if len(v) != self.tiles:
                raise ValueError(f"{n}: {len(v)} tiles, built for {self.tiles}")
        return [p(x, sh, i, s) for p, x, sh, i, s in zip(self.parts, xs, shareds, idx_l1s, scores_l1s)]
