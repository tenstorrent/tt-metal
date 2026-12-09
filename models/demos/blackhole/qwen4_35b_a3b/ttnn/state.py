# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-MODEL: per-chip decode STATE of the TP4 design (shapes, bytes, allocation), from ``Qwen4Config`` only.

One chip's slice (the same on every chip of the 1x4 mesh, so the capacity of one chip == the capacity per chip of the ring):
  GDN layer   fp32 recurrent state ``[users, 8, 128, 128]`` (DRAM, updated in place) + 4 conv-ring slots ``[1,1,users,2048]`` bf16
              (b2-gdn puts the ring in L1; ``ring_mem`` selects; the capacity count puts it in DRAM = the conservative side)
  QSA layer   KV pool ``[1, qusers, ctx, 2*head_dim]`` bf16 row-major ([V|K] of the chip's single kv head), compressed index keys
              ``[qusers, 1, ctx/4 + 32, 128]`` bf16 TILE, raw-key ring ``[1, qusers, 32, 128]``, KV staging ``[1,32,32,512]``
              (b2-qsa ``QsaChipStock`` state; ``qusers`` = users / dp = 16, ``ctx`` = context + 128 decode window)
  PLE         9 ring slots ``[1,4,32,2048]`` bf16 (b2-embhead ``PleDevice(ring=True)``)
  residual    ``[1,4,32,2048]`` bf16 (+ scratch copies)
Byte counts here are the TILE/row-major payload; the allocator view (``ttnn.get_memory_view``) is the truth (bank padding, alignment).
"""

from __future__ import annotations

from dataclasses import dataclass

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.config import LINEAR, TILE, Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE

DECODE_WINDOW = (
    128  # rows past the context a QSA pool keeps (b2-qsa: ctx = context + 128; row ctx-1 of user 0 is the all-zero row)
)
GDN_RING_SLOTS = 4  # conv kernel 4: 3 older slots + the slot the token is written into
PLE_SLOTS = 9  # (conv kernel - 1) * dilation


def _pad(n: int, to: int = TILE) -> int:
    return -(-n // to) * to


@dataclass(frozen=True)
class Buf:
    """One state tensor: logical ``shape``, dtype name ('bf16' | 'fp32' | 'e4m3' = raw fp8, the P2 KV pool), layout ('tile' | 'rm'), payload bytes."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    layout: str

    @property
    def bytes(self) -> int:
        item = {"bf16": 2, "fp32": 4, "e4m3": 1}[self.dtype]
        dims = list(self.shape)
        if self.layout == "tile":
            dims[-2], dims[-1] = _pad(dims[-2]), _pad(dims[-1])
        n = 1
        for d in dims:
            n *= d
        return n * item


@dataclass(frozen=True)
class StateSpec:
    """Everything one chip allocates besides weights for a decode step of ``users`` users at ``context`` tokens."""

    users: int
    context: int
    qsa_users: int  # users whose KV this chip holds (users / dp)
    ctx: int  # allocated rows per QSA user = context + DECODE_WINDOW (multiple of 128)
    gdn_layers: int
    qsa_layers: int
    gdn: tuple[Buf, ...]  # per GDN layer
    qsa: tuple[Buf, ...]  # per QSA layer
    ple: tuple[Buf, ...]
    residual: tuple[Buf, ...]
    block_table: tuple[
        Buf, ...
    ] = ()  # paged KV: the ONE per-device block map (``paged_kv.BlockMapTable``), shared by every QSA layer

    @classmethod
    def from_config(
        cls,
        cfg: Qwen4Config,
        *,
        users: int = 32,
        context: int = 8192,
        tp: int = 4,
        live: int | None = None,
        kv_pool_pages: int | None = None,
        kv_fmt: str = "bf16",
    ) -> "StateSpec":
        """``kv_fmt`` ('bf16' default | 'e4m3', P2 F1): the dtype of the KV pool (``qsa_kv``; the plain 512-wide row: 1024 B -> 512 B per token).  ``live`` = B live users (default ``users``): the GDN state / ring rows are B (the QSA pool, PLE ring and residual stay the 32-row carrier).
        ``kv_pool_pages`` (paged KV, P1): pages of 128 rows per pair pool (``PagedKV.n_pages``); the KV pool is then ``[1, 1, pages * 128, 2hd]`` (the static slab's ``qusers * ctx`` rows + the reserved pages by default) and the
        block table ``[1, 1, 32, block_rows]`` fp32 is added once per chip.  The index cache and ring stay per-lane slabs.
        """
        pc = cfg.per_chip(tp)
        live = users if live is None else live
        if not 1 <= live <= users:
            raise ValueError(f"live users {live} outside 1..{users}")
        g, q = pc.gdn, pc.qsa
        if users % q.dp:
            raise ValueError(f"users {users} do not split over dp {q.dp}")
        qusers = users // q.dp
        ctx = _pad(context + DECODE_WINDOW, 128)
        block_rows = ctx // cfg.index_compress_ratio + TILE
        if kv_fmt not in ("bf16", "e4m3"):
            raise ValueError(f"kv_fmt {kv_fmt!r}: bf16 | e4m3")
        kv_row = (
            2 * cfg.qsa_head_dim * q.kv_heads_per_chip
        )  # [V|K] of the chip's kv head(s) (plain row; the K-split's ones / pad columns are not part of this accounting)
        hid, br = cfg.hidden_size, cfg.residual_branches
        gdn = (
            Buf("gdn_state", (live, *g.state_shape), "fp32", "tile"),
            *(Buf(f"gdn_ring{i}", (1, 1, live, g.qkv_width), "bf16", "tile") for i in range(GDN_RING_SLOTS)),
        )
        qsa = (
            Buf(
                "qsa_kv",
                (1, qusers, ctx, kv_row) if kv_pool_pages is None else (1, 1, kv_pool_pages * PAGE, kv_row),
                kv_fmt,
                "rm",
            ),
            Buf("qsa_idx", (qusers, 1, block_rows, cfg.index_head_dim), "bf16", "tile"),
            Buf("qsa_idx_ring", (1, qusers, TILE, cfg.index_head_dim), "bf16", "tile"),
            Buf("qsa_staging", (1, TILE, TILE, kv_row), "bf16", "tile"),
        )
        ple = tuple(Buf(f"ple_slot{i}", (1, br, users, hid), "bf16", "tile") for i in range(PLE_SLOTS))
        res = tuple(Buf(f"residual{i}", (1, br, users, hid), "bf16", "tile") for i in range(3))  # in / out / scratch
        table = () if kv_pool_pages is None else (Buf("block_table", (1, 1, TILE, block_rows), "fp32", "rm"),)
        return cls(users, context, qusers, ctx, len(cfg.gdn_layers), len(cfg.qsa_layers), gdn, qsa, ple, res, table)

    # ---- bytes ---------------------------------------------------------------------------------------------------------
    @staticmethod
    def _sum(bufs) -> int:
        return sum(b.bytes for b in bufs)

    @property
    def gdn_layer_bytes(self) -> int:
        return self._sum(self.gdn)

    @property
    def qsa_layer_bytes(self) -> int:
        return self._sum(self.qsa)

    @property
    def total_bytes(self) -> int:
        return (
            self.gdn_layers * self.gdn_layer_bytes
            + self.qsa_layers * self.qsa_layer_bytes
            + self._sum(self.ple)
            + self._sum(self.residual)
            + self._sum(self.block_table)
        )

    def kv_bytes_per_user_token(self) -> float:
        """DRAM per (QSA user x context token) per QSA layer: the KV row + the compressed index row share (+ ring/staging excluded)."""
        kv = self.qsa[0].bytes / (self.qsa_users * self.ctx)
        idx = self.qsa[1].bytes / (self.qsa_users * self.ctx)
        return kv + idx


def allocate(mesh, buf: Buf, memory_config=None, *, zero: bool = False):
    """One state tensor on the chip. ``zero=False`` = allocation only (no write, no kernel: the capacity test);
    ``zero=True`` copies a host zero tensor in (a plain H2D write, still no kernel)."""
    import torch

    memory_config = memory_config or ttnn.DRAM_MEMORY_CONFIG
    dt = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32, "e4m3": ttnn.DataType.FP8_E4M3}[buf.dtype]
    ly = ttnn.TILE_LAYOUT if buf.layout == "tile" else ttnn.ROW_MAJOR_LAYOUT
    dev = ttnn.allocate_tensor_on_device(ttnn.Shape(buf.shape), dt, ly, mesh, memory_config)
    if zero and buf.dtype == "e4m3":  # no host float32 image / ``fill`` for FP8: zero blocks written by ``kv_pool``
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_pool

        kv_pool.zero_(dev)
    elif zero:
        tdt = {"bf16": torch.bfloat16, "fp32": torch.float32}[buf.dtype]
        host = ttnn.from_torch(torch.zeros(buf.shape, dtype=tdt), dtype=dt, layout=ly)
        ttnn.copy_host_to_device_tensor(host, dev)
    return dev


def is_linear(cfg: Qwen4Config, layer: int) -> bool:
    return cfg.layer_types[layer] == LINEAR
