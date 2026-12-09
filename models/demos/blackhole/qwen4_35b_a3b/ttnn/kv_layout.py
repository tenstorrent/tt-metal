# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The ONE source of the KV pool row geometry (P2 "F1": b5-model ``p2/P2_F1_CPU_SPEC_v2.md`` s2 / s3, ``P2_F1_CPU_SPEC_v3.md`` s3).  Pure python: stdlib only, no torch / ttnn (file-loadable in CPU tests).

``KvLayout(fmt, ksplit)`` answers every width / offset question about a pool row and its sparse query row, in ELEMENTS and in BYTES, for the bf16 pool (today) and the raw fp8_e4m3 pool:

    plain          [V 256 | K 256]                                 512 elements   bf16 1024 B   e4m3  512 B
    K-split bf16   [V 256 | ones 32 | K 256]                       544 elements   bf16 1088 B
    K-split e4m3   [V 256 | ones 32 (0x38) | K 256 | pad 32 (0x00)] 576 elements   e4m3  576 B   (544 B is not 64 B aligned: ``sparse_sdpa`` refuses it)

K sits at ``k_col`` (256 plain, 288 K-split) in every format.  It is NOT at ``row_cols - head_dim``: that is 288 only for the bf16 K-split row, and 32 columns further right for the e4m3 one (a silent K shift by 32 columns that reads
K[32:256] + the pad).  The sparse query row is bf16 and as wide as the pool row in elements (``q_cols``): K-split e4m3 Q = ``[0 (288) | q (256) | 0 (32)]`` = 1152 B, q at BYTE 576 in both K-split formats.

``PoolPlan`` is the placement arithmetic of the per-layer pool (one tensor per layer: ``sparse_sdpa`` takes a single ``kv`` tensor; no chunking, D-486 / ``p2/P2_POOL_CHUNKING_v1.md``): per-bank bytes, the SUM rule and the largest-block rule of the W0 probe (D-484).
"""

from __future__ import annotations

from dataclasses import dataclass

FMTS = ("bf16", "e4m3")
ENV_FMT = "QWEN4_KV_FMT"  # default bf16; e4m3 = the raw fp8 pool (P2 F1); parsed ONCE, in ``qsa_flag.kv_fmt``
HD = 256  # key / value width of the one kv head
ONES = 32  # constant-1 value columns of the K-split row (one tile column block)
ALIGN = 64  # DRAM read alignment: ``sparse_sdpa`` needs (row elements * element size) % 64 == 0
ELEM_BYTES = {"bf16": 2, "e4m3": 1}
ONES_BYTE = 0x38  # e4m3 1.0
PAGE = 128  # rows per KV page (= ``server.page_pool.PAGE``; pinned equal by the layout test)
IDX_BYTES = 64  # the compressed-index key bytes per token slot of one layer
BANKS = 8  # DRAM banks per Blackhole chip
LAYERS = 11  # 10 QSA layers + the MTP draft layer


@dataclass(frozen=True)
class KvLayout:
    fmt: str = "bf16"
    ksplit: bool = False
    head_dim: int = HD

    def __post_init__(self):
        if self.fmt not in FMTS:
            raise ValueError(f"KvLayout fmt {self.fmt!r}: expected one of {FMTS}")

    # ---- columns (elements)
    @property
    def elem_bytes(self) -> int:
        return ELEM_BYTES[self.fmt]

    @property
    def ones_cols(self) -> int:
        return ONES if self.ksplit else 0

    @property
    def k_col(self) -> int:
        """First key column of the pool row (and of the sparse query row)."""
        return self.head_dim + self.ones_cols

    @property
    def pad_cols(self) -> int:
        """Zero columns after K that make the row a multiple of ``ALIGN`` bytes (e4m3 K-split only: 544 B -> 576 B)."""
        return (-(self.k_col + self.head_dim) * self.elem_bytes % ALIGN) // self.elem_bytes

    @property
    def row_cols(self) -> int:
        return self.k_col + self.head_dim + self.pad_cols

    @property
    def v_dim(self) -> int:
        """``sparse_sdpa`` v_dim = the attention row width: V (+ the ones block)."""
        return self.head_dim + self.ones_cols

    @property
    def q_cols(self) -> int:
        """Sparse query row width in elements: ``sparse_sdpa`` needs Q and K to agree on the last dimension."""
        return self.row_cols

    # ---- bytes
    @property
    def row_bytes(self) -> int:
        return self.row_cols * self.elem_bytes

    @property
    def ones_byte_col(self) -> int:
        """Byte offset of the ones block in a pool row."""
        return self.head_dim * self.elem_bytes

    @property
    def pool_k_byte(self) -> int:
        """Byte offset of K in a POOL row (288 e4m3 K-split, 576 bf16 K-split, 256 / 512 plain)."""
        return self.k_col * self.elem_bytes

    @property
    def q_row_bytes(self) -> int:
        return self.q_cols * 2  # the sparse query is bf16 in every pool format

    @property
    def q_k_byte(self) -> int:
        """Byte offset of q in a QUERY row (bf16 elements): 576 in both K-split formats (the writer kernels hard-code it)."""
        return self.k_col * 2

    @property
    def dtype_name(self) -> str:
        return {"bf16": "bfloat16", "e4m3": "FP8_E4M3"}[self.fmt]

    def check_width(self, cols: int) -> int:
        """``cols`` must be exactly this layout's row width (a helper that took any width silently returned an unconverted 576-wide tensor)."""
        if cols != self.row_cols:
            raise ValueError(
                f"row width {cols} is not the {self.fmt}{' K-split' if self.ksplit else ''} row width {self.row_cols}"
            )
        return cols

    # ---- capacity
    @property
    def bytes_per_token_layer(self) -> int:
        """Pool bytes of one token slot of one layer: the row (64 B DRAM stride) + the index key bytes."""
        return -(-self.row_bytes // ALIGN) * ALIGN + IDX_BYTES

    def bytes_per_user_token(self, layers: int = LAYERS) -> int:
        return self.bytes_per_token_layer * layers


def kv_bytes(layout: KvLayout, users: int, ctx: int) -> int:
    """One chip's KV pool of one layer for the static slab: ``users x ctx`` rows (the former ``users * ctx * 2 * head_dim * 2``)."""
    return users * ctx * layout.row_bytes


# ----------------------------------------------------------------------------------------------------------------------- pool placement (W0 / D-484)
def per_bank_bytes(rows: int, row_bytes: int, banks: int = BANKS) -> int:
    """Bytes one bank holds of an interleaved row-major tensor of ``rows`` rows (page = row, round robin over the banks)."""
    return -(-rows // banks) * (-(-row_bytes // ALIGN) * ALIGN)


@dataclass(frozen=True)
class PoolPlan:
    """The pool of ONE layer on one chip: ONE tensor of ``n_pages`` pages of ``PAGE`` rows (``sparse_sdpa`` takes a single ``kv`` tensor, so a layer's pool is not split; D-486: the free tail is one contiguous block per bank,
    the rule is the SUM rule, no chunking, ``p2/P2_POOL_CHUNKING_v1.md``) + the layer's index tensor.  The arithmetic the boot sizing and the capacity tests use.
    """

    layout: KvLayout
    n_pages: int

    def __post_init__(self):
        if self.n_pages <= 0:
            raise ValueError(f"n_pages {self.n_pages}")

    @property
    def n_rows(self) -> int:
        return self.n_pages * PAGE

    def tensor_shape(self) -> tuple[int, int, int, int]:
        return (1, 1, self.n_rows, self.layout.row_cols)

    def bank_bytes(self) -> int:
        """Bytes per DRAM bank of the layer's row tensor (the block the allocator needs contiguous in every bank)."""
        return per_bank_bytes(self.n_rows, self.layout.row_bytes)

    def idx_bank_bytes(self) -> int:
        """Per-bank bytes of the layer's index tensor (``IDX_BYTES`` per token slot)."""
        return per_bank_bytes(self.n_rows, IDX_BYTES)

    def total_bank_bytes(self, layers: int = LAYERS) -> int:
        """Per-bank bytes of the whole pool: ``layers`` x (the row tensor + the index tensor)."""
        return layers * (self.bank_bytes() + self.idx_bank_bytes())

    def fits(
        self,
        free_bank_bytes: int,
        layers: int = LAYERS,
        reserve_bank_bytes: int = 0,
        largest_free_block: int | None = None,
    ) -> bool:
        """The SUM rule (D-486) plus the block rule: the pool of every layer fits the free per-bank bytes minus a reserve, and ONE layer tensor fits the largest contiguous free block per bank (a tensor of S bytes is placeable iff S / 8
        <= that block).  ``largest_free_block`` = None assumes the pure-build state W0 measured (one contiguous tail per bank: largest block == free bytes); the reserve comes off the block as well.
        """
        room = free_bank_bytes - reserve_bank_bytes
        block = room if largest_free_block is None else min(room, largest_free_block - reserve_bank_bytes)
        return self.total_bank_bytes(layers) <= room and self.bank_bytes() <= block


def free_bank_bytes(free_gib_per_chip: float) -> int:
    """Per-bank free bytes from the W0 per-chip free DRAM (GiB), banks equally loaded."""
    return int(free_gib_per_chip * (1 << 30)) // BANKS
