# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-qsa F-QSA (a): host side of the ``sparse_sdpa`` K-split (pure python / torch, NO ttnn import: file-loadable in CPU tests).

Why: stock ``sparse_sdpa`` is core-bound per query TOKEN at small user counts (U live lanes per chip: 94.7 us at U=2 vs 8.2 us bound), so every lane
becomes ``k`` VIRTUAL query tokens that each attend to a ``1/k`` slice of the lane's selection (b2-tinytile T1 / ``bench_sdpa_split.py``).  Exact merge:

* the op is called with ``attention_sink`` = a logit ``X`` far above every real logit: out = N / (D + exp(X - m)) with m = max(l_max, X) = X, i.e. the
  UNNORMALIZED numerator times exp(-X) (the "+1" of the sink dominates the denominator);
* the KV pool row carries a constant-1 value column block: row = ``[V(256) | ones(32) | K(256)]`` (544 wide, ``v_dim`` 288), so output columns
  256..287 return D (times exp(-X)) the same way;
* ``out(lane) = sum_s N_s / sum_s D_s`` (all partials share the exp(-X) factor, it cancels).  Folded into ``post_attention`` (one group-sum matmul per
  32-row tile + reciprocal + column broadcast, see ``group_matrices`` / ``merge_matmul_ref``).

Validity: needs ``X - l_max >= ~10`` (``D_s = sum exp(l - X)`` must stay << 1); ``logit_margin_ok`` is the host check, ``SINK_X`` the default.
The row of lane l, split s is the VIRTUAL row ``l * k + s`` of the sparse query / selection / attention (rows = lanes * k <= 64).  Selection of a virtual
row: the lane's top-k block ids ``[s * 512/k, (s + 1) * 512/k)`` (a row-major VIEW of the ids as ``[lanes_total * k, 512 / k]``) expanded x4, the body
columns of the K=1 row ``[s * 2048/k, (s + 1) * 2048/k)`` and, for the LAST split only, the 64 tail columns (the 3 tail tokens + sentinels); the other
splits get 64 sentinel columns (SENT / keep 0), so every virtual row is ``2048/k + 64`` wide.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

TILE = 32
HD = 256  # value / key width of one kv head
ONES = 32  # constant-1 value columns (one tile column block)
V_DIM = HD + ONES  # sparse_sdpa v_dim = attention row width (288)
K_COL = V_DIM  # first key column of the pool row
KV_WIDTH = V_DIM + HD  # 544 = 17 x 64 B-aligned (DRAM alignment 64 B): [V | ones | K]
ROW_BYTES = KV_WIDTH * 2  # 1088
K_BYTES = K_COL * 2  # byte offset of K in a pool / query row (576)
BODY = 2048  # token budget columns of the K=1 selection row
TAIL = 64  # tail + sentinel columns (selection width 2112)
TOPK = BODY // 4  # 512 blocks
SENT = 0xFFFFFFFF
SINK_X = 40.0  # sink logit (the op multiplies the sink value by scale: the tensor holds X / scale)
MARGIN = 10.0  # required X - l_max
MAX_ROWS = 2 * TILE
VALID_K = (2, 4, 8, 16, 32)
ENV, ENV_K, ENV_X = (
    "QWEN4_QSA_KSPLIT",
    "QWEN4_QSA_KSPLIT_K",
    "QWEN4_QSA_KSPLIT_X",
)  # default OFF, except B = 4 in the V2 ring round (D-274: model.STACK_LEVERS; =0 opts out)
ENV_TRIPWIRE = (
    "QWEN4_QSA_KSPLIT_TRIPWIRE"  # N: eager K-split merge tripwire every N-th QsaShard.mixer call (default 0 = off)
)
EXP_UNDERFLOW = (
    75.0  # X - row max logit above this: exp(l - X) underflows (fp32 min normal ~ e^-87), the row's D = 0 -> 0 / 0
)


@dataclass(frozen=True)
class KSplit:
    """``k`` virtual query tokens for each of ``lanes`` live lanes of the chip (``k`` = 1 is the plain chain: no ones column, no sink)."""

    k: int
    lanes: int

    def __post_init__(self):
        if self.k != 1 and self.k not in VALID_K:
            raise ValueError(f"K-split k must be 1 or one of {VALID_K}, got {self.k}")
        if not 1 <= self.lanes <= TILE:
            raise ValueError(f"1..{TILE} live lanes, got {self.lanes}")
        if self.rows > MAX_ROWS:
            raise ValueError(f"{self.lanes} lanes x k={self.k} = {self.rows} virtual rows > {MAX_ROWS}")

    @property
    def rows(self) -> int:  # virtual query tokens (S of the sparse query [1, 32, S, 544])
        return self.lanes * self.k

    @property
    def ids_per_row(self) -> int:  # top-k block ids of one virtual row
        return TOPK // self.k

    @property
    def body_cols(self) -> int:
        return BODY // self.k

    @property
    def cols(self) -> int:  # selection width of a virtual row (TOPK of sparse_sdpa)
        return self.body_cols + TAIL

    @property
    def chunk(
        self,
    ) -> (
        int
    ):  # sparse_sdpa k_chunk_size: a multiple of 32 dividing the selection width (96 measured best, 64 for 320 / 1088 ..)
        return 96 if self.cols % 96 == 0 else 64

    @property
    def row_tiles(self) -> int:
        return -(-self.rows // TILE)

    def row(self, lane: int, s: int) -> int:
        return lane * self.k + s

    def lane_of(self, row: int) -> int:
        return row // self.k


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def pick_k(lanes: int, default: int | None = None) -> int:
    """K for ``lanes`` live lanes per chip: ``QWEN4_QSA_KSPLIT_K`` if set, else ``default`` (e.g. ``BConfig.sdpa_split_k``), else the measured table
    (b2-tinytile: U = 2 / 4 / 8 -> 16 / 8 / 8, absent = 1).  1 = no split.  Larger than 64 / lanes is clipped to the largest valid k that fits.
    """
    k = int(os.environ.get(ENV_K, 0)) or (default if default is not None else {2: 16, 4: 8, 8: 8}.get(lanes, 1))
    while k > 1 and lanes * k > MAX_ROWS:
        k //= 2
    return k


# --------------------------------------------------------------------------------------------------------------------------------------------
# D-81 program-count budget (B6-FUSION): the in-situ gain report in the format of hcdense's absorb_insitu.py
# --------------------------------------------------------------------------------------------------------------------------------------------
FLOOR_US = 5.3  # stock program floor (B6-FUSION)
LAUNCH_SAVE_US = 1.5  # D-85: launch overhead a removed program saves in a trace replay (the silicon census: full launch floor <= 4 ms for 760 programs)
EST_US_PER_LAYER = {
    2: 58.0,
    4: 44.2,
    8: 28.3,
}  # K-split estimate per QSA layer by lanes per chip (b2-tinytile bench: U = 2 / 4 / 8); absent = 0


def programs_per_layer(
    rows_per_user: int = 1, users: int = 8, tail_fused: bool = False, one_index: bool = False
) -> int:
    """Programs of one QSA layer of the FAST chain (RESULT.md census): 14; MTP (rows_per_user 2) runs the second index_tail program (+1); the plain
    chain with fewer than 4 users per chip used the 28-program stock tail before the key-less query pairs; (c) index_tail || main_tail_live: -1.
    K-split changes no count (the merge lives in post_attention). K1 (``one_index``): the rows of a user share one index_tail program: -(rows_per_user - 1).
    """
    n = 14 + (rows_per_user - 1) * (1 - int(one_index)) + (14 if rows_per_user == 1 and users < 4 else 0)
    return n - int(tail_fused)


def expected_saved_us(removed_kernel_us: float, programs_removed: int, added_kernel_us: float = 0.0) -> float:
    """D-85 gate rule (replaces ``removed x 5.3 us``): expected saved_us = kernel us of the removed programs + 1.5 us x programs_removed - kernel us added elsewhere.
    A program merged into a concurrent one hides its kernel time (the merged program runs max(a, b)): pass the SMALLER kernel as ``removed_kernel_us``.
    """
    return removed_kernel_us + LAUNCH_SAVE_US * programs_removed - added_kernel_us


def gain_event(off_us: list, on_us: list, programs_removed: int, est_us: float | None = None) -> dict:
    """The merge-gate numbers of a lever from the replay-only medians of its flag-off / flag-on runs: ``ratio`` = saved_us / (programs_removed x 5.3 us)
    (None when no program is removed: a kernel-time lever), ``ratio_vs_est`` = saved_us / the estimate (gate >= 0.5)."""
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    saved = med(off_us) - med(on_us)
    product = programs_removed * FLOOR_US
    return dict(
        replay_us_off=off_us, replay_us_on=on_us, saved_us=round(saved, 1), programs_removed=programs_removed, product_us=round(product, 1),
        ratio=round(saved / product, 2) if programs_removed else None, est_us=est_us, ratio_vs_est=round(saved / est_us, 2) if est_us else None,
    )  # fmt: skip


# --------------------------------------------------------------------------------------------------------------------------------------------
# selection tables
# --------------------------------------------------------------------------------------------------------------------------------------------
def split_tables(
    keep: torch.Tensor, fill: torch.Tensor, row0: int, ks: KSplit, ctx: int, zero: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The K=1 selection tables ``keep`` / ``fill`` [TILE, BODY + TAIL] (row ``row0 + l`` = lane l) -> [rows, cols] tables of the virtual rows.

    F-1 (audit): a virtual row whose split holds no valid token (every entry SENT: positions below (s / K) * 2048) would give ``sparse_sdpa`` an all-sentinel row;
    the op forces one valid key (sparse_sdpa_reader.cpp) and gathers pool page 0xFFFFFFFF (garbage, state dependent). Every such EMPTY row gets ONE dummy key
    ``fill[v, 0] = ctx - 1``, the all-zero pool row (V = K = 0 and ones = 0, see ``QsaChipStock`` pool init): N and D contribute exactly 0 to the merge.
    ``zero`` = that row when it is not ``ctx - 1`` (paged KV: ``kv_rows.PagedRows.zero``).
    """
    zero = ctx - 1 if zero is None else zero
    if keep.shape[-1] != BODY + TAIL or fill.shape != keep.shape:
        raise ValueError(f"tables must be [*, {BODY + TAIL}], got {tuple(keep.shape)} / {tuple(fill.shape)}")
    bc, k = ks.body_cols, ks.k
    kv = torch.zeros(ks.rows, ks.cols, dtype=keep.dtype)
    fv = torch.full((ks.rows, ks.cols), SENT, dtype=fill.dtype)
    for lane in range(ks.lanes):
        for s in range(k):
            v = ks.row(lane, s)
            kv[v, :bc] = keep[row0 + lane, s * bc : (s + 1) * bc]
            fv[v, :bc] = fill[row0 + lane, s * bc : (s + 1) * bc]
            if s == k - 1:
                kv[v, bc:] = keep[row0 + lane, BODY:]
                fv[v, bc:] = fill[row0 + lane, BODY:]
    empty = (fv == SENT).all(dim=1)
    kv[empty, 0] = 0
    fv[empty, 0] = zero
    return kv, fv


def strip_dummy(sel: torch.Tensor, ctx: int, zero: int | None = None) -> torch.Tensor:
    """``sel`` [R, cols] token rows -> the same with the F-1 dummy key (the only valid entry of a row, column 0 = ctx - 1 or ``zero``) turned back into SENT."""
    out = sel.clone()
    only = ((sel != SENT).sum(dim=1) == 1) & (sel[:, 0] == (ctx - 1 if zero is None else zero))
    out[only, 0] = SENT
    return out


def split_offsets(ctx: int, user_of: list[int], ks: KSplit, rm=None) -> torch.Tensor:
    """[rows, body_cols] int64 token offsets: virtual row of lane l = KV region start of its user + (column % 4); ``rm`` (``kv_rows``): the base is ``rm.block_base(user)`` (paged: 0)."""
    if len(user_of) != ks.lanes:
        raise ValueError(f"one user per lane: {len(user_of)} vs {ks.lanes}")
    offs = torch.zeros(ks.rows, ks.body_cols, dtype=torch.int64)
    for lane, user in enumerate(user_of):
        base = user * ctx if rm is None else int(rm.block_base(user))
        offs[lane * ks.k : (lane + 1) * ks.k] = base + torch.arange(4).repeat(ks.body_cols // 4)
    return offs


def selection_ref(ids: torch.Tensor, offsets: torch.Tensor, keep: torch.Tensor, fill: torch.Tensor) -> torch.Tensor:
    """``QsaChipStock.select_row`` (stock op chain) / selection_row kernel math: ids [R, n] block ids -> [R, 4n + TAIL] uint32-valued int64 token rows."""
    exp = (ids.to(torch.int64) << 2).repeat_interleave(4, dim=1) + offsets
    tmpl = torch.cat([exp, torch.full((ids.shape[0], TAIL), SENT, dtype=torch.int64)], dim=1)
    return (tmpl & keep.to(torch.int64)) | fill.to(torch.int64)


def selection_split_ref(
    ids: torch.Tensor, row0: int, ctx: int, user_of: list[int], keep: torch.Tensor, fill: torch.Tensor, ks: KSplit
) -> torch.Tensor:
    """K-split selection: ``ids`` [TILE, TOPK] (topk of every tile row) -> [rows, cols].  The ids are VIEWED as [TILE * k, TOPK / k] (row-major, free)."""
    view = ids.reshape(ids.shape[0] * ks.k, ks.ids_per_row)[row0 * ks.k : (row0 + ks.lanes) * ks.k]
    kv, fv = split_tables(keep, fill, row0, ks, ctx)
    return selection_ref(view, split_offsets(ctx, user_of, ks), kv, fv)


# --------------------------------------------------------------------------------------------------------------------------------------------
# attention reference (what the stock op returns with the sink) and the merge
# --------------------------------------------------------------------------------------------------------------------------------------------
def sdpa_ref(
    q: torch.Tensor, kv: torch.Tensor, sel: torch.Tensor, v_dim: int, scale: float, sink_logit: float | None = None
) -> torch.Tensor:
    """sparse_sdpa semantics in float64 (max-shifted domain, invalid index = SENT skipped).  q [H, R, W], kv [T, W] (W = v_dim + key width, the
    logit is q . kv over ALL W columns, V = kv[:, :v_dim]), sel [R, TOPK] token indices.  ``sink_logit`` X: out = N / (D + exp(X - m)), m = max(l_max, X)
    (X absent: plain softmax).  Returns [H, R, v_dim]."""
    h, r, _ = q.shape
    out = torch.zeros(h, r, v_dim, dtype=torch.float64)
    q, kv = q.double(), kv.double()
    for row in range(r):
        idx = sel[row]
        valid = idx != SENT
        rows = kv[idx[valid].to(torch.int64)]  # [n, W]
        if rows.shape[0] == 0 and sink_logit is None:
            raise ValueError("empty selection without a sink")
        logit = (q[:, row] @ rows.T) * scale  # [H, n]
        m = logit.max(dim=1).values if rows.shape[0] else torch.full((h,), -torch.inf, dtype=torch.float64)
        if sink_logit is not None:
            m = torch.maximum(m, torch.full_like(m, sink_logit))
        p = torch.exp(logit - m[:, None])
        den = p.sum(dim=1) + (torch.exp(sink_logit - m) if sink_logit is not None else 0.0)
        out[:, row] = (p @ rows[:, :v_dim]) / den[:, None]
    return out


def merge_ref(att: torch.Tensor, ks: KSplit) -> torch.Tensor:
    """att [H, rows, V_DIM] (N | D columns) -> [H, lanes, HD] = sum_s N_s / sum_s D_s."""
    a = att.double().reshape(att.shape[0], ks.lanes, ks.k, V_DIM)
    num, den = a[..., :HD].sum(2), a[..., HD : HD + 1].sum(2)
    return num / den


def sink_x() -> float:
    """The sink logit X of the chain: ``QWEN4_QSA_KSPLIT_X`` or ``SINK_X``."""
    return float(os.environ.get(ENV_X, SINK_X))


def logit_margin_ok(max_logit: float, sink_x: float = SINK_X) -> bool:
    return sink_x - max_logit >= MARGIN


def row_max_logits(q_rows: torch.Tensor, kv_rows: torch.Tensor, sel: torch.Tensor, scale: float) -> torch.Tensor:
    """The merge precondition measured: for every (head, lane) the MAX logit q . k * scale over the lane's selected tokens (``SENT`` entries skipped).
    q_rows [H, lanes, HD] (normalized + roped queries), kv_rows [T, >= HD] (the pool rows; the LAST HD columns are the keys: works for the 512 and the 544 layout),
    sel [lanes, W] token indices of the K=1 selection. Returns [H, lanes] float64 (-inf if a lane selected nothing)."""
    h, lanes, hd = q_rows.shape
    keys = kv_rows[:, -hd:].double()
    out = torch.full((h, lanes), -torch.inf, dtype=torch.float64)
    for lane in range(lanes):
        tok = sel[lane][sel[lane] != SENT].to(torch.int64)
        if tok.numel():
            out[:, lane] = ((q_rows[:, lane].double() @ keys[tok].T) * scale).max(dim=1).values
    return out


def margin_report(row_max: torch.Tensor, sink: float = SINK_X) -> dict:
    """``row_max`` [..] from ``row_max_logits`` (one or many steps / layers stacked): the K-split is exact iff every row max lies in
    [sink - EXP_UNDERFLOW, sink - MARGIN] (upper: D_s << 1 so the sink dominates; lower: exp(l - X) must not underflow, else N = D = 0). Fallbacks, in order: raise X
    (``choose_sink``), else K = 1."""
    finite = row_max[torch.isfinite(row_max)]
    hi, lo = float(finite.max()), float(finite.min())
    return dict(
        max=hi, min=lo, sink=sink, ok=bool(sink - hi >= MARGIN and sink - lo <= EXP_UNDERFLOW), x_for_max=hi + MARGIN, x_for_min=lo + EXP_UNDERFLOW,
        suggested_sink=choose_sink(hi, lo),
    )  # fmt: skip


def choose_sink(row_max_hi: float, row_max_lo: float) -> float | None:
    """A sink X that keeps every row max in the valid window, or None (spread > EXP_UNDERFLOW - MARGIN = 65: use K = 1). X is rounded up to a multiple of 5."""
    if row_max_hi - row_max_lo > EXP_UNDERFLOW - MARGIN:
        return None
    x = row_max_hi + MARGIN + (EXP_UNDERFLOW - MARGIN - (row_max_hi - row_max_lo)) / 2  # centre the window
    return float(-(-x // 5) * 5)


def d_column_ok(att: torch.Tensor, limit: float = 1e-2) -> bool:
    """Debug guard on the sparse_sdpa output [H, rows, V_DIM] of a K-split chain: with the sink dominating, the denominator columns are ~ sum exp(l - X) << 1;
    a violated margin makes a partial self-normalized (its D column -> 1)."""
    return bool((att[..., HD:].float().abs().amax() < limit).item())


def tripwire(att: torch.Tensor, limit: float = 1e-2) -> dict:
    """Runtime tripwire of the K-split merge on the sparse_sdpa output ``att`` [.., rows, V_DIM] (host copy, every virtual row of the chain): ``finite``, ``dmax`` = absmax of the
    denominator (ones) columns (UPPER side violated: a split self-normalizes, D -> 1; must stay < ``limit``) and ``nmax`` = absmax of the numerator columns (LOWER side
    violated: exp(l - X) underflows, N = D = 0 on EVERY row, the merged output is exactly 0; must be > 0 somewhere: single rows may be exactly 0, the empty splits are). ``ok`` = all three.
    """
    a = att.float()
    fin = bool(torch.isfinite(a).all())
    dmax, nmax = float(a[..., HD:].abs().amax()), float(a[..., :HD].abs().amax())
    return dict(ok=bool(fin and dmax < limit and nmax > 0.0), finite=fin, dmax=dmax, nmax=nmax)


def tripwire_every() -> int:
    """``QWEN4_QSA_KSPLIT_TRIPWIRE=N`` (default 0 = off): ``QsaShard.mixer`` runs the tripwire on every N-th eager K-split call (never in a trace)."""
    return int(os.environ.get(ENV_TRIPWIRE, "0"))


KV_WIDTH_E4M3 = (
    KV_WIDTH + 32
)  # 576: the raw fp8_e4m3 K-split pool row [V | ones | K | pad 32] (``kv_layout``: 544 B is not 64 B aligned); K is still at K_COL


def strip_ones(x: torch.Tensor) -> torch.Tensor:
    """A K-split pool tensor [.., 544] (bf16) or [.., 576] (fp8_e4m3, K at the same column, 32 pad columns after it) -> the plain [V | K] [.., 512] view (drops the ones and the pad columns); the plain width 512 is returned
    unchanged, and so is anything NARROWER (no pool row is narrower than 512: toy tensors of the host tests); a width ABOVE 512 that is not a known K-split width is an ERROR (it used to be returned unconverted, which
    hid a 576-wide pool)."""
    w = x.shape[-1]
    if w in (KV_WIDTH, KV_WIDTH_E4M3):
        return torch.cat([x[..., :HD], x[..., K_COL : K_COL + HD]], dim=-1)
    if w > 2 * HD:
        raise ValueError(
            f"strip_ones: width {w} is above the plain pool row (512) and is neither of the K-split widths (544 / 576)"
        )
    return x


# --------------------------------------------------------------------------------------------------------------------------------------------
# post_attention merge as tile math (what the compute kernel does)
# --------------------------------------------------------------------------------------------------------------------------------------------
def group_matrices(row0: int, ks: KSplit) -> list[torch.Tensor]:
    """One [TILE, TILE] 0/1 matrix per 32-row tile t of the attention: ``G_t[row0 + l, v - 32 t] = 1`` for every virtual row v = l * k + s of lane l inside the
    tile (groups never straddle tiles: k | 32).  ``sum_t G_t @ X_t`` puts the per-lane sum of the k split rows on OUTPUT tile row ``row0 + l`` (the lane's
    tile row of the gate / out-proj); every other output row is exactly 0."""
    if row0 + ks.lanes > TILE:
        raise ValueError(f"lanes row0 {row0} + {ks.lanes} exceed {TILE}")
    mats = [torch.zeros(TILE, TILE) for _ in range(ks.row_tiles)]
    for lane in range(ks.lanes):
        for s in range(ks.k):
            v = ks.row(lane, s)
            mats[v // TILE][row0 + lane, v % TILE] = 1.0
    return mats


def dead_tile(row0: int, ks: KSplit) -> torch.Tensor:
    """[TILE, TILE] tile: 1 on the output rows that are NOT live lanes (their denominator sum is 0; adding 1 keeps reciprocal finite: 0 * 1 = 0)."""
    t = torch.ones(TILE, TILE)
    t[row0 : row0 + ks.lanes] = 0.0
    return t


def merge_matmul_ref(att_rows: torch.Tensor, row0: int, ks: KSplit) -> torch.Tensor:
    """One head: att_rows [rows, V_DIM] bf16-valued -> [TILE, HD] = (sum_t G_t @ N_t) * 1 / (sum_t G_t @ D_t + dead), the compute kernel's order.  Float32 math."""
    out_n = torch.zeros(TILE, HD)
    out_d = torch.zeros(TILE, ONES)
    for t, g in enumerate(group_matrices(row0, ks)):
        tile = torch.zeros(TILE, V_DIM)
        part = att_rows[t * TILE : (t + 1) * TILE].float()
        tile[: part.shape[0]] = part
        out_n += g @ tile[:, :HD]
        out_d += g @ tile[:, HD:]
    den = out_d + dead_tile(row0, ks)[:, :ONES]
    return out_n * (1.0 / den[:, :1])


# --------------------------------------------------------------------------------------------------------------------------------------------
# pool / query row layouts (bytes the writer kernels produce)
# --------------------------------------------------------------------------------------------------------------------------------------------
def kv_row(v: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Pool row [V(256) | ones(32) | K(256)] of one token (bf16)."""
    return torch.cat([v.bfloat16(), torch.ones(ONES, dtype=torch.bfloat16), k.bfloat16()])


def kv_rows(v: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """History rows: v, k [..., HD] -> [..., KV_WIDTH] = [V | ones | K] (bf16), the pool layout of the K-split chain."""
    ones = torch.ones(*v.shape[:-1], ONES, dtype=torch.bfloat16)
    return torch.cat([v.bfloat16(), ones, k.bfloat16()], dim=-1)


def query_rows(qn: torch.Tensor, ks: KSplit, width: int = KV_WIDTH) -> torch.Tensor:
    """Sparse query of ONE head: qn [lanes, HD] (normalized + roped) -> [rows, width] (544; 576 for the fp8_e4m3 pool): zeros over V | ones (and the pad after q), the lane's q replicated on its k rows at K_COL."""
    if width not in (KV_WIDTH, KV_WIDTH_E4M3):
        raise ValueError(f"query_rows: width {width} is not a K-split query width (544 / 576)")
    out = torch.zeros(ks.rows, width, dtype=torch.bfloat16)
    out[:, K_COL : K_COL + HD] = qn.bfloat16().repeat_interleave(ks.k, dim=0)
    return out
