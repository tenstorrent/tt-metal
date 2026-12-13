# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA (Qwen sparse attention) PREFILL of one user's chunk, per chip (TP=4), on the 1x4 mesh.

Owner: QSA prefill agent. Caller: tt/prefill.py (prefill pipeline), one call per QSA layer per chunk.

API
  qp = QsaPrefill(mesh, state)                    # state: tt/device_state.DeviceState (caches, block table)
  y  = qp(L, x, slot=u, pos0=p0, S=S)             # x [1, 1, Sp, 2048] bf16 TILE replicated (attn GR output of
                                                  # tokens p0 .. p0 + S - 1; Sp = S rounded up to 32)
  -> y [1, 1, Sp, 2048] bf16 TILE per chip = this chip's o_proj partial (heads 4c..4c+3, gate applied); the caller
     all-reduces. Rows >= S are padding (finite, ignore).
  Side effect: user `slot`'s caches of layer L (state.qsa[L]: kv, kc, tail; decode layouts of tt/mk/qsa_stage.py) hold
  tokens 0 .. p0 + S - 1 afterwards (qsa_ref.prefill_user contract); tokens < p0 must already be there (earlier chunks
  / prefix reuse: the tail group of the previous chunk completes inside this one).

Math (qsa_ref.py / reference/model.py qsa): per chip x @ W [2048, 3200] -> q (4 x 256) | gate (4 x 256) | k | v |
q_idx (4 x 128) | k_idx (128) (columns of this file's weight layout); q, k, q_idx RMSNorm(1 + w) + partial RoPE (dims
0..63, theta 1e7); kv rows = k | v (bf16); compressed keys = RoPE_{4g}(RMSNorm(1 + w)(mean of the 4 raw k_idx)) of the
groups completed in this chunk (the previous chunk's tail rows are read back); new tail = the incomplete group's raw
k_idx (fp32). Per query p: cg = (p + 1) // 4; cg > 512: scores s_g = sum_h relu(q_idx_h . kc_g) / sqrt(128) (fp32),
top-512 groups (ties -> lower index) + the tail tokens 4 cg .. p; else causal. Attention (scale 1/16, GQA 4 q heads on
the chip's KV head), * sigmoid(gate), o_proj slice.

Device program per call (version 1, "ttnn + 2 custom DM kernels"):
  projections (ttnn.linear) -> norms / RoPE (ttnn eltwise fp32) -> kv / kc / tail cache writes (kernels/prefill/
  qsa_pf_copy.cpp, list-driven page copies through the block table) -> gather of the user's K/V (0 .. T-1) and kc rows
  from the paged caches (same kernel) -> per query chunk: indexer scores (ttnn.matmul fp32, relu, head sum) ->
  qsa_pf_sel.cpp (exact top-512 per row, writes the row's additive mask) -> ttnn SDPA with the mask (+ a block map
  that skips causally invisible blocks) -> * sigmoid(gate) -> o_proj.
"""

from __future__ import annotations

import math
import os

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.gen_core import TAIL_ROW, TAIL_SLOTS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R
from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill_weights import (  # noqa: F401
    C_END,
    C_G,
    C_IK,
    C_IQ,
    C_K,
    C_Q,
    C_V,
    DEFAULT_CACHE,
    NCHIP,
    host_weights,
    random_host_weights,
)

MF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from models.autoports.qwen_qwen4_35b_a3b.tt import pf_desc  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ksrc  # noqa: E402

KDIR = os.path.join(ksrc.MODEL_DIR, "kernels", "prefill")
# QWEN4_QSA_PRO_ITEMS=1: the prologue's work items are (tile-row, unit) pairs over every core (qsa_pf_pro_dm.cpp
# QPRO_ITEMS; the units are independent, same math) instead of one tile-row per core with its 10 units in a row
PRO_ITEMS = os.environ.get("QWEN4_QSA_PRO_ITEMS", "0") == "1"
# QWEN4_QSA_KVTILE_P=P (1, 2, 4, 8, 16; 1 = off): the dense K / V gather's 32-row groups split into P column parts
# (qsa_pf_kvtile.cpp QKV_PARTS): P x more work items over the RISCs, same bytes
KVTILE_P = int(os.environ.get("QWEN4_QSA_KVTILE_P", "1"))
# dense chunks (no sparse rows): the additive mask (qsa_pf_selt.cpp mode 0, no scores) and the SDPA block map depend on
# (p0, nvalid, rows, Tp) only, the same for every QSA layer of a chunk: built once per chunk (n x Tp <= 4M), freed in
# release(). Default on after results/mc1: logits + carried state bitwise at 150 / 1K / 4K
MASK_CACHE = int(os.environ.get("QWEN4_QSA_MASK_CACHE", "1"))
_MCACHE: "dict" = {}


def _mc_get(key, make):
    if not MASK_CACHE:
        return make()
    v = _MCACHE.pop(key, None)
    if v is None:
        v = make()
        while len(_MCACHE) >= 8:
            ttnn.deallocate(_MCACHE.pop(next(iter(_MCACHE))))
    _MCACHE[key] = v
    return v


QSA_LAYERS = tuple(range(3, 40, 4))
BLOCK_TOK = 128
FP32, BF16 = ttnn.float32, ttnn.bfloat16
COPY_SCR = 1024 + 8 * 4096  # per RISC (qsa_pf_copy.cpp)
KVTILE_SCR = 1024 + 32 * 1024 + 16 * 2048  # per RISC (qsa_pf_kvtile.cpp)
KVPACK_SCR = 1024 + 4 * (2304 + 4 * 1024)  # per RISC (qsa_pf_kvpack.cpp)


# K1-0 (tbperf): QWEN4_KV_FQ = 1 bfp8_b | 2 int8 per-row (k / v) scale | 3 e4m3: the cache rows [.., S, 512] (k | v,
# bf16 TILE) are rounded to that format's value grid and kept as bf16 (decode: qsa_common.hpp fq_row)
KV_FQ = int(os.environ.get("QWEN4_KV_FQ", "0"))
# K1-3 (tbperf) QWEN4_KV_FMT=bfp8: the cache holds bfp8_b group pages (tt/kvfmt.py): the chunk's rows are packed into
# them on the RISC-V (qsa_pf_kvpack.cpp) and the dense K / V gather decodes them (qsa_pf_kvtile.cpp KV_BFP8)
KV_BFP8 = os.environ.get("QWEN4_KV_FMT", "bf16") == "bfp8"
assert not (KV_BFP8 and KV_FQ), "QWEN4_KV_FMT=bfp8 rounds the rows itself: QWEN4_KV_FQ must be 0"


def _kv_fq(t):
    if KV_FQ == 0:
        return t
    if KV_FQ == 1:  # one exponent per 16 consecutive dims of a token (tile face row)
        return ttnn.typecast(ttnn.typecast(t, ttnn.bfloat8_b), BF16)
    if KV_FQ == 3:
        rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)  # ttnn's FP8_E4M3 typecast is ROW_MAJOR only
        return ttnn.to_layout(ttnn.typecast(ttnn.typecast(rm, ttnn.DataType.FP8_E4M3), BF16), ttnn.TILE_LAYOUT)
    shp = t.shape
    halves = []
    for j in range(2):
        x = ttnn.typecast(ttnn.slice(t, (0, 0, 0, 256 * j), (shp[0], shp[1], shp[2], 256 * (j + 1))), FP32)
        sc = ttnn.typecast(
            ttnn.typecast(ttnn.multiply(ttnn.max(ttnn.abs(x), dim=-1, keepdim=True), 1.0 / 127.0), BF16), FP32
        )
        q = ttnn.clamp(ttnn.round(ttnn.div(x, ttnn.maximum(sc, 1e-30))), -127.0, 127.0)
        halves.append(ttnn.typecast(ttnn.multiply(q, sc), BF16))
    return ttnn.concat(halves, dim=3)


KVRM_SCR = 1024 + 2 * 32 * 1024 + 64  # per RISC (qsa_pf_kvrm.cpp)
KVRM_SCR_BFP8 = KVRM_SCR + 8 * 2304  # + raw bfp8 group pages after the 64 B tail (KV_BFP8)
SP_TOPK = 2080  # sparse_sdpa index row: 512 groups x 4 + <= 3 incomplete-group tokens, padded to 65 x 32
IDX_SCR = 2 * SP_TOPK * 4 + 4096  # per RISC (qsa_pf_idx.cpp)


CTX_POW2_MAX = 8192  # context buckets: powers of two 128 .. 8192, then multiples of 8192


def ctx_bucket(T, Sp):
    """the context length every attention shape of a chunk uses (K / V rows, mask columns, score row stride, CB sizes):
    the smallest bucket >= max(T, Sp). Positions >= T are zero K / V rows, always masked: one program set per
    (Sp, bucket), so no program compiles after QsaPrefill.warm"""
    n = max(T, Sp, 128)
    if n <= CTX_POW2_MAX:
        return 1 << (n - 1).bit_length()
    return (n + CTX_POW2_MAX - 1) // CTX_POW2_MAX * CTX_POW2_MAX


def sparse_q_chunk(Tp):
    """query rows per sub-chunk on the sparse path (QSA_PF_SPARSE_MIN): fp32 scores [rows, Tp / 4] <= 512 MiB (no mask;
    the dense path's 2048-row floor would make them 2 GiB at a 1M bucket)"""
    return max(512, (1 << 29) // Tp // 128 * 128)


def ctx_buckets(Sp, max_ctx):
    """every context bucket a chunk of Sp rows can use with contexts <= max_ctx"""
    out, b = [], ctx_bucket(Sp, Sp)
    while True:
        out.append(b)
        if b >= max_ctx:
            return out
        b = ctx_bucket(b + 1, Sp)


def _transient_over(Sp, Tc):
    """a chunk of Sp > 1024 rows at context bucket Tc exceeds prefill.QSA_TRANSIENT_MAX, so prefill.chunk_at halves
    every chunk that could produce the pair (Sp, Tc): QsaPrefill.warm skips it (at 1M: 784 -> 547 calls, and no
    8192 x 1M transients)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import QSA_TRANSIENT_MAX, qsa_transient

    return qsa_transient(Sp, Tc) > QSA_TRANSIENT_MAX


def _past_512(Tc):
    """every chunk of context bucket Tc (> 8192: ends in (Tc - 8192, Tc]) ends past prefill.PF_512_ABOVE"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import PF_512_ABOVE

    return bool(PF_512_ABOVE) and Tc > 8192 and Tc - 8192 >= PF_512_ABOVE


# QSA_PF_LONG auto: the in-L1 selection scratch (12 gmax + 88 KB per RISC, 2 RISCs < 1200 KB) holds score rows up to
# 43008 groups (172032 tokens); longer rows take the streamed path
LONG_AUTO_GMAX = 43008


def rup(a, b):
    return (a + b - 1) // b * b


# ------------------------------------------------------------------------------------------------------- module
class QsaPrefill:
    def __init__(self, mesh, state, layers=QSA_LAYERS, host_w: dict | None = None, cache_dir: str = DEFAULT_CACHE,
                 q_chunk: int | None = None, debug: bool = False, score_kernel: bool = True,
                 mask_tiles: bool = True, prologue_kernel: bool = True, wdtype: str = "bf16",
                 mask_bf8: bool = True, sdpa_chunks: tuple = (128, 256), dense_src: dict | None = None,
                 bound: dict | None = None):  # fmt: skip
        """host_w: {L: host_weights dict} (default: from the checkpoint via the cache files).
        dense_src: {L: {"qsa_in": decode qkv Matvec (h.mv_in), "qsa_out": decode o_proj Matvec (h.mv_out)}}: the
        projection / o_proj weights are then gathered per call from the decode copy (tt/prefill_gather.py) into one
        shared one-layer scratch (no prefill copy; only the norm weights come from host_w)"""
        self.mesh, self.state = mesh, state
        # bisect switches (environment, read once here):
        #   QSA_PF_OWN_W=1    own projection / o_proj weights even when dense_src is given (no decode-copy gather)
        #   QSA_PF_NOBUCKET=1 the pre-477a679f240 geometry: context Tp = T rounded to 128, indexer rows rup(r + S, 128),
        #                     score stride rup(G, 32), scores by position, kc pooling by slice / concat / pad (shapes
        #                     then depend on pos0 / S: programs compile after warm-up)
        if os.environ.get("QSA_PF_OWN_W", "0") == "1":
            dense_src = None
        self.nobucket = os.environ.get("QSA_PF_NOBUCKET", "0") == "1"
        #   QSA_PF_SPLIT=0    every chip scores and selects every row (the indexer is replicated: 4x the work); default
        #                     (validated qsa_pf_split2): each chip scores / selects its quarter of the tile-rows, the
        #                     selection bits all-gathered, every chip the whole mask from them
        self.split = os.environ.get("QSA_PF_SPLIT", "1") == "1"
        #   QSA_PF_FIXED_MM=0 ttnn.linear's own program config (depends on M: chunked != one-shot, pad count changes real
        #                     rows by 1 ulp); default (validated qsa_pf_split2): one program config whose K blocking does
        #                     not depend on the row count (every row's result the same for any chunking / bucket)
        self.fixed_mm = os.environ.get("QSA_PF_FIXED_MM", "1") == "1"
        #   QSA_PF_FINE=0     the split's selection with one tile-row per work unit; default (validated qsa_pf_fine, 32K:
        #                     41.6 -> 15.4 ms): one row per unit (qsa_pf_selt2.cpp mode 1; a chip has only ntr / 4
        #                     tile-rows). The mask from the bits stays qsa_pf_selt.cpp mode 2 (selt2's key-tile quarters
        #                     measured 32.1 vs 30.1 ms)
        self.fine = os.environ.get("QSA_PF_FINE", "1") == "1"
        #   QSA_PF_FASTMASK   (default 1, validated qsa_pf_fm) the split's mask from bits with the bf8 fast paths
        #                     (qsa_pf_selt2.cpp mode 2); 0: selt mode 2
        self.fastmask = os.environ.get("QSA_PF_FASTMASK", "1") == "1"
        # _bits_shape; default since l1m_serve262k_b (262K rand: selection exact 32/32, pcc 0.999596 = unpadded)
        self.bits_pad = os.environ.get("QSA_PF_BITS_PAD", "1") == "1"
        #   QSA_PF_KVTILE     (default 1 since l1m_kvtile: bytes equal to the unfused gather at 32K / 100003 / 262K / 1M
        #                     with a permuted block table; 262K rand selection unchanged) the dense K / V gather as one kernel (qsa_pf_kvtile.cpp: paged rows ->
        #                     K, V TILE) instead of zeros + row gather + to_layout + 2 slices (~1 s per call at 1M);
        #                     QSA_PF_KVTILE_CHECK=1 also runs the unfused path and asserts the same bytes
        self.kvtile = os.environ.get("QSA_PF_KVTILE", "1") == "1"
        self.kvtile_check = os.environ.get("QSA_PF_KVTILE_CHECK", "0") == "1"
        #   QSA_PF_SPARSE_MIN (opt-in, 0 = off) context buckets Tp >= this run the attention through
        #                     ttnn.transformer.sparse_sdpa over each row's selected tokens (no mask, no dense K / V tiles):
        #                     rows [v | k] (qsa_pf_kvrm.cpp), q [0 | q] padded to 32 heads, index rows from the split's
        #                     bits (qsa_pf_idx.cpp). Not bitwise equal to the masked SDPA (summation order)
        self.sparse_min = int(os.environ.get("QSA_PF_SPARSE_MIN", "0"))
        self.sparse_kch = int(os.environ.get("QSA_PF_SPARSE_KCH", "160"))
        self._qpad = {}  # n -> the q buffer's copy tables (sparse path)
        self._zpage = None  # one zero page [1, 1, 1, 256] bf16 (sparse path)
        # QSA_PF_DZERO=1: the row-major zero buffers of the cache writes (raw fp32 rows, kcb) filled on the device from
        # the zero page (ttnn.zeros fills row-major tensors on the host and uploads them: ~4 MB per call). Bitwise
        self.dzero = os.environ.get("QSA_PF_DZERO", "1") == "1"
        self._ztbl = {}  # rows -> copy table zero page -> rows 0 .. rows - 1
        # QSA_PF_SPARSE_PAIR=1 (with QSA_PF_SPARSE_MIN): the chip pair sharing a KV head splits the rows (_sparse_pair)
        self.sparse_pair = os.environ.get("QSA_PF_SPARSE_PAIR", "0") == "1"
        self.sparse_pair_check = os.environ.get("QSA_PF_SPARSE_PAIR_CHECK", "0") == "1"
        # QSA_PF_SPARSE_CMP=1 (debug, slow): per sparse call also the masked dense SDPA on the same selection; the last
        # valid tile-row of both vs an fp32 torch reference (q / K / V / mask read back): rel errors printed
        self.sparse_cmp = os.environ.get("QSA_PF_SPARSE_CMP", "0") == "1"
        # QSA_PF_SPARSE_SHIFT=1: sparse_sdpa keeps q . k in bf16 (its QK / max / sum CBs) and real scores are large, so
        # each row's scores are shifted by c = q . mu (mu: mean key of the context head) before that rounding: the kv
        # rows get a 33rd key tile column [1, 0..] and q the column [-c, 0..] (softmax is shift-invariant per row)
        self.sparse_shift = os.environ.get("QSA_PF_SPARSE_SHIFT", "0") == "1"
        self.kvw = 544 if self.sparse_shift else 512  # kv row / q row width (elements)
        self._mu = None  # the call's [1, 1, 256, 32] bf16 mean-key matrix (column 0)
        # QSA_PF_SCORE2=1: indexer scores by qsa_pf_score2_* (work units of 64 group tiles over every core, batched K
        # reads, no write round trip per tile): the same per-tile operations, so the same bytes. _CHECK=1 runs both
        # kernels per call and asserts equal score bytes
        # QSA_PF_SELBM=1 (QSA_PF_LONG selection, mode 1): exact top-512 from the keys >= a block-maximum threshold
        # (qsa_pf_selt2.cpp select_row_bm): the same bits, tau and gcut with two cheap passes instead of the histogram
        self.selbm = os.environ.get("QSA_PF_SELBM", "0") == "1"
        # QSA_PF_SELBM_HINT=1 (with SELBM): each RISC selects a contiguous block of rows and tries the previous row's
        # threshold first (one pass over the scores when >= 512 keys reach it): the same selection
        self.selbm_hint = os.environ.get("QSA_PF_SELBM_HINT", "0") == "1"
        self.score2 = os.environ.get("QSA_PF_SCORE2", "0") == "1"
        self.score2_check = os.environ.get("QSA_PF_SCORE2_CHECK", "0") == "1"
        # QSA_PF_SCBM=1 (with SCORE2 + SELBM): the score writer also emits each row's 32-group block maxima, so the
        # SELBM selection reads them instead of making its own pass over the scores. Same maxima: same selection
        self.scbm = os.environ.get("QSA_PF_SCBM", "0") == "1"
        self._bmt = None  # the current chunk's block maxima [1, 1, n, Gp / 32] u32
        self.score2_r = int(os.environ.get("QSA_PF_SCORE2_R", "1"))  # tile-rows per score2 unit (K reads shared)
        self._pairt = {}  # n -> the pair split's per-chip copy tables
        #   QSA_PF_SDPA_PRESCALE=1 (opt-in until gated) q * SCALE and SDPA scale 1: no mask copy inside ttnn SDPA;
        #                     QSA_PF_SDPA_PRESCALE_CHECK=1 also runs the scaled SDPA and asserts the same output bits
        # default since l1m_serve1m: SDPA output bitwise equal at 32768 / 262144 / 100003 (permuted block table)
        self.sdpa_prescale = os.environ.get("QSA_PF_SDPA_PRESCALE", "1") == "1"
        self.sdpa_prescale_check = os.environ.get("QSA_PF_SDPA_PRESCALE_CHECK", "0") == "1"
        #   QSA_PF_LONG=1     (opt-in until gated) the split's selection / mask from bits with scratch independent of the
        #                     context (qsa_pf_selt2.cpp -DQSA_PF_LONG: score rows streamed per 8192 groups, uint32 digit
        #                     histogram, bits per window); same selection and mask bitwise. Lifts the 172032 context cap
        #                     (2 x scratch < 1200 KB; uint16 histogram counters at Gp >= 65536). Needs the split path
        #                     (mode 0 and the row-major _select keep the cap: asserted)
        #                     Default "auto" (since the 262K / 1M gates, l1m_pflong262k / l1m_pflong1m): on exactly
        #                     where the in-L1 path cannot run (score row > 43008 groups, contexts > 172032); "1" always,
        #                     "0" never
        _lg = os.environ.get("QSA_PF_LONG", "auto")
        self.long = None if _lg == "auto" else _lg == "1"  # None: auto (per call, by the score row length)
        #   QSA_PF_KSLICE=1   (opt-in, timing: warm does not cover every pos0 yet) SDPA's K / V / mask columns cut to
        #                     the chunk's last key rounded up to a context bucket (keys past it are all masked)
        self.kslice = os.environ.get("QSA_PF_KSLICE", "0") == "1"
        # timing bounds only (wrong outputs): {"selt_phase": bit 0 no selection, bit 1 no mask tiles; "sdpa": "causal"
        # (is_causal, no mask) | "nomask_full" (no mask, not causal)}
        self.bound = bound or {}
        self.ndev = int(mesh.get_num_devices())
        self.q_chunk = q_chunk
        self.score_kernel = score_kernel
        self.mask_tiles = mask_tiles
        # SDPA (q, k) chunk rows when the query chunk / context are multiples (32K: 128 / 256 65.7 ms, 128 / 128 69.8,
        # 64 / 256 71.7, 256 / 128 85.5, 256 / 256 does not fit L1)
        self.sdpa_chunks = sdpa_chunks
        self.mask_dtype = ttnn.bfloat8_b if mask_bf8 else BF16  # tile mask format (0 / -2^99 exact in bfp8_b)
        self.prologue_kernel = prologue_kernel
        self.debug = debug
        self.dbg = {}
        g = mesh.compute_with_storage_grid_size()
        self.gx, self.gy = int(g.x), int(g.y)
        self.cores = [ttnn.CoreCoord(x, y) for y in range(self.gy) for x in range(self.gx)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])
        self.wdt = {"bf16": BF16, "bf8": ttnn.bfloat8_b}[wdtype]  # projection / o_proj weights
        self.w = {}
        self.dsrc = {}
        for L in layers:
            hw = host_w[L] if host_w is not None else host_weights(L, cache_dir=cache_dir)
            src = (dense_src or {}).get(L)
            self.w[L] = self._upload_weights(hw, own=src is None)
            if src is not None:
                self._decode_tables(L, src["qsa_in"], src["qsa_out"])
        self.ck_mm = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                            math_approx_mode=False, fp32_dest_acc_en=True,
                                                            packer_l1_acc=True)  # fmt: skip
        # SDPA accuracy-for-speed switches (32K bounds qsa_pf_sdpa2: SDPA 57.5 ms -> 36.4 with a bf16 DEST,
        # 36.7 with exp approx; the fp32 DEST runs the op's legacy compute-bound kernel):
        #   QSA_PF_SDPA_FP32ACC=0    bf16 DEST (the op's streaming kernel; opt-in)
        #   QSA_PF_SDPA_EXPAPPROX    approximate exp in the softmax; default 1 (strict A/B reasoning + agentic and
        #                            prefill-built long2 at v1, long + long2 pooled within the long rule); 0 restores
        self.sdpa_exp_approx = os.environ.get("QSA_PF_SDPA_EXPAPPROX", "1") == "1"
        self.ck_sdpa = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=os.environ.get("QSA_PF_SDPA_FP32ACC", "1") == "1", packer_l1_acc=False)  # fmt: skip
        self._plan_key = None
        # image input (QWEN4_VISION, tt/vision_host.py): the current request's 3D M-RoPE positions [3, L] (None = text:
        # RoPE of the token index, the unchanged path). Set by Prefill.run for a request with images.
        self.pos3 = None
        # allocated here (before any decode trace capture), not lazily inside a call: persistent tensors only
        self._dummy_t = self._rep(torch.zeros(1, 16, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self.prof = None  # {} -> per-section device time (synchronizes between sections: timing runs only)

    def _mm_cfg(self, M, N):
        """matmul program config with a row-count independent K order (in0_block_w 2 tiles, l1 accumulation)"""
        Mt, Nt = M // 32, N // 32
        pcn = -(-Nt // self.gx)
        pcm = -(-Mt // self.gy)
        obh = max(d for d in (1, 2, 4) if pcm % d == 0) if pcm < 4 else 4
        pcm = rup(pcm, obh)
        sbw = max(d for d in (1, 2, 3, 4) if pcn % d == 0)
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(self.gx, self.gy), in0_block_w=2, out_subblock_h=1,
            out_subblock_w=sbw, out_block_h=obh, out_block_w=pcn, per_core_M=pcm, per_core_N=pcn,
            transpose_mcast=False, fused_activation=None)  # fmt: skip

    def _mark(self, name):
        if self.prof is None:
            return
        import time

        ttnn.synchronize_device(self.mesh)
        now = time.time()
        if name is not None:
            self.prof[name] = self.prof.get(name, 0.0) + now - self._t
        self._t = now

    # -------------------------------------------------------------------------------------------- uploads
    def _rep(self, t, dtype, layout=ttnn.TILE_LAYOUT):
        h = ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        return ttnn.to_device(h, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _shard(self, t, dtype, layout=ttnn.TILE_LAYOUT):
        """t [ndev, ...] -> per-chip t[c]"""
        h = ttnn.from_torch(t.reshape(-1, *t.shape[2:]), dtype=dtype, layout=layout,
                            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))  # fmt: skip
        return ttnn.to_device(h, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _decode_tables(self, L, mv_in, mv_out):
        """gather tables decode Matvec -> standard TILE scratch. qkv: the decode columns are per head q | gate (16
        tiles per head), k, v, indexer; ours are q heads | gates | k | v | indexer: whole-tile column moves only"""
        import numpy as np

        from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gather import Gather, upload_table, word

        assert (mv_in.kt, mv_in.nt, mv_out.kt, mv_out.nt) == (64, 100, 32, 64), (mv_in.kt, mv_in.nt, mv_out.kt)
        if not hasattr(self, "gather"):
            self.gather = Gather(self.mesh)
            dt = {"bf8": ttnn.bfloat8_b, "bf16": BF16}
            self.scr_in = ttnn.empty([1, 1, 2048, C_END], dt[mv_in.wdtype], ttnn.TILE_LAYOUT, self.mesh,
                                     ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            self.scr_out = ttnn.empty([1, 1, 1024, 2048], dt[mv_out.wdtype], ttnn.TILE_LAYOUT, self.mesh,
                                      ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip

        def col(n):  # decode tile column -> ours
            h, r = n // 16, n % 16
            return np.where(n >= 64, n, np.where(r < 8, 8 * h + r, 32 + 8 * h + r - 8))

        tabs = []
        for mv, remap in ((mv_in, col), (mv_out, lambda n: n)):
            ts = np.asarray(mv.tile_src, dtype=np.int64)
            flat = np.nonzero(ts >= 0)[0]
            k, n = flat // mv.nt, flat % mv.nt
            s, d = word(0, ts[flat]), word(1, k * mv.nt + remap(n))
            tabs.append((upload_table(self.mesh, s, d), len(s), {"bf8": 1088, "bf16": 2048}[mv.wdtype], mv))
        self.dsrc[L] = tabs

    def _fill_from_decode(self, L):
        (ti, ni, pi, mvi), (to, no, po, mvo) = self.dsrc[L]
        self.gather.run(ti, ni, pi, [(mvi.wt, 1, mvi.shard_tiles), (self.scr_in, 0, 1)])
        self.gather.run(to, no, po, [(mvo.wt, 1, mvo.shard_tiles), (self.scr_out, 0, 1)])
        return self.scr_in, self.scr_out

    def _upload_weights(self, hw, own=True):
        n = lambda v: self._rep((1.0 + v.float()).reshape(1, 1, 1, -1), FP32)  # noqa: E731
        return dict(
            proj=self._shard(hw["proj"], self.wdt) if own else None,
            o=self._shard(hw["o"], self.wdt) if own else None,
            qn=n(hw["q_norm"]),
            kn=n(hw["k_norm"]),
            iqn=n(hw["iq_norm"]),
            ikn=n(hw["ik_norm"]),
            wt=self._rep(
                torch.cat([1.0 + hw[k].float() for k in ("q_norm", "k_norm", "iq_norm")])[None]
                .expand(32, 640)
                .contiguous(),
                FP32,
            ),  # norm weight tiles of the prologue kernel  # fmt: skip
        )

    def _dummy(self):
        """a small device tensor (generic_op wants >= 1 input besides the output)"""
        return self._dummy_t

    def _table(self, ent: torch.Tensor):
        """entries [n, 4] int -> DRAM u32 [npages, 256] (64 entries per 1 KiB page), replicated"""
        n = ent.shape[0]
        npg = max(1, (n + 63) // 64)
        t = torch.zeros(npg * 64, 4, dtype=torch.int64)
        t[:n] = ent
        return self._rep(t.reshape(npg, 256).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), n

    # -------------------------------------------------------------------------------------------- kernels
    def _mesh(self, prog_fn):
        """per-chip programs: prog_fn(chip) -> ProgramDescriptor, chip c at mesh coordinate (0, c)"""
        mpd = ttnn.MeshProgramDescriptor()
        for c in range(self.ndev):
            m = ttnn.MeshCoordinate(0, c)
            mpd[ttnn.MeshCoordinateRange(m, m)] = prog_fn(c)
        return mpd

    def _dm_program(self, src, args_fn, scr_bytes, defines=(), key=None, cargs=None):
        """one DM kernel source on BRISC and NCRISC of every core; args_fn(core_index, risc) -> runtime args;
        CB 0 = scratch of 2 x scr_bytes (one half per RISC). key: every input args_fn reads (QWEN4_PF_DESC_CACHE:
        the descriptor built for the same key is reused, tt/pf_desc.py)"""
        if key is not None:
            return pf_desc.get(("dm", id(self), src, scr_bytes, tuple(defines), cargs is not None) + tuple(key),
                               lambda: self._dm_program(src, args_fn, scr_bytes, defines, cargs=cargs))  # fmt: skip
        if cargs is not None:  # common args only (QWEN4_PF_CARGS): the kernel derives its range from the core index
            gx = str(int(self.mesh.compute_with_storage_grid_size().x))
            cb = ttnn.CBDescriptor(total_size=2 * scr_bytes, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=2 * scr_bytes)])  # fmt: skip
            kdc = lambda risc, cfg: ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=ksrc.inline_source(os.path.join(KDIR, src)), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=self.crs, compile_time_args=[], runtime_args=ttnn.RuntimeArgs(), common_runtime_args=list(cargs),
                defines=list(defines) + [("PF_CARGS", "1"), ("PF_GX", gx), ("QPF_RISC", str(risc))], config=cfg)  # fmt: skip
            dmc = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)  # noqa: E731
            return ttnn.ProgramDescriptor(
                kernels=[kdc(0, dmc(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default)),
                         kdc(1, dmc(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default))],
                semaphores=[], cbs=[cb])  # fmt: skip
        rts = []
        for risc in range(2):
            rt = ttnn.RuntimeArgs()
            for i, c in enumerate(self.cores):
                rt[c.x][c.y] = args_fn(i, risc)
            rts.append(rt)
        cb = ttnn.CBDescriptor(total_size=2 * scr_bytes, core_ranges=self.crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=2 * scr_bytes)])  # fmt: skip
        kd = lambda rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=ksrc.inline_source(os.path.join(KDIR, src)), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.crs, compile_time_args=[], runtime_args=rt, defines=list(defines), config=cfg)  # fmt: skip
        dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)  # noqa: E731
        return ttnn.ProgramDescriptor(
            kernels=[
                kd(rts[0], dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default)),
                kd(rts[1], dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default)),
            ],
            semaphores=[],
            cbs=[cb],
        )

    def _copy(self, src, dst, tbl, unit, src_page, dst_page):
        """dst pages <- src pages per the table (tbl = (device table, n entries))"""
        tdev, n = tbl  # n == 0 still launches (a no-op): the program set does not depend on the chunk geometry
        if n == 0 and self.nobucket:
            return
        assert unit <= 4096 and unit % 16 == 0
        nr = 2 * len(self.cores)
        per = (n + nr - 1) // nr

        def args(i, risc):
            r = 2 * i + risc
            e0, e1 = min(n, r * per), min(n, (r + 1) * per)
            return [src.buffer_address(), src_page, dst.buffer_address(), dst_page, unit, tdev.buffer_address(),
                    e0, e1, risc * COPY_SCR]  # fmt: skip

        key = (src.buffer_address(), src_page, dst.buffer_address(), dst_page, unit, tdev.buffer_address(), n)
        from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_gr as _gr

        ca = ([src.buffer_address(), src_page, dst.buffer_address(), dst_page, unit, tdev.buffer_address(), n, per,
               COPY_SCR] if _gr.CARGS else None)  # fmt: skip
        ttnn.generic_op([src, tdev, dst], self._dm_program("qsa_pf_copy.cpp", args, COPY_SCR, key=key, cargs=ca))

    def _kvtile(self, kv, btt, T, Tp):
        """qsa_pf_kvtile.cpp: paged kv rows 0 .. T-1 -> K, V [1, 1, Tp, 256] bf16 TILE (rows >= T zero)"""
        K = ttnn.empty([1, 1, Tp, 256], BF16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        V = ttnn.empty([1, 1, Tp, 256], BF16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        P = KVTILE_P if KVTILE_P in (2, 4, 8, 16) and not KV_BFP8 else 1  # the parts path reads bf16 pages
        ng, nr = Tp // 32 * P, 2 * len(self.cores)  # work items: groups x parts
        per = (ng + nr - 1) // nr

        def args(i, risc):
            r = 2 * i + risc
            return [kv.buffer_address(), btt.buffer_address(), K.buffer_address(), V.buffer_address(), T,
                    min(ng, r * per), min(ng, (r + 1) * per), risc * KVTILE_SCR]  # fmt: skip

        key = (kv.buffer_address(), btt.buffer_address(), K.buffer_address(), V.buffer_address(), T, Tp, P)
        dfs = ([("QKV_PARTS", str(P))] if P > 1 else []) + ([("KV_BFP8", "1")] if KV_BFP8 else [])
        ttnn.generic_op([kv, btt, K, V], self._dm_program("qsa_pf_kvtile.cpp", args, KVTILE_SCR, defines=dfs, key=key))
        return K, V

    def _kvpack(self, rows, kv, tbl):
        """qsa_pf_kvpack.cpp (KV_BFP8): chunk rows [.., Sp, 512] bf16 ROW_MAJOR -> bfp8_b group pages (one table entry
        per group: row i0, group id, first row in the group, rows; a group is packed by one RISC)"""
        tdev, n = tbl
        nr = 2 * len(self.cores)
        per = (n + nr - 1) // nr

        def args(i, risc):
            r = 2 * i + risc
            return [rows.buffer_address(), kv.buffer_address(), tdev.buffer_address(), min(n, r * per),
                    min(n, (r + 1) * per), risc * KVPACK_SCR]  # fmt: skip

        key = (rows.buffer_address(), kv.buffer_address(), tdev.buffer_address(), n)
        ttnn.generic_op([rows, tdev, kv], self._dm_program("qsa_pf_kvpack.cpp", args, KVPACK_SCR, key=key))

    def _kvrm(self, kv, btt, T, Tp):
        """qsa_pf_kvrm.cpp: paged kv rows 0 .. T-1 -> [1, 1, Tp, 512] bf16 ROW_MAJOR rows [v | k] (rows >= T unwritten)"""
        D = ttnn.empty([1, 1, Tp, self.kvw], BF16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        ng, nr = Tp // 32, 2 * len(self.cores)
        per = (ng + nr - 1) // nr
        scr, dfn = (KVRM_SCR_BFP8, [("KV_BFP8", "1")]) if KV_BFP8 else (KVRM_SCR, [])

        def args(i, risc):
            r = 2 * i + risc
            return [kv.buffer_address(), btt.buffer_address(), D.buffer_address(), T, min(ng, r * per),
                    min(ng, (r + 1) * per), risc * scr, 2 * self.kvw]  # fmt: skip

        key = (kv.buffer_address(), btt.buffer_address(), D.buffer_address(), T, Tp, self.kvw)
        ttnn.generic_op([kv, btt, D], self._dm_program("qsa_pf_kvrm.cpp", args, scr, defines=dfn, key=key))
        if (
            os.environ.get("QSA_PF_KVRM_CHECK", "0") == "1"
        ):  # rows 0 .. T-1 must equal the K / V tiles (qsa_pf_kvtile.cpp)
            K, V = self._kvtile(kv, btt, T, Tp)
            comp = ttnn.ConcatMeshToTensor(self.mesh, dim=0)
            d = ttnn.to_torch(D, mesh_composer=comp).reshape(self.ndev, Tp, self.kvw)[:, :T, :512].view(torch.int16)
            k = ttnn.to_torch(K, mesh_composer=comp).reshape(self.ndev, Tp, 256)[:, :T].view(torch.int16)
            v = ttnn.to_torch(V, mesh_composer=comp).reshape(self.ndev, Tp, 256)[:, :T].view(torch.int16)
            nd = int((d[..., 256:] != k).sum()) + int((d[..., :256] != v).sum())
            print(f"QSA_PF_KVRM_CHECK T {T} Tp {Tp} bfp8 {KV_BFP8}: {nd} differing values", flush=True)
            assert nd == 0, f"QSA_PF_KVRM: [v | k] rows differ from the K / V tiles in {nd} values"
            ttnn.deallocate(K)
            ttnn.deallocate(V)
        return D

    def _idx(self, allb, bwp, rpc, p0, nvalid, nrows, pair=False):
        """qsa_pf_idx.cpp: the split's gathered bit rows -> sparse_sdpa index rows [1, 1, nrows, SP_TOPK] u32. pair:
        chip c only the rows of half c % 2 ([1, 1, nrows / 2, SP_TOPK])"""
        nout = nrows // 2 if pair else nrows
        idx = ttnn.empty([1, 1, nout, SP_TOPK], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        nr = 2 * len(self.cores)
        per = (nout + nr - 1) // nr

        def prog(c):
            base = (c % 2) * nout if pair else 0

            def args(i, risc):
                r = 2 * i + risc
                return [allb.buffer_address(), bwp, rpc, self.ndev, idx.buffer_address(), SP_TOPK, p0, nvalid,
                        base + min(nout, r * per), base + min(nout, (r + 1) * per), risc * IDX_SCR, base]  # fmt: skip

            key = (allb.buffer_address(), bwp, rpc, idx.buffer_address(), p0, nvalid, nrows, base)
            return self._dm_program("qsa_pf_idx.cpp", args, IDX_SCR, key=key)

        ttnn.generic_op([allb, idx], self._mesh(prog) if pair else prog(0))
        return idx

    def _table_per_chip(self, ents):
        """per-chip entry lists (same length) [ndev x [n, 4]] -> a sharded DRAM u32 table (chip c: its own entries)"""
        n = ents[0].shape[0]
        npg = max(1, (n + 63) // 64)
        t = torch.zeros(len(ents), npg * 64, 4, dtype=torch.int64)
        for c, e in enumerate(ents):
            assert e.shape[0] == n
            t[c, :n] = e
        return self._shard(t.reshape(len(ents), 1, npg, 256).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), n

    def _pair_tables(self, n):
        """the pair split's copy tables for n query rows (cached): chip c (pair heads 8 (c // 2) .. +7, rows of half
        h = c % 2): zero page -> q buffer columns 0..255 of heads 0..7; gathered q rows [1, 16, n, 256] -> the q buffer
        [1, 32, n / 2, 512] columns 256..; gathered attention [1, 32, n / 2, 256] (chip k's 8 pair heads at 8 k ..) ->
        this chip's heads j0 = 4 (c % 2) .. +3 for all n rows [1, 4, n, 256]"""
        if n not in self._pairt:
            m = n // 2
            rl = torch.arange(m)
            zs, qs, os_ = [], [], []
            for c in range(self.ndev):
                hb, h, p, j0 = 8 * (c // 2), c % 2, c ^ 1, 4 * (c % 2)
                dst = torch.cat([j * m + rl for j in range(8)])
                z = torch.zeros_like(dst)
                zs.append(torch.stack([z, z, dst, z], 1))
                src = torch.cat([(hb + j) * n + h * m + rl for j in range(8)])
                qs.append(torch.stack([src, z, dst, torch.full_like(dst, 512)], 1))
                osrc, odst = [], []
                for jj in range(4):
                    for k, hh in ((c, h), (p, 1 - h)):  # own half from this chip's block, the other from the partner
                        osrc.append((8 * k + j0 + jj) * m + rl)
                        odst.append(jj * n + hh * m + rl)
                osrc, odst = torch.cat(osrc), torch.cat(odst)
                os_.append(torch.stack([osrc, torch.zeros_like(osrc), odst, torch.zeros_like(osrc)], 1))
            self._pairt[n] = (self._table_per_chip(zs), self._table_per_chip(qs), self._table_per_chip(os_))
        return self._pairt[n]

    def _pair_ctbl(self, n):
        """QSA_PF_SPARSE_SHIFT: shift column rows [1, 16, n, 32] (the gathered heads) -> the pair q buffer columns 512..
        (byte offset 1024): the same rows as _pair_tables' q table"""
        k = ("c", n)
        if k not in self._pairt:
            m = n // 2
            rl = torch.arange(m)
            cs = []
            for c in range(self.ndev):
                hb, h = 8 * (c // 2), c % 2
                dst = torch.cat([j * m + rl for j in range(8)])
                src = torch.cat([(hb + j) * n + h * m + rl for j in range(8)])
                cs.append(torch.stack([src, torch.zeros_like(dst), dst, torch.full_like(dst, 1024)], 1))
            self._pairt[k] = self._table_per_chip(cs)
        return self._pairt[k]

    def _sparse_pair(self, q16, c0, n, idx, kvr):
        """QSA_PF_SPARSE_PAIR: chips 2k, 2k + 1 hold the same KV head, so each runs sparse_sdpa for half the rows with
        all 8 of the pair's q heads (the 32-head padding absorbs them): half the K / V reads per chip. q all-gathered
        in, the attention all-gathered back. Per row the same op inputs as the unsplit path"""
        m = n // 2
        ztbl, qtbl, otbl = self._pair_tables(n)
        qrm = ttnn.to_layout(ttnn.slice(q16, (0, 0, c0, 0), (1, 4, c0 + n, 256)), ttnn.ROW_MAJOR_LAYOUT)
        # every buffer a chip uses between two all-gathers stays allocated until the next all-gather is enqueued: the
        # gather's senders write straight into the receivers' output buffers without waiting for them, so an output
        # placed on memory freed a moment ago can be overwritten by a lagging receiver's own earlier op (seen: each
        # chip's partner half came back garbage while its own half was exact)
        qall = ttnn.all_gather(qrm, 1, cluster_axis=1, topology=ttnn.Topology.Linear,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        if self._zpage is None:
            self._zpage = self._rep(torch.zeros(1, 1, 1, 256), BF16, ttnn.ROW_MAJOR_LAYOUT)
        qp = ttnn.empty([1, 32, m, self.kvw], BF16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        self._copy(self._zpage, qp, ztbl, 512, 512, 2 * self.kvw)
        self._copy(qall, qp, qtbl, 512, 512, 2 * self.kvw)
        crm = None
        if self.sparse_shift:  # the pair's 16 heads share this chip's KV head, so its mu
            crm = self._shift_col(ttnn.to_layout(qall, ttnn.TILE_LAYOUT), 16, n)
            self._copy(crm, qp, self._pair_ctbl(n), 64, 64, 2 * self.kvw)
        o32 = ttnn.transformer.sparse_sdpa(qp, kvr, idx, 256, kv_format=ttnn.SparseKVFormat.BF16, scale=R.SCALE,
                                           k_chunk_size=self.sparse_kch, compute_kernel_config=self.ck_sdpa)  # fmt: skip
        o8 = ttnn.slice(o32, (0, 0, 0, 0), (1, 8, m, 256))
        oall = ttnn.all_gather(o8, 1, cluster_axis=1, topology=ttnn.Topology.Linear,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        if self.sparse_pair_check and os.environ.get("QSA_PF_SPARSE_PAIR_DUMP"):  # debug: the split's intermediates
            ct = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
            self._pair_dbg = dict(qall=ct(qall), qp=ct(qp), idx=ct(idx).view(torch.int32), o8=ct(o8), oall=ct(oall),
                                  kvr=ct(kvr)[:, :, :4096], q16=ct(q16), c0=c0, n=n)  # fmt: skip
        for t in (qrm, qall, qp, o32, o8) + ((crm,) if crm is not None else ()):
            ttnn.deallocate(t)
        orm = ttnn.empty([1, 4, n, 256], BF16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        self._copy(oall, orm, otbl, 512, 512, 512)
        ttnn.deallocate(oall)
        o = ttnn.to_layout(orm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(orm)
        return o

    def _qpad_get(self, n):
        """the q buffer [1, 32, n, 512] bf16 ROW_MAJOR, per call (32 KiB per row is too much DRAM to keep per row
        bucket; ttnn.zeros fills on the host and uploads): ttnn.empty, then heads 0..3 get zeros in columns 0..255
        (they meet the v half of the [v | k] rows) and q in 256..511 (_sparse_attn). Heads 4..31 stay garbage: their
        softmax rows are independent and their outputs are dropped. Cached per n: the two copy tables"""
        if n not in self._qpad:
            r = torch.arange(4 * n)
            z = torch.zeros_like(r)
            self._qpad[n] = (self._table(torch.stack([z, z, r, z], 1)),  # zero page -> columns 0..255
                             self._table(torch.stack([r, z, r, torch.full_like(r, 512)], 1)))  # fmt: skip
        if self._zpage is None:
            self._zpage = self._rep(torch.zeros(1, 1, 1, 256), BF16, ttnn.ROW_MAJOR_LAYOUT)
        qp = ttnn.empty([1, 32, n, self.kvw], BF16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        ztbl, qtbl = self._qpad[n]
        self._copy(self._zpage, qp, ztbl, 512, 512, 2 * self.kvw)
        return qp, qtbl

    def _qpad_c(self, n):
        """copy table: shift column rows [1, 4, n, 32] -> the q buffer's columns 512.. of heads 0..3 (byte offset 1024)"""
        k = ("c", n)
        if k not in self._qpad:
            r = torch.arange(4 * n)
            z = torch.zeros_like(r)
            self._qpad[k] = self._table(torch.stack([r, z, r, torch.full_like(r, 1024)], 1))
        return self._qpad[k]

    def _mean_key(self, kvr, T):
        """QSA_PF_SPARSE_SHIFT: mu = mean of the k half of kv rows 0 .. min(T, 8192) // 32 * 32 - 1, as the column 0
        of a [1, 1, 256, 32] bf16 TILE matrix (any mu keeps the softmax; a central one makes q . k - q . mu small)"""
        ns = max(32, min(T, 8192) // 32 * 32)
        kt = ttnn.to_layout(ttnn.slice(kvr, (0, 0, 0, 256), (1, 1, ns, 512)), ttnn.TILE_LAYOUT)
        mu = ttnn.mean(ttnn.typecast(kt, FP32), dim=2, keepdim=True)  # [1, 1, 1, 256]
        mu = ttnn.pad(ttnn.transpose(mu, 2, 3), [(0, 0), (0, 0), (0, 0), (0, 31)], 0.0)  # [1, 1, 256, 32]
        return ttnn.typecast(ttnn.to_layout(mu, ttnn.TILE_LAYOUT), BF16)

    def _shift_col(self, qrm_tile, nh, n):
        """-(q . mu) as [1, nh, n, 32] bf16 ROW_MAJOR (column 0; 64 B pages) from q [1, nh, n, 256] TILE"""
        c = ttnn.matmul(qrm_tile, self._mu, dtype=FP32, compute_kernel_config=self.ck_mm)
        c = ttnn.typecast(ttnn.neg(c), BF16)
        return ttnn.to_layout(c, ttnn.ROW_MAJOR_LAYOUT)

    def _sparse_attn(self, q16, c0, n, scores, dbg, p0, nvalid, Tp, gmax, kvr_box, st, P):
        """the sparse path of one query chunk: selection bits -> index rows; q [0 | q]; sparse_sdpa -> [1, 4, n, 256]
        bf16 TILE (heads 0..3). kvr_box: [kv rows tensor or None], gathered once per call (after the first selection)"""
        allb, bwp, rpc = self._select_tiles(scores, None, dbg, p0, nvalid, n, Tp, gmax, 0, 0, split=True,
                                            bits_only=True)  # fmt: skip
        pair = self.sparse_pair and self.ndev == 4 and n % 2 == 0
        idx = self._idx(allb, bwp, rpc, p0, nvalid, n, pair=pair)
        idx_full = self._idx(allb, bwp, rpc, p0, nvalid, n) if pair and self.sparse_pair_check else None
        late = [allb] + ([scores] if scores is not None and dbg is None else [])  # pair: freed after its q gather
        if not pair:
            for t in late:
                ttnn.deallocate(t)
            late = []
        self._mark("  sparse: index rows")
        if kvr_box[0] is None:
            kvr_box[0] = self._kvrm(st["kv"], P["bt_t"], P["T"], Tp)
            if self.sparse_shift:
                self._mu = self._mean_key(kvr_box[0], P["T"])
            self._mark("  sparse: kv rows")
        if not pair:
            return self._sparse_full(q16, c0, n, idx, kvr_box[0])
        o = self._sparse_pair(q16, c0, n, idx, kvr_box[0])
        for t in late + [idx]:
            ttnn.deallocate(t)
        if idx_full is not None:  # QSA_PF_SPARSE_PAIR_CHECK=1: the unsplit path must give the same bytes
            dd = os.environ.get("QSA_PF_SPARSE_PAIR_DUMP")
            ift = (
                ttnn.to_torch(idx_full, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).view(torch.int32)
                if dd
                else None
            )
            ref = self._sparse_full(q16, c0, n, idx_full, kvr_box[0])
            ta = ttnn.to_torch(o, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).view(torch.int16)
            tb = ttnn.to_torch(ref, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).view(torch.int16)
            nd = int((ta != tb).sum())
            print(f"QSA_PF_SPARSE_PAIR_CHECK L{getattr(self, '_cur_L', -1)} p0 {p0} n {n}: {nd} differing values of "
                  f"{ta.numel()}", flush=True)  # fmt: skip
            if nd:  # where: per chip, head, row half (and is the pair output another row / head of the reference?)
                d = (ta != tb).reshape(self.ndev, 4, 2, n // 2, 256).sum(-1).sum(-1)
                print(f"  differing per [chip][head][half]: {d.tolist()}", flush=True)
                for c in range(self.ndev):
                    for hd in range(4):
                        for hh in range(2):
                            r = hh * (n // 2)
                            a_ = ta.reshape(self.ndev, 4, n, 256)[c, hd, r]
                            hit = [
                                (c2, h2, r2)
                                for c2 in range(self.ndev)
                                for h2 in range(4)
                                for r2 in (r, r + 1, r - 1, 0)
                                if 0 <= r2 < n and torch.equal(a_, tb.reshape(self.ndev, 4, n, 256)[c2, h2, r2])
                            ]
                            print(f"  chip {c} head {hd} row {r}: pair row equals ref (chip, head, row) {hit[:3]}")
            if nd and dd and getattr(self, "_pair_dbg", None) is not None:
                torch.save(dict(self._pair_dbg, o=ta, ref=tb, idx_full=ift, p0=p0), dd)
                print(f"QSA_PF_SPARSE_PAIR_DUMP -> {dd}", flush=True)
            assert nd == 0, f"QSA_PF_SPARSE_PAIR: {nd} values differ from the unsplit sparse path"
            ttnn.deallocate(ref)
        return o

    def _sparse_cmp_dense(self, q16, scores, c0, n, pos0, S, Tp, Gp, split, gather_kv):
        """QSA_PF_SPARSE_CMP: the masked dense attention of this query chunk (same scores, same selection) and the
        host copies for an fp32 reference of its last valid tile-row"""
        K, V = gather_kv()
        qc, kc_ = 128 if n % 128 == 0 else 32, 128
        mask = ttnn.empty([1, 1, n, Tp], self.mask_dtype, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        nvalid = max(0, min(n, S - c0))
        self._select_tiles(scores, mask, None, pos0 + c0, nvalid, n, Tp, Gp, qc, kc_, split=split)
        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(self.gx, self.gy), q_chunk_size=qc,
                                    k_chunk_size=kc_, exp_approx_mode=self.sdpa_exp_approx)  # fmt: skip
        qq = ttnn.slice(q16, (0, 0, c0, 0), (1, 4, c0 + n, 256))
        od = ttnn.transformer.scaled_dot_product_attention(qq, K, V, is_causal=False, attn_mask=mask, scale=R.SCALE,
                                                           program_config=pc, compute_kernel_config=self.ck_sdpa)  # fmt: skip
        t0 = (nvalid - 1) // 32 * 32
        cc = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()  # noqa: E731
        h = dict(t0=t0, p=pos0 + c0 + t0, q=cc(ttnn.slice(qq, (0, 0, t0, 0), (1, 4, t0 + 32, 256))),
                 K=cc(K), V=cc(V), m=cc(ttnn.slice(mask, (0, 0, t0, 0), (1, 1, t0 + 32, Tp))),
                 od=cc(ttnn.slice(od, (0, 0, t0, 0), (1, 4, t0 + 32, 256))))  # fmt: skip
        for t in (K, V, mask, od):  # not qq: a whole-range slice is q16 itself
            ttnn.deallocate(t)
        return h

    def _sparse_cmp_report(self, L, P, Tp, c0, o, h):
        t0 = h["t0"]
        os_ = ttnn.to_torch(ttnn.slice(o, (0, 0, t0, 0), (1, 4, t0 + 32, 256)),
                            mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()  # fmt: skip
        q, K, V, m = h["q"].double(), h["K"].double(), h["V"].double(), h["m"].double()  # [nd,4,32,256] [nd,1,Tp,256]
        s = torch.einsum("chqd,ckd->chqk", q, K[:, 0]) * R.SCALE + m[:, :1]
        pr = torch.softmax(s, dim=-1)
        ref = torch.einsum("chqk,ckd->chqd", pr, V[:, 0])
        rel = lambda a: float((a.double() - ref).norm() / ref.norm())  # noqa: E731
        # emulation of sparse_sdpa's bf16 score / max CBs: q . k rounded to bf16 before (s - max) * scale
        sb = torch.einsum("chqd,ckd->chqk", q, K[:, 0]).to(torch.bfloat16).double() + m[:, :1] / R.SCALE
        emu = torch.einsum("chqk,ckd->chqd", torch.softmax(sb * R.SCALE, dim=-1), V[:, 0])
        sel = m[:, :1] > -1e30  # [nd, 1, 32, Tp]
        T_ = P["T"]
        mu = K[:, 0, :T_].mean(1, keepdim=True)  # [nd, 1, 256]: keys centred on the context mean (softmax shift)
        Kc = (K[:, 0] - mu).to(torch.bfloat16).double()
        sc = torch.einsum("chqd,ckd->chqk", q, Kc).to(torch.bfloat16).double() + m[:, :1] / R.SCALE
        emu_c = torch.einsum("chqk,ckd->chqd", torch.softmax(sc * R.SCALE, dim=-1), V[:, 0])
        s0 = s / R.SCALE  # exact q.k (+ mask)
        mx = s0.max(-1, keepdim=True).values
        sm = (s0 - mx).to(torch.bfloat16).double() + mx  # bf16 of (s - max): the best a shifted kernel can do
        emu_m = torch.einsum("chqk,ckd->chqd", torch.softmax(sm * R.SCALE, dim=-1), V[:, 0])
        qk = torch.einsum("chqd,ckd->chqk", q, K[:, 0])
        qkc = torch.einsum("chqd,ckd->chqk", q, Kc)
        selb = sel.expand_as(qk)
        mag = float(qk[selb].abs().mean()) if selb.any() else 0.0
        magc = float(qkc[selb].abs().mean()) if selb.any() else 0.0
        nsel = int((m[0, 0, -1] > -1e30).sum())
        smax = float((s.max(-1).values - torch.logsumexp(s, -1)).mean())
        print(f"QSA_PF_SPARSE_CMP L{L} T {P['T']} Tp {Tp} c0 {c0} rows {h['p']}..+31 nsel {nsel}: rel vs fp64 sparse "
              f"{rel(os_):.3e} dense {rel(h['od']):.3e} sparse-dense {float((os_ - h['od']).norm() / h['od'].norm()):.3e}"
              f" emu-bf16-scores {rel(emu):.3e} emu-centred-K {rel(emu_c):.3e} emu-shift-max {rel(emu_m):.3e}"
              f" |q.k| sel mean {mag:.1f} centred {magc:.1f} maxabs sparse {float((os_.double() - ref).abs().max()):.3e} dense {float((h['od'].double() - ref).abs().max()):.3e}"
              f" | score range {float((s.max(-1).values * 1).abs().mean()):.2f} logp(max) {smax:.3f}", flush=True)  # fmt: skip

    def _sparse_full(self, q16, c0, n, idx, kvr):
        """sparse_sdpa over all n rows with this chip's 4 heads (frees idx)"""
        qp, tbl = self._qpad_get(n)
        qt = ttnn.slice(q16, (0, 0, c0, 0), (1, 4, c0 + n, 256))
        qrm = ttnn.to_layout(qt, ttnn.ROW_MAJOR_LAYOUT)
        self._copy(qrm, qp, tbl, 512, 512, 2 * self.kvw)
        ttnn.deallocate(qrm)
        if self.sparse_shift:
            crm = self._shift_col(qt, 4, n)
            self._copy(crm, qp, self._qpad_c(n), 64, 64, 2 * self.kvw)
            ttnn.deallocate(crm)
        o32 = ttnn.transformer.sparse_sdpa(qp, kvr, idx, 256, kv_format=ttnn.SparseKVFormat.BF16,
                                           scale=R.SCALE, k_chunk_size=self.sparse_kch,
                                           compute_kernel_config=self.ck_sdpa)  # fmt: skip
        ttnn.deallocate(idx)
        ttnn.deallocate(qp)
        o = ttnn.to_layout(ttnn.slice(o32, (0, 0, 0, 0), (1, 4, n, 256)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(o32)
        return o

    def _select(self, scores, mask, dbg, p0, nvalid, nrows, Tp, gmax):
        nr = 2 * len(self.cores)
        assert gmax < 65536
        scr = 2 * gmax * 4 + 65536 + 2048 + Tp * 2 + 64
        scr = rup(scr, 64)
        assert 2 * scr < 1200 * 1024, f"select scratch {scr} B per RISC: context too long for the mask path"
        sca = scores.buffer_address() if scores is not None else 0
        scb = [self._bmt.buffer_address(), gmax // 32 * 4] if bm and self._bmt is not None else []

        def args(i, risc):
            return [sca, gmax * 4, mask.buffer_address(), Tp * 2, dbg.buffer_address() if dbg is not None else 0,
                    p0, nvalid, nrows, Tp, 2 * i + risc, nr, risc * scr, gmax]  # fmt: skip

        io = [scores if scores is not None else self._dummy()] + ([dbg] if dbg is not None else []) + [mask]
        key = (sca, gmax, mask.buffer_address(), Tp, dbg.buffer_address() if dbg is not None else 0, p0, nvalid, nrows)
        ttnn.generic_op(io, self._dm_program("qsa_pf_sel.cpp", args, scr, key=key))

    def _score(self, iq, kc, btd, nbt, scores, c0, n, pos0, S, G, Gp, Sp, split=False, v2=None):
        if split:  # chip c: tile-rows k = c (mod ndev)
            mpd = self._mesh(
                lambda c: self._score_prog(iq, kc, btd, nbt, scores, c0, n, pos0, S, G, Gp, Sp, c, self.ndev, v2)
            )
            ttnn.generic_op([iq, kc, btd, scores], mpd)
        else:
            ttnn.generic_op([iq, kc, btd, scores], self._score_prog(iq, kc, btd, nbt, scores, c0, n, pos0, S, G, Gp, Sp,
                                                                     0, 1, v2))  # fmt: skip
        if self.score2_check and v2 is None:  # both kernels; compare the bytes each one writes
            ref = ttnn.empty(list(scores.shape), FP32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
            self._score(iq, kc, btd, nbt, ref, c0, n, pos0, S, G, Gp, Sp, split=split, v2=not self.score2)
            ta = ttnn.to_torch(scores, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).view(torch.int32)
            tb = ttnn.to_torch(ref, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).view(torch.int32)
            ttnn.deallocate(ref)
            nd = nv = 0
            for k in range(n // 32):  # the written part: tile-row k's group tiles (split: on its own chip)
                r0 = c0 + 32 * k
                if r0 >= S:
                    break
                cg = (pos0 + min(r0 + 31, S - 1) + 1) // 4
                if cg <= 512:
                    continue
                w = 32 * ((cg + 31) // 32)
                ch = [k % self.ndev] if split else range(self.ndev)
                for c in ch:
                    a_, b_ = ta[c, 0, 32 * k : 32 * k + 32, :w], tb[c, 0, 32 * k : 32 * k + 32, :w]
                    nd += int((a_ != b_).sum())
                    nv += a_.numel()
            print(
                f"QSA_PF_SCORE2_CHECK L{getattr(self, '_cur_L', -1)} c0 {c0} n {n}: {nd} differing of {nv}", flush=True
            )
            assert nd == 0, f"QSA_PF_SCORE2: {nd} score values differ between the kernels"

    def _score_prog(self, iq, kc, btd, nbt, scores, c0, n, pos0, S, G, Gp, Sp, chip, nchip, v2=None):
        """fused indexer scores of the chunk's sparse tile-rows -> scores [n, Gp] fp32 ROW_MAJOR (qsa_pf_score*)"""
        NC = len(self.cores)
        ntr = n // 32
        base = [NC, ntr, c0, pos0, S, G, iq.buffer_address(), Sp // 32, kc.buffer_address(), btd.buffer_address(),
                nbt, scores.buffer_address(), Gp, chip, nchip]  # fmt: skip
        v2 = self.score2 if v2 is None else v2
        if v2 and self._bmt is not None:
            base = base + [self._bmt.buffer_address(), Gp // 32]
        return pf_desc.get(
            ("score", id(self), v2, self.score2_r) + tuple(base), lambda: self._score_build(base, nbt, v2)
        )

    def _score_build(self, base, nbt, v2=False):
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            rt[c.x][c.y] = [i] + base
        cbs = [
            ttnn.CBDescriptor(total_size=16 * (self.score2_r if v2 else 1) * 4096, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=FP32, page_size=4096)]),
            ttnn.CBDescriptor(total_size=(32 if v2 else 8) * 2048, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=1, data_format=BF16, page_size=2048)]),
            ttnn.CBDescriptor(total_size=(4 if v2 else 2) * 4096, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=2, data_format=FP32, page_size=4096)]),
            ttnn.CBDescriptor(total_size=rup(nbt * 4, 64), core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.uint32, page_size=rup(nbt * 4, 64))]),
        ]  # fmt: skip
        scbm = v2 and len(base) > 15
        if scbm:
            sz = self.score2_r * 32 * 64 * 4
            cbs.append(ttnn.CBDescriptor(total_size=sz, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.uint32, page_size=sz)]))  # fmt: skip
        kd = lambda src, cfg, defs=(): ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=ksrc.inline_source(os.path.join(KDIR, src)), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.crs, compile_time_args=[], runtime_args=rt, defines=list(defs), config=cfg)  # fmt: skip
        dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)  # noqa: E731
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                          fp32_dest_acc_en=True)  # fmt: skip
        sfx = "2" if v2 else ""
        probe = (
            [("QPF_PROBE", os.environ["QSA_PF_SCORE2_PROBE"])] if v2 and os.environ.get("QSA_PF_SCORE2_PROBE") else []
        )
        if scbm:
            probe = probe + [("QPF_SCBM", "1")]
        if v2 and self.score2_r > 1:  # QSA_PF_SCORE2_R: tile-rows per work unit sharing its K reads
            probe = probe + [("QPF_R", str(self.score2_r))]
        if v2 and os.environ.get("QSA_PF_SCORE2_UNTIL", "0") == "1":  # packer untilizes: 32 x 128 B writes per tile
            probe = probe + [("QPF_UNTIL", "1")]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                kd(
                    f"qsa_pf_score{sfx}_dm.cpp",
                    dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default),
                    [("QPF_READER", "1")] + probe,
                ),  # fmt: skip
                kd(
                    f"qsa_pf_score{sfx}_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default), probe
                ),
                kd(f"qsa_pf_score{sfx}_compute.cpp", cc, probe),
            ],
            semaphores=[],
            cbs=cbs,
        )
        return prog

    def _select_tiles(self, scores, mask, dbg, p0, nvalid, nrows, Tp, gmax, qc, kc, split=False, bits_only=False):
        """selection + the additive mask as bf16 / bfp8_b TILES (qsa_pf_selt.cpp). split: each chip selects its
        tile-rows (mode 1) -> bit rows all-gathered -> every chip the whole mask from them (mode 2)"""
        if split:
            bwp, rpc = self._bits_shape(nrows, gmax)
            loc = ttnn.empty([1, 1, rpc, bwp], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh,
                             ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            io = [scores] + ([dbg] if dbg is not None else []) + [loc]
            self._mark(None)  # (timing runs: the split's three steps as their own sections)
            ttnn.generic_op(io, self._mesh(lambda c: self._selt_prog(scores, loc, dbg, p0, nvalid, nrows, Tp, gmax, 1,
                                                                     loc, c)))  # fmt: skip
            self._mark("  split: select own rows")
            allb = ttnn.all_gather(loc, 2, cluster_axis=1, topology=ttnn.Topology.Linear,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            ttnn.deallocate(loc)
            self._mark("  split: all-gather bits")
            if bits_only:  # the sparse path: the caller turns the bits into index rows
                return allb, bwp, rpc
            dd = os.environ.get("QSA_PF_DUMP_BITS")  # debug: the gathered selection bits of chunks at p0 >= MINPOS
            if dd and p0 >= int(os.environ.get("QSA_PF_DUMP_MINPOS", "0")):
                tb = ttnn.to_torch(allb, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))[0]
                os.makedirs(dd, exist_ok=True)
                torch.save(dict(bits=tb.reshape(-1, tb.shape[-1]).clone(), rpc=rpc, bwp=bwp, p0=p0, nrows=nrows,
                                nvalid=nvalid, ndev=self.ndev, L=getattr(self, "_cur_L", -1), Tp=Tp, gmax=gmax),
                           f"{dd}/L{getattr(self, '_cur_L', -1)}_p{p0}.pt")  # fmt: skip
                self._mark(None)
            ttnn.generic_op([allb, mask], self._selt_prog(None, mask, None, p0, nvalid, nrows, Tp, gmax, 2, allb, 0))
            self._mark("  split: mask from bits")
            ttnn.deallocate(allb)
            return
        io = [scores if scores is not None else self._dummy()] + ([dbg] if dbg is not None else []) + [mask]
        ttnn.generic_op(io, self._selt_prog(scores, mask, dbg, p0, nvalid, nrows, Tp, gmax, 0, None, 0))

    def _bits_shape(self, nrows, gmax):
        """the split's bit rows per chip: (row pitch in u32 words, rows per chip). Every distinct all-gather shape is a
        cached program holding 2 global semaphores in L1_SMALL (24 KiB per bank, ~1500 semaphores): one shape per
        (chunk rows, context bucket) pair exhausted it in a 262144 warm-up (l1m_serve262k: TT_FATAL L1_SMALL out of
        memory in this all_gather). QSA_PF_BITS_PAD=1 pads both to powers of two (<= 2x the bits, ~14 x ~9 shapes)"""
        bw, rpc = gmax // 32, nrows // self.ndev
        if self.bits_pad:
            bw, rpc = 1 << (bw - 1).bit_length(), 1 << (rpc - 1).bit_length()
        return bw, rpc

    def _selt_prog(self, scores, mask, dbg, p0, nvalid, nrows, Tp, gmax, mode, bits, chip):
        """qsa_pf_selt.cpp program; mode 0 select + mask, 1 select this chip's tile-rows -> bits, 2 mask from bits;
        `mask` = the output tensor (mode 1: the bits; its address is not read)"""
        nr = 2 * len(self.cores)
        sel2 = (self.fine and mode == 1) or (self.fastmask and mode == 2)
        # the streamed layout exists for the split's modes 1 / 2 only; mode 0 (unsplit: rows without sparse groups, or
        # a row count that does not split over the chips) keeps the in-L1 scratch, whose own assert bounds it (the
        # served path's sparse chunks always split: row buckets are multiples of 32 x ndev). Forcing QSA_PF_LONG=1
        # used to assert on every mode-0 call (warm-up buckets at small contexts)
        lng = (self.long if self.long is not None else gmax > LONG_AUTO_GMAX) and sel2 and mode in (1, 2)
        if lng:
            # qsa_pf_selt2.cpp QSA_PF_LONG layout: 2 score chunks + uint32 histogram + h8 + candidates (g, key) + one
            # chunk's bit words + the 32 rows' bit window + tile ring + dbg + constant tile (no gmax term)
            assert sel2 and mode in (
                1,
                2,
            ), "QSA_PF_LONG: the split selection (mode 1, QSA_PF_FINE) and the mask from bits (mode 2, QSA_PF_FASTMASK) only"
            assert gmax % 32 == 0
            scr = rup(
                2 * 8192 * 4 + 32768 * 4 + 2048 + 2 * 8192 * 4 + 8192 // 32 * 4 + 32 * 256 * 4 + 8 * 2048 + 2048 + 2048,
                64,
            )
        else:
            assert gmax < 65536 and gmax % 32 == 0
            scr = rup(2 * gmax * 4 + 65536 + 2048 + 32 * gmax // 8 + 8 * 2048 + 2048 + 2048, 64)
        bm = lng and mode == 1 and self.selbm
        if bm:  # QSA_PF_SELBM: + the block maxima (8192 u32) and the kept keys (2 x 16384 u32) after the constant tile
            scr += 8192 * 4 + 2 * 16384 * 4
        assert 2 * scr < 1200 * 1024, f"select scratch {scr} B per RISC"
        bwp, rpc = self._bits_shape(nrows, gmax) if mode in (1, 2) else (gmax // 32, nrows // self.ndev)
        sca = scores.buffer_address() if scores is not None else 0
        scb = [self._bmt.buffer_address(), gmax // 32 * 4] if bm and self._bmt is not None else []

        def args(i, risc):
            return [sca, gmax * 4, mask.buffer_address(), dbg.buffer_address() if dbg is not None else 0, p0, nvalid,
                    nrows, Tp, 2 * i + risc, nr, risc * scr, gmax, int(mask.dtype == ttnn.bfloat8_b),
                    self.bound.get("selt_phase", 0), mode, bits.buffer_address() if bits is not None else 0, chip,
                    self.ndev, bwp, rpc] + scb  # fmt: skip

        key = tuple(scb) + (sca, gmax, mask.buffer_address(), dbg.buffer_address() if dbg is not None else 0, p0, nvalid, nrows, Tp,
               int(mask.dtype == ttnn.bfloat8_b), self.bound.get("selt_phase", 0), mode,
               bits.buffer_address() if bits is not None else 0, chip, self.ndev, bwp, rpc)  # fmt: skip
        return self._dm_program("qsa_pf_selt2.cpp" if sel2 else "qsa_pf_selt.cpp", args, scr,
                                ([("QSA_PF_LONG", "1")] if lng else []) + ([("QSA_PF_SELBM", "1")] if bm else [])
                                + ([("QSA_PF_SELBM_HINT", "1")] if bm and self.selbm_hint else [])
                                + ([("QSA_PF_SCBM", "1")] if scb else []),
                                key=key)  # fmt: skip

    def _prologue(self, xw, rope, wt, Sp):
        """norms / RoPE / casts of the projections (qsa_pf_pro*) -> q16 [1,4,Sp,256] bf16, kv [1,1,Sp,512] bf16
        (k normed + roped | v), iq [1,4,Sp,128] fp32 (TILE)"""
        q16 = ttnn.empty([1, 4, Sp, 256], BF16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        kv = ttnn.empty([1, 1, Sp, 512], BF16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        iq = ttnn.empty([1, 4, Sp, 128], FP32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        rk = None
        if self.debug:  # the k unit's 1 / rms per row (column 0): lets the test reproduce the device's arithmetic
            rk = ttnn.empty([1, 1, Sp, 32], FP32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
            self.dbg["rk"] = rk

        def build():
            NC = len(self.cores)
            base = [NC, Sp // 32, xw.buffer_address(), rope.buffer_address(), wt.buffer_address(), q16.buffer_address(),
                    kv.buffer_address(), iq.buffer_address(), Sp // 32, rk.buffer_address() if rk is not None else 0]  # fmt: skip
            rt = ttnn.RuntimeArgs()
            for i, c in enumerate(self.cores):
                rt[c.x][c.y] = [i] + base
            cbd = lambda idx, dt, page, n: ttnn.CBDescriptor(
                total_size=page * n,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
            )  # noqa: E731 # fmt: skip
            cbs = [cbd(0, FP32, 4096, 16), cbd(1, FP32, 4096, 20), cbd(2, FP32, 4096, 4), cbd(3, FP32, 4096, 8),
                   cbd(4, FP32, 4096, 1), cbd(5, BF16, 2048, 16), cbd(6, FP32, 4096, 8), cbd(7, FP32, 4096, 1)]  # fmt: skip
            ex = [("QPRO_ITEMS", "1")] if PRO_ITEMS else []
            kd = lambda src, cfg, defs=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=ksrc.inline_source(os.path.join(KDIR, src)), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=self.crs, compile_time_args=[], runtime_args=rt, defines=list(defs) + ex, config=cfg)  # fmt: skip
            dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)  # noqa: E731
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True)  # fmt: skip
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for k in (0, 1, 2, 3, 4):
                modes[k] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    kd(
                        "qsa_pf_pro_dm.cpp",
                        dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default),
                        [("QPRO_READER", "1")],
                    ),  # fmt: skip
                    kd("qsa_pf_pro_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default)),
                    kd("qsa_pf_pro_compute.cpp", cc),
                ],
                semaphores=[],
                cbs=cbs,
            )
            return prog

        prog = pf_desc.get(
            (
                "pro",
                PRO_ITEMS,
                id(self),
                Sp,
                xw.buffer_address(),
                rope.buffer_address(),
                wt.buffer_address(),
                q16.buffer_address(),
                kv.buffer_address(),
                iq.buffer_address(),
                rk.buffer_address() if rk is not None else 0,
            ),
            build,
        )
        ttnn.generic_op([xw, rope, wt, q16, kv, iq] + ([rk] if rk is not None else []), prog)
        return q16, kv, iq

    # -------------------------------------------------------------------------------------------- warm-up
    def warm(self, L, slot, buckets, max_ctx):
        """compile every program a QSA prefill call can use (outside a trace): one call of layer L per (row bucket Sp,
        context bucket) pair with contexts <= max_ctx, zero activations. Every shape of a call is a function of that
        pair (ctx_bucket), so afterwards no QSA prefill call compiles a program. Overwrites `slot`'s QSA caches of
        layer L (positions < max_ctx); frees everything it allocated."""
        n = 0
        memlog = os.environ.get("QWEN4_WARM_MEMLOG", "0") == "1"
        for Sp in sorted(buckets):
            x = self._zeros((1, 1, Sp, 2048), BF16, ttnn.TILE_LAYOUT)
            for Tc in ctx_buckets(Sp, max_ctx):
                T = min(Tc, max_ctx)
                S = min(Sp, T)
                pos0 = T - S
                if ctx_bucket(T, Sp) != Tc:  # max_ctx inside a lower bucket's range: covered already
                    continue
                if Sp > 1024 and _transient_over(Sp, Tc):  # prefill.chunk_at never runs Sp rows at this context
                    continue
                if Sp == 1024 and _past_512(Tc):  # nor 1024 rows past QSA_PF_512_ABOVE
                    continue
                if memlog:  # QWEN4_WARM_MEMLOG=1: DRAM allocated per chip before each pair (the 1M warm-up's budget)
                    v = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
                    print(f"QSA_WARM_MEM Sp {Sp} Tc {Tc}: DRAM {int(v.num_banks) * int(v.total_bytes_allocated_per_bank) / 1e9:.3f} GB",
                          flush=True)  # fmt: skip
                y = self(L, x, slot=slot, pos0=pos0, S=S)
                ttnn.deallocate(y)
                n += 1
            ttnn.deallocate(x)
        self.release()
        return n

    def share_tables(self, other: "QsaPrefill"):
        """use `other`'s cached copy tables and zero page (functions of the row count and geometry only, not of the
        layer). The MTP drafter's layer-40 prefill (spec_mtp.MtpPrefill) runs on the target's chunks: sharing the
        target's caches, which its warm-up fills before the decode traces are captured, keeps the MTP layer from
        uploading its own tables after capture (the first >= QSA_PF_SPARSE_MIN prompt did: the trace allocation
        tracker then refused the next chain-stack replay, "N device buffer(s) still alive")."""
        assert (self.ndev, self.kvw) == (other.ndev, other.kvw), "QSA prefill geometries differ"
        if other._zpage is None:
            other._zpage = other._rep(torch.zeros(1, 1, 1, 256), BF16, ttnn.ROW_MAJOR_LAYOUT)
        self._pairt, self._qpad, self._ztbl, self._zpage = other._pairt, other._qpad, other._ztbl, other._zpage

    # -------------------------------------------------------------------------------------------- plan
    def release(self):
        """free every per-chunk device tensor held between calls (the chunk plan: rope / copy tables; debug outputs).
        Call after the chunk's last QSA layer (before a decode trace replay): nothing per-call stays allocated."""
        self._plan_key, self._planv = None, None
        self.dbg = {}
        for v in _MCACHE.values():  # MASK_CACHE: per chunk only (a buffer alive at a decode replay trips the tracker)
            ttnn.deallocate(v)
        _MCACHE.clear()

    def _rope3(self, idx):
        """cos, sin [n, 32] of token indices idx under the request's 3D positions (indices past the known positions,
        i.e. padded rows, continue as text: index + delta)"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.vision_host import mrope_cos_sin32

        P3 = self.pos3
        L = P3.shape[1]
        delta = int(P3[:, -1].max()) + 1 - L if L else 0
        idx = idx.long()
        inside = idx < L
        pos = torch.empty(3, idx.numel(), dtype=torch.long)
        pos[:, inside] = P3[:, idx[inside]]
        pos[:, ~inside] = (idx[~inside] + delta).view(1, -1)
        return mrope_cos_sin32(pos, theta=R.THETA)

    def _plan(self, slot, pos0, S, Sp):
        """host-side geometry of one chunk (shared by the QSA layers of the chunk, kept until release() or the next
        chunk): rope tables, copy tables. Sp = rows of x (a bucket length >= S; rows >= S are padding: never written
        to the caches, never selected, their outputs are don't-care)"""
        bt = self.state.bt[slot].long()
        key = (slot, pos0, S, Sp, hash(bt.numpy().tobytes()), None if self.pos3 is None else hash(self.pos3.contiguous().numpy().tobytes()))  # content, not id(): ids recycle
        if self._plan_key == key:
            return self._planv
        self.release()
        T = pos0 + S
        P = {}
        P["Sp"], P["T"] = Sp, T
        P["Tp"] = Tp = (
            rup(T, 128) if self.nobucket else ctx_bucket(T, Sp)
        )  # attention shapes: the context bucket (rows >= T: zero K / V, masked)
        # rope of the chunk's positions
        c, s = R.rope_cos_sin(torch.arange(pos0, pos0 + Sp)) if self.pos3 is None else self._rope3(torch.arange(pos0, pos0 + Sp))
        P["cos"] = self._rep(c.reshape(1, 1, Sp, 32), FP32)
        P["sin"] = self._rep(s.reshape(1, 1, Sp, 32), FP32)
        P["rope"] = self._rep(torch.cat([c, s], -1).reshape(1, 1, Sp, 64), FP32)
        # kv writes: chunk row i (token pos0 + i) -> page bt[t // 128] * 32 + (t % 128) // 4, offset (t % 4) * 1024
        t = torch.arange(pos0, T)
        assert T <= bt.numel() * BLOCK_TOK, (
            f"QSA prefill: context {T} (pos0 {pos0} + S {S}) beyond slot {slot}'s block table "
            f"({bt.numel()} blocks = {bt.numel() * BLOCK_TOK} tokens: the state's max_ctx / max_seq_len)"
        )
        kvpage = bt[t // BLOCK_TOK] * 32 + (t % BLOCK_TOK) // 4
        P["kv_w"] = self._table(torch.stack([torch.arange(S), torch.zeros(S, dtype=torch.long), kvpage,
                                             (t % 4) * 1024], 1))  # fmt: skip
        if KV_BFP8:  # one entry per group of the chunk's tokens: (row i0, group id, first row in the group, rows)
            gs = torch.arange(pos0 // 4, (T + 3) // 4)
            ta, tb = torch.clamp(4 * gs, min=pos0), torch.clamp(4 * gs + 4, max=T)
            P["kv_pack"] = self._table(torch.stack([ta - pos0, bt[ta // BLOCK_TOK] * 32 + (ta % BLOCK_TOK) // 4,
                                                    ta % 4, tb - ta], 1))  # fmt: skip
        # kv gather: tokens 0 .. T-1 -> dense rows
        ta = torch.arange(T)
        pa = bt[ta // BLOCK_TOK] * 32 + (ta % BLOCK_TOK) // 4
        P["kv_g"] = self._table(torch.stack([pa, (ta % 4) * 1024, ta, torch.zeros(T, dtype=torch.long)], 1))
        if self.kvtile:  # block ids of blocks 0 .. ceil(T / 128) - 1, 256 per 1 KiB page (qsa_pf_kvtile.cpp)
            nb = -(-T // BLOCK_TOK)
            b = torch.zeros(rup(nb, 256), dtype=torch.int64)
            b[:nb] = bt[:nb]
            P["bt_t"] = self._rep(b.reshape(-1, 256).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        # indexer raw rows: r = pos0 % 4 tail rows (from the tail slot), then the chunk's S rows
        r = pos0 % 4
        P["r"] = r
        P["Rp"] = Rp = rup(r + S, 128) if self.nobucket else Sp + 128  # >= r + S (r <= 3): fixed by the bucket
        go = pos0 // 4  # the open group (its slots: ring of TAIL_SLOTS, gen_core)
        P["tail_r"] = self._table(
            torch.tensor([[slot, 512 * ((4 * go + j) % TAIL_SLOTS), j, 0] for j in range(r)], dtype=torch.long).reshape(
                -1, 4
            )
        )
        P["ik_r"] = self._table(torch.stack([torch.arange(S), torch.zeros(S, dtype=torch.long), torch.arange(S) + r,
                                             torch.zeros(S, dtype=torch.long)], 1))  # fmt: skip
        ng = (r + S) // 4  # groups completed in this chunk
        g0 = (pos0 - r) // 4  # first of them
        P["ng"], P["g0"] = ng, g0
        nt = (r + S) % 4  # new tail rows
        P["tail_w"] = self._table(torch.tensor([[4 * ng + j, 0, slot, 512 * ((4 * (g0 + ng) + j) % TAIL_SLOTS)]
                                                for j in range(nt)],
                                               dtype=torch.long).reshape(-1, 4))  # fmt: skip
        e0 = g0 % 32
        P["e0"] = e0
        # kc tile rows of the chunk, built row-major in kcb [Rp // 4 + 32, 128] bf16: rows < e0 keep the cache's first
        # tile row, rows e0 .. e0 + ng - 1 the new groups (row copies: no shape depends on e0 / ng)
        P["kcb_old"] = self._table(torch.tensor([[j, 0, j, 0] for j in range(e0)], dtype=torch.long).reshape(-1, 4))
        P["kcb_new"] = self._table(torch.tensor([[j, 0, e0 + j, 0] for j in range(ng)],
                                                dtype=torch.long).reshape(-1, 4))  # fmt: skip
        if ng:
            gidx = torch.arange(g0, g0 + Rp // 4) * 4  # group-start tokens: the group key takes their RoPE
            gc, gs = R.rope_cos_sin(gidx) if self.pos3 is None else self._rope3(gidx)
            P["gcos"] = self._rep(gc.reshape(1, 1, Rp // 4, 32), FP32)
            P["gsin"] = self._rep(gs.reshape(1, 1, Rp // 4, 32), FP32)
            e0 = g0 % 32
            P["e0"] = e0
            tr0 = g0 // 32
            ntr = (e0 + ng + 31) // 32
            P["kc_ntr"] = ntr
            # existing first tile row (rows < e0 keep their values) -> temp tiles 0..3
            P["kc_old"] = self._table(torch.tensor([[4 * int(bt[tr0]) + d, 0, d, 0] for d in range(4)],
                                                   dtype=torch.long))  # fmt: skip
            P["kc_w"] = self._table(torch.tensor([[4 * j + d, 0, 4 * int(bt[tr0 + j]) + d, 0] for j in range(ntr)
                                                  for d in range(4)], dtype=torch.long))  # fmt: skip
        # kc gather for scoring: complete groups 0 .. T//4 - 1, tile rows
        G = T // 4
        P["G"] = G
        P["Gp"] = Gp = (
            max(32, rup(G, 32)) if self.nobucket else Tp // 4
        )  # score row stride / selection CB sizes: fixed by the context bucket
        P["kc_g"] = self._table(torch.tensor([[4 * int(bt[j]) + d, 0, 4 * j + d, 0]
                                              for j in range(min(Gp // 32, bt.numel())) for d in range(4)],
                                             dtype=torch.long).reshape(-1, 4))  # fmt: skip
        nbt = rup(max(1, Gp // 32), 16)
        btrow = torch.zeros(1, nbt, dtype=torch.int32)
        btrow[0, : min(nbt, bt.numel())] = bt[:nbt].int()
        P["btd"], P["nbt"] = self._rep(btrow, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), nbt
        self._plan_key, self._planv = key, P
        return P

    # -------------------------------------------------------------------------------------------- math helpers
    @staticmethod
    def _rms(x, w):
        ms = ttnn.mean(ttnn.mul(x, x), dim=-1, keepdim=True)
        return ttnn.mul(ttnn.mul(x, ttnn.rsqrt(ttnn.add(ms, R.EPS))), w)

    @staticmethod
    def _rope(x, c, s):
        D = x.shape[-1]
        b, h, n = x.shape[0], x.shape[1], x.shape[2]
        x1 = ttnn.slice(x, (0, 0, 0, 0), (b, h, n, 32))
        x2 = ttnn.slice(x, (0, 0, 0, 32), (b, h, n, 64))
        o1 = ttnn.sub(ttnn.mul(x1, c), ttnn.mul(x2, s))
        o2 = ttnn.add(ttnn.mul(x2, c), ttnn.mul(x1, s))
        parts = [o1, o2]
        if D > 64:
            parts.append(ttnn.slice(x, (0, 0, 0, 64), (b, h, n, D)))
        return ttnn.concat(parts, dim=3)

    @staticmethod
    def _heads(xw, c0, nh, d, Sp):
        return ttnn.concat([ttnn.slice(xw, (0, 0, 0, c0 + d * h), (1, 1, Sp, c0 + d * h + d)) for h in range(nh)],
                           dim=1)  # fmt: skip

    def _zeros(self, shape, dtype, layout):
        if self.dzero and layout == ttnn.ROW_MAJOR_LAYOUT and shape[0] == shape[1] == 1:
            esz = {FP32: 4, BF16: 2}.get(dtype)
            row = shape[3] * esz if esz else 0
            if row and row <= 512 and row % 16 == 0:
                rows = shape[2]
                if rows not in self._ztbl:
                    r = torch.arange(rows)
                    z = torch.zeros_like(r)
                    self._ztbl[rows] = self._table(torch.stack([z, z, r, z], 1))
                if self._zpage is None:
                    self._zpage = self._rep(torch.zeros(1, 1, 1, 256), BF16, ttnn.ROW_MAJOR_LAYOUT)
                t = ttnn.empty(list(shape), dtype, layout, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
                self._copy(self._zpage, t, self._ztbl[rows], row, 512, row)
                return t
        return ttnn.zeros(list(shape), dtype=dtype, layout=layout, device=self.mesh,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip

    # -------------------------------------------------------------------------------------------- call
    def __call__(self, L, x, *, slot: int, pos0: int, S: int):
        Sx = int(tuple(x.shape)[-2])
        assert Sx % 32 == 0 and Sx >= S > 0, (x.shape, S)
        P = self._plan(slot, pos0, S, Sx)
        self._cur_L = L
        W = self.w[L]
        st = self.state.qsa[L]
        Sp, T, Tp, G, Gp = P["Sp"], P["T"], P["Tp"], P["G"], P["Gp"]
        assert tuple(x.shape)[-2:] == (Sp, 2048), (x.shape, Sp)
        dbg = self.dbg if self.debug else None
        self._mark(None)
        # ---- projections, norms, RoPE (fp32)
        w_proj, w_o = self._fill_from_decode(L) if L in self.dsrc else (W["proj"], W["o"])
        if L in self.dsrc:
            self._mark("weight gather (decode copy)")
        xw = ttnn.linear(
            x,
            w_proj,
            dtype=FP32,
            compute_kernel_config=self.ck_mm,
            program_config=self._mm_cfg(Sp, C_END) if self.fixed_mm else None,
        )  # [1, 1, Sp, 3200]
        if dbg is not None:
            dbg["xw"] = xw
        ik = ttnn.slice(xw, (0, 0, 0, C_IK), (1, 1, Sp, C_END))
        if self.prologue_kernel:
            q16, kvt, iq = self._prologue(xw, P["rope"], W["wt"], Sp)
            self._mark("proj+norm+rope")
            kvrow = ttnn.to_layout(_kv_fq(kvt), ttnn.ROW_MAJOR_LAYOUT)
        else:
            q = self._rope(self._rms(self._heads(xw, C_Q, 4, 256, Sp), W["qn"]), P["cos"], P["sin"])
            k = self._rope(self._rms(ttnn.slice(xw, (0, 0, 0, C_K), (1, 1, Sp, C_V)), W["kn"]), P["cos"], P["sin"])
            v = ttnn.slice(xw, (0, 0, 0, C_V), (1, 1, Sp, C_IQ))
            iq = self._rope(self._rms(self._heads(xw, C_IQ, 4, 128, Sp), W["iqn"]), P["cos"], P["sin"])
            q16 = ttnn.typecast(q, BF16)
            self._mark("proj+norm+rope")
            # ---- kv cache rows (k | v bf16)
            kvrow = ttnn.to_layout(_kv_fq(ttnn.typecast(ttnn.concat([k, v], dim=3), BF16)), ttnn.ROW_MAJOR_LAYOUT)
        if KV_BFP8:
            self._kvpack(kvrow, st["kv"], P["kv_pack"])
        else:
            self._copy(kvrow, st["kv"], P["kv_w"], 1024, 1024, 4096)
        # ---- indexer raw rows -> compressed keys of the completed groups, new tail
        raw = self._zeros((1, 1, P["Rp"], 128), FP32, ttnn.ROW_MAJOR_LAYOUT)
        self._copy(st["tail"], raw, P["tail_r"], 512, TAIL_ROW, 512)
        ik_rm = ttnn.to_layout(ik, ttnn.ROW_MAJOR_LAYOUT)
        self._copy(ik_rm, raw, P["ik_r"], 512, 512, 512)
        self._copy(raw, st["tail"], P["tail_w"], 512, 512, TAIL_ROW)
        if P["ng"]:
            Rq = P["Rp"] // 4
            raw4 = ttnn.to_layout(ttnn.reshape(raw, (1, 1, Rq, 512)), ttnn.TILE_LAYOUT)
            sl = [ttnn.slice(raw4, (0, 0, 0, 128 * j), (1, 1, Rq, 128 * j + 128)) for j in range(4)]
            mean = ttnn.mul(ttnn.add(ttnn.add(ttnn.add(sl[0], sl[1]), sl[2]), sl[3]), 0.25)
            kcn = self._rope(self._rms(mean, W["ikn"]), P["gcos"], P["gsin"])  # [1, 1, Rq, 128] fp32
            kcn = ttnn.to_layout(ttnn.typecast(kcn, BF16), ttnn.ROW_MAJOR_LAYOUT)  # [1, 1, Rq, 128]
        if P["ng"] and self.nobucket:  # pre-477a679f240 kc pooling (bisect)
            kcn = ttnn.slice(kcn, (0, 0, 0, 0), (1, 1, P["ng"], 128))
            e0 = P["e0"]
            if e0:
                old = self._zeros((1, 1, 32, 128), BF16, ttnn.TILE_LAYOUT)
                self._copy(st["kc"], old, P["kc_old"], 2048, 2048, 2048)
                old = ttnn.slice(ttnn.to_layout(old, ttnn.ROW_MAJOR_LAYOUT), (0, 0, 0, 0), (1, 1, e0, 128))
                kcn = ttnn.concat([old, kcn], dim=2)
            n = e0 + P["ng"]
            if n % 32:
                kcn = ttnn.pad(kcn, [(0, 0), (0, 0), (0, rup(n, 32) - n), (0, 0)], 0.0)
            self._copy(ttnn.to_layout(kcn, ttnn.TILE_LAYOUT), st["kc"], P["kc_w"], 2048, 2048, 2048)
        elif P["ng"]:
            old = self._zeros((1, 1, 32, 128), BF16, ttnn.TILE_LAYOUT)
            self._copy(st["kc"], old, P["kc_old"], 2048, 2048, 2048)
            old = ttnn.to_layout(old, ttnn.ROW_MAJOR_LAYOUT)
            kcb = self._zeros((1, 1, Rq + 32, 128), BF16, ttnn.ROW_MAJOR_LAYOUT)  # rows past e0 + ng stay 0
            self._copy(old, kcb, P["kcb_old"], 256, 256, 256)
            self._copy(kcn, kcb, P["kcb_new"], 256, 256, 256)
            kct = ttnn.to_layout(kcb, ttnn.TILE_LAYOUT)
            self._copy(kct, st["kc"], P["kc_w"], 2048, 2048, 2048)
        self._mark("cache writes (kv, kc, tail)")

        # ---- gathers for attention: K / V of tokens 0 .. T-1, compressed keys 0 .. G-1
        def gather_kv():
            K = V = None
            if self.kvtile:
                K, V = self._kvtile(st["kv"], P["bt_t"], P["T"], Tp)
            if not self.kvtile or self.kvtile_check:
                assert not KV_BFP8, "QWEN4_KV_FMT=bfp8: the dense K / V gather is qsa_pf_kvtile.cpp (QSA_PF_KVTILE=1)"
                kvr = self._zeros((1, 1, Tp, 512), BF16, ttnn.ROW_MAJOR_LAYOUT)
                self._copy(st["kv"], kvr, P["kv_g"], 1024, 4096, 1024)
                kvd = ttnn.to_layout(kvr, ttnn.TILE_LAYOUT)
                ttnn.deallocate(kvr)
                K0 = ttnn.slice(kvd, (0, 0, 0, 0), (1, 1, Tp, 256))
                V0 = ttnn.slice(kvd, (0, 0, 0, 256), (1, 1, Tp, 512))
                ttnn.deallocate(kvd)  # (1 GB per chip at a 1M context bucket: freed before the scores / mask / SDPA)
                if self.kvtile:
                    for a, b, nm in ((K, K0, "K"), (V, V0, "V")):
                        ta = ttnn.to_torch(a, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).view(torch.int16)
                        tb = ttnn.to_torch(b, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).view(torch.int16)
                        nd = int((ta != tb).sum())
                        print(f"QSA_PF_KVTILE_CHECK L{L} T {P['T']} Tp {Tp} {nm}: {nd} differing values")
                        assert nd == 0, f"QSA_PF_KVTILE: {nm} differs from the unfused gather in {nd} values"
                        ttnn.deallocate(b)
                else:
                    K, V = K0, V0
            return K, V

        # QSA_PF_KV_LATE=1: the dense K / V (1.07 GB per chip at a 1M bucket) gathered after the selection, the scores
        # freed first: the peak is max(scores + mask, mask + K / V) instead of scores + mask + K / V (l1m_serve1m:
        # warm-up out of DRAM at Sp 1024 x 794624). Same ops, same bytes
        kv_late = os.environ.get("QSA_PF_KV_LATE", "0") == "1"
        sp_call = bool(self.sparse_min) and Tp >= self.sparse_min and self.kvtile  # QSA_PF_SPARSE_MIN
        kvr_box = [None]  # the sparse path's [v | k] rows, gathered once per call
        K, V = (None, None) if kv_late or sp_call else gather_kv()
        any_sparse = (Tp // 4) > R.TOPK_G
        if any_sparse and not self.score_kernel:
            kcd = self._zeros((1, 1, Gp, 128), BF16, ttnn.TILE_LAYOUT)
            self._copy(st["kc"], kcd, P["kc_g"], 2048, 2048, 2048)
            kcT = ttnn.transpose(kcd, 2, 3)  # [1, 1, 128, Gp]
        self._mark("gathers (K/V, kc)")
        if dbg is not None:
            dbg["q16"] = q16
        # ---- attention per query chunk
        gate = ttnn.sigmoid(self._heads(xw, C_G, 4, 256, Sp))
        outs = []
        # query chunk: as many rows as keep the additive mask <= 512 MB (SDPA parallelises over heads x q-chunks of
        # 128 rows: 2048-row chunks used only 64 of the 110 cores)
        Cq = self.q_chunk or (sparse_q_chunk(Tp) if sp_call else max(2048, (1 << 28) // Tp // 128 * 128))
        Cq = min(Cq, Sp)
        for c0 in range(0, Sp, Cq):
            n = min(Cq, Sp - c0)
            sparse = (
                (pos0 + c0 + n) // 4 if self.nobucket else Tp // 4
            ) > R.TOPK_G  # by the bucket, not the position: one program set per bucket
            scores = None
            # rows split across the chips (by tile-row mod ndev) for the scores and the selection
            split = (self.split and sparse and self.score_kernel and self.mask_tiles and self.ndev > 1
                     and n % (32 * self.ndev) == 0)  # fmt: skip
            self.last_split = split
            if sparse and self.score_kernel:
                # every column the selection reads is written by the kernel (no zero fill: 64 MB / chunk at 32K)
                scores = ttnn.empty([1, 1, n, Gp], FP32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
                if self._bmt is not None:
                    ttnn.deallocate(self._bmt)
                    self._bmt = None
                if self.scbm and self.score2 and self.selbm and split:
                    self._bmt = ttnn.empty([1, 1, n, Gp // 32], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh,
                                           ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
                self._score(iq, st["kc"], P["btd"], P["nbt"], scores, c0, n, pos0, S, G, Gp, Sp, split=split)
            elif sparse:
                iqc = ttnn.slice(iq, (0, 0, c0, 0), (1, 4, c0 + n, 128))
                sc = ttnn.relu(ttnn.matmul(iqc, kcT, dtype=FP32, compute_kernel_config=self.ck_mm))  # [1,4,n,Gp]
                hs = [ttnn.slice(sc, (0, h, 0, 0), (1, h + 1, n, Gp)) for h in range(4)]
                ssum = ttnn.mul(ttnn.add(ttnn.add(ttnn.add(hs[0], hs[1]), hs[2]), hs[3]), 1.0 / math.sqrt(R.IXD))
                scores = ttnn.to_layout(ssum, ttnn.ROW_MAJOR_LAYOUT)
            self._mark("indexer scores")
            seld = self._zeros((1, 1, n, 16), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT) if dbg is not None else None
            cmp_ = None
            if sp_call and split and self.sparse_cmp and S > c0:
                cmp_ = self._sparse_cmp_dense(q16, scores, c0, n, pos0, S, Tp, Gp, split, gather_kv)
            if sp_call and split:
                o = self._sparse_attn(q16, c0, n, scores, seld, pos0 + c0, max(0, min(n, S - c0)), Tp, Gp, kvr_box,
                                      st, P)  # fmt: skip
                self._mark("sparse sdpa")
                if cmp_ is not None:
                    self._sparse_cmp_report(L, P, Tp, c0, o, cmp_)
                if dbg is not None:
                    dbg.setdefault("sel", []).append(seld)
                    dbg.setdefault("scores", []).append(scores)
                    dbg.setdefault("split", []).append(split)
            else:
                qc, kc_ = self.sdpa_chunks
                if n % qc or Tp % kc_:
                    qc, kc_ = (128 if n % 128 == 0 else 32), 128
                if self.mask_tiles and scores is None and seld is None and n * Tp <= (1 << 22):
                    nv_ = max(0, min(n, S - c0))

                    def _mk(n=n, Tp=Tp, p_=pos0 + c0, nv_=nv_, qc=qc, kc_=kc_):
                        m_ = ttnn.empty([1, 1, n, Tp], self.mask_dtype, ttnn.TILE_LAYOUT, self.mesh,
                                        ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
                        self._select_tiles(None, m_, None, p_, nv_, n, Tp, Gp, qc, kc_, split=False)
                        return m_

                    mask = _mc_get(("m", pos0 + c0, nv_, n, Tp, str(self.mask_dtype), id(self.mesh)), _mk)
                elif self.mask_tiles:
                    mask = ttnn.empty(
                        [1, 1, n, Tp], self.mask_dtype, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
                    )
                    self._select_tiles(scores, mask, seld, pos0 + c0, max(0, min(n, S - c0)), n, Tp, Gp, qc, kc_,
                                       split=split)  # fmt: skip
                else:
                    mask = self._zeros((1, 1, n, Tp), BF16, ttnn.ROW_MAJOR_LAYOUT)
                    self._select(scores, mask, seld, pos0 + c0, max(0, min(n, S - c0)), n, Tp, Gp)
                    mask = ttnn.to_layout(mask, ttnn.TILE_LAYOUT)
                if dbg is not None:
                    dbg.setdefault("mask", []).append(mask)
                    dbg.setdefault("sel", []).append(seld)
                    dbg.setdefault("scores", []).append(scores)
                    dbg.setdefault("split", []).append(
                        split
                    )  # split: row i's debug words / scores on chip (i // 32) % ndev
                self._mark("select + mask")
                if K is None:
                    if scores is not None and dbg is None:
                        ttnn.deallocate(scores)
                    K, V = gather_kv()
                    self._mark("gathers (K/V) late")
                Kc, Vc, Tk = K, V, Tp
                if self.kslice:
                    Tk = min(Tp, ctx_bucket(pos0 + c0 + n, 0))
                    if Tk < Tp and Tk % kc_ == 0:
                        Kc = ttnn.slice(K, (0, 0, 0, 0), (1, 1, Tk, 256))
                        Vc = ttnn.slice(V, (0, 0, 0, 0), (1, 1, Tk, 256))
                        mask = ttnn.slice(mask, (0, 0, 0, 0), (1, 1, n, Tk))
                    else:
                        Tk = Tp
                nq, nk = n // qc, Tk // kc_
                bm = torch.zeros(1, 1, nq, nk, dtype=torch.int32)
                for i in range(nq):
                    pm = pos0 + c0 + min((i + 1) * qc, S - c0 if S > c0 else 1) - 1
                    bm[0, 0, i, : pm // kc_ + 1] = 1
                pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(self.gx, self.gy),
                                            q_chunk_size=qc, k_chunk_size=kc_,
                                            exp_approx_mode=self.sdpa_exp_approx
                                            or bool(self.bound.get("sdpa_exp_approx")))  # fmt: skip
                qq = ttnn.slice(q16, (0, 0, c0, 0), (1, 4, c0 + n, 256))
                if self.bound.get("sdpa") in ("causal", "nomask_full"):  # timing bounds only
                    o = ttnn.transformer.scaled_dot_product_attention(
                        qq, Kc, Vc, is_causal=self.bound["sdpa"] == "causal", scale=R.SCALE, program_config=pc,
                        compute_kernel_config=self.ck_sdpa)  # fmt: skip
                else:
                    bmd = (_mc_get(("b", bm.numpy().tobytes(), nq, nk, id(self.mesh)),
                                   lambda: self._rep(bm, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT))
                           if scores is None and n * Tp <= (1 << 22) else self._rep(bm, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT))  # fmt: skip
                    if self.sdpa_prescale:
                        # ttnn SDPA multiplies the mask by 1 / scale into a COPY when scale != 1 (sdpa.cpp: n x Tp bfp8,
                        # 1.13 GB per chip at a 1M bucket: the 1M warm-up's OOM). SCALE = 1/16 is a power of two: q * SCALE
                        # and scale 1 give the same softmax arguments exactly, with no mask copy
                        assert R.SCALE == 1 / 16
                        o = ttnn.transformer.scaled_dot_product_attention(
                            ttnn.multiply(qq, R.SCALE), Kc, Vc, is_causal=False, attn_mask=mask, scale=1.0,
                            program_config=pc, compute_kernel_config=self.ck_sdpa, attn_mask_block_map=bmd)  # fmt: skip
                        if self.sdpa_prescale_check:
                            o0 = ttnn.transformer.scaled_dot_product_attention(
                                qq, Kc, Vc, is_causal=False, attn_mask=mask, scale=R.SCALE, program_config=pc,
                                compute_kernel_config=self.ck_sdpa, attn_mask_block_map=bmd)  # fmt: skip
                            ta = ttnn.to_torch(o, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).view(
                                torch.int16
                            )
                            tb = ttnn.to_torch(o0, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).view(
                                torch.int16
                            )
                            nd = int((ta != tb).sum())
                            print(
                                f"QSA_PF_SDPA_PRESCALE_CHECK L{L} T {P['T']} Tp {Tp} n {n}: {nd} differing values of {ta.numel()}"
                            )
                            assert nd == 0, f"QSA_PF_SDPA_PRESCALE: {nd} output values differ"
                            ttnn.deallocate(o0)
                    else:
                        o = ttnn.transformer.scaled_dot_product_attention(
                            qq, Kc, Vc, is_causal=False, attn_mask=mask, scale=R.SCALE, program_config=pc,
                            compute_kernel_config=self.ck_sdpa, attn_mask_block_map=bmd)  # fmt: skip
                self._mark("sdpa")
            if dbg is not None:
                dbg.setdefault("attn", []).append(o)
            o = ttnn.mul(ttnn.typecast(o, FP32), ttnn.slice(gate, (0, 0, c0, 0), (1, 4, c0 + n, 256)))
            o = ttnn.typecast(o, BF16)
            o = ttnn.concat([ttnn.slice(o, (0, h, 0, 0), (1, h + 1, n, 256)) for h in range(4)], dim=3)  # [1,1,n,1024]
            outs.append(
                ttnn.linear(
                    o,
                    w_o,
                    dtype=BF16,
                    compute_kernel_config=self.ck_mm,
                    program_config=self._mm_cfg(n, 2048) if self.fixed_mm else None,
                )
            )
            self._mark("gate + o_proj")
        if self._bmt is not None:
            ttnn.deallocate(self._bmt)
            self._bmt = None
        if kvr_box[0] is not None:
            ttnn.deallocate(kvr_box[0])
        return outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)


def qsa_prefill(L, x, *, slot, pos0, S, state, weights: QsaPrefill):
    """the prefill pipeline's call signature (weights = the QsaPrefill object)"""
    assert weights.state is state
    return weights(L, x, slot=slot, pos0=pos0, S=S)
