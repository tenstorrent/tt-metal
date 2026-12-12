# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only parts of the Qwen4 vLLM generator (tt/generator.py): no ttnn import, unit-tested in tests/serving.

* vLLM block <-> device QSA block mapping (block table rows)
* GDN state block layout inside a QSA kv tensor (the page-copy tables that move a state between a vLLM MambaSpec
  block and a DeviceState slot row)
* exact host replica of the device sampler (kernels/stages/head.hpp hd_sample: top-k merge order, Q31 exp2 table,
  top-p prefix, counter-based rng24(seed, position)) for the token sampled at the end of a prefill
* per-slot sampling book (seeds: request seed as unsigned 64 bit; unseeded requests get a host-generated seed once per
  request admission, kept across decode steps and row moves)
* DRAM budget -> KV pool tokens

Mapping (doc/SERVING.md "Generator"):
  vLLM attention block = VB = 1024 tokens = 8 device QSA blocks of 128 tokens (BLOCK_TOK) = 256 kv pages (4 tokens /
  4 KiB page).  Device block id of token t of a row = 8 * vblock[t // 1024] + (t % 1024) // 128.
  GDN state of MambaSpec block b, GDN layer L (group position j -> vLLM tensor_idx j -> QSA layer QL[j]): the 1 MiB
  region of QSA layer QL[j]'s kv tensor at pages [256 b, 256 b + 256): pages 0..127 = S (fp32 [8, 128, 128] tiles,
  verbatim tile order of the slot row), bytes from page 128 on = the 8 conv records [8, 1152] fp32 (36 KiB).
"""

from __future__ import annotations

import os
import secrets
import struct

import numpy as np
import torch

VB = 1024  # vLLM attention block (tokens); chosen by get_kv_cache_spec (GDN state page <= attention page)
BLOCK_TOK = 128  # device QSA block (tokens)
DEV_PER_VB = VB // BLOCK_TOK  # 8
# K1 (tbperf) QWEN4_KV_FMT=bfp8: QSA k | v rows in bfp8_b, 2 groups (4 tokens each, 2304 B: tt/kvfmt.py) per 4608-B kv
# page (16 pages per device block, 128 per vLLM block = 589824 B >= the GDN state 561152 B: S tile k = page k bytes
# 0..4095, conv-record unit u (512 B) = page u bytes 4096..4607). bf16 (release): 1 group per 4096-B page.
KV_FMT = os.environ.get("QWEN4_KV_FMT", "bf16")
assert KV_FMT in ("bf16", "bfp8"), KV_FMT
KV_BFP8 = KV_FMT == "bfp8"
KV_PAGE = 4608 if KV_BFP8 else 4096
GROUPS_PER_PAGE = 2 if KV_BFP8 else 1
PAGES_PER_DEV_BLOCK = 32 // GROUPS_PER_PAGE
# QSA indexer tail ring (raw fp32 keys, 512 B per slot): the open group's slot of position p is p % TAIL_SLOTS.
# 8 (two groups) with speculative decoding: a chain row past a group's completing row writes the NEXT group's slot
# instead of clobbering a key of the open group (a rejected completion re-completes the group next round from the
# tail: F2 s16_00 kc of groups 513/514/517/526 wrong with 4 slots). 4 = the release layout (plain serving).
TAIL_SLOTS = int(os.environ.get("QWEN4_TAIL_SLOTS", "8" if int(os.environ.get("QWEN4_SPEC_K", "0") or 0) > 0 else "4"))
assert TAIL_SLOTS in (4, 8), TAIL_SLOTS
TAIL_ROW = 512 * TAIL_SLOTS  # bytes per tail row (one batch slot)  # kv pages per device block (32 groups)
PAGES_PER_VB = DEV_PER_VB * PAGES_PER_DEV_BLOCK  # 256 x 4096 = 1 MiB | 128 x 4608
S_TILES = 8 * 16  # fp32 [8, 128, 128] = 128 tiles of 4096 B
REC_ROWS, REC_PAGE = 8, 1152 * 4  # conv records per slot: 8 rows of 4608 B
REC_UNIT = 512  # copy unit for records (4608 = 9 x 512, 4096 = 8 x 512: no unit straddles a page)
EOS_IDS = (248046, 248044)
EOS_CTX = 248044  # head_stage.EOS: n-gram context initialisation
VOCAB = 248320
KC = 32
# prefill chunk lengths (tt/prefill.py buckets): every chunk runs at the smallest bucket >= its length, so every
# prefill program exists before the decode trace capture (Qwen4Generator._warm_prefill -> Prefill.warm)
PREFILL_BUCKETS = (128, 512, 1024, 2048, 4096, 8192)
# QWEN4_PF_BUCKET_LIST="128,256,512,...": another bucket set (e.g. a 256 bucket for chat-template-padded 128-token
# prompts, which otherwise run the 512 programs); every bucket's programs are warmed at start (warm time, program cache)
if os.environ.get("QWEN4_PF_BUCKET_LIST"):
    PREFILL_BUCKETS = tuple(sorted(int(v) for v in os.environ["QWEN4_PF_BUCKET_LIST"].split(",")))
    assert PREFILL_BUCKETS[-1] == 8192 and all(b % 128 == 0 for b in PREFILL_BUCKETS), PREFILL_BUCKETS


# ---------------------------------------------------------------------------------------------------------- blocks
def device_bt(page_table: torch.Tensor, max_blocks: int, rows: int = 32) -> torch.Tensor:
    """vLLM page table [B, nvb] (block ids, 0 = unused) -> device block table [rows, max_blocks] int32:
    entry 8 j + k = 8 vblock[j] + k.  Row i of the result = vLLM row i; columns past max_blocks are dropped (the
    caller sized max_blocks for max_model_len)."""
    pt = torch.as_tensor(page_table).to(torch.int64)
    B, n = pt.shape
    dev = (pt[:, :, None] * DEV_PER_VB + torch.arange(DEV_PER_VB)[None, None]).reshape(B, n * DEV_PER_VB)
    dev = torch.where(pt.repeat_interleave(DEV_PER_VB, 1) > 0, dev, torch.zeros_like(dev))
    out = torch.zeros(rows, max_blocks, dtype=torch.int32)
    w = min(max_blocks, dev.shape[1])
    out[: min(rows, B), :w] = dev[: min(rows, B), :w].to(torch.int32)
    return out


def rec_loc(r: int, q: int):
    """(page within the vLLM block's region, byte offset) of conv record row r, 512-B unit q of a GDN state"""
    if KV_BFP8:  # unit u = r * 9 + q in the 512-B tail of page u (S tile k = page k bytes 0 .. 4095)
        return r * (REC_PAGE // REC_UNIT) + q, 4096
    off = S_TILES * KV_PAGE + r * REC_PAGE + q * REC_UNIT
    return off // KV_PAGE, off % KV_PAGE


assert S_TILES * 4096 + REC_ROWS * REC_PAGE <= PAGES_PER_VB * KV_PAGE
assert not KV_BFP8 or (REC_ROWS * REC_PAGE // REC_UNIT <= PAGES_PER_VB and KV_PAGE - 4096 == REC_UNIT)


def state_copy_entries(slot: int, block: int, to_block: bool):
    """page-copy table entries (src_page, src_off, dst_page, dst_off) moving slot `slot`'s GDN state rows to vLLM block
    `block`'s region of a kv tensor (to_block) or back.  Returns (S entries [128, 4] unit 4096, rec entries [72, 4] unit
    512).  Slot side: S tensor pages (tiles) slot * 128 + k; records tensor pages (rows) 8 slot + r (page 4608 B)."""
    base = block * PAGES_PER_VB
    s = torch.tensor([[slot * S_TILES + k, 0, base + k, 0] for k in range(S_TILES)], dtype=torch.int64)
    rec = []
    for r in range(REC_ROWS):
        for q in range(REC_PAGE // REC_UNIT):
            pg, off = rec_loc(r, q)
            rec.append([REC_ROWS * slot + r, q * REC_UNIT, base + pg, off])
    rec = torch.tensor(rec, dtype=torch.int64)
    if not to_block:
        s, rec = s[:, [2, 3, 0, 1]], rec[:, [2, 3, 0, 1]]
    return s, rec


# multi-tensor copy tables (kernels/gen/page_copy.cpp): page bases by kind, filled per call
K_NONE, K_S_A, K_R_A, K_BLOCK, K_S_B, K_R_B = 0, 1, 2, 3, 4, 5


def bases(slot_a: int = 0, block: int = 0, slot_b: int = 0) -> list:
    return [0, slot_a * S_TILES, slot_a * REC_ROWS, block * PAGES_PER_VB, slot_b * S_TILES, slot_b * REC_ROWS, 0, 0]


def xfer_table(layers: list, to_block: bool | None):
    """one table for every GDN layer's state move. layers: [(s_addr, rec_addr, kv_addr)] per layer.
    to_block True: slot A -> block; False: block -> slot A; None: slot A -> slot B. -> int64 [n, 8]"""
    ent = []
    for s_a, r_a, kv_a in layers:
        for k in range(S_TILES):
            slot = (s_a, 4096, k | (K_S_A << 28), 0)
            if to_block is None:
                ent.append((*slot, s_a, 4096, k | (K_S_B << 28), 0 | (4096 << 16)))
                continue
            blk = (kv_a, KV_PAGE, k | (K_BLOCK << 28), 0)
            src, dst = (slot, blk) if to_block else (blk, slot)
            ent.append((*src, dst[0], dst[1], dst[2], dst[3] | (4096 << 16)))
        for r in range(REC_ROWS):
            for q in range(REC_PAGE // REC_UNIT):
                slot = (r_a, REC_PAGE, r | (K_R_A << 28), q * REC_UNIT)
                if to_block is None:
                    ent.append((*slot, r_a, REC_PAGE, r | (K_R_B << 28), q * REC_UNIT | (REC_UNIT << 16)))
                    continue
                pg, off = rec_loc(r, q)
                blk = (kv_a, KV_PAGE, pg | (K_BLOCK << 28), off)
                src, dst = (slot, blk) if to_block else (blk, slot)
                ent.append((*src, dst[0], dst[1], dst[2], dst[3] | (REC_UNIT << 16)))
    return torch.tensor(ent, dtype=torch.int64)


def slot_copy_entries(moves: list):
    """moves [(src_slot, dst_slot)] within one layer's slot tensors -> (S entries unit 4096, rec entries unit 512)
    (pages 4096 / 4608)"""
    s, rec = [], []
    for a, b in moves:
        s += [[a * S_TILES + k, 0, b * S_TILES + k, 0] for k in range(S_TILES)]
        rec += [
            [REC_ROWS * a + r, q * REC_UNIT, REC_ROWS * b + r, q * REC_UNIT]
            for r in range(REC_ROWS)
            for q in range(REC_PAGE // REC_UNIT)
        ]
    return torch.tensor(s, dtype=torch.int64).reshape(-1, 4), torch.tensor(rec, dtype=torch.int64).reshape(-1, 4)


def remap_cycles(remap):
    """absolute permutation remap[i] = j (slot i takes old slot j) -> list of cycles [i0, i1, ...] with
    new[i_k] = old[i_{k+1}] (i_{k+1} = remap[i_k]); fixed points dropped"""
    remap = [int(x) for x in remap]
    n = len(remap)
    assert sorted(remap) == list(range(n)), f"slot_remap is not a permutation: {remap}"
    seen, cycles = [False] * n, []
    for i in range(n):
        if seen[i] or remap[i] == i:
            seen[i] = True
            continue
        c, k = [], i
        while not seen[k]:
            seen[k] = True
            c.append(k)
            k = remap[k]
        cycles.append(c)
    return cycles


# ---------------------------------------------------------------------------------------------------------- sampler
def _f32(x) -> np.float32:
    return np.float32(x)


def _exp2tab():
    v = [0x80000000]
    for _ in range(256):
        v.append((v[-1] * 2141676973) >> 31)
    return v


EXP2TAB = _exp2tab()


def fmix32(h: int) -> int:
    h &= 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def rng24(seed: int, pos: int) -> int:
    """head.hpp rng24(seed_lo, seed_hi, pos)"""
    seed &= (1 << 64) - 1
    lo, hi = seed & 0xFFFFFFFF, seed >> 32
    h = fmix32((pos * 0x9E3779B9 + 0x7F4A7C15) & 0xFFFFFFFF)
    h = fmix32(h ^ hi ^ 0x632BE5AB)
    h = fmix32(h ^ lo)
    return h >> 8


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def sample_device_rule(logits: torch.Tensor, temp: float, top_k: int, top_p: float, seed: int, pos: int) -> int:
    """the device sampler's token for fp32 logits [V] of the input token at position `pos` (the sampled token is at
    pos + 1, the draw is keyed by pos: head.hpp).  Bit-exact replica of hd_sample's arithmetic."""
    lg = logits.float().reshape(-1)
    tb = f32_bits(temp)
    kk = int(top_k)
    if kk == 0 or kk > KC or kk < 0:
        kk = KC
    greedy = (tb & 0x7FFFFFFF) == 0 or (tb & 0x80000000) != 0
    # (key desc, id asc): torch.topk is not tie-stable; sort by (-value, id)
    v, i = torch.topk(lg, min(KC + 8, lg.numel()))
    order = sorted(zip(v.tolist(), i.tolist()), key=lambda t: (-t[0], t[1]))
    if greedy:
        # exact: the best value, lowest id among ties (ties beyond the top KC + 8 cannot exist above it)
        return int(order[0][1])
    order = order[:kk]
    vals = [np.float32(t[0]) for t in order]
    ids = [t[1] for t in order]
    l0 = vals[0]
    sc = np.float32(1.4426950408889634) / np.float32(temp)
    prob = []
    for r in range(kk):
        d = np.float32((l0 - vals[r]) * sc)
        p = 0
        if d < np.float32(40.0):
            q = int(np.float32(d * np.float32(65536.0)))
            n, k, lo = q >> 16, (q >> 8) & 0xFF, q & 0xFF
            a, b2 = EXP2TAB[k], EXP2TAB[k + 1]
            vv = (a - (((a - b2) * lo) >> 8)) & 0xFFFFFFFF
            p = 0 if n >= 32 else (vv >> n)
        prob.append(p)
    tot = sum(prob)
    tp = np.float32(top_p)
    nkeep = kk
    if tp < np.float32(1.0):
        lim = int(np.float32(tp * np.float32(16777216.0))) * tot
        before = 0
        for r in range(kk):
            if (before << 24) >= lim and r > 0:
                nkeep = r
                break
            before += prob[r]
    kept = sum(prob[:nkeep])
    draw = rng24(seed, pos)
    target = (draw * kept) >> 24
    cum, pick = 0, nkeep - 1
    for r in range(nkeep):
        cum += prob[r]
        if cum > target:
            pick = r
            break
    return int(ids[pick])


# ---------------------------------------------------------------------------------------------------------- sampling book
class SamplingBook:
    """per-slot sampling params (temperature, top_k, top_p, seed u64).  Unseeded rows get a fresh host seed when a
    request is admitted into the slot (prefill with start_pos 0 or a resume, `admit`); decode reloads keep it."""

    def __init__(self, slots: int = 32):
        self.temp = [0.0] * slots
        self.top_k = [1] * slots
        self.top_p = [1.0] * slots
        self.seed = [0] * slots
        self.explicit = [False] * slots

    @staticmethod
    def _seed(s):
        return int(s) & ((1 << 64) - 1)

    def admit(self, slot: int, temp, top_k, top_p, seed):
        self.temp[slot], self.top_k[slot], self.top_p[slot] = float(temp), int(top_k), float(top_p)
        if seed is None:
            self.seed[slot], self.explicit[slot] = secrets.randbits(64), False
        else:
            self.seed[slot], self.explicit[slot] = self._seed(seed), True

    def update(self, slot: int, temp, top_k, top_p, seed):
        """decode reload: params may be re-sent; an unseeded row keeps its admitted host seed"""
        self.temp[slot], self.top_k[slot], self.top_p[slot] = float(temp), int(top_k), float(top_p)
        if seed is not None:
            self.seed[slot], self.explicit[slot] = self._seed(seed), True
        elif self.explicit[slot]:  # the slot held a seeded request: a new unseeded one was admitted without prefill?
            self.seed[slot], self.explicit[slot] = secrets.randbits(64), False

    def permute(self, remap):
        r = [int(x) for x in remap]
        for name in ("temp", "top_k", "top_p", "seed", "explicit"):
            v = getattr(self, name)
            setattr(self, name, [v[j] for j in r] + v[len(r) :])


def ngram_ctx(history, pos: int):
    """(ids[pos - 2], ids[pos - 1]) with EOS for positions < 0 (head_stage DecodeState ctx)"""
    a = int(history[pos - 2]) if pos >= 2 else EOS_CTX
    b = int(history[pos - 1]) if pos >= 1 else EOS_CTX
    return a, b


# ---------------------------------------------------------------------------------------------------------- DRAM
GIB = 1 << 30
DRAM_PER_CHIP = 4_238_786_944 * 8  # DRAM bank size x 8 with the served config (256 MiB trace region): 33.91 GB
KV_BYTES_PER_TOKEN_LAYER = (
    KV_PAGE // (4 * GROUPS_PER_PAGE) + 64
)  # kv row share (1024 | 576 bfp8) + kc (128 bf16 / 4 tok)
N_QSA = 10
N_GDN = 30
GDN_SLOT_BYTES = S_TILES * 4096 + REC_ROWS * REC_PAGE  # 561152 per layer per slot


DRAM_MEASURED_JSON = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "dram_measured.json"
)


def seq_steady_bytes() -> int:
    """steady DRAM per chip one more running sequence costs: its GDN slot rows (N_GDN layers) and the plugin's MambaSpec
    blocks (one output-reservation block per attention group + one state block per GDN group, VB tokens each).
    dram_meas B=8 -> 16: model 0.491 GB, measured steady +0.494 GB, headroom -0.494 GB"""
    return N_GDN * GDN_SLOT_BYTES + (1 + N_GDN // N_QSA) * VB * N_QSA * KV_BYTES_PER_TOKEN_LAYER


def dram_variant() -> str:
    """the DRAM-layout variant a dram_measured.json key carries after "/" ("" = the default layout): measurements of
    one layout never size the pool of another"""
    v = []
    if os.environ.get("QWEN4_PLE_FMT", "bf16") == "bfp8":
        v.append("ple_bfp8")
    if os.environ.get("QWEN4_KV8", "0") == "1":
        v.append("kv8")
    if KV_BFP8:  # K1 (tbperf): QWEN4_KV_FMT=bfp8
        v.append("kv_bfp8")
    return "+".join(v)


def dram_plan_measured(
    slots: int, margin_gb: float | None = None, path: str | None = None, max_ctx: int = 65536
) -> dict:
    """KV pool from a measured served init (QWEN4_DRAM_PEAK=1, tools/dram_measured.json): at pool P0 the warm-up and
    the probe left at least H bytes free per chip (lowest largest-contiguous free seen, every bank), so the pool can
    grow by (H - margin) / KV bytes per token (or must shrink, H < margin). The margin covers buffers the poller cannot
    see (alive only inside one op). Uses the measurement for the smallest measured slot count >= slots (GDN slot rows
    grow with slots: a larger-slot measurement is conservative); above every measured count, the largest measurement's
    headroom less the per-sequence steady growth (the larger of seq_steady_bytes() and the slope between the two
    largest measurements) for each extra sequence. No measurement at all: raises (the static plan is known to OOM)."""
    import json

    path = path or os.environ.get("QWEN4_DRAM_JSON") or DRAM_MEASURED_JSON
    if not os.path.exists(path):
        raise RuntimeError(f"no DRAM measurement {path}: run tools/dram_measure.py on a QWEN4_DRAM_PEAK=1 served init "
                           f"(or QWEN4_KV_POOL_TOKENS / QWEN4_DRAM_MEASURED=0)")  # fmt: skip
    # keys "B" (measured at max_model_len 65536) or "B@ctx": the QSA prefill warm-up's largest context bucket (and so
    # the workspace peak) grows with max_model_len, so only a measurement at >= this max_ctx counts
    allm = {}
    var = dram_variant()
    for k, v in json.load(open(path)).items():
        k, _, kvar = k.partition("/")  # "B@ctx/variant": only this layout's measurements count
        if kvar != var:
            continue
        b, _, c = k.partition("@")
        allm.setdefault(int(b), []).append((int(c) if c else 65536, v))
    meas = {}
    for b, lst in allm.items():
        ok = sorted((c, v) for c, v in lst if c >= int(max_ctx))
        if ok:
            meas[b] = ok[0][1]
    if not meas:
        raise RuntimeError(f"{path} holds no measurement at max_model_len >= {max_ctx} for layout '{var}' "
                           f"(run dram_meas at that length and layout)")  # fmt: skip
    head_of = lambda m: min(int(m["min_largest_free_bytes"]), int(m["min_free_bytes"]))  # noqa: E731
    keys = sorted(k for k in meas if k >= slots)
    if keys:
        ref, extra_seqs, per_seq = keys[0], 0, 0
    else:
        ks = sorted(meas)
        ref, extra_seqs = ks[-1], slots - ks[-1]
        per_seq = seq_steady_bytes()
        if len(ks) >= 2:
            a, b = ks[-2], ks[-1]
            per_seq = max(per_seq, (head_of(meas[a]) - head_of(meas[b])) / (b - a))
    m = meas[ref]
    margin = float(os.environ.get("QWEN4_DRAM_MARGIN_GB", "0.5") if margin_gb is None else margin_gb) * 1e9
    head = head_of(m) - extra_seqs * per_seq
    per_tok = int(m["kv_bytes_per_token"])
    grow = int((head - margin) // per_tok)
    tokens = max(0, (int(m["pool_tokens"]) + grow) // VB * VB)
    return dict(measured_slots=ref, extrapolated_seqs=extra_seqs, per_seq_gb=round(per_seq / 1e9, 4),
                measured_pool_tokens=int(m["pool_tokens"]), headroom_gb=round(head / 1e9, 3),
                margin_gb=round(margin / 1e9, 3), kv_bytes_per_token=per_tok, pool_tokens=tokens,
                source=m.get("source", ""))  # fmt: skip


def dram_plan(slots: int = 32, prefill_weights_gb: float | None = None, reserve_gb: float = 1.5) -> dict:
    """per-chip DRAM plan -> KV pool tokens.  Weights: the decode cache (layers + head), PLE table, prefill-only
    weights (v0 own copy ~9 GB/chip until prefill reads the decode layouts), GDN slot rows (30 layers x slots), a
    reserve for prefill activations / scratch / programs.  QWEN4_DRAM_JSON (a measured run) overrides."""
    decode_w = float(
        os.environ.get("QWEN4_DECODE_W_GB", "11.1")
    )  # measured (serve 2026-12-04): 40 layers ~10.0 + head 1.02
    # PLE n-gram table per chip: bf16 10.24 GB; bfp8 (QWEN4_PLE_FMT=bfp8, tools/ple_bfp8.py) 136 of 256 B per row
    ple = 5.44 if os.environ.get("QWEN4_PLE_FMT", "bf16") == "bfp8" else 10.24
    # prefill v0 cache: 36 GB = ~9 GB/chip, of which routed experts ~8.6 (moe_xp 859 MB per layer over 4 chips); with
    # QWEN4_PREFILL_XP_FROM_DECODE=1 prefill uses the decode bank tensors and keeps only ~0.5 GB/chip of its own
    xp_shared = os.environ.get("QWEN4_PREFILL_XP_FROM_DECODE", "1") == "1"
    pw = float(
        os.environ.get("QWEN4_PREFILL_W_GB", "2.1" if xp_shared else "10.6")
    )  # GR 0.71, lm_head, QSA proj (v0 cache)
    pw = pw if prefill_weights_gb is None else prefill_weights_gb
    gdn = N_GDN * slots * GDN_SLOT_BYTES / 1e9
    free = DRAM_PER_CHIP / 1e9 - decode_w - ple - pw - gdn - reserve_gb
    per_tok = N_QSA * KV_BYTES_PER_TOKEN_LAYER
    tokens = max(0, int(free * 1e9 // per_tok)) // VB * VB
    return dict(decode_w_gb=decode_w, ple_gb=ple, prefill_w_gb=pw, gdn_slots_gb=round(gdn, 3), reserve_gb=reserve_gb,
                kv_free_gb=round(free, 3), kv_bytes_per_token=per_tok, pool_tokens=tokens)  # fmt: skip


def decode_buckets(max_b: int) -> list:
    """the decode batch buckets of a generator with max_batch_size max_b: QWEN4_DECODE_BUCKETS (comma list of sizes
    below max_b, e.g. "1" or "1,4"; "auto" = 1, 2, 4, 8, 16 below max_b (the vLLM adapter's default); "none" / "0" /
    empty / unset = one bucket, max_b) plus max_b. Each bucket is its own DecodeStack (and trace) over the one
    DeviceState (doc/SERVING.md 11, doc/AB_buckets.md)"""
    env = os.environ.get("QWEN4_DECODE_BUCKETS", "").strip()
    if env == "auto":  # max_b above QWEN4_BUCKET_AUTO_MAX (16): one bucket (B 32 restore after the bucket builds fails)
        if max_b > int(os.environ.get("QWEN4_BUCKET_AUTO_MAX", "16")):
            return [max_b]
        return sorted({b for b in (1, 2, 4, 8, 16) if b < max_b} | {max_b})
    if env in ("", "0", "none"):
        return [max_b]
    extra = {int(x) for x in env.split(",") if x.strip()}
    bad = [b for b in extra if not 1 <= b < max_b]
    if bad:
        raise ValueError(f"QWEN4_DECODE_BUCKETS {sorted(bad)}: each bucket must be in 1..{max_b - 1}")
    return sorted(extra | {max_b})


# QSA batch-sum limit for the adapter's pool sizing (no ttnn import): pure copies of tt/mk/qsa_stage.py's
# qsa_score_cores / qsa_max_tile_rows (the generator asserts they agree at init)
QSA_MAXTR, QSA_BLOCK_TOK = 256, 128


def qsa_score_cores(Bh: int, B: int, NC: int) -> int:
    hlp = 2 if (8 * Bh <= NC and NC >= 2 * Bh + B) else (1 if (4 * Bh <= NC and NC >= Bh + B) else 0)
    return NC - hlp * Bh


def qsa_max_tile_rows(B: int, NC: int) -> int:
    return QSA_MAXTR * min(qsa_score_cores(bh, B, NC) for bh in range(1, B + 1))


def vllm_extra_blocks(max_seqs: int, prefix_caching: bool, spec_k: int = 0) -> int:
    """blocks vLLM allocates on top of the attention pool (vllm-tt-plugin worker._mamba_hybrid_num_blocks): per running
    request one output-reservation block per attention group (1) and its blocks in every Mamba group (N_GDN / N_QSA
    groups; 2 each with prefix caching, mamba_cache_mode align: 1c0ef11, CI image), plus the null block. An upper bound:
    the pins plugin f6fe76b allocated fewer (bk_agentic8: 8 for 8 seats). CI 47874139911 / 47879390601 failed at start
    with B 4's limit when the cap counted the mode-none 4 per seat. Speculative decoding (spec_k > 0): MambaSpec
    num_speculative_blocks = K more state blocks per Mamba group per request (f3b spec_on 20:57Z, K=2, 8 seats: B=8
    saw 1487 blocks = pool 1382 + 105 = 8 x (1 + 4 x 3) + 1)"""
    return max_seqs * (1 + ((2 if prefix_caching else 1) + spec_k) * (N_GDN // N_QSA)) + 1


def qsa_stack_cores(b: int) -> int:
    """QSA cores qsa_pool_cap counts for the B=b decode stack (B 1 and B >= 8: 59 on the 1x4 mesh; B 2..long_maxb: 59
    with QWEN4_POOL_LONG_CORES=1, else QMK_QSA_MIN_CORES)"""
    nc = int(os.environ.get("QMK_QSA_MIN_CORES", 23))
    long_maxb = int(os.environ.get("QMK_QSA_LONG_MAXB", "4")) if os.environ.get("QWEN4_POOL_LONG_CORES") == "1" else 1
    return 59 if (b == 1 or b >= 8) else (max(nc, 59) if b <= long_maxb else nc)


def decode_context_token_limits(max_seqs: int) -> tuple:
    """the plugin's decode_context_token_limits: entry n-1 = context tokens (summed over the rows) a step of n rows
    admits on the stack that serves it (the smallest decode bucket >= n): (qsa_max_tile_rows - b) x 128, each row
    adding <= 1 partial tile row. Rows that share prefix blocks are not bounded by the pool (tbperf FINDINGS 12-11 A
    shared-prefix overflow); the generator checks this table against its stacks' real QSA cores at init"""
    bks = decode_buckets(max_seqs)
    out = []
    for n in range(1, max_seqs + 1):
        b = min(x for x in bks if x >= n)
        nc = qsa_stack_cores(b)
        out.append((qsa_max_tile_rows(b, max(b, nc)) - b) * QSA_BLOCK_TOK)
    return tuple(out)


def qsa_pool_cap(buckets, max_seqs: int, max_len: int, prefix_caching: bool = True, spec_k: int = 0):
    """largest KV pool (tokens, VB multiple) every decode stack's QSA batch-sum limit admits, or None (no cap): the
    generator refuses to start when min(blocks vLLM allocates x VB, B x max_len) can exceed it (tt/generator.py). Only
    B 2-7 are capped here: they stay on QMK_QSA_MIN_CORES (23) cores whatever the context (layer.py); B 1 takes 64
    cores for long context, B 8-16 have 64. vLLM's blocks on top of the pool (vllm_extra_blocks) count against it"""
    nc = int(os.environ.get("QMK_QSA_MIN_CORES", 23))
    # QMK_QSA_LONG_MAXB (tt/mk/qsa_stage.qsa_long_maxb, default 4) puts the B 2..4 stacks on 59 QSA cores, which admit
    # far more than any DRAM pool; the cap still uses the 23-core limit unless QWEN4_POOL_LONG_CORES=1, so the served
    # pools stay the release ones (a larger pool, e.g. 8@262144 563200 -> 662528 from the DRAM measurement, is a
    # separate change that needs its own DRAM check)
    long_maxb = int(os.environ.get("QMK_QSA_LONG_MAXB", "4")) if os.environ.get("QWEN4_POOL_LONG_CORES") == "1" else 1
    cap = None
    for b in buckets:
        if b < 2 or b * max_len <= 0:
            continue
        # B >= 8 stacks: up to 64 QSA cores, but 59 seen on the 1x4 mesh (tbperf A integ_v3: 8@524288 at pool 1611776
        # refused at start, "B=8 on 59 QSA cores ... ~1473536 tokens"); count them at 59, the generator's own check is exact
        ncb = 59 if b >= 8 else (max(nc, 59) if b <= long_maxb else nc)
        lim = (qsa_max_tile_rows(b, max(b, ncb)) - b) * QSA_BLOCK_TOK  # tokens in flight the stack admits
        if b * max_len <= lim:
            continue
        blocks = lim // VB - vllm_extra_blocks(max_seqs, prefix_caching, spec_k)
        cap = blocks * VB if cap is None else min(cap, blocks * VB)
    return cap
