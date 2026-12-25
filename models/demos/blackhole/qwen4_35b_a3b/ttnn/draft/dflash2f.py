# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 2: ``DraftFused`` = ``DraftTT`` with the fused ops (``fused/dyn_conv``, ``fused/draft_ring``, ...) replacing the stock chains, switchable one by one (``FusedOpts``) so each
step is validated against the stock program (the phase 1 program, itself validated against the torch mirror and G-E1 on silicon). The stock ``DraftTT`` stays the oracle of the device
algebra; ``mirror.DraftMirror`` the oracle of the math.

D5 of all layers: 62 -> 10 programs. Programs per layer of the D6 block, stock -> fused (measured counts: ``tools/draft_op_count.py``): conv 40 -> 6 (one kernel_projection matmul + pre + post apply per sublayer), ring write 6 -> 1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import BF16, DRAM, FP32, RM, TILE, DraftTT, RoundTables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.place import cat
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_ring import POS_WORDS, DraftRingWrite
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_walk import out_words
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.dyn_conv import DynConv
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.head_shuffle import HeadShuffle


@dataclass
class FusedOpts:
    conv: bool = True  # fused/dyn_conv (+ one kernel_projection matmul per sublayer)
    ring: bool = True  # fused/draft_ring write (device slot arithmetic, no hit / keep tables)
    d5: bool = True  # D5 context append of all layers at once: batched kv matmuls, ONE norm / rope chain, ONE ring program (needs ring)
    attn: bool = True  # D6 attention on the attention layout: head_shuffle split / merge, norm + rope on [B, 1, nh * 8, hd], stock SDPA over the ring (needs ring)
    mlp: bool = True  # silu fused into the gate * up multiply (validated on ttsim: draft_sim_check --fused all)
    # core-count caps of the custom ops (None = one unit per core over the whole grid): a program with per-core unique runtime args pays dispatch per core (G-E2: the traced round is 24.5 us per program, not 12)
    conv_cores: int | None = None
    ring_cores: int | None = None
    shuf_cores: int | None = None
    # G-E2b (silicon, 1 chip, traced round 4.331 -> 3.159 ms, D 3.315 ms): the defaults below are the "v3" config. mm_tiles 32 (64 was worse: 3.327), norm_cores 16, head_bf8; ``FusedOpts.v0()`` = the pre-profile round
    # G-E2 profile: weight matmuls are latency-bound at in0_block_w 2 (see ``DraftTT._mm_cfg``); 0 = stock config
    mm_tiles: int = 32
    # G-E2 profile: stock SDPA = 143-150 us per layer (the prefill-style flash kernel runs one core per (lane, head group) and walks all 2080 keys serially: 4 busy cores of 110). attn_mm = QK^T matmul
    # + scale-mask-softmax + PV matmul (3 programs, N-split over the grid): ~3 x 10-18 us [E]; scores / probabilities fp32 when attn_fp32. G-E2b on silicon: no gain (v4 3.182 vs v3 3.159 ms) -> off
    attn_mm: bool = False
    attn_fp32: bool = True
    # R2 (DRAFTER_LEVERS.md): flash-DECODE SDPA (``ttnn.transformer.scaled_dot_product_attention_decode``: ``is_causal=False`` + a per-row ``attn_mask``; the op parallelizes over the batch AND the key chunks, so the 5 x 150 us
    # stock calls (4 busy cores of 110, 2080 keys walked serially) become ~13 chunk cores per lane [E: ~35 us each]). The lane rings [B, 1, RS, hd], the packed q rows [B, 1, 32, hd] and the mask [B, 1, 32, RS] are already the op's
    # shapes (q / mask / output are re-viewed as [1, B, 32, .]); NOT bit-equal to the stock kernel (PCC gate ``tests/attn_decode_sim.py``). dec_k_chunk = keys per chunk (the op: a power of two and a multiple of 32; the mask length RS = 2080 = 32 x 65 must be divisible by it: 32 only, 65 chunks),
    # dec_cores = ``max_cores_per_head_batch``. Default OFF.
    attn_decode: bool = False
    dec_k_chunk: int = 32
    dec_cores: int = 16
    # D-749 R-T1 (host staging before trace A: G-E4 traced bench D 5.024 = 3.766 [a + merge + b] + words 0.252 + ~1.0 ms of host work in ``Drafter.step`` before the enqueue: ``build_tables`` + ~10 host -> device writes, each replicated
    # to the 4 chips, ~23 us per device write, device idle). stage_pack: the round's tables go up as 4 writes (bf16 cos / sin rows, bf16 per-lane q rope rows, the mask, uint32 positions / ids) and are unpacked INSIDE trace A by 11 small
    # slice / copy programs into the SAME persistent tensors (addresses unchanged); host_lean: ``build_tables`` skips the hit / keep tables the ring path never reads and builds the additive mask without float32 intermediates (bit-equal).
    stage_pack: bool = False
    host_lean: bool = False
    # G-E2 profile: the stock interleaved rms_norm of a [32, 2048] row block runs on ONE core, 33 us each x 12. norm_cores = N > 0: width-sharded over N cores in L1 (interleaved_to_sharded + sharded
    # rms_norm + sharded_to_interleaved, 3 programs); N is rounded down to a divisor of the tile count
    norm_cores: int = 16
    head_bf8: bool = True  # the selector's lm_head shard in bfloat8_b (the target's production FinalHead); G-E2 ran bf16 (254 MB per rank)

    @classmethod
    def v0(cls, **kw):
        """The G-E2 / G-E2b base round: stock matmul configs, interleaved 1-core norm, bf16 head (4.331 ms traced)."""
        return cls(**{**dict(mm_tiles=0, norm_cores=0, head_bf8=False, attn_mm=False), **kw})

    @classmethod
    def from_spec(cls, spec: str = "v3"):
        """``'v3'`` (the default config) or ``'v0'`` (the pre-profile round), then optional comma tokens: ``name`` (bool True), ``no_name`` (False), ``name=int``, e.g. ``v3,mm_tiles=64`` / ``v0,head_bf8``."""
        toks = [t for t in spec.split(",") if t]
        base = toks.pop(0) if toks and toks[0] in ("v0", "v3") else "v3"
        kw = {}
        for tok in toks:
            k, _, v = tok.partition("=")
            neg = k.startswith("no_")
            k = k[3:] if neg else k
            assert k in cls.__dataclass_fields__, f"unknown fused knob {k}"
            kw[k] = False if neg else (int(v) if v else True)
        return (cls.v0 if base == "v0" else cls)(**kw)


def pk_rows(nid: int) -> int:
    """Rows of the packed int tensor: p_ctx | p_blk | ``nid`` id rows (n / POS_WORDS), 8 up to 6 id rows."""
    return max(8, 2 + int(nid))


def pack_round_host(T: RoundTables, ids, lanes: int, qh: int, hd: int, qs: float = 1.0, rows: int = LANE_ROWS):
    """The host side of ``DraftFused.stage_round_packed`` (pure torch): (a [4 n, hd] = ctx_cos | ctx_sin | blk_cos | blk_sin rows, q [lanes, 1, 2 rows, hd] = per lane the q rope cos rows | sin rows (the lane's rows block
    rows repeated for every head, x ``qs``), ints [1, 1, pk_rows, POS_WORDS] int32 (8 at n <= 96) = p_ctx | p_blk | ids rows). ``unpack_round`` slices these back into the per-round tables of ``stage_round``.
    """
    dt = T.blk_cos.dtype
    rep = (
        lambda x: (x.reshape(lanes, 1, rows, -1).repeat(1, qh, 1, 1).float() * qs)
        .to(dt)
        .reshape(lanes, 1, qh * rows, hd)
    )  # noqa: E731
    a = torch.cat([T.ctx_cos, T.ctx_sin, T.blk_cos, T.blk_sin], 0)
    q = torch.cat([rep(T.blk_cos), rep(T.blk_sin)], 2)
    nid = torch.as_tensor(ids).numel() // POS_WORDS  # id rows: 2 at 32 block rows, 4 at 64 (D-796)
    ints = torch.zeros(pk_rows(nid), POS_WORDS, dtype=torch.int32)
    ints[0, : len(T.p_ctx)] = torch.as_tensor([int(x) for x in T.p_ctx], dtype=torch.int32)
    ints[1, : len(T.p_blk)] = torch.as_tensor([int(x) for x in T.p_blk], dtype=torch.int32)
    ints[2 : 2 + nid] = torch.as_tensor(ids).to(torch.int32).reshape(nid, POS_WORDS)
    return a, q, ints.reshape(1, 1, ints.shape[0], POS_WORDS)


class DraftFused(DraftTT):
    def __init__(self, *a, opts: FusedOpts | None = None, **kw):
        opts = opts or FusedOpts()
        if opts.head_bf8:
            kw.setdefault("head_dtype", ttnn.bfloat8_b)
        super().__init__(*a, **kw)
        self.o = opts
        self.dbg = None  # numerics hook (draft_ge1 --ref): dbg(layer, residual) after each layer's output, the last call is the pre-norm residual of the final layer
        self.mm_tiles = self.o.mm_tiles
        self.norm_sharded = 0  # test hook: sharded rms_norm calls
        self.run_layers = (
            self.cfg.layers
        )  # profiling knob (draft_prof.py): block_steps runs the first n layers only (the hidden is then meaningless)
        cfg, h = self.cfg, self.cfg.hidden
        if (self.o.d5 or self.o.attn) and not self.o.ring:
            raise ValueError("FusedOpts.d5 / attn need ring")
        if self.n > 32 and not (self.o.ring and self.o.attn and self.o.d5):
            raise ValueError(
                f"{self.n} block rows (D-796, QWEN4_WIDE_ROWS64): the stock host-table path is 32 rows; needs the fused ring + attn + d5 ops"
            )
        self.pos_ctx = self._pos_tensor()
        self.pos_blk = self._pos_tensor()
        if self.o.ring:
            self._persistent_tables()
        self.PK = None
        if self.o.stage_pack:
            if not (self.o.ring and self.o.attn) or self.n % POS_WORDS or self.n < 2 * POS_WORDS:
                raise ValueError(
                    f"stage_pack needs ring + attn and a multiple of {POS_WORDS} block rows >= {2 * POS_WORDS} (got n = {self.n})"
                )
            self._pack_tables()
        if self.o.attn:
            qd = self.qd
            self.shuf = HeadShuffle(self.dev, self.lanes, self.s.q_heads, cfg.hd, cores=self.o.shuf_cores, rows=self.R)
            rs = cfg.ring_slots
            kc = max(c for c in range(32, min(rs, 416) + 1, 32) if rs % c == 0)
            g = self.dev.compute_with_storage_grid_size()
            self.sdpa_pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=32, k_chunk_size=kc, exp_approx_mode=False
            )
            self.ckc_sdpa = (
                self.ckc
            )  # HiFi4, fp32 dest accumulation: PCC 0.999996 against the fp32 softmax at the real shapes (ttsim)
            if self.o.attn_decode:
                kd = self.o.dec_k_chunk
                if (
                    kd % 32 or kd & (kd - 1) or rs % kd
                ):  # (the op: a power of two, a multiple of 32; the mask length divisible by it: RS = 2080 = 32 x 65 allows 32 only)
                    raise ValueError(
                        f"dec_k_chunk {kd}: must be a power of two, a multiple of 32, dividing the ring slots {rs}"
                    )
                self.sdpa_dpc = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=(g.x, g.y),
                    q_chunk_size=32,
                    k_chunk_size=kd,
                    exp_approx_mode=False,
                    max_cores_per_head_batch=self.o.dec_cores,
                )
        if self.o.d5:
            hd, L = cfg.hd, cfg.layers
            w = self.rank.w_kv_all.reshape(cfg.hidden, L, 2, hd)  # columns (layer, k | v, hd)
            self.D5 = dict(
                wk=self._t(w[:, :, 0].permute(1, 0, 2).unsqueeze(1).contiguous()),  # [L, 1, hidden, hd]: batch = layer
                wv=self._t(w[:, :, 1].permute(1, 0, 2).unsqueeze(1).contiguous()),
                gk=self._t(torch.stack([ls.k_norm for ls in self.rank.layers]).reshape(L, 1, 1, hd)),
            )
        self.F = []
        qd_ = self.qd
        for ls in self.rank.layers:
            base = lambda b: ttnn.from_torch(
                b.reshape(1, 1, 4, h).to(torch.bfloat16), dtype=BF16, layout=RM, device=self.dev, memory_config=DRAM
            )  # rows (pre tap0, pre tap1, post tap0, post tap1)
            self.F.append(
                dict(
                    wqv=self._t(
                        cat([ls.w_qkv[:, :qd_], ls.w_qkv[:, qd_ + cfg.hd :]], 1)
                    ),  # q | v of ONE matmul (k has its own: norm + rope)
                    a_kp=self._t(ls.a_kp),
                    m_kp=self._t(ls.m_kp),
                    a_conv=DynConv(self.dev, h, cfg.conv_gs, base(ls.a_base), cores=self.o.conv_cores, rows=self.R),
                    m_conv=DynConv(self.dev, h, cfg.conv_gs, base(ls.m_base), cores=self.o.conv_cores, rows=self.R),
                )
            )

    # ------------------------------------------------------------------------------------------------------------------------ persistent per-round tables
    def _persistent_tables(self):
        """Every per-round table lives in a device tensor allocated ONCE (before any trace capture); ``stage_round`` rewrites them in place (``copy_host_to_device_tensor``), so a trace replay reads
        fresh values at the captured addresses and nothing is allocated per round."""
        cfg, s, B = self.cfg, self.s, self.lanes
        hd, rs, n = cfg.hd, cfg.ring_slots, self.n
        z = lambda *shape: self._t(torch.zeros(*shape))
        cq = (B, 1, s.q_heads * self.R, hd) if self.o.attn else (1, 1, n, s.q_heads * hd)
        self.P = dict(
            ctx_cos=z(1, 1, n, hd),
            ctx_sin=z(1, 1, n, hd),
            cosk=z(1, 1, n, hd),
            sink=z(1, 1, n, hd),
            cosq=z(*cq),
            sinq=z(*cq),
            mask=z(B, 1, s.q_heads * self.R, rs),
            ids=ttnn.from_torch(
                torch.zeros(1, n, dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=self.dev, memory_config=DRAM
            ),
            anc=ttnn.from_torch(
                torch.zeros(B, 1, cfg.topk, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=RM,
                device=self.dev,
                memory_config=DRAM,
            ),  # the anchors as the predecessor ids of the selector's slot 0
            walk=ttnn.from_torch(
                torch.zeros(1, 1, 1, out_words(B, self.R - 1), dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=RM,
                device=self.dev,
                memory_config=DRAM,
            ),  # the walk op's output words
        )

    def _anchors(self, anchors):
        if not self.o.ring:
            return super()._anchors(anchors)
        if anchors is None:  # staged already (``stage_round(..., anchors=)``): the trace-replay entry, no host write
            return self.P["anc"]
        self._stage(
            "anc",
            torch.as_tensor(anchors)
            .to(torch.int32)
            .reshape(self.lanes, 1, 1)
            .expand(self.lanes, 1, self.cfg.topk)
            .contiguous(),
        )
        return self.P["anc"]

    def _walk_out(self):
        return super()._walk_out() if not self.o.ring else self.P["walk"]

    def _stage(self, name, x):
        t = self.P[name]
        if t.dtype == ttnn.uint32:
            h = ttnn.from_torch(x.to(torch.int32).reshape(tuple(t.shape)), dtype=ttnn.uint32, layout=RM)
        else:
            h = ttnn.from_torch(x.reshape(tuple(t.shape)).to(torch.bfloat16), dtype=BF16, layout=TILE)
        ttnn.copy_host_to_device_tensor(h, t)

    def stage_round(self, T: RoundTables, ids=None, anchors=None):
        """Host -> the persistent tables of one round (D5 cos / sin + positions, D6 cos / sin / mask / positions, block ids, the selector's anchor ids). The only per-round H2D traffic of the fused path."""
        B, qh, n = self.lanes, self.s.q_heads, self.n
        self.set_pos(self.pos_ctx, T.p_ctx)
        self.set_pos(self.pos_blk, T.p_blk)
        self._stage("ctx_cos", T.ctx_cos)
        self._stage("ctx_sin", T.ctx_sin)
        self._stage("cosk", T.blk_cos)
        self._stage("sink", T.blk_sin)
        if (
            self.o.attn
        ):  # row (h, j) of lane u rotates by position p_u + j: the lane's 8 block rows repeated for every head
            qs = (
                self.cfg.hd**-0.5 if self.o.attn_mm else 1.0
            )  # attn_mm: the softmax scale rides on the q rope tables (rope is linear)
            self._stage(
                "cosq", (T.blk_cos.reshape(B, 1, self.R, -1).repeat(1, qh, 1, 1).float() * qs).to(T.blk_cos.dtype)
            )
            self._stage(
                "sinq", (T.blk_sin.reshape(B, 1, self.R, -1).repeat(1, qh, 1, 1).float() * qs).to(T.blk_sin.dtype)
            )
        else:
            self._stage("cosq", T.blk_cos.repeat(1, qh))
            self._stage("sinq", T.blk_sin.repeat(1, qh))
        self._stage("mask", T.mask)
        if ids is not None:
            self._stage("ids", ids)
        if anchors is not None:
            self._anchors(anchors)

    def _pack_tables(self):
        """The staging tensors of ``stage_round_packed`` (allocated once, before any capture): ``a`` = ctx_cos | ctx_sin | cosk | sink rows, ``q`` = per lane cosq rows | sinq rows, ``i`` = uint32 rows (pos_ctx, pos_blk, ids x 2, spare)."""
        B, n, hd = self.lanes, self.n, self.cfg.hd
        rows = self.s.q_heads * self.R
        self.PK = dict(
            a=self._t(torch.zeros(1, 1, 4 * n, hd)),
            q=self._t(torch.zeros(B, 1, 2 * rows, hd)),
            i=self.place.put(
                torch.zeros(1, 1, pk_rows(self.n // POS_WORDS), POS_WORDS, dtype=torch.int32), ttnn.uint32, RM
            ),
        )

    def stage_round_packed(self, T: RoundTables, ids, anchors=None):
        """``stage_round`` as FOUR host -> device writes (the tables of ``self.PK`` + the mask); trace A's first programs (``unpack_round``) move them into the persistent tensors the block reads."""
        if ids is None:
            raise ValueError("stage_round_packed: the block ids are part of the packed round")
        qs = (
            self.cfg.hd**-0.5 if self.o.attn_mm else 1.0
        )  # (as ``stage_round``: attn_mm folds the softmax scale into the q rope tables)
        a, q, ints = pack_round_host(T, ids, self.lanes, self.s.q_heads, self.cfg.hd, qs, self.R)
        self._refill(self.PK["a"], a)
        self._refill(self.PK["q"], q)
        self.place.refill(self.PK["i"], ints, ttnn.uint32, RM)
        self._stage("mask", T.mask)
        if anchors is not None:
            self._anchors(anchors)

    def unpack_round(self):
        """The device half of ``stage_round_packed`` (11 small programs: put it at the top of the traced stage): slices of the packed tensors into the persistent per-round tables, in place (``output_tensor``): the
        tensors the block / append read keep their addresses, nothing is allocated that outlives the call."""
        if self.PK is None:
            return
        B, n, hd = self.lanes, self.n, self.cfg.hd
        rows = self.s.q_heads * self.R
        for j, name in enumerate(("ctx_cos", "ctx_sin", "cosk", "sink")):
            ttnn.slice(self.PK["a"], (0, 0, j * n, 0), (1, 1, (j + 1) * n, hd), output_tensor=self.P[name])
        ttnn.slice(self.PK["q"], (0, 0, 0, 0), (B, 1, rows, hd), output_tensor=self.P["cosq"])
        ttnn.slice(self.PK["q"], (0, 0, rows, 0), (B, 1, 2 * rows, hd), output_tensor=self.P["sinq"])
        ttnn.slice(self.PK["i"], (0, 0, 0, 0), (1, 1, 1, POS_WORDS), output_tensor=self.pos_ctx)
        ttnn.slice(self.PK["i"], (0, 0, 1, 0), (1, 1, 2, POS_WORDS), output_tensor=self.pos_blk)
        ids2 = ttnn.slice(self.PK["i"], (0, 0, 2, 0), (1, 1, 2 + n // POS_WORDS, POS_WORDS))
        ttnn.copy(ttnn.reshape(ids2, tuple(self.P["ids"].shape)), self.P["ids"])
        ttnn.deallocate(ids2)

    # ------------------------------------------------------------------------------------------------------------------------ device position tables
    def _pos_tensor(self):
        return ttnn.from_torch(
            torch.zeros(1, 1, 1, POS_WORDS, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=RM,
            device=self.dev,
            memory_config=DRAM,
        )

    def set_pos(self, dev_tensor, p):
        """Rewrite a persistent position table in place (a host write before a trace replay): word u = p_u."""
        words = torch.zeros(POS_WORDS, dtype=torch.int32)
        words[: len(p)] = torch.as_tensor([int(x) for x in p], dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(words.reshape(1, 1, 1, POS_WORDS), dtype=ttnn.uint32, layout=RM), dev_tensor
        )

    # ------------------------------------------------------------------------------------------------------------------------ D5
    def upload_ctx(self, T: RoundTables):
        if not self.o.ring:
            return super().upload_ctx(T)
        if T is not None:
            self.stage_round(T)
        return dict(cos=self.P["ctx_cos"], sin=self.P["ctx_sin"], kind="ctx")

    def ring_rows(self, l, k, v, T):
        if not self.o.ring:
            return super().ring_rows(l, k, v, T)
        ctx = T.get("kind") == "ctx"
        DraftRingWrite(
            self.dev,
            self.lanes,
            self.cfg.ring_slots,
            self.cfg.hd,
            self.ringK[l],
            self.ringV[l],
            self.pos_ctx if ctx else self.pos_blk,
            row_layout=1 if ctx else 0,
            cores=self.o.ring_cores,
            lane_rows=self.R,
            rows_tiles=self.tiles,
        ).write(k, v)

    def append(self, taps_cat, T: RoundTables | None, dev_tables=None):
        """D5 for ALL layers in 10 programs: fc, hidden_norm, K and V matmuls batched over the layers (in0 broadcast), one norm + gamma, rope (rot matmul, x * cos, addcmul), ONE ring write.
        ``T`` None: the tables were staged already (``stage_round``)."""
        if not self.o.d5:
            return super().append(taps_cat, T, dev_tables)
        d = dev_tables or self.upload_ctx(T)
        self._append_rows(taps_cat, d, row_layout=1)

    def prefill(self, taps_cat, lane: int, p0: int, rows: int = 32):
        """A prefill chunk: ``rows`` CONSECUTIVE rows of ONE lane at positions p0 .. p0 + rows - 1 (``taps_cat`` [1, 1, rows, 5 hidden], row r = position p0 + r) into the lane's ring: the D5 chain with ``draft_ring`` row layout 2.
        Rows past the chunk's real tokens are garbage at positions >= the lane's DLEN (invisible: the ring has 32 slots of margin over the window). Needs ``d5``.
        D-797: ``rows`` = 32 * NG is a SLAB (one ring program per 32 * NG rows + one cos / sin staging of the slab) - the prefill fill's host dispatch was ~0.9 ms per 32-row granule; ``rows == 32`` is the shipping granule.
        """
        if not (self.o.d5 and self.o.ring):
            raise ValueError("DraftFused.prefill needs the d5 + ring ops")
        cfg = self.cfg
        if rows % 32 or rows < 32:
            raise ValueError(f"prefill rows {rows}: whole 32-row tiles of one lane")
        cos, sin = R.rope_rows(np.arange(p0, p0 + rows), cfg.hd, cfg.theta, torch.bfloat16)
        if rows == 32 and self.n == 32:
            names = ("ctx_cos", "ctx_sin")
        else:  # D-796: at 64 block rows the persistent ctx tables are 64 rows; a prefill chunk (rows of one lane) has its own, allocated on first use (prefill is eager, never traced)
            names = (f"pf_cos{rows}", f"pf_sin{rows}")
            for nm in names:
                if nm not in self.P:
                    self.P[nm] = self._t(torch.zeros(1, 1, rows, cfg.hd))
        self._stage(names[0], cos)
        self._stage(names[1], sin)
        pl = [0] * self.lanes
        pl[lane] = p0
        self.set_pos(self.pos_ctx, pl)
        self._append_rows(
            taps_cat,
            dict(cos=self.P[names[0]], sin=self.P[names[1]]),
            row_layout=2,
            lane=lane,
            rows_tiles=rows // 32,
        )

    def _append_rows(self, taps_cat, d, row_layout: int, lane: int = 0, rows_tiles: int = 1):
        cfg = self.cfg
        ctxh = self.ctx_kv_rows(taps_cat)
        k5, v5 = self.mm(ctxh, self.D5["wk"]), self.mm(ctxh, self.D5["wv"])  # [L, 1, 32 * NG, hd]
        kn = ttnn.rms_norm(k5, epsilon=cfg.eps, memory_config=DRAM, compute_kernel_config=self.ckc)
        kn = ttnn.multiply(kn, self.D5["gk"], memory_config=DRAM)  # per-layer gamma (rows broadcast)
        k = ttnn.addcmul(
            ttnn.multiply(kn, d["cos"], memory_config=DRAM),
            self.mm(kn, self.rot_k),
            d["sin"],
            value=1.0,
            memory_config=DRAM,
        )  # x cos + (x rot) sin
        DraftRingWrite(
            self.dev,
            self.lanes,
            cfg.ring_slots,
            cfg.hd,
            self.ringK,
            self.ringV,
            self.pos_ctx,
            row_layout=row_layout,
            lane=lane,
            cores=self.o.ring_cores,
            lane_rows=self.R,
            rows_tiles=rows_tiles if row_layout == 2 else self.tiles,
        ).write(k, v5)
        for t in (ctxh, k5, v5, kn, k):
            ttnn.deallocate(t)

    # ------------------------------------------------------------------------------------------------------------------------ D6
    def block_steps(self, ids, T: RoundTables | None):
        """``T`` None: the round was staged already (``stage_round``; the trace-replay entry): the block runs on the persistent tables and ``ids`` is ignored (staged with them)."""
        cfg = self.cfg
        if not self.o.ring:
            tab = dict(
                cosk=self.up(T.blk_cos),
                sink=self.up(T.blk_sin),
                cosq=self.up(T.blk_cos.repeat(1, self.s.q_heads)),
                sinq=self.up(T.blk_sin.repeat(1, self.s.q_heads)),
                hit=self.up(T.blk_hit),
                keep=self.up(T.blk_keep),
                mask=self.up(T.mask),
                kind="blk",
            )
            idt = ttnn.from_torch(
                ids.to(torch.int32).reshape(1, self.n),
                dtype=ttnn.uint32,
                layout=RM,
                device=self.dev,
                memory_config=DRAM,
            )
        else:
            if T is not None:
                self.stage_round(T, ids)
            tab = dict(
                cosk=self.P["cosk"],
                sink=self.P["sink"],
                cosq=self.P["cosq"],
                sinq=self.P["sinq"],
                mask=self.P["mask"],
                kind="blk",
            )
            idt = self.P["ids"]
        res = ttnn.reshape(
            ttnn.embedding(idt, self.embed, layout=ttnn.TILE_LAYOUT, dtype=BF16), (1, 1, self.n, cfg.hidden)
        )
        h = None
        for l in range(self.run_layers):
            W, F = self.L[l], self.F[l]
            if h is not None:
                res = ttnn.add(h, res, memory_config=DRAM)
                if self.dbg is not None:
                    self.dbg(l - 1, res)
            a = self.rms(res, W["in_ln"])
            a, d_post = self._conv_pre(a, W["a_kp"], W["a_base"], F["a_kp"], F["a_conv"])
            att = yield self.attention(l, a, tab)
            o = self._conv_post(att, d_post, W["a_base"][1], F["a_conv"])
            res = ttnn.add(o, res, memory_config=DRAM)
            a = self.rms(res, W["post_ln"])
            a, d_post = self._conv_pre(a, W["m_kp"], W["m_base"], F["m_kp"], F["m_conv"])
            mlp = yield self.mlp(l, a)
            h = self._conv_post(mlp, d_post, W["m_base"][1], F["m_conv"])
        res = ttnn.add(h, res, memory_config=DRAM)
        if self.dbg is not None:
            self.dbg(self.run_layers - 1, res)
        return self.rms(res, self.g_norm)

    def _norm_setup(self):
        tiles = self.cfg.hidden // 32
        nc = max(d for d in range(1, min(self.o.norm_cores, tiles) + 1) if tiles % d == 0)
        gx = min(nc, 8)
        gy = -(-nc // gx)
        bw = tiles // nc
        self._norm_mc = ttnn.create_sharded_memory_config(
            shape=(32, self.cfg.hidden // nc),
            core_grid=ttnn.CoreGrid(x=gx, y=gy),
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self._norm_pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=(gx, gy),
            subblock_w=max(d for d in range(1, min(bw, 4) + 1) if bw % d == 0),
            block_h=1,
            block_w=bw,
            inplace=False,
        )

    def rms(self, x, gamma):
        """[32, hidden] row blocks on ``norm_cores`` cores (sharded) instead of one; every other width (k_norm, 128) stays stock."""
        if (
            not self.o.norm_cores
            or tuple(x.shape)[-2:] != (32, self.cfg.hidden)
            or any(d != 1 for d in tuple(x.shape)[:-2])
        ):
            return super().rms(x, gamma)
        if not hasattr(self, "_norm_mc"):
            self._norm_setup()
        self.norm_sharded += 1
        xs = ttnn.to_memory_config(x, self._norm_mc)
        y = ttnn.rms_norm(
            xs,
            epsilon=self.cfg.eps,
            weight=gamma,
            program_config=self._norm_pc,
            memory_config=self._norm_mc,
            compute_kernel_config=self.ckc,
        )
        ttnn.deallocate(xs)
        out = ttnn.to_memory_config(y, DRAM)
        ttnn.deallocate(y)
        return out

    def _rope(self, x, cos, sin):
        """x cos + (x rot) sin on the last dim (hd, any leading dims): rot matmul, x * cos, addcmul = 3 programs (stock: 4)."""
        a = ttnn.multiply(x, cos, memory_config=DRAM)
        r = self.mm(x, self.rot_k)
        out = ttnn.addcmul(a, r, sin, value=1.0, memory_config=DRAM)
        ttnn.deallocate(a)
        ttnn.deallocate(r)
        return out

    def sdpa_mm(self, q4, k, v, mask):
        """softmax(q k^T + mask) v with four programs (q4 is PRE-SCALED by hd^-0.5: ``stage_round`` folds the scale into the q rope tables; ``scale_mask_softmax`` broadcasts the mask's first row,
        wrong for per-row masks, so the mask is a plain add). q4 [B, 1, 32, hd], k / v [B, 1, RS, hd], mask [B, 1, 32, RS] additive; every program is split over the grid by its N tiles / tile rows.
        """
        dt = FP32 if self.o.attn_fp32 else BF16
        sc = ttnn.matmul(q4, k, transpose_b=True, dtype=dt, memory_config=DRAM, compute_kernel_config=self.ckc)
        sm = ttnn.add(sc, mask, dtype=dt, memory_config=DRAM)
        ttnn.deallocate(sc)
        pr = ttnn.softmax(sm, dim=-1, memory_config=DRAM, compute_kernel_config=self.ckc, numeric_stable=True)
        ttnn.deallocate(sm)
        o = ttnn.matmul(pr, v, dtype=BF16, memory_config=DRAM, compute_kernel_config=self.ckc)
        ttnn.deallocate(pr)
        return o

    def sdpa_decode(self, q4, k, v, mask):
        """R2: the stock SDPA call of ``attention`` replaced by the flash-decode op. q4 [B, 1, 32, hd] (4 heads x 8 rows of lane u, NOT pre-scaled), k / v the lane rings [B, 1, RS, hd], mask [B, 1, 32, RS] additive bf16.
        The leading dims (B, 1) <-> (1, B) of the tile tensors are views (the last two dims are unchanged); returns [B, 1, 32, hd].
        """
        B, hd, rs = self.lanes, self.cfg.hd, self.cfg.ring_slots
        rows = q4.shape[2]
        o = ttnn.transformer.scaled_dot_product_attention_decode(
            ttnn.reshape(q4, (1, B, rows, hd)),
            k,
            v,
            is_causal=False,
            attn_mask=mask,  # [B, 1, rows, RS]: the op's mask BATCH is dim 0 (Bmask = shape[0]: a [1, B, ..] mask would give every lane lane 0's mask)
            scale=hd**-0.5,
            program_config=self.sdpa_dpc,
            compute_kernel_config=self.ckc_sdpa,
            memory_config=DRAM,
        )
        return ttnn.reshape(o, (B, 1, rows, hd))

    def attention(self, l, xs, T: dict):
        """Attention PARTIAL of this rank on the attention layout (16 programs, stock 35): q | v matmul, k matmul, head_shuffle split, q norm + rope on [B, 1, nh * 8, hd], k norm + rope,
        ONE ring write (V read in place from the q | v output), stock SDPA over the lane's ring with the additive mask, head_shuffle merge, o_proj.
        """
        if not self.o.attn:
            return super().attention(l, xs, T)
        cfg, W, F, B = self.cfg, self.L[l], self.F[l], self.lanes
        qv, kk = self.mm(xs, F["wqv"]), self.mm(xs, W["wk"])
        q4 = self.shuf.split(qv, 0)
        q4 = ttnn.rms_norm(q4, epsilon=cfg.eps, weight=W["q_norm"], memory_config=DRAM, compute_kernel_config=self.ckc)
        q4 = self._rope(q4, T["cosq"], T["sinq"])
        k = self._rope(self.rms(kk, W["k_norm"]), T["cosk"], T["sink"])
        DraftRingWrite(
            self.dev,
            B,
            cfg.ring_slots,
            cfg.hd,
            self.ringK[l],
            self.ringV[l],
            self.pos_blk,
            row_layout=0,
            cores=self.o.ring_cores,
            lane_rows=self.R,
            rows_tiles=self.tiles,
        ).write(k, qv, 0, self.qd // 32)
        if self.o.attn_decode:
            o4 = self.sdpa_decode(q4, self.ringK[l], self.ringV[l], T["mask"])
        else:
            o4 = (
                self.sdpa_mm(q4, self.ringK[l], self.ringV[l], T["mask"])
                if self.o.attn_mm
                else ttnn.transformer.scaled_dot_product_attention(
                    q4,
                    self.ringK[l],
                    self.ringV[l],
                    attn_mask=T["mask"],
                    is_causal=False,
                    scale=cfg.hd**-0.5,
                    program_config=self.sdpa_pc,
                    compute_kernel_config=self.ckc_sdpa,
                )
            )
        o = self.shuf.merge(o4)
        out = self.mm(o, W["wo"])
        for t in (qv, kk, q4, k, o4, o):
            ttnn.deallocate(t)
        return out

    def mlp(self, l, xs):
        if not self.o.mlp:
            return super().mlp(l, xs)
        W = self.L[l]
        act = ttnn.multiply(
            self.mm(xs, W["wg"]),
            self.mm(xs, W["wu"]),
            input_tensor_a_activations=[ttnn.UnaryOpType.SILU],
            memory_config=DRAM,
        )  # silu(gate) * up in one program
        return self.mm(act, W["wd"])

    def _conv_pre(self, x, kps, bases, kp_all, conv_op):
        """-> (conv_pre(x), state for conv_post): the fused path's state is the [32, 4G] fp32 kernel_projection output; the stock path's the other conv's deltas."""
        if not self.o.conv:
            return self.conv(x, kps, bases, 0)
        D = self.mm(x, kp_all, FP32)
        return conv_op.apply(x, D, 0), D

    def _conv_post(self, y, state, base_post, conv_op):
        if not self.o.conv:
            return self._conv_core(y, state, base_post)
        return conv_op.apply(y, state, 1)
