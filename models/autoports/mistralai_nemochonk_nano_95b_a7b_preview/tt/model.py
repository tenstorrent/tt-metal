"""NemoChonk-Nano on a 1x4 QB2 mesh: model-level assembly.

Prefill runs the ttnn-op path (glue + stage prefill functions); decode runs one fused program per block
(tt/fused, assembled in tt/decode.py). Both share the caches/states owned by the stages:
- GDP: conv + fp32 recurrent state per (slot, block)  -> tt/gdp
- MQA: paged KV + indexer key caches                  -> tt/mqa
Weight prep is per stage (prepare_<stage>_weights), cached on disk under ckpt.CACHE.
"""
from __future__ import annotations

import importlib
import math
import os
import time

import torch

import ttnn

from . import ckpt
from .common import all_reduce, heartbeat
from .glue import DenseFFN, Embedding, LMHead, Streams, norm_weight, read_factors, write_factors

PKG = __name__.rsplit(".", 1)[0]

# Prefill chunk lengths are padded to a fixed set of shapes. ttnn programs (and their kernels' compile-time args) are
# keyed by shape, so every new padded length compiled ~85 programs: a served 2048-token prompt took 2-30 s of compile
# while a repeat of the same length took 0.27 s (tests/prefill_lengths.py, job prefill_len). Buckets grow by <= 1.5x
# below 1024 (weight-read bound there, padding is nearly free) and by <= 1.25x above; past 8192 (the served chunk
# limit) multiples of 2048. Padding rows are masked out of the GDP state, and MQA writes only the real rows to its
# caches; every per-token op ignores them. Default on after served_warm and warmcheck (NEMOCHONK_PREFILL_BUCKETS=0
# restores the old 32-row padding).
PREFILL_BUCKETS = (32, 64, 128, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192)


# NEMOCHONK_PREFILL_RTLAST (default 1; =0 restores the slice path): no prefill program keyed on the prompt length or
# on the slots of a call. Job warmcheck (5f4ba2d; served flags, 1M, the bench pattern + served_warm's 123 prefill calls
# replayed, tests/prefill_warmcheck.py): 0 new programs and 0 re-captures after warm-up, against 54 programs and 35
# re-captures with the slice path; the last-token hidden is bit-identical.
# served_warm found, after warm-up, 1-3 compiles per new (start, length) piece and per new slot set: the last-token
# ttnn.slice at row T - 1 (slice keys its program on the start), and logits_rows' ttnn.concat, whose program hash
# carries an input-aliasing signature (one zero tensor repeated for the absent rows, so each set of present rows was
# another program). With RT_LAST the head read runs over all Tp rows (row-wise) and a runtime-indexed copy
# (gdp/rtcopy.EntryCopy) picks row T - 1; the absent rows of logits_rows are distinct persistent zero rows.
RT_LAST = os.environ.get("NEMOCHONK_PREFILL_RTLAST", "1") != "0"
# NEMOCHONK_PREFILL_RTSLICE=1 (opt-in, batched rows only): prefill_rows cuts each row's segment out of the pass and
# assembles the mixer outputs with gdp/rtcopy.RangeCopy (offsets and counts are runtime args, one program) instead of
# ttnn.slice at offset o (a program per offset) and ttnn.concat (a program per set of row shapes); the pass's tail pad
# is filled from one persistent zero tile row (wrap). Same data: a page-range copy of a TILE tensor's tile rows.
RT_SLICE = os.environ.get("NEMOCHONK_PREFILL_RTSLICE", "0") != "0"


def buckets_on() -> bool:
    return os.environ.get("NEMOCHONK_PREFILL_BUCKETS", "1") != "0"


def prefill_pad(T: int) -> int:
    if not buckets_on():
        return max(32, math.ceil(T / 32) * 32)
    for b in PREFILL_BUCKETS:
        if T <= b:
            return b
    return math.ceil(T / 2048) * 2048


def _stage(name):
    return importlib.import_module(f"{PKG}.{name}")


class BlockGlue:
    """Per-block reads/writes/norms (the wide-residual connections around mixer and FFN)."""

    def __init__(self, mesh, b: ckpt.Block):
        m = f"layers.{b.mixer_sub}."
        self.b = b
        self.mix_read = read_factors(m + "attention_connection.reader.read_logit")
        self.mix_norm = norm_weight(mesh, m + "attention_norm.weight")
        self.mix_write = write_factors(m + "attention_connection.")
        if b.ffn != "none":
            f = f"layers.{b.ffn_sub}."
            self.ffn_read = read_factors(f + "ffn_connection.reader.read_logit")
            self.ffn_norm = norm_weight(mesh, f + "ffn_norm.weight")
            self.ffn_write = write_factors(f + "ffn_connection.")
        if b.ffn == "moe":
            self.sc_read = read_factors(m + "shortcut_moe_reader.read_logit")
            self.sc_norm = norm_weight(mesh, m + "shortcut_moe_pre_norm.weight")


class NemoChonk:
    def __init__(self, mesh, *, max_slots: int, caches=None, layers=None):
        """layers: optional subset of block indices (tests)."""
        self.mesh = mesh
        self.blocks = [b for b in ckpt.blocks() if layers is None or b.idx in layers]
        gdp, mqa, moe = _stage("gdp"), _stage("mqa"), _stage("moe")
        self.gdp, self.mqa, self.moe = gdp, mqa, moe
        with heartbeat("model weights"):
            self.embed = Embedding(mesh)
            self.head = LMHead(mesh)
            self.glue, self.mixer_w, self.ffn_w = [], [], []
            for b in self.blocks:
                print(f"[model] block {b.idx} {b.mixer}/{b.ffn}", flush=True)
                self.glue.append(BlockGlue(mesh, b))
                self.mixer_w.append(
                    gdp.prepare_gdp_weights(mesh, b) if b.mixer == "gdp" else mqa.prepare_mqa_weights(mesh, b)
                )
                if b.ffn == "dense":
                    self.ffn_w.append(DenseFFN(mesh, b))
                elif b.ffn == "moe":
                    self.ffn_w.append(moe.prepare_moe_weights(mesh, b))
                else:
                    self.ffn_w.append(None)
        self.max_slots = max_slots
        self.dummy_slot = max_slots  # GDP state slot that inactive decode rows (pos -1) write into
        self.prof = {}  # NEMO_TRACE=2: seconds per prefill part (synchronized; for breakdowns only)
        self.caches = caches  # set by allocate_caches()
        self._tail_pad = {}  # prefill_rows: zero tail pads of the mixer output, per (rows, width, dtype)
        self._zero_row = {}  # prefill_rows RT_SLICE: one zero tile row [1, 1, 32, W] per (width, dtype)
        self._zero_rows = []  # RT_LAST: logits_rows' absent rows, one distinct zero tensor per row

    # ---------------------------------------------------------------- caches / state
    def allocate_caches(self, num_kv_blocks: int, block_size: int):
        gdp_blocks = [b for b in self.blocks if b.mixer == "gdp"]
        mqa_blocks = [b for b in self.blocks if b.mixer == "mqa"]
        self.caches = {
            "gdp": self.gdp.allocate_gdp_state(self.mesh, gdp_blocks, self.max_slots + 1),  # last slot = dummy for inactive decode rows
            "mqa": self.mqa.allocate_mqa_caches(self.mesh, mqa_blocks, num_kv_blocks, block_size),
        }
        return self.caches

    # ---------------------------------------------------------------- prefill (one row)
    def prefill_row(self, ids: torch.Tensor, start: int, slot: int, page_table_row: torch.Tensor, want_hidden=True):
        """Compute ids[start:] at absolute positions start..len-1 for one sequence (state in `slot`, KV through
        page_table_row). Returns the last position's normed final hidden [1,1,1,D] bf16 (replicated) if want_hidden."""
        T = ids.shape[-1] - start
        Tp = prefill_pad(T)
        chunk = torch.zeros(1, Tp, dtype=torch.int32)
        chunk[0, :T] = ids[start:].int()
        idt = ttnn.from_torch(chunk, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        X = Streams.from_embedding(self.embed(idt))
        ttnn.deallocate(idt)
        gstate, mcache = self.caches["gdp"], self.caches["mqa"]
        trace = os.environ.get("NEMO_TRACE", "0")
        prof = self.prof if trace == "2" else None
        t_last = [time.time()]

        def mark(what, b):
            if trace == "0":
                return
            ttnn.synchronize_device(self.mesh)
            now = time.time()
            if prof is not None:
                prof[what] = prof.get(what, 0.0) + now - t_last[0]
            else:
                print(f"[prefill] block {b.idx} {what} {now:.3f}", flush=True)
            t_last[0] = now

        mark("embed", self.blocks[0])

        def block_reads(gl, b):
            """The reads at a block's start (same X): mixer input h, and the MoE shortcut u for MoE blocks."""
            return [(gl.mix_read, gl.mix_norm)] + ([(gl.sc_read, gl.sc_norm)] if b.ffn == "moe" else [])

        # the wide residual runs fused (residual.py): every write is one pass with the reads that follow it
        pend = X.reads(block_reads(self.glue[0], self.blocks[0]))
        mark("reads", self.blocks[0])
        nb = len(self.blocks)
        for i, (b, gl, mw, fw) in enumerate(zip(self.blocks, self.glue, self.mixer_w, self.ffn_w)):
            h = pend[0]
            u = pend[1] if b.ffn == "moe" else None
            nxt = block_reads(self.glue[i + 1], self.blocks[i + 1]) if i + 1 < nb else []
            if b.mixer == "gdp":
                y = self.gdp.gdp_prefill(mw, h, gstate[b.idx], slot, start, T)
            else:
                y = self.mqa.mqa_prefill(mw, h, mcache[b.idx], page_table_row, start, T)
            ttnn.deallocate(h)
            mark(b.mixer, b)
            y = all_reduce(y)
            mark("all_reduce", b)
            if b.ffn == "none":
                pend = X.write_read(gl.mix_write, y, nxt)
                mark("write_read" if nxt else "writes", b)
                ttnn.deallocate(y)
                continue
            (g,) = X.write_read(gl.mix_write, y, [(gl.ffn_read, gl.ffn_norm)])
            mark("write_read", b)
            ttnn.deallocate(y)
            z = fw(g) if b.ffn == "dense" else self.moe.moe_prefill(fw, g, u, n_valid=T)
            mark(b.ffn, b)
            z = all_reduce(z)
            mark("all_reduce", b)
            pend = X.write_read(gl.ffn_write, z, nxt)
            mark("write_read" if nxt else "writes", b)
            ttnn.deallocate(z)
            ttnn.deallocate(g)
            if u is not None:
                ttnn.deallocate(u)
        if not want_hidden:
            for x in X.xs:
                ttnn.deallocate(x)
            return None
        (h,) = self._last_hidden(X, [T - 1])  # [1,1,1,D]
        for x in X.xs:
            ttnn.deallocate(x)
        return h

    def _last_hidden(self, X, idx):
        """Normed final hidden of rows idx of the streams X -> [[1,1,1,D] bf16 TILE] per row. RT_LAST: the head read
        over all rows, then each row by EntryCopy (row index a runtime arg); else ttnn.slice at the row (a program per
        row index), then the read."""
        if not RT_LAST:
            out = []
            for t in idx:
                last = Streams([ttnn.slice(x, (0, 0, t, 0), (1, 1, t + 1, ckpt.D)) for x in X.xs])
                out.append(last.read(self.head.f, self.head.norm, out_dtype=ttnn.bfloat16))
                for x in last.xs:
                    ttnn.deallocate(x)
            return out
        from .gdp import rtcopy

        dram = ttnn.DRAM_MEMORY_CONFIG
        h = X.read(self.head.f, self.head.norm, out_dtype=ttnn.bfloat16)  # [1,1,Tp,D] TILE
        hr = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(h)
        Tp = int(hr.shape[2])
        src = ttnn.reshape(hr, (Tp, 1, ckpt.D))  # one 6 KB page per row
        out = []
        for t in idx:
            dst = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, ckpt.D]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT,
                                                 self.mesh, dram)
            rtcopy.entry_copy(self.mesh)(src, int(t), dst, 0)
            out.append(ttnn.to_layout(ttnn.reshape(dst, (1, 1, 1, ckpt.D)), ttnn.TILE_LAYOUT, memory_config=dram))
            ttnn.deallocate(dst)
        ttnn.deallocate(hr)  # (src: a view of hr)
        return out

    def prefill_rows(self, rows):
        """Batched rows (NEMOCHONK_PREFILL_BATCH=1, opt-in): rows = [(ids, start, slot, page_table_row, want_hidden)],
        one pass over all rows' new tokens for the token-wise parts (embedding, wide residual, MoE / dense FFN,
        all-reduces), the mixers (GDP state per slot, MQA caches per page table) per row on its tile-aligned segment.
        Each row is padded to prefill_pad(T) (the per-row mixer programs stay the single-row shapes), the whole pass to
        prefill_pad(sum) (the token-wise programs' shape). Pad rows: masked out of the GDP state and the MQA caches by
        the mixers (n_valid = T per row), computed and discarded by the token-wise parts (row-wise math: MoE routing,
        norms and matmuls are per token). Returns [normed last hidden [1,1,1,D] or None] per row (prefill_row's)."""
        segs, off = [], 0
        for ids, start, _slot, _pt, _wh in rows:
            T = ids.shape[-1] - start
            Tp = prefill_pad(T)
            segs.append((off, T, Tp))
            off += Tp
        Tt = prefill_pad(off)
        chunk = torch.zeros(1, Tt, dtype=torch.int32)
        for (ids, start, *_), (o, T, _) in zip(rows, segs):
            chunk[0, o: o + T] = ids[start:].int()
        idt = ttnn.from_torch(chunk, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        X = Streams.from_embedding(self.embed(idt))
        ttnn.deallocate(idt)
        gstate, mcache = self.caches["gdp"], self.caches["mqa"]
        # MoE valid mask (moe.prefill.valid_mask, default on after job moe_vmask): the rows' inner pads [o + T, o + Tp)
        # get no experts and a zero routed output, as the pass's tail past `off` (n_valid)
        from .moe.prefill import valid_mask

        # Only when the inner pads are a large share of a long pass: moe_vmaskt (378fe6e) measured the mask variant
        # +0.18 ms at T 1024 (10% pads), +0.07 (40%), +0.46 at 8192 (1.3%), -0.7 at 8192 (34%) per MoE layer. Without
        # it the pad rows take experts like real rows; MoE is row-wise, so the real rows are bit-identical either way.
        inner = sum(Tp - T for _, T, Tp in segs)
        vt = None
        if Tt >= 4096 and inner > 0.15 * Tt:
            v = torch.zeros(Tt, dtype=torch.int32)
            for o, T, _ in segs:
                v[o: o + T] = 1
            vt = valid_mask(self.mesh, v)

        def block_reads(gl, b):
            return [(gl.mix_read, gl.mix_norm)] + ([(gl.sc_read, gl.sc_norm)] if b.ffn == "moe" else [])

        def mixer(b, mw, h):
            if RT_SLICE:
                return self._mixer_rt(b, mw, h, rows, segs, Tt, off)
            ys = []
            for (ids, start, slot, pt, _wh), (o, T, Tp) in zip(rows, segs):
                hi = ttnn.slice(h, (0, 0, o, 0), (1, 1, o + Tp, h.shape[-1]))
                if b.mixer == "gdp":
                    yi = self.gdp.gdp_prefill(mw, hi, gstate[b.idx], slot, start, T)
                else:
                    yi = self.mqa.mqa_prefill(mw, hi, mcache[b.idx], pt, start, T)
                ttnn.deallocate(hi)
                ys.append(yi)
            if Tt > off:  # the pass's tail pad: zeros (a per-shape tensor kept for later calls)
                key = (Tt - off, ys[0].shape[-1], ys[0].dtype)
                if key not in self._tail_pad:
                    self._tail_pad[key] = ttnn.from_torch(
                        torch.zeros(1, 1, key[0], key[1]), dtype=key[2], layout=ttnn.TILE_LAYOUT, device=self.mesh,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
                ys.append(self._tail_pad[key])
            y = ttnn.concat(ys, dim=2) if len(ys) > 1 else ys[0]
            for t in ys[: len(rows)]:
                if t is not y:
                    ttnn.deallocate(t)
            return y

        pend = X.reads(block_reads(self.glue[0], self.blocks[0]))
        nb = len(self.blocks)
        for i, (b, gl, mw, fw) in enumerate(zip(self.blocks, self.glue, self.mixer_w, self.ffn_w)):
            h = pend[0]
            u = pend[1] if b.ffn == "moe" else None
            nxt = block_reads(self.glue[i + 1], self.blocks[i + 1]) if i + 1 < nb else []
            y = mixer(b, mw, h)
            ttnn.deallocate(h)
            y = all_reduce(y)
            if b.ffn == "none":
                pend = X.write_read(gl.mix_write, y, nxt)
                ttnn.deallocate(y)
                continue
            (g,) = X.write_read(gl.mix_write, y, [(gl.ffn_read, gl.ffn_norm)])
            ttnn.deallocate(y)
            z = fw(g) if b.ffn == "dense" else self.moe.moe_prefill(fw, g, u, n_valid=off, valid=vt)
            z = all_reduce(z)
            pend = X.write_read(gl.ffn_write, z, nxt)
            ttnn.deallocate(z)
            ttnn.deallocate(g)
            if u is not None:
                ttnn.deallocate(u)
        want = [o + T - 1 for (*_, wh), (o, T, _) in zip(rows, segs) if wh]
        hs = iter(self._last_hidden(X, want) if want else [])
        out = [next(hs) if wh else None for (*_, wh) in rows]
        for x in X.xs:
            ttnn.deallocate(x)
        if vt is not None:  # valid_mask: None when no row is masked (bf12ffc)
            ttnn.deallocate(vt)
        return out

    def _mixer_rt(self, b, mw, h, rows, segs, Tt, off):
        """prefill_rows' mixer pass with runtime-indexed copies (RT_SLICE): row segment [o, o + Tp) of h -> the row's
        mixer -> rows [o, o + Tp) of one [1, 1, Tt, W] output; rows [off, Tt) zero. h and the mixer outputs are
        DRAM-interleaved TILE tensors (tile rows = page ranges)."""
        from .gdp import rtcopy

        rc = rtcopy.range_copy(self.mesh)
        dram = ttnn.DRAM_MEMORY_CONFIG
        assert rtcopy._dram_interleaved(h), "prefill_rows RT_SLICE: the mixer input must be DRAM interleaved"
        _, hw = rtcopy.tile_rows(h)
        gstate, mcache = self.caches["gdp"], self.caches["mqa"]
        y = None
        for (ids, start, slot, pt, _wh), (o, T, Tp) in zip(rows, segs):
            hi = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Tp, int(h.shape[-1])]), h.dtype, ttnn.TILE_LAYOUT,
                                                self.mesh, dram)
            rc(h, (o // 32) * hw, hi, 0, (Tp // 32) * hw)
            if b.mixer == "gdp":
                yi = self.gdp.gdp_prefill(mw, hi, gstate[b.idx], slot, start, T)
            else:
                yi = self.mqa.mqa_prefill(mw, hi, mcache[b.idx], pt, start, T)
            ttnn.deallocate(hi)
            assert rtcopy._dram_interleaved(yi), "prefill_rows RT_SLICE: mixer outputs must be DRAM interleaved"
            ytr, yw = rtcopy.tile_rows(yi)
            assert ytr * 32 == Tp, (list(yi.padded_shape), Tp)
            if y is None:
                W = int(yi.shape[-1])
                y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Tt, W]), yi.dtype, ttnn.TILE_LAYOUT, self.mesh,
                                                   dram)
            rc(yi, 0, y, (o // 32) * yw, ytr * yw)
            ttnn.deallocate(yi)
        if Tt > off:  # the pass's tail pad: zeros, from one persistent zero tile row
            key = (int(y.shape[-1]), y.dtype)
            if key not in self._zero_row:
                self._zero_row[key] = ttnn.from_torch(
                    torch.zeros(1, 1, 32, key[0]), dtype=key[1], layout=ttnn.TILE_LAYOUT, device=self.mesh,
                    memory_config=dram, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
            _, yw = rtcopy.tile_rows(y)
            rc(self._zero_row[key], 0, y, (off // 32) * yw, ((Tt - off) // 32) * yw, wrap=yw)
        return y

    def logits_rows(self, rows: dict, nrows: int, out=None):
        """rows: {row: normed hidden [1,1,1,D] bf16}. LM head over an [nrows, D] block (absent rows zero) ->
        per-chip vocab slice [1,1,nrows,V/tp] bf16 (written into `out` if given)."""
        zero = None
        parts = []
        if RT_LAST:  # distinct zero rows: concat's program hash includes which inputs alias (see RT_LAST)
            while len(self._zero_rows) < nrows:
                self._zero_rows.append(ttnn.from_torch(torch.zeros(1, 1, 1, ckpt.D), dtype=ttnn.bfloat16,
                                                       layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                                       mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)))
        for r in range(nrows):
            if r in rows:
                parts.append(ttnn.to_layout(rows[r], ttnn.ROW_MAJOR_LAYOUT))
            elif RT_LAST:
                parts.append(self._zero_rows[r])
            else:
                if zero is None:
                    zero = ttnn.from_torch(torch.zeros(1, 1, 1, ckpt.D), dtype=ttnn.bfloat16,
                                           layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                                           mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
                parts.append(zero)
        hb = ttnn.to_layout(ttnn.concat(parts, dim=2), ttnn.TILE_LAYOUT)
        lg = ttnn.linear(hb, self.head.w, compute_kernel_config=self.head.cc, dtype=ttnn.bfloat16)
        ttnn.deallocate(hb)
        if out is not None:
            ttnn.copy(lg, out)
            ttnn.deallocate(lg)
            return out
        return lg

    def logits_host(self, h):
        """Normed hidden [1,1,1,D] -> fp32 logits [V] on the host (tests)."""
        lg = ttnn.linear(h, self.head.w, compute_kernel_config=self.head.cc, dtype=ttnn.float32)
        return torch.cat([ttnn.to_torch(t).float().reshape(-1) for t in ttnn.get_device_tensors(lg)])

    # ---------------------------------------------------------------- slot-owned state
    def remap_slots(self, perm):
        for st in self.caches["gdp"].values():
            st.remap(perm)

    def move_slots(self, moves):
        for st in self.caches["gdp"].values():
            st.move(moves)
