# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced prefill passes (``GEMMA4_PREFILL_TRACE=1``; off by default).

A one-row pass of ``Gemma4Prefill`` always has a padded length P from a small fixed set (``_bucket``: 128, 256, 512,
1024, then multiples of 1024 up to the chunk). For each P this module keeps one trace of the whole pass (embedding,
48 layers, last-row select) and one trace of the LM head, so a pass costs device time only (the eager pass enqueues
about 1500 ops: 64 ms of host time at 128 tokens). Everything that depends on the call is a persistent device tensor,
written before the replay with ``copy_host_to_device_tensor``:

* token ids [1, P]; RoPE cos/sin per layer kind [1, 1, P, hd] at positions c0 .. c0 + P - 1;
* per KV group, the fill table [1, P/32]: the 32-token blocks of [c0, c0 + P). Tiles past the row's last allocated
  block go to block 0, vLLM's null block (no request owns it; it is never read unmasked), so the fill always writes P
  rows; tiles after the last real row inside the row's own last block get padding rows, as the eager fill's last tile
  does;
* per SDPA call, a page table of fixed width (full layers: the whole context; sliding layers: window + alignment +
  query part) and its start as a [1] int32 tensor (SDPA's flexible chunked mode reads it at run time);
* keep = start - c0: rows of the segment below its real start keep their cached K/V. kernels/pf_kv_head.cpp copies
  them from the cache into the new K/V before the fill (the eager path restores the same rows after its fill);
* the one-hot select [1, 1, 32, P] of the last real row (all zero when the pass is not the row's last).

Trace memory: every input and output tensor is allocated when the tracer is created (with the core, before any trace
is captured), so no trace writes a tensor allocated after another trace's capture (the served path's
``TT_METAL_TRACE_ALLOC_TRACKING=1`` refuses such a replay). Intermediates live only inside a trace's replay. The
served warmup only compiles; each length is captured at its first use, after the decode warmup has made its own
persistent allocations.

Only one-row calls run traced (vLLM's batched prefill of several rows runs eagerly), through
``Gemma4Prefill.forward`` with a KV layout. A pass whose length has no slot, or whose tables cannot be expressed (a
row owning block 0), runs the eager pass. A pass whose length has no trace yet runs eagerly on the device inputs
(compiling its programs) and is captured at the end of the call, after every eager pass (no program is compiled
after a capture), so the next pass of that length replays. Traced and eager
passes give the same bits (tests/test_prefill.py trace), so a row's chunks may take either.
"""

from __future__ import annotations

import os

import torch

import ttnn

from .kv_layout import standalone_layout

DRAM = ttnn.DRAM_MEMORY_CONFIG
TILE = 32
KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels")
HEAD_PARAMS = 8  # int32 words of the keep tensor (one 32-byte row)

# program-cache-miss switch as last set through set_misses_allowed (ttnn has no getter)
_MISSES_ALLOWED: dict[int, bool] = {}


def set_misses_allowed(dev, allowed: bool):
    _MISSES_ALLOWED[id(dev)] = bool(allowed)
    dev.set_program_cache_misses_allowed(bool(allowed))


def misses_allowed(dev) -> bool:
    return _MISSES_ALLOWED.get(id(dev), True)


def trace_buckets(chunk: int) -> list[int]:
    """Padded lengths a one-row pass can have (Gemma4Prefill._bucket, rounded to 128)."""
    out = [b for b in (128, 256, 512, 1024) if b <= chunk]
    step = 1024 if chunk >= 4096 else 512
    out += list(range(2048 if step == 1024 else 1536, chunk + 1, step))
    return sorted(set(out))


def capture(dev, fn):
    """Capture fn() as one trace with program-cache misses forbidden (every program must be compiled)."""
    prev = misses_allowed(dev)
    set_misses_allowed(dev, False)
    try:
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        try:
            fn()
        except BaseException:
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.release_trace(dev, tid)
            raise
        ttnn.end_trace_capture(dev, tid, cq_id=0)
    finally:
        set_misses_allowed(dev, prev)
    return tid


class KVHeadPatch:
    """generic_op of kernels/pf_kv_head.cpp: rows below `keep` of the first tiles of src take the cache's values."""

    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        self._progs = {}

    def _program(self, dtype, nkv, ht, nj):
        key = (dtype, nkv, ht, nj)
        if key not in self._progs:
            tb = 1088 if dtype == ttnn.bfloat8_b else 2048
            table_rd = -(-(nj * 4) // 64) * 64  # the kernel reads table[0 .. nj)
            units = [(h << 16) | j for h in range(nkv) for j in range(nj)]
            assert len(units) <= len(self.cores)
            cores = self.cores[: len(units)]
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            rt = ttnn.RuntimeArgs()
            for c, u in zip(cores, units):
                rt[c.x][c.y] = [1, u]
            scratch = 64 + table_rd + 2 * (-(-tb // 64) * 64)
            kd = ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, "pf_kv_head.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                named_compile_time_args=[
                    ("tile_bytes", tb),
                    ("bfp8", int(dtype == ttnn.bfloat8_b)),
                    ("nkv", nkv),
                    ("ht", ht),
                    ("table_rd", table_rd),
                ],
                runtime_args=rt,
                common_runtime_args=[0, 0, 0, 0, 0, 0],
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                ),
            )
            cb = ttnn.CBDescriptor(
                total_size=scratch,
                core_ranges=crs,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=scratch)
                ],
            )
            self._progs[key] = (kd, cb)
        return self._progs[key]

    def __call__(self, src, cache, table, keep, nj, off=0):
        """src [1, nkv, P, hd] (cache dtype, tile, DRAM) is patched in place from row `off` (a multiple of 32): rows
        below keep[0] of tile rows off/32 + j, j < nj, take cache block table[j]. cache: 32-token view."""
        _, nkv, P, hd = src.shape
        assert src.dtype == cache.dtype and cache.shape[1] == nkv and cache.shape[2] == TILE and off % TILE == 0
        assert off + nj * TILE <= P
        kd, cb = self._program(src.dtype, nkv, hd // TILE, nj)
        kd.common_runtime_args = [
            src.buffer_address(),
            cache.buffer_address(),
            table.buffer_address(),
            keep.buffer_address(),
            P // TILE,
            off // TILE,
        ]
        pd = ttnn.ProgramDescriptor(kernels=[kd], cbs=[cb], semaphores=[])
        return ttnn.generic_op([cache, table, keep, src], pd)


def _zeros(dev, shape, dtype, layout):
    t = torch.zeros(shape, dtype=torch.int32 if dtype in (ttnn.int32, ttnn.uint32) else torch.float32)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=DRAM)


class _Slot:
    """Persistent inputs and the trace of one pass length P."""

    def __init__(self, tr, P):
        pre, dev = tr.pre, tr.dev
        cfg = pre.cfg
        self.P = P
        RM, TL = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        self.ids = _zeros(dev, (1, P), ttnn.uint32, RM)
        self.rope = {}
        for full in (False, True):
            hd = cfg.fa_head_dim if full else cfg.sl_head_dim
            cs_dtype = ttnn.float32 if pre.pf_qkv is not None else pre.qkv_dtype  # as Gemma4Prefill._rope
            self.rope[full] = tuple(_zeros(dev, (1, 1, P, hd), cs_dtype, TL) for _ in range(2))
        self.parts = {full: tr.query_parts(full, P) for full in (False, True)}
        self.fill = [_zeros(dev, (1, P // TILE), ttnn.int32, RM) for _ in tr.groups]
        self.sdpa = [
            [_zeros(dev, (1, tr.width[g.kind == "full"]), ttnn.int32, RM) for _ in self.parts[g.kind == "full"]]
            for g in tr.groups
        ]
        self.starts = {full: [_zeros(dev, (1,), ttnn.int32, RM) for _ in self.parts[full]] for full in (False, True)}
        self.keep = _zeros(dev, (1, HEAD_PARAMS), ttnn.int32, RM)
        self.sel = _zeros(dev, (1, 1, TILE, P), ttnn.bfloat16, TL)
        self.tid = None
        self.key = None


class PrefillTracer:
    def __init__(self, pre, buckets=None, max_seq_len=None):
        self.pre = pre
        self.dev = pre.dev
        cfg = pre.cfg
        self.max_seq_len = max_seq_len or int(os.environ.get("GEMMA4_PREFILL_TRACE_MAXLEN", "262144"))
        ref = standalone_layout(num_blocks=1, max_seq_len=self.max_seq_len)
        self.groups = ref.groups
        self.layer_group = list(ref.layer_group)
        self.block_size = {g.kind == "full": g.block_size for g in ref.groups}
        self.buckets = sorted(buckets or trace_buckets(pre.chunk))
        # SDPA table widths (multiples of 8 entries: the flexible kernel reads whole 32-byte rows)
        r8 = lambda n: -(-n // 8) * 8  # noqa: E731
        self.width = {True: r8(-(-self.max_seq_len // self.block_size[True]))}
        if pre.sliding_shift:
            qs = max(q1 - q0 for P in self.buckets for q0, q1 in self.query_parts(False, P))
            need = -(-(cfg.window + pre.align + qs) // self.block_size[False]) + 1
            self.width[False] = max(8, 1 << (need - 1).bit_length())
        else:
            self.width[False] = r8(-(-self.max_seq_len // self.block_size[False]))
        self.patch = KVHeadPatch(self.dev)
        self.slots = {P: _Slot(self, P) for P in self.buckets}
        self.h_buf = _zeros(self.dev, (1, 1, TILE, cfg.hidden), ttnn.float32, ttnn.TILE_LAYOUT)
        self.logits_buf = _zeros(self.dev, (1, 1, TILE, cfg.vocab), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.head_tid = None
        self.head_key = None
        self.stats = {"traced_passes": 0, "eager_dev_passes": 0, "captures": 0, "eager_passes": 0}

    # ----------------------------------------------------------------------------------------------- structure
    def query_parts(self, full, P):
        qs = P
        if not full and self.pre.sliding_qsplit:
            qs = self.pre.sliding_qsplit
        return [(q0, min(P, q0 + qs)) for q0 in range(0, P, qs)]

    def layout_ok(self, layout):
        if layout is None or len(layout.groups) != len(self.groups) or list(layout.layer_group) != self.layer_group:
            return False
        return all(
            g.kind == r.kind and g.block_size == r.block_size and g.num_kv_heads == r.num_kv_heads
            for g, r in zip(layout.groups, self.groups)
        )

    def plan(self, starts, ends, layout):
        """The passes of a call if it can run through the tracer, else None."""
        pre = self.pre
        if len(starts) != 1 or pre.timer is not None or not self.layout_ok(layout):
            return None
        if int(ends[0]) > self.max_seq_len:
            return None
        return pre._segments(starts, ends)

    # ------------------------------------------------------------------------------------------------- inputs
    @staticmethod
    def _copy(host, target):
        t = ttnn.from_torch(host.contiguous(), dtype=target.dtype, layout=target.layout)
        ttnn.copy_host_to_device_tensor(t, target)

    def host_inputs(self, tokens, seg, page_tables, layout):
        """Host tensors of the pass inputs of segment `seg` (row seg.row), or None if it must run eagerly."""
        pre = self.pre
        P, c0, start, end = seg.P, seg.c0, seg.start, seg.end
        n = end - c0
        tabs = []
        for g, grp in enumerate(layout.groups):
            full = grp.kind == "full"
            bs = grp.block_size
            f = bs // TILE
            pt = pre._row_table(page_tables, layout, grp.layers[0], seg.row).to(torch.int64)
            n_alloc = -(-end // bs)
            if pt.shape[0] < n_alloc or bool((pt[c0 // bs : n_alloc] == 0).any()):
                return None  # block 0 is the fill's scratch block: a row must not own it
            sub = torch.arange(c0 // TILE, (c0 + P) // TILE)
            blk = sub // f
            fill = torch.where(blk < n_alloc, pt[blk.clamp(max=n_alloc - 1)] * f + sub % f, sub % f)
            sd_list = []
            for q0, q1 in self.query_parts(full, P):
                base = 0
                if not full and pre.sliding_shift:
                    base = max(0, (c0 + q0 - pre.cfg.window) // pre.align * pre.align)
                b0 = base // bs
                W = self.width[full]
                if -(-(c0 + q1) // bs) - b0 > W:
                    return None
                sd = torch.empty(W, dtype=torch.int64)
                n_own = min(n_alloc, b0 + W) - b0
                sd[:n_own] = pt[b0 : b0 + n_own]
                sd[n_own:] = pt[n_alloc - 1]
                sd_list.append((sd[None].to(torch.int32), c0 + q0 - base))
            tabs.append((fill[None].to(torch.int32), sd_list))
        ids = torch.zeros(1, P, dtype=torch.int32)
        ids[0, :n] = tokens[seg.row, c0:end].to(torch.int32)
        keep = torch.zeros(1, HEAD_PARAMS, dtype=torch.int32)
        keep[0, 0] = start - c0
        sel = torch.zeros(1, 1, TILE, P)
        if seg.last:
            sel[0, 0, 0, n - 1] = 1.0
        return dict(ids=ids, keep=keep, sel=sel, tabs=tabs, rope=pre._rope_host(torch.arange(c0, c0 + P)))

    def write(self, slot, host, layout):
        self._copy(host["ids"], slot.ids)
        for full in (False, True):
            for src, dst in zip(host["rope"][full], slot.rope[full]):
                self._copy(src, dst)
        starts_done = set()
        for g, (fill, sd_list) in enumerate(host["tabs"]):
            self._copy(fill, slot.fill[g])
            full = layout.groups[g].kind == "full"
            for j, (sd, st) in enumerate(sd_list):
                self._copy(sd, slot.sdpa[g][j])
                if (full, j) not in starts_done:
                    self._copy(torch.tensor([st], dtype=torch.int32), slot.starts[full][j])
                    starts_done.add((full, j))
        self._copy(host["keep"], slot.keep)
        self._copy(host["sel"], slot.sel)

    def reset(self, slot):
        """Dummy inputs: every table names block 0 (the null block), keep 0, start 0."""
        for g, tabs in enumerate(slot.sdpa):
            self._copy(torch.zeros(1, slot.P // TILE, dtype=torch.int32), slot.fill[g])
            for t in tabs:
                self._copy(torch.zeros(tuple(t.shape), dtype=torch.int32), t)
        for ts in slot.starts.values():
            for t in ts:
                self._copy(torch.zeros(1, dtype=torch.int32), t)
        self._copy(torch.zeros(1, HEAD_PARAMS, dtype=torch.int32), slot.keep)

    # --------------------------------------------------------------------------------------------------- body
    def _body(self, slot, kv, layout):
        """The pass on slot's inputs (no host reads or writes: capturable). Writes the selected row into h_buf."""
        from .prefill import Segment

        pre, cfg, P = self.pre, self.pre.cfg, slot.P
        x = ttnn.embedding(slot.ids, pre.w.embed, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)
        x = ttnn.reshape(x, (1, 1, P, cfg.hidden))
        if pre.res_dtype != ttnn.bfloat16:
            x = ttnn.typecast(x, pre.res_dtype)
        seg = Segment(row=0, c0=0, P=P, start=0, end=P, off=0, last=True)  # structure only: positions are inputs
        for i in range(pre.n_layers):
            g = layout.layer_group[i]
            full = cfg.is_full(i)
            tb = dict(
                dev=True,
                fill=slot.fill[g],
                keep=slot.keep,
                fill_len=P,
                head=None,
                sdpa_parts=[
                    (q0, q1, slot.sdpa[g][j], slot.starts[full][j]) for j, (q0, q1) in enumerate(slot.parts[full])
                ],
            )
            x = pre.layer(i, x, [seg], kv[i], [tb], slot.rope)
        h = pre.select_rows(x, None, TILE, sel_tt=slot.sel)
        ttnn.deallocate(x)
        ttnn.copy(h, self.h_buf)
        ttnn.deallocate(h)

    def _head_body(self):
        out = self.pre.head(self.h_buf)
        ttnn.copy(out, self.logits_buf)
        ttnn.deallocate(out)

    @staticmethod
    def _kv_key(kv):
        return tuple(int(k.buffer_address()) for kv_i in kv if kv_i is not None for k in kv_i)

    # ------------------------------------------------------------------------------------------------ forward
    def has_traces(self) -> bool:
        return self.head_tid is not None or any(s.tid is not None for s in self.slots.values())

    def _eager_slot(self, slot, kv, layout):
        """Run the pass eagerly on slot's inputs (compiling its programs); its trace is captured by _capture_pending."""
        if slot.tid is not None:
            ttnn.release_trace(self.dev, slot.tid)
            slot.tid = None
        self._body(slot, kv, layout)
        self.stats["eager_dev_passes"] += 1

    def _capture_pending(self, slots, kv, layout, key, head):
        """Capture after every eager pass of the call: a program compiled after a capture holds its first tensors in
        the program cache, which the trace allocation tracker reports as live buffers at that trace's replay.
        A capture only records commands, so the slots' current inputs do not matter."""
        for slot in slots:
            slot.tid = capture(self.dev, lambda: self._body(slot, kv, layout))
            slot.key = key
            self.stats["captures"] += 1
        if head:
            self.head_tid = capture(self.dev, self._head_body)
            self.stats["captures"] += 1

    def forward(self, tokens, starts, ends, page_tables, kv, layout):
        """Logits [1, 1, 32, vocab] (a fresh copy) of the call's one row, or None if the call must run eagerly."""
        passes = self.plan(starts, ends, layout)
        if passes is None:
            return None
        tokens = torch.as_tensor(tokens)
        if tokens.dim() == 1:
            tokens = tokens[None]
        key = self._kv_key(kv)
        pending = []
        for segs in passes:
            seg = segs[0]
            slot = self.slots.get(seg.P) if len(segs) == 1 else None
            host = self.host_inputs(tokens, seg, page_tables, layout) if slot is not None else None
            if host is None:  # eager pass (same bits)
                pre = self.pre
                x = pre.run_pass(tokens, segs, page_tables, kv, layout)
                if seg.last:
                    h = pre.select_rows(x, [(0, seg.off + seg.n_real - 1)], TILE)
                    ttnn.copy(h, self.h_buf)
                    ttnn.deallocate(h)
                ttnn.deallocate(x)
                self.stats["eager_passes"] += 1
                continue
            self.write(slot, host, layout)
            if slot.tid is not None and slot.key == key and slot not in pending:
                ttnn.execute_trace(self.dev, slot.tid, cq_id=0, blocking=False)
                self.stats["traced_passes"] += 1
            else:
                self._eager_slot(slot, kv, layout)
                if slot not in pending:
                    pending.append(slot)
        head = self.head_tid is None
        if head:
            self._head_body()
        else:
            ttnn.execute_trace(self.dev, self.head_tid, cq_id=0, blocking=False)
        out = ttnn.clone(self.logits_buf, memory_config=DRAM)
        self._capture_pending(pending, kv, layout, key, head)
        return out

    def warmup(self, kv, layout, capture_now=False):
        """Compile every pass length and the head on dummy inputs (all tables name block 0, the null block).

        capture_now=False (the served order): the traces are captured at each length's first use. The core's decode
        warmup, which runs after this one, still allocates persistent tensors (attention stage, norm tiles), and a
        trace captured before them could have its intermediates where they land."""
        if not self.layout_ok(layout):
            return
        key = self._kv_key(kv)
        pending = []
        for slot in self.slots.values():
            if slot.tid is not None and slot.key == key:
                continue
            self.reset(slot)
            self._eager_slot(slot, kv, layout)
            pending.append(slot)
        self._head_body()
        ttnn.deallocate(ttnn.clone(self.logits_buf, memory_config=DRAM))  # compiles forward's output copy
        if capture_now:
            self._capture_pending(pending, kv, layout, key, self.head_tid is None)
        ttnn.synchronize_device(self.dev)

    def release(self):
        for slot in self.slots.values():
            if slot.tid is not None:
                ttnn.release_trace(self.dev, slot.tid)
                slot.tid = None
        if self.head_tid is not None:
            ttnn.release_trace(self.dev, self.head_tid)
            self.head_tid = None


def trace_enabled() -> bool:
    return os.environ.get("GEMMA4_PREFILL_TRACE", "0") == "1"
