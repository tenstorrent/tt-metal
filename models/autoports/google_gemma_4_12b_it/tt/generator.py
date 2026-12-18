# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced token-in/token-out decode, prefill and the device sampler over the Gemma4Core interface.

The core (``tt/core.py``, or the stand-in ``tests/standin_core.py``) owns weights, the fused layer programs and the
layout of its persistent decode inputs; this generator owns everything around them:

* KV allocation over vLLM's hybrid KV groups (``kv_layout.KVLayout``), page tables per group.
* Decode: one model trace and one sampler trace per batch bucket, replayed back to back. The model trace runs
  ``core.decode_step`` and advances positions on device; the sampler trace samples from the trace's logits, writes
  the token into the persistent token input of the next step and advances the per-row seeds. Host writes between
  steps go only through ``copy_host_to_device_tensor`` into persistent tensors, and only when commanded or changed
  (page tables are compared per group and uploaded only when they differ).
* Device sampler: the common ``TTSampling`` with ``max_top_k=64`` (``TTNN_NANBEIGE_SAMPLING_TOP64=1`` makes the
  ``ttnn.sampling`` kernel keep 64 candidates; the stack's 32-candidate default would cut the card's top_k=64).
  Seeds: per-row uint32 device seed = H(request seed) + absolute position of the consumed token (H = SplitMix64
  reduced to the device range), so seeded streams survive chunking, preemption and slot moves and do not depend on
  batch composition; unseeded rows draw a fresh random base on every sampling-state reset.
* Prefill of rows at absolute positions; only last-token logits leave the core. Host sampling reads back the rows'
  logits; device sampling samples on device and reads back token ids.
* Traced prefill (``GEMMA4_PREFILL_TRACE=1``, tt/prefill_trace.py): one-row prefill passes replay per-length traces
  captured at a length's first use (``warmup`` compiles them); their inputs and outputs are allocated with the core,
  before any capture.
* Trace safety: every program is compiled before the first capture (``warmup``). A prefill that still needs a new
  program after capture is caught (program-cache misses are forbidden while decode or prefill traces live), all
  traces are released,
  the prefill runs again with compilation allowed, and the decode traces are captured again before the next decode.
"""

from __future__ import annotations

import os

# Must be set before the first ttnn.sampling program is built: keep 64 candidates in the sampling kernel.
os.environ.setdefault("TTNN_NANBEIGE_SAMPLING_TOP64", "1")

import gc  # noqa: E402
import secrets  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.common.sampling.tt_sampling import TTSampling  # noqa: E402

from .kv_layout import KVLayout  # noqa: E402
from .prefill_trace import set_misses_allowed  # noqa: E402

MAX_TOP_K = 64
VOCAB = 262144
ROWS = 32
_U64 = (1 << 64) - 1
CACHE_MISS_TEXT = "program cache miss occurred, but cache misses are forbidden"


def splitmix64(x: int) -> int:
    x = (int(x) + 0x9E3779B97F4A7C15) & _U64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _U64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _U64
    return (x ^ (x >> 31)) & _U64


class Gemma4Generator:
    def __init__(self, core, mesh_device, *, max_batch=16, decode_buckets=None, max_seq_len=262144):
        if max_batch > ROWS:
            raise ValueError("decode batch is at most 32 rows")
        self.core = core
        self.mesh = mesh_device
        self.max_batch = max_batch
        self.max_seq_len = max_seq_len
        buckets = decode_buckets or getattr(core, "decode_buckets", None) or (1, 2, 4, 8, 16)
        self.buckets = sorted({int(b) for b in buckets if int(b) <= max_batch} | {max_batch})
        # Seeds live in [1, SEED_MOD]; base + position stays below 2**31 for every position of the context.
        self.seed_mod = (1 << 31) - max_seq_len - 2
        args = SimpleNamespace(
            vocab_size=VOCAB,
            padded_vocab_size=VOCAB,
            max_batch_size=ROWS,
            max_top_k=MAX_TOP_K,
            cluster_shape=tuple(mesh_device.shape),
            model_config={},
        )
        self.sampler = TTSampling(mesh_device, None, args)
        if self.sampler.max_top_k != MAX_TOP_K:
            raise RuntimeError("device sampler did not take max_top_k=64")
        self.prefill_tokens = ttnn.from_torch(
            torch.zeros(1, 1, 1, ROWS, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.layout: KVLayout | None = None
        self.kv = None
        self.inputs = None
        self.host_tables = None
        self.traces: dict[tuple[int, str], int] = {}
        # Decode logits live in one buffer allocated before any capture: every bucket's model trace writes it
        # (core.decode_step(..., out=)), the one sampler trace reads it. A trace output allocated during a later
        # capture would sit where an earlier trace keeps its intermediates and be overwritten when that trace replays.
        self.logits_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, ROWS, VOCAB]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
        )
        self.need_capture = False
        self.warmed = False
        self.bucket = self.buckets[-1]
        self.stats = Counter()
        self.seed_bases = [1] * ROWS
        self.sampling_rows = None  # host copy of the per-row (temperature, top_k, top_p) last uploaded

    # ------------------------------------------------------------------ KV
    def allocate(self, layout: KVLayout):
        self.layout = layout
        self.kv = self.core.allocate_kv_cache(layout)
        self.inputs = self.core.decode_inputs(self.max_batch)
        self.host_tables = [torch.zeros(ROWS, g.table_width, dtype=torch.int32) for g in layout.groups]
        self._last_src = [None] * len(layout.groups)
        tables = self.inputs["page_tables"]
        if len(tables) != len(layout.groups):
            raise ValueError("core must create one decode page table per KV group")
        for g, (t, grp) in enumerate(zip(tables, layout.groups)):
            if tuple(t.shape) != (ROWS, grp.table_width):
                raise ValueError(f"decode page table {g} shape {tuple(t.shape)} != {(ROWS, grp.table_width)}")
        return self.kv

    # -------------------------------------------------------------- uploads
    def _copy(self, host, target, counter):
        t = ttnn.from_torch(host.contiguous(), dtype=target.dtype, layout=target.layout)
        ttnn.copy_host_to_device_tensor(t, target)
        self.stats[counter] += 1

    def load_tokens_positions(self, tokens, positions):
        """Full forward-input reload: rows beyond len(tokens) are inactive (position -1)."""
        ids = torch.zeros(1, 1, 1, ROWS, dtype=torch.int32)
        pos = torch.full((ROWS,), -1, dtype=torch.int32)
        tokens = torch.as_tensor(tokens, dtype=torch.int64).reshape(-1)
        positions = torch.as_tensor(positions, dtype=torch.int64).reshape(-1)
        n = len(positions)
        if n > ROWS or len(tokens) != n:
            raise ValueError("tokens and positions must name the same rows")
        if ((positions < -1) | (positions >= self.max_seq_len)).any():
            raise ValueError("decode positions must be -1 or inside the context")
        active = positions >= 0
        if ((tokens[active] < 0) | (tokens[active] >= VOCAB)).any():
            raise ValueError("token id outside the vocabulary")
        ids.view(-1)[:n] = torch.where(active, tokens, 0).to(torch.int32)
        pos[:n] = positions.to(torch.int32)
        self._copy(ids, self.inputs["tokens"], "token_uploads")
        self._copy(pos, self.inputs["positions"], "position_uploads")

    def load_page_tables(self, tables):
        """tables: one torch table per KV group, [rows, W]. Uploads only groups whose content changed."""
        # Fast path: compare the plugin's live rows with what was last uploaded (tables are [rows, up to 8192] per
        # group at max_model_len 262144; building and checking the full padded table every step cost ~4 ms at 1 row).
        if not hasattr(self, "_last_src") or len(self._last_src) != len(self.layout.groups):
            self._last_src = [None] * len(self.layout.groups)
        for g, (src, grp) in enumerate(zip(tables, self.layout.groups)):
            r = min(src.shape[0], ROWS)
            w = min(src.shape[1], grp.table_width)
            s = src[:r, :w]
            last = self._last_src[g]
            if last is not None and last.shape == s.shape and torch.equal(last, s):
                continue
            if s.numel() and (int(s.min()) < 0 or int(s.max()) >= self.layout.num_blocks):
                raise ValueError(f"page table of group {g} names a block outside the pool")
            dst = torch.zeros(ROWS, grp.table_width, dtype=torch.int32)
            dst[:r, :w] = s
            self._last_src[g] = s.clone()
            if not torch.equal(dst, self.host_tables[g]):
                self._copy(dst, self.inputs["page_tables"][g], "page_table_uploads")
                self.host_tables[g] = dst

    # ------------------------------------------------------------- sampling
    def seed_base(self, seed):
        if seed is None:
            return secrets.randbelow(self.seed_mod) + 1
        return splitmix64(int(seed) & _U64) % self.seed_mod + 1

    @staticmethod
    def format_rows(temperature, top_k, top_p):
        """Per-row (k, p, 1/T) as the sampling kernel takes them; greedy rows are k=1, p=0, T=1."""
        k, p, t = [], [], []
        for temp, kk, pp in zip(temperature, top_k, top_p):
            temp = float(temp)
            kk = int(kk)
            pp = min(max(float(pp), 0.0), 1.0)
            if temp <= 0.0 or kk == 1:
                k.append(1), p.append(0.0), t.append(1.0)
                continue
            if kk < 1 or kk > MAX_TOP_K:
                raise ValueError(f"top_k {kk} is outside the device sampler's bound {MAX_TOP_K}")
            k.append(kk), p.append(pp), t.append(1.0 / temp)
        return k, p, t

    def set_sampling_params(self, temperature, top_k, top_p):
        """Rows are padded greedy up to 32."""
        n = len(temperature)
        pad = ROWS - n
        k, p, t = self.format_rows(list(temperature) + [0.0] * pad, list(top_k) + [1] * pad, list(top_p) + [0.0] * pad)
        self.sampler.reset_params(k=torch.tensor(k), p=torch.tensor(p), temp=torch.tensor(t))
        self.sampling_rows = (k, p, t)
        self.stats["sampling_param_uploads"] += 1

    def set_seeds(self, bases, positions):
        """Device seed of row r = bases[r] + positions[r] (position of the token the next draw consumes)."""
        vals = torch.ones(ROWS, dtype=torch.int64)
        for r, (b, pos) in enumerate(zip(bases, positions)):
            vals[r] = int(b) + max(int(pos), 0)
        if (vals >= (1 << 31)).any():
            raise ValueError("device seed overflow")
        self._copy(vals.to(torch.int32), self.sampler.seeds_tt_tensor, "seed_uploads")

    # ----------------------------------------------------------- trace parts
    def _model_step(self, b):
        logits = self.core.decode_step(self.kv, b, out=self.logits_out)
        if logits.buffer_address() != self.logits_out.buffer_address():
            raise RuntimeError("core.decode_step must write its logits into `out`")
        ttnn.plus_one(self.inputs["positions"], skip_negative_entries=True)

    def _sample_step(self):
        self.sampler(self.logits_out, tt_out_tok=self.inputs["tokens"])
        ttnn.plus_one(self.sampler.seeds_tt_tensor)

    def _capture(self, fn):
        set_misses_allowed(self.mesh, False)
        try:
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                out = fn()
            except BaseException:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                ttnn.release_trace(self.mesh, tid)
                raise
            ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
        finally:
            set_misses_allowed(self.mesh, True)
        return tid, out

    def release_traces(self):
        for tid in self.traces.values():
            ttnn.release_trace(self.mesh, tid)
        self.traces.clear()
        self.need_capture = True

    def capture(self):
        """Capture model and sampler traces for every bucket (programs must already be compiled)."""
        self.release_traces()
        gc.collect()  # drop eager tensors kept only by reference cycles (e.g. a caught exception's frames)
        t0 = time.perf_counter()
        for b in self.buckets:
            tid, _ = self._capture(lambda: self._model_step(b))
            self.traces[(b, "model")] = tid
        tid, _ = self._capture(self._sample_step)
        self.traces[(0, "sample")] = tid
        self.need_capture = False
        self.stats["trace_captures"] += 1
        self.stats["capture_ms"] += int((time.perf_counter() - t0) * 1000)

    def warmup(self, prefill=True):
        """Compile every decode/prefill/sampler program, then capture the decode traces.

        Decode warmup runs with every row inactive (position -1): no cache write, no attention read. Token, position
        and seed inputs it touches are reloaded by the first real decode (always a full reload).
        """
        t0 = time.perf_counter()
        self.release_traces()
        if prefill and hasattr(self.core, "warmup_prefill"):
            self.core.warmup_prefill(self.kv)
        # Sampler programs: eager run on a prefill-shaped and a decode-shaped logits tensor.
        self.set_sampling_params([1.0] * ROWS, [MAX_TOP_K] * ROWS, [0.95] * ROWS)
        self.load_tokens_positions(torch.zeros(ROWS, dtype=torch.int64), torch.full((ROWS,), -1))
        for b in self.buckets:
            self._model_step(b)
            self._sample_step()
        # Prefill sampling output path and greedy path.
        self.sampler(self.logits_out, tt_out_tok=self.prefill_tokens)
        self.set_sampling_params([0.0] * ROWS, [1] * ROWS, [0.0] * ROWS)
        self.sampler(self.logits_out, tt_out_tok=self.prefill_tokens)
        ttnn.synchronize_device(self.mesh)
        self.capture()
        ttnn.synchronize_device(self.mesh)
        self.warmed = True
        self.stats["warmup_ms"] += int((time.perf_counter() - t0) * 1000)

    # --------------------------------------------------------------- decode
    def pick_bucket(self, rows):
        for b in self.buckets:
            if b >= rows:
                return b
        raise ValueError(f"decode batch {rows} exceeds the largest bucket {self.buckets[-1]}")

    def decode(self, bucket, sample):
        """Replay one decode step. Returns the device output handle (token tensor or logits)."""
        if self.need_capture or (bucket, "model") not in self.traces:
            self.capture()
        ttnn.execute_trace(self.mesh, self.traces[(bucket, "model")], cq_id=0, blocking=False)
        self.stats["decode_steps"] += 1
        if sample:
            ttnn.execute_trace(self.mesh, self.traces[(0, "sample")], cq_id=0, blocking=False)
            self.stats["device_sampled_steps"] += 1
            return ("tokens", self.inputs["tokens"])
        self.stats["host_sampled_steps"] += 1
        return ("logits", self.logits_out)

    def read(self, handle, async_read=False):
        """Enqueue the host copy of a decode output; it precedes the next replay on the queue."""
        kind, t = handle
        host = ttnn.from_device(t, blocking=not async_read)
        events = [ttnn.record_event(self.mesh, 0)] if async_read else None
        return host, events

    @staticmethod
    def to_host(kind, host, rows):
        x = ttnn.to_torch(host)
        if kind == "tokens":
            return x.reshape(-1)[:rows].to(torch.int64)
        return x.view(-1, x.shape[-1])[:rows, :VOCAB].float()  # view, then convert only the live rows

    # -------------------------------------------------------------- prefill
    def _prefill_tracer(self):
        return getattr(getattr(self.core, "prefill_engine", None), "tracer", None)

    def _guarded(self, fn):
        """Run eager work after capture; a program-cache miss releases the traces (decode and traced prefill) and
        reruns with compilation."""
        tracer = self._prefill_tracer()
        if not self.traces and not (tracer is not None and tracer.has_traces()):
            return fn()
        set_misses_allowed(self.mesh, False)  # through the helper: traced prefill captures restore this state
        try:
            return fn()
        except RuntimeError as e:
            if CACHE_MISS_TEXT not in str(e):
                raise
        finally:
            set_misses_allowed(self.mesh, True)
        self.stats["prefill_cache_misses"] += 1
        self.release_traces()
        if tracer is not None:
            tracer.release()
        gc.collect()  # the failed attempt's tensors are held by the exception's frames until collected
        return fn()

    def prefill(self, tokens, starts, ends, tables, *, sampling=None, emit=None):
        """Rows compute tokens[r, starts[r]:ends[r]] at absolute positions.

        tables: per-group torch page tables [rows, W]. sampling: None (return host logits [rows, 1, V]) or a dict with
        per-row temperature/top_k/top_p/seed_bases (device-sampled ids [rows, 1]). emit: per-row bool; False rows
        update the cache only (their output row is a placeholder).
        """
        rows = len(starts)
        if rows > ROWS or rows < 1:
            raise ValueError("1..32 prefill rows")
        for r in range(rows):
            if not 0 <= int(starts[r]) < int(ends[r]) <= self.max_seq_len:
                raise ValueError(f"row {r}: invalid chunk [{starts[r]}, {ends[r]})")
        emit = [True] * rows if emit is None else list(emit)

        def run():
            logits = self.core.prefill(tokens, starts, ends, tables, self.kv)
            if sampling is None:
                if not any(emit):
                    return torch.zeros(rows, 1, VOCAB)
                host = ttnn.to_torch(ttnn.from_device(logits)).reshape(ROWS, -1)[:rows, :VOCAB].float()
                self.stats["prefill_logit_readbacks"] += 1
                return host.reshape(rows, 1, VOCAB)
            self.set_sampling_params(sampling["temperature"], sampling["top_k"], sampling["top_p"])
            self.set_seeds(
                list(sampling["seed_bases"]) + [1] * (ROWS - rows), [int(e) - 1 for e in ends] + [0] * (ROWS - rows)
            )
            self.sampler(logits, tt_out_tok=self.prefill_tokens)
            ids = ttnn.to_torch(ttnn.from_device(self.prefill_tokens)).reshape(-1)[:rows].to(torch.int64)
            self.stats["prefill_device_samples"] += 1
            return torch.where(torch.tensor(emit), ids, torch.zeros_like(ids)).reshape(rows, 1)

        out = self._guarded(run)
        tracer = self._prefill_tracer()
        if tracer is not None:
            for k, v in tracer.stats.items():
                self.stats["prefill_" + k] = v
        self.stats["prefill_calls"] += 1
        self.stats["prefill_tokens"] += int(sum(int(e) - int(s) for s, e in zip(starts, ends)))
        return out

    # ------------------------------------------------------------ teardown
    def close(self):
        self.release_traces()
