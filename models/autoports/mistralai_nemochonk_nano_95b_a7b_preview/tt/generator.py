"""NemoChonk generator: prefill rows at absolute positions, traced decode (fused block programs), device sampling.

Device-resident decode state (persistent, trace inputs):
  tokens      [1,1,1,32] uint32   current input token per slot (the sampler writes the next one here)
  positions   [B]        int32    absolute position of the input token; -1 = inactive slot (touches no state)
  page_table  [B, W]     int32    KV block ids per slot (MQA blocks)
  logits      [1,1,32,V/4] bf16   per chip vocab slice, row = slot (sampler input)
Request state owned by the model (slot-indexed): GDP conv + recurrent state, sampler seeds/params.

Three traces: the model step (DecodeStep + position advance) and two sampler steps (sample + seed advance), one
without and one with the vLLM grammar bitmask (persistent packed mask, applied to the logits before top-k).
min_p is part of every sampler step (persistent per-row threshold offsets; offset -1e30 = off).
Sampling may be split from the model step (vLLM device-grammar contract: forward first, sample once the mask is known).
"""
from __future__ import annotations

import gc
import math
import os
import time
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import torch

import ttnn
from models.common.sampling.tt_sampling import TTSampling
from models.common.tt_ccl import TT_CCL

from . import ckpt
from .model import NemoChonk

VOCAB = ckpt.VOCAB
INTERIM = os.environ.get("NEMOCHONK_INTERIM_DECODE") == "1"
# Trace safety (tech_reports/.../TraceCorrectness.md): any buffer allocated after a capture and alive at replay may be
# overwritten by the trace's transient buffers. Prefill compiles programs per new shape (program-cache buffers) and the
# snapshot/slot ops allocate, so the decode traces are re-captured whenever the allocation tracker reports a live
# post-capture buffer for one of them (cheap: no warm-up, programs are cached). Without the tracker
# (TT_METAL_TRACE_ALLOC_TRACKING unset) every eager device op after a capture forces a re-capture.
try:
    from ttnn._ttnn.operations.trace import get_unsafe_tracked_ids, trace_allocation_tracking_enabled

    TRACKING = bool(trace_allocation_tracking_enabled())
except ImportError:  # pragma: no cover
    TRACKING, get_unsafe_tracked_ids = False, None
SAMPLE_ROWS = 32
DEVICE_GRAMMAR = os.environ.get("NEMOCHONK_DEVICE_GRAMMAR", "1") == "1"
# Sampler candidates per vocab shard (TTSampling max_top_k). Explicit top_k requests stay <= 32 (the adapter's
# max_device_top_k); rows with top_k unset + min_p draw from the min_p survivors among the best SAMPLER_CANDIDATES tokens.
# 64 (ttnn.sampling's 64-candidate variant) passes tests/test_sampler_card.py but costs +35 us per sampler step, so it is
# opt-in (serving/README.md "64 candidates").
SAMPLER_CANDIDATES = int(os.environ.get("NEMOCHONK_SAMPLER_CANDIDATES", "32"))
# Decode buckets: NEMOCHONK_DECODE_BUCKETS="1,16" (default since job decode_buckets6) builds one DecodeStep and one
# model trace per bucket; a step runs the smallest bucket that holds every active row (rows are compact: the plugin
# condenses them, slot = row). The largest bucket is always max_batch. NEMOCHONK_DECODE_BUCKETS="" = max_batch only.
DECODE_BUCKETS = os.environ.get("NEMOCHONK_DECODE_BUCKETS", "1,16")
# Batched-row prefill (opt-in, NEMOCHONK_PREFILL_BATCH=1): the rows of one prefill call share one pass of the
# token-wise parts (model.prefill_rows; prefill_bound at 4017a54: 128 tokens take ~79 ms of device time on 2701 small
# ops, a 2048-token pass 264 ms, so 16 x 128 rows go from ~1.33 s one by one to ~0.55 s bound); mixers stay per row.
# Groups hold at most NEMOCHONK_PREFILL_BATCH_TOKENS padded tokens (the served chunk limit).
PREFILL_BATCH = os.environ.get("NEMOCHONK_PREFILL_BATCH", "0") != "0"
PREFILL_BATCH_TOKENS = int(os.environ.get("NEMOCHONK_PREFILL_BATCH_TOKENS", "8192"))


def batch_warm_specs(max_tokens: int, max_rows_tokens: int):
    """Row lengths of the batched-row warm-up calls (generator.warm_prefill, PREFILL_BATCH): 3 rows of 21 tokens (a
    pass of 96 padded to 128: the range copies and the zero tail), then per pass bucket Tt >= 4096 within max_tokens
    the fewest equal rows whose padding puts > 15% inner pads in a pass of exactly Tt (model.prefill_rows' MoE
    valid-mask variant). Host-only (no device)."""
    from .model import PREFILL_BUCKETS, prefill_pad

    out = [[21, 21, 21]]
    for Tt in PREFILL_BUCKETS:
        if Tt < 4096 or Tt > max_tokens:
            continue
        pick = None
        for n in range(2, 17):
            for j, Tp in enumerate(PREFILL_BUCKETS):
                lo = PREFILL_BUCKETS[j - 1] + 1 if j else 1
                if n * Tp > Tt or prefill_pad(n * Tp) != Tt or lo > max_rows_tokens:
                    continue
                if n * (Tp - lo) > 0.15 * Tt:
                    pick = [lo] * n
                    break
            if pick:
                break
        if pick:
            out.append(pick)
    return out


def decode_buckets(max_batch):
    got = {int(v) for v in DECODE_BUCKETS.replace(" ", "").split(",") if v} if DECODE_BUCKETS else set()
    return sorted({b for b in got if 1 <= b < max_batch} | {max_batch})


class QB2Sampling(TTSampling):
    """Common top-k/top-p sampler over the four-chip ring (as models/demos/llama31_8b_qb2)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # the per-chip top-32 as one program (sampler_fast.LocalTopK, through TTSampling.local_topk), default since jobs
        # topk32 + draw2; NEMOCHONK_SAMPLER_TOPK=ttnn keeps ttnn.topk; 32 candidates only
        from . import sampler_fast

        if sampler_fast.topk_enabled() and self.max_top_k == 32:
            self.local_topk = sampler_fast.LocalTopK(self.mesh_device)

    def enable_device_grammar(self):
        super().enable_device_grammar()
        # the grammar mask as one sparse in-place program (sampler_fast.GrammarMask), default since job gmask;
        # NEMOCHONK_SAMPLER_GMASK=ttnn keeps TTSampling's ttnn ops
        from . import sampler_fast

        if sampler_fast.enabled() and not isinstance(self.__dict__.get("_apply_grammar_bitmask"),
                                                     sampler_fast.GrammarMask):
            sampler_fast.install(self.mesh_device, self)

    def enable_min_p(self):
        super().enable_min_p()
        # global indices + min_p + bound watch + greedy tie-break as one program (sampler_fast.CandidateStage, through
        # TTSampling.candidate_stage), default since job cand; NEMOCHONK_SAMPLER_CAND=ttnn keeps the ttnn ops.
        # The token is drawn in the same program (no manual_seed + ttnn.sampling), default since jobs draw2 + topk2;
        # NEMOCHONK_SAMPLER_DRAW=ttnn keeps manual_seed + ttnn.sampling
        from . import sampler_fast

        if sampler_fast.cand_enabled() and self.candidate_stage is None:
            self.candidate_stage = sampler_fast.CandidateStage(self.mesh_device, self,
                                                               draws=sampler_fast.draw_enabled())

    def _perform_all_gather(self, tensor, dim, cluster_axis, memory_config, num_links, buffer_key=None):
        return ttnn.experimental.all_gather_async(
            tensor,
            dim=dim,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(),
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(),
            num_links=2 if tuple(self.mesh_device.shape) == (1, 4) else 1,
            topology=ttnn.Topology.Ring if tuple(self.mesh_device.shape) == (1, 4) else ttnn.Topology.Linear,
            memory_config=memory_config,
            chunks_per_sync=1,
            num_workers_per_link=1,
            num_buffers_per_channel=2,
        )

    def _get_force_argmax_all_gather_config(self, cluster_axis):
        ring = tuple(self.mesh_device.shape) == (1, 4)
        return (2, ttnn.Topology.Ring) if ring else (1, ttnn.Topology.Linear)


class NemoGenerator:
    def __init__(self, mesh, *, max_batch: int, max_seq_len: int, block_size: int = 128, layers=None):
        if max_batch > SAMPLE_ROWS:
            raise ValueError("at most 32 decode rows (one sampler tile)")
        self.mesh = mesh
        self.B = max_batch
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.W = math.ceil(max_seq_len / block_size)
        self.tp = mesh.get_num_devices()
        self.vshard = VOCAB // self.tp
        self.model = NemoChonk(mesh, max_slots=max_batch, layers=layers)
        self.stats = Counter()
        self._eager_since_capture = False
        self.tokens = self._dev(torch.zeros(1, 1, 1, SAMPLE_ROWS, dtype=torch.int32), ttnn.uint32)
        self.prefill_tokens = self._dev(torch.zeros(1, 1, 1, SAMPLE_ROWS, dtype=torch.int32), ttnn.uint32)
        self.positions = self._dev(torch.full((max_batch,), -1, dtype=torch.int32), ttnn.int32)
        self.page_table_host = torch.zeros(max_batch, self.W, dtype=torch.int32)
        self.page_table = self._dev(self.page_table_host, ttnn.int32)
        self.h_table = self.page_table_host
        self.h_tokens = torch.zeros(max_batch, dtype=torch.int32)
        self.h_pos = torch.full((max_batch,), -1, dtype=torch.int32)
        self.logits = ttnn.empty((1, 1, SAMPLE_ROWS, self.vshard), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.token_read_view = ttnn.get_device_tensors(self.tokens)[0]
        self.token_read_range = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))
        self.ccl = TT_CCL(mesh)
        args = SimpleNamespace(
            vocab_size=VOCAB, padded_vocab_size=VOCAB, max_batch_size=SAMPLE_ROWS, max_top_k=SAMPLER_CANDIDATES,
            cluster_shape=tuple(mesh.shape), pad_logits_to_power_of_2=True,
            model_config={"SAMPLING_AG_CONFIG": {"allow_force_argmax": False, "num_links": 2,
                                                 "topology": ttnn.Topology.Ring}},
        )
        self.sampler = QB2Sampling(mesh, self.ccl, args)
        # persistent sampler inputs must exist before any trace is captured
        self.sampler.enable_min_p()
        self.grammar_enabled = False
        if DEVICE_GRAMMAR:
            self.sampler.enable_device_grammar()
            self.grammar_enabled = True
        self.buckets = decode_buckets(max_batch)
        self.bucket = self.buckets[-1]  # bucket of the next decode step (refresh_inputs)
        self.steps = {}  # bucket -> DecodeStep, built in allocate_caches
        self.step = None  # the largest bucket's DecodeStep
        self.model_traces = {}  # bucket -> model trace id
        self.model_trace = None  # the current bucket's (None: not captured)
        self.sample_trace = None
        self.sample_trace_grammar = None
        self._caches_sig = None

    # ------------------------------------------------------------------ helpers
    def _dev(self, value, dtype):
        return ttnn.from_torch(value.contiguous(), dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))

    def _copy(self, value, target, counter):
        host = ttnn.from_torch(value.contiguous(), dtype=target.dtype, layout=target.layout,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        ttnn.copy_host_to_device_tensor(host, target)
        self.stats[counter] += 1

    def _read0(self, t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

    @contextmanager
    def _no_cache_misses(self):
        self.mesh.set_program_cache_misses_allowed(False)
        try:
            yield
        finally:
            self.mesh.set_program_cache_misses_allowed(True)

    # ------------------------------------------------------------------ caches
    def allocate_caches(self, num_kv_blocks: int):
        self.release_traces()
        caches = self.model.allocate_caches(num_kv_blocks, self.block_size)
        if INTERIM:
            self.step = None  # interim serving-path test vehicle: decode by 1-token prefill rows (not traced)
        else:
            from .decode import DecodeStep  # fused block programs (tt/fused + stage roles)

            # one step per bucket over the same inputs (tokens / positions / page table / logits of max_batch rows:
            # a bucket-b step reads rows < b); residents of all buckets side by side (L1 contract checked per build)
            self.steps = {b: DecodeStep(self.mesh, self.model, caches, b, page_table_width=self.W)
                          for b in reversed(self.buckets)}
            self.step = self.steps[self.B]
        return caches

    def warm_prefill(self, max_tokens: int, num_kv_blocks: int):
        """Compile every prefill bucket up to max_tokens (model.PREFILL_BUCKETS) at start 0, into the dummy GDP slot
        and the first KV blocks (no request holds them yet). Returns {bucket: seconds}."""
        from .model import PREFILL_BUCKETS, RT_LAST

        self._eager_since_capture = True
        done = {}

        def run(ids, start, pt):
            # RT_LAST: the last-token read and logits_rows are shape-stable, so they are warmed too (and the persistent
            # zero rows exist before the decode capture)
            h = self.model.prefill_row(ids, start, self.model.dummy_slot, pt, want_hidden=RT_LAST)
            if h is not None:
                self.model.logits_rows({0: h}, SAMPLE_ROWS, out=self.logits)

        for b in PREFILL_BUCKETS:
            if b > max_tokens or b > num_kv_blocks * self.block_size:
                break
            t = time.perf_counter()
            ids = torch.full((b,), 1000, dtype=torch.int64)
            pt = torch.arange(0, math.ceil(b / self.block_size), dtype=torch.int32)
            run(ids, 0, pt)
            ttnn.synchronize_device(self.mesh)
            done[b] = round(time.perf_counter() - t, 2)
            print(f"[nemochonk] warm prefill bucket {b}: {done[b]} s", flush=True)  # progress for the job watchdog
        # continuations (start > 0: prefix-cache hits, chunked prompts) take other GDP/MoE/MQA program shapes: one per
        # bucket at start = one block, same dummy slot and blocks
        bs = self.block_size
        for b in PREFILL_BUCKETS:
            if b > max_tokens or bs + b > num_kv_blocks * bs:
                break
            t = time.perf_counter()
            ids = torch.full((bs + b,), 1000, dtype=torch.int64)
            pt = torch.arange(0, math.ceil((bs + b) / bs), dtype=torch.int32)
            run(ids, bs, pt)
            ttnn.synchronize_device(self.mesh)
            done[f"{bs}+{b}"] = round(time.perf_counter() - t, 2)
            print(f"[nemochonk] warm prefill continuation {bs}+{b}: {done[f'{bs}+{b}']} s", flush=True)
        if PREFILL_BATCH:
            # batched rows: the programs only a batched pass runs (model.RT_SLICE's range copies and zero tail, the
            # MoE valid-mask variant of each pass bucket >= 4096 with > 15% inner pads); the token-wise and per-row
            # mixer shapes are the single-row buckets above. Every row into the dummy GDP slot and the first blocks.
            for spec in batch_warm_specs(min(max_tokens, PREFILL_BATCH_TOKENS), num_kv_blocks * self.block_size):
                t = time.perf_counter()
                rws = [(torch.full((n,), 1000, dtype=torch.int64), 0, self.model.dummy_slot,
                        torch.arange(0, math.ceil(n / self.block_size), dtype=torch.int32), i == 0) for i, n in
                       enumerate(spec)]
                hs = self.model.prefill_rows(rws)
                if RT_LAST and hs[0] is not None:
                    self.model.logits_rows({0: hs[0]}, SAMPLE_ROWS, out=self.logits)
                ttnn.synchronize_device(self.mesh)
                key = "batch " + "+".join(str(n) for n in spec)
                done[key] = round(time.perf_counter() - t, 2)
                print(f"[nemochonk] warm prefill {key}: {done[key]} s", flush=True)
        if os.environ.get("NEMOCHONK_PREFILL_P0_BUCKETS", "1") != "0":
            # the MQA shape-stable path's start-dependent programs (every chunk bucket x key bucket x alignment),
            # shared by all MQA layers; warmed on one layer with a scratch cache
            from .mqa.prefill import warm_p0_shapes

            i = next(i for i, b in enumerate(self.model.blocks) if b.mixer == "mqa")
            lens = [b for b in PREFILL_BUCKETS if b <= max_tokens]
            cap = min(self.max_seq_len, int(os.environ.get("NEMOCHONK_WARM_P0_MAX", "65536")))  # beyond: compiled lazily
            r = warm_p0_shapes(self.model.mixer_w[i], self.mesh, lens, cap)
            done["p0_shapes"] = r
        self.stats["prefill_warm_buckets"] = len(done)
        return done

    # ------------------------------------------------------------------ inputs
    def refresh_page_table(self, table):
        table = torch.as_tensor(table, dtype=torch.int32)
        padded = torch.zeros(self.B, self.W, dtype=torch.int32)
        padded[: table.shape[0], : table.shape[1]] = table[:, : self.W]
        if not torch.equal(padded, self.page_table_host):
            self._copy(padded, self.page_table, "page_table_refreshes")
            self.page_table_host = padded
        self.h_table = self.page_table_host

    def refresh_inputs(self, tokens, positions, page_table=None):
        ids = torch.as_tensor(tokens, dtype=torch.int32).reshape(-1)
        pos = torch.as_tensor(positions, dtype=torch.int32).reshape(-1)
        v = torch.zeros(1, 1, 1, SAMPLE_ROWS, dtype=torch.int32)
        v.flatten()[: len(ids)] = ids
        p = torch.full((self.B,), -1, dtype=torch.int32)
        p[: len(pos)] = pos
        if ((p < -1) | (p >= self.max_seq_len)).any():
            raise ValueError("decode position outside the supported context")
        self._copy(v, self.tokens, "token_refreshes")
        self._copy(p, self.positions, "position_refreshes")
        self.h_tokens, self.h_pos = v.flatten()[: self.B].clone(), p.clone()
        act = (p >= 0).nonzero()
        need = int(act.max()) + 1 if act.numel() else 1
        self.bucket = next(b for b in self.buckets if b >= need)
        self.model_trace = self.model_traces.get(self.bucket)
        if page_table is not None:
            self.refresh_page_table(page_table)

    def set_sampling(self, *, top_k, top_p, temperature, seed=None, seed_positions=0, min_p=None, min_p_watch=None):
        def rows(value, dtype, fill):
            t = torch.as_tensor(value if value is not None else fill, dtype=dtype).flatten()
            if t.numel() == 1:
                return t.repeat(SAMPLE_ROWS)
            return torch.nn.functional.pad(t, (0, SAMPLE_ROWS - t.numel()), value=t[0].item())

        k = rows(top_k, torch.int64, 1)
        p = rows(top_p, torch.float32, 1.0)
        temp = rows(temperature, torch.float32, 1.0)
        bound = self.sampler.max_top_k  # unset top_k (vocab size, or < 1) -> every candidate the sampler keeps
        k = torch.where(k < 1, bound, k).clamp(max=bound)
        k = torch.where(temp == 0, 1, k)
        # top_p >= 1 means no nucleus cut (vLLM). ttnn.sampling cuts at "cumulative bf16 probability > p", and the bf16
        # probabilities can sum past 1.0 before the k-th candidate, which then is never drawn (diag_sampler_rng): send 2.0
        p = torch.where(p >= 1.0, 2.0, p)
        p = torch.where(temp == 0, 0.0, p)
        temp = torch.where(temp == 0, 1.0, temp)
        mp = rows(min_p, torch.float32, 0.0)
        watch = None
        if min_p_watch is not None:  # rows past the batch are padding: never watched (rows() would repeat row 0)
            w = torch.as_tensor(min_p_watch, dtype=torch.float32).flatten()[:SAMPLE_ROWS]
            watch = torch.nn.functional.pad(w, (0, SAMPLE_ROWS - w.numel()), value=0.0)
        self.sampler.reset_params(k=k, p=p, temp=temp.reciprocal(), min_p=mp, min_p_watch=watch)
        if seed is not None:
            modulus = (1 << 31) - self.max_seq_len - 1
            seeds = rows(seed, torch.int64, 0).remainder(modulus)
            seeds += rows(seed_positions, torch.int64, 0).clamp_min(0)
            self._copy(seeds.to(torch.int32), self.sampler.seeds_tt_tensor, "seed_refreshes")

    # ------------------------------------------------------------------ prefill
    def prefill(self, tokens, starts, ends, slots, page_table, want_logits):
        """Rows at absolute positions; writes last-position logits of rows with want_logits into self.logits
        (row = slot). Returns the list of slots that produced logits."""
        self._eager_since_capture = True
        self.release_traces_if_needed()
        rows = {}
        if PREFILL_BATCH and len(slots) > 1 and len(set(int(s) for s in slots)) == len(slots):
            # batched rows (opt-in): groups of at most PREFILL_BATCH_TOKENS padded tokens, one pass each
            from .model import prefill_pad

            group, size = [], 0
            groups = []
            for i, slot in enumerate(slots):
                n = prefill_pad(int(ends[i]) - int(starts[i]))
                if group and size + n > PREFILL_BATCH_TOKENS:
                    groups.append(group)
                    group, size = [], 0
                group.append(i)
                size += n
            groups.append(group)
            for grp in groups:
                spec = [(torch.as_tensor(tokens[i, : ends[i]]), int(starts[i]), int(slots[i]),
                         torch.as_tensor(page_table[i]), bool(want_logits[i])) for i in grp]
                hs = self.model.prefill_rows(spec) if len(grp) > 1 else [
                    self.model.prefill_row(*spec[0][:4], want_hidden=spec[0][4])]
                for i, h in zip(grp, hs):
                    if want_logits[i]:
                        rows[int(slots[i])] = h
            self.stats["prefill_batched_calls"] += 1
        else:
            for i, slot in enumerate(slots):
                ids = torch.as_tensor(tokens[i, : ends[i]])
                h = self.model.prefill_row(ids, int(starts[i]), int(slot), torch.as_tensor(page_table[i]),
                                           want_hidden=bool(want_logits[i]))
                if want_logits[i]:
                    rows[int(slot)] = h
        if rows:
            self.model.logits_rows(rows, SAMPLE_ROWS, out=self.logits)
        self.stats["prefill_calls"] += 1
        return sorted(rows)

    def update_grammar(self, bitmask, slots=None):
        """Stage a vLLM packed grammar mask ([rows, ceil(V/32)] int32, -1 = all allowed) for the next grammar-on
        sample. Row i of `bitmask` goes to sampler row slots[i] (default: row i); every other row is all-allowed.
        Validates (shape, dtype, no empty row) before touching device state."""
        if not self.grammar_enabled:
            raise RuntimeError("device grammar is disabled (NEMOCHONK_DEVICE_GRAMMAR=0)")
        bitmask = torch.as_tensor(bitmask)
        if slots is not None:
            full = torch.full((SAMPLE_ROWS, bitmask.shape[1]), -1, dtype=torch.int32)
            for i, s in enumerate(slots):
                full[int(s)] = bitmask[i]
            bitmask = full
        self.sampler.validate_grammar_bitmask(bitmask)
        self.sampler.update_grammar_bitmask(bitmask)
        self.stats["grammar_mask_uploads"] += 1

    def sample_prefill(self, slots, grammar=False):
        """Device sampling of self.logits (rows = slots) into a separate token buffer (decode tokens untouched).
        grammar=True applies the mask staged with update_grammar."""
        self.sampler(self.logits, tt_out_tok=self.prefill_tokens, apply_grammar=grammar)
        ids = self._read0(self.prefill_tokens).flatten().to(torch.int64)
        return ids[list(slots)]

    def read_logits_rows(self, rows):
        full = torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(self.logits)], dim=-1)
        self.stats["full_logits_readbacks"] += 1
        return full.reshape(SAMPLE_ROWS, VOCAB)[list(rows)]

    # ------------------------------------------------------------------ decode
    def _model_step(self, bucket=None):
        self.steps[bucket or self.bucket](self.tokens, self.positions, self.page_table, self.logits)
        ttnn.plus_one(self.positions, skip_negative_entries=True)

    def _capture_models(self):
        for b in self.buckets:
            self.model_traces[b] = self._capture(lambda b=b: self._model_step(b))
        self.model_trace = self.model_traces[self.bucket]

    def _sample_step(self, grammar=False):
        self.sampler(self.logits, tt_out_tok=self.tokens, apply_grammar=grammar)
        ttnn.plus_one(self.sampler.seeds_tt_tensor)

    def _sample_step_grammar(self):
        self._sample_step(grammar=True)

    def _capture(self, fn):
        with self._no_cache_misses():
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                fn()
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
        return tid

    def prepare_traces(self):
        if INTERIM or self.model_traces:
            return
        if self.step is None:
            raise RuntimeError("allocate_caches first")
        # compile with every slot inactive (no state touched), then restore the small state and capture
        saved = [self._read0(t).clone() for t in (self.tokens, self.positions, self.sampler.seeds_tt_tensor)]
        self._copy(torch.full((self.B,), -1, dtype=torch.int32), self.positions, "warmup")
        saved_logits = ttnn.clone(self.logits)
        for b in self.buckets:
            self._model_step(b)
        self._sample_step()
        if self.grammar_enabled:
            self._sample_step_grammar()  # compile the grammar-on variant (staged mask: all-allowed unless updated)
        ttnn.synchronize_device(self.mesh)
        for host, t in zip(saved, (self.tokens, self.positions, self.sampler.seeds_tt_tensor)):
            self._copy(host, t, "warmup_restore")
        self._capture_models()
        self.sample_trace = self._capture(self._sample_step)
        if self.grammar_enabled:
            self.sample_trace_grammar = self._capture(self._sample_step_grammar)
        ttnn.copy(saved_logits, self.logits)
        ttnn.deallocate(saved_logits)
        self.stats["trace_captures"] += 1

    def _traces(self):
        return [t for t in (*self.model_traces.values(), self.sample_trace, self.sample_trace_grammar)
                if t is not None]

    def _traces_unsafe(self):
        if not TRACKING:
            return self._eager_since_capture
        if not any(get_unsafe_tracked_ids(self.mesh, t) for t in self._traces()):
            return False
        gc.collect()  # tensors kept only by reference cycles
        return any(get_unsafe_tracked_ids(self.mesh, t) for t in self._traces())

    def ensure_traces(self):
        """Capture on first use; re-capture when a buffer allocated after the capture is still alive (see TRACKING)."""
        if INTERIM:
            return
        if not self.model_traces:
            self.prepare_traces()
        elif self._traces_unsafe():
            t = time.perf_counter()
            grammar = self.sample_trace_grammar is not None
            self.release_traces()
            self._capture_models()
            self.sample_trace = self._capture(self._sample_step)
            if grammar:
                self.sample_trace_grammar = self._capture(self._sample_step_grammar)
            self.stats["trace_recaptures"] += 1
            self.stats["trace_recapture_ms"] += int(1000 * (time.perf_counter() - t))
        self._eager_since_capture = False

    def release_traces_if_needed(self):
        """Prefill runs eager ttnn ops that may allocate: traces stay valid only if nothing they own moves.
        Traces own no allocations here (all persistent), so they are kept."""

    def release_traces(self):
        for tid in self.model_traces.values():
            ttnn.release_trace(self.mesh, tid)
        self.model_traces = {}
        self.model_trace = None
        for name in ("sample_trace", "sample_trace_grammar"):
            tid = getattr(self, name)
            if tid is not None:
                ttnn.release_trace(self.mesh, tid)
                setattr(self, name, None)

    def _forward_interim(self):
        """Serving-path test vehicle only (NEMOCHONK_INTERIM_DECODE=1): each active row runs a 1-token prefill at its
        position (ttnn-op path, ~0.13 s per row). Not the product decode; not traced."""
        rows = {}
        for i in range(self.B):
            pos = int(self.h_pos[i])
            if pos < 0:
                continue
            ids = torch.zeros(pos + 1, dtype=torch.int64)
            ids[pos] = int(self.h_tokens[i])
            rows[i] = self.model.prefill_row(ids, pos, i, self.h_table[i])
        if rows:
            self.model.logits_rows(rows, SAMPLE_ROWS, out=self.logits)
        self.stats["decode_steps"] += 1
        active = self.h_pos >= 0
        self.h_pos = torch.where(active, self.h_pos + 1, self.h_pos)
        self._copy(self.h_pos, self.positions, "interim_positions")

    def forward_decode(self):
        """Model step only: logits of every slot land in self.logits (device); nothing is sampled."""
        if INTERIM:
            return self._forward_interim()
        self.ensure_traces()
        ttnn.execute_trace(self.mesh, self.model_traces[self.bucket], cq_id=0, blocking=False)
        self.stats["decode_steps"] += 1
        self.stats[f"decode_steps_b{self.bucket}"] += 1

    def sample_decode(self, *, grammar: bool = False):
        """Sampler step on self.logits -> self.tokens (the next decode input) and seed advance. grammar=True applies
        the mask staged with update_grammar (separate trace)."""
        if grammar and not self.grammar_enabled:
            raise RuntimeError("device grammar is disabled")
        if INTERIM:
            self._sample_step(grammar=grammar)
            self.h_tokens = self._read0(self.tokens).flatten()[: self.B].clone()
        else:
            self.ensure_traces()
            trace = self.sample_trace_grammar if grammar else self.sample_trace
            ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
        self.stats["device_sampled_steps"] += 1
        if grammar:
            self.stats["device_grammar_steps"] += 1
        return self.tokens

    def decode(self, *, sample: bool):
        self.forward_decode()
        if sample:
            return self.sample_decode(grammar=False)
        self.stats["host_sampled_steps"] += 1
        return self.logits

    def read_output(self, output, async_read=False):
        src = self.token_read_view if output is self.tokens else output
        host = ttnn.from_device(src, blocking=not async_read)
        if async_read:
            rng = self.token_read_range if output is self.tokens else None
            return host, [ttnn.record_event(self.mesh, 0, device_range=rng)]
        return host

    def output_to_host(self, output, is_tokens=True):
        if is_tokens:
            t = output if isinstance(output, torch.Tensor) else ttnn.to_torch(
                output if output.storage_type() != ttnn.StorageType.DEVICE else ttnn.get_device_tensors(output)[0])
            return t.flatten()[: self.B].to(torch.int64)
        if not isinstance(output, torch.Tensor) and output.storage_type() == ttnn.StorageType.DEVICE:
            return self.read_logits_rows(range(self.B))
        parts = ttnn.get_device_tensors(output) if not isinstance(output, torch.Tensor) else [output]
        full = torch.cat([ttnn.to_torch(t).float() for t in parts], dim=-1)
        return full.reshape(SAMPLE_ROWS, VOCAB)[: self.B]

    # ------------------------------------------------------------------ slot-owned state
    def remap_slots(self, remap):
        """vLLM slot_remap: new slot i takes old slot remap[i]'s state (GDP state; sampler seeds/params are reloaded
        by the plugin on layout changes)."""
        self._eager_since_capture = True
        self.model.remap_slots([int(x) for x in remap])
        self.stats["slot_remaps"] += 1

    def move_slots(self, moves):
        self._eager_since_capture = True
        self.model.move_slots({int(k): int(v) for k, v in moves.items()})

    # ------------------------------------------------------------------ standalone use (tests, demo)
    def generate(self, prompt, max_new, *, page_table_row, slot=0, greedy=True):
        """Single-sequence generation for tests: prefill, then traced decode with device sampling (greedy)."""
        n = len(prompt)
        self.set_sampling(top_k=1, top_p=0.0, temperature=0.0, seed=0)
        t0 = time.perf_counter()
        tok = torch.tensor([prompt])
        pt = torch.as_tensor(page_table_row).reshape(1, -1)
        self.prefill(tok, [0], [n], [slot], pt, [True])
        first = int(self.sample_prefill([slot])[0])
        ttft = time.perf_counter() - t0
        out = [first]
        ids = torch.zeros(self.B, dtype=torch.int32)
        ids[slot] = first
        pos = torch.full((self.B,), -1, dtype=torch.int32)
        pos[slot] = n
        table = torch.zeros(self.B, pt.shape[1], dtype=torch.int32)
        table[slot] = pt[0]
        self.refresh_inputs(ids, pos, table)
        t1 = time.perf_counter()
        for _ in range(max_new - 1):
            self.decode(sample=True)
            out.append(int(self._read0(self.tokens).flatten()[slot]))
        dt = time.perf_counter() - t1
        return out, {"ttft_s": ttft, "decode_ms_per_step": 1000 * dt / max(1, max_new - 1)}
