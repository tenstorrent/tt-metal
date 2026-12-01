# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""vLLM adapter for the resident Qwen3.6 / 3.8-27B serving several users at once (rows mode).

The device side is a rows-mode ResidentModel (launches of ROWS independent users, paged KV pool, one trace per
launch) and the pipeline-parallel prefill; the contract is .omc/research/resident-multiuser-api.md. This module
holds the host bookkeeping the vLLM plugin's contract (docs/DECODE_RELOAD_CONTRACT.md) asks of a stateful model:

- Resident slots. A request lives in one resident slot (launch slot // ROWS, row slot % ROWS) from its prefill to
  its release; the device never moves state. The plugin addresses requests by its own state slots and permutes them
  (slot_remap); SlotMap keeps vLLM slot -> resident slot on the host and applies each remap there exactly once.
  A new request takes the lowest launch with a free row, and within it the first free row in the model's
  row_order() (rows on different GDN head cores run in parallel: [0, 4, 1, 5, 2, 6, 3, 7] at two head groups), so
  8 users or fewer replay one launch.
- Prefill into a slot: the PP prefill of all prompt tokens but the last, the handoff into the slot (GDN state,
  conv history row, KV into the request's block-table pages), then one masked first-token launch (only the new row
  active; preserve set when the launch has live neighbours) whose logits are the prefill's output.
- Chunked prefill (the plugin's TT chunk core with tt_prefill_chunk_tokens and tt_prefill_exclusive_chunks): the
  PP pipeline keeps one prompt's state across calls; every call feeds whole PP chunks, the final call drains the
  pipeline, hands off and runs the first-token launch. Decode steps of the live users run between the calls. Every
  call of a sequence, split or whole, runs the PP chunk the sequence's whole length picks (prefill_total_lens from
  the chunk core): a split prompt computes exactly what it would whole, whatever the other users were doing.
- Decode: on reload_inputs the host writes every replayed launch's token state (all live rows of a launch active:
  without preserve a launch rewrites every row's conv history, so a live row that sits out needs preserve) and the
  page tables; reload_page_table rewrites only the page tables; otherwise the launches replay on the token states
  the hubs fed (device sampling). Host sampling reads the launches' logits; device sampling reads each launch's
  per-row (token, position, valid) words.

RowsEngine binds this to ResidentModel / PPPrefill; tests/test_vllm_rows_fake.py drives the same adapter on CPU
with a fake model and prefill that check slots, block tables, conv-history preservation and outputs.
"""
import json
import math
import os
import time

import torch
from loguru import logger

ROWS = 8  # users per launch by default: one 8-row group (a build with row groups: 8 * groups, ResidentModel groups=)
# RESIDENT_SCHED_TRACE=<file>: one JSON line per prefill_forward call (wall times of each row's PP + handoff and of
# the first-token launches; the PP calls end in a device sync, so host time is device time) for the scheduling analysis
SCHED_TRACE = os.environ.get("RESIDENT_SCHED_TRACE")
# 0: one first-token launch per prompt (A/B) instead of one per launch for every prompt a step hands off
FIRST_TOKEN_BATCH = os.environ.get("RESIDENT_FIRST_TOKEN_BATCH", "1") == "1"
# 0: one PP pass per whole prompt (A/B) even where the PP prefill streams several through one pass (run_batch)
PP_BATCH = os.environ.get("RESIDENT_PP_BATCH", "1") == "1"
# Strata S1 option C: host memory (GB) for the whole prompts' prefix cache (RowsEngine._prefill_cached); 0 = off
PREFIX_CACHE_GB = float(os.environ.get("RESIDENT_PREFIX_CACHE_GB", "0"))
# (the least a new boundary must extend a hit by to be stored on the way: storing stops the prefill there for a
# handoff, a snapshot and a reload, ~0.3 s at 14K — not worth it for a chat turn's few hundred tokens)
PREFIX_CACHE_STEP = int(os.environ.get("RESIDENT_PREFIX_CACHE_STEP", "4096"))
# (Strata (나)) a cache miss of at least this many tokens is prefilled alone through the cache, storing its boundary,
# also when other misses arrive in its step (those go through one batched PP pass and store nothing): a burst of long
# first turns — sessions starting together — would otherwise leave their next turns nothing to hit (0: never). Four
# unique prompts one by one through the cache vs batched (tests/batch_vs_alone.py, 2026-11-28): 32K wall 1.27x, median
# ready 0.79x; 16K 1.46x / 0.91x; 8K 1.75x / 1.10x (a store costs ~0.5-0.8 s: the snapshot, the reload, a pipeline fill)
PREFIX_ALONE = int(os.environ.get("RESIDENT_PREFIX_ALONE", "32768"))
# (다-1) a cached prefix's resumed prefill (load_prefix + run_from: a fresh pipeline) runs at the PP chunk fastest for
# its own tokens and context (PPPrefill.pick_resume_chunk), not the whole prompt's: a chat turn's hit resumes a few
# hundred tokens past a 12K prefix, one 1,024 chunk through the 4 stages ~380 ms vs ~200 at 256 (est.). Changes the
# resumed tokens' rounding only (near ties; the hit already differs from an uncached prefill there). 0: the whole
# prompt's chunk (A/B)
RESUME_CHUNK = os.environ.get("RESIDENT_RESUME_CHUNK", "1") == "1"
# (M1) a prompt that misses the cache stores its last boundary H without stopping there: one pass to the end in which
# each chip's GDN states and conv carries are copied as it finishes the chunk ending at H (PPPrefill capture_at), then
# that state is handed into the slot and snapshotted, the final handoff follows, and the entry is built from the
# snapshot and the pool's KV below H (model.entry_from) — no drain at H, no reload (load_prefix), no second pipeline
# fill; the prompt's own tokens past H attend to its prefill's KV as an uncached prefill does. Needs the PP's capture
# buffers (RESIDENT_PREFIX_CAPTURE, default on). 0: the drain + store + reload of before (A/B)
STORE_CAPTURE = os.environ.get("RESIDENT_STORE_CAPTURE", "1") == "1"
# (다-3) host copies left until after the prompt's first token: a captured boundary's entry (the pool's KV below H to
# host, ~55 ms at 12K tokens, ~110 at 32K, + its drafter taps) and the prompt's window taps (on_taps, ~20-35 ms) are
# queued and built at a later engine call (flush_stores: at the start of the next prefill / propose / preemption /
# release, and before any PP pass — PPPrefill.on_reset: the tap ring and the request's KV pages are as the prefill
# left them until then; a decode step's dispatch runs what was queued before the previous one, as the first token
# leaves only after the next dispatch returns). 0: built at once (A/B)
DEFER_HOST = os.environ.get("RESIDENT_DEFER_HOST", "1") == "1"
# (다-3) a hit's load_prefix takes the conv history row from the host snapshot just restored (its "hist", the compact
# pages a gather from the slot reads back) instead of gathering it from the device (~8 ms). 0: gathered (A/B)
HIST_FROM_SNAP = os.environ.get("RESIDENT_HIST_FROM_SNAP", "1") == "1"
# (다-3) logits reads (a first token, a host-sampled step) take only the rows asked for from each launch's logits,
# before the host's vocab gather (model.logits rows): the same values, ~20 ms less host time a read. 0: whole launches
LOGITS_ROWS = os.environ.get("RESIDENT_LOGITS_ROWS", "1") == "1"
# Strata S3 (GB of host memory; 0 = off): a request vLLM preempts keeps its decode state in host memory
# (prefix_cache.SwapStore) and its resume restores it instead of prefilling prompt + output again (needs the plugin's
# preempt_request hook, vllm-tt-plugin 0c319a7 / c0ec046)
SWAP_GB = float(os.environ.get("RESIDENT_SWAP_GB", "0"))
# Strata (나) (GB; 0 = off): one host-RAM budget over the prefix cache and the swap store together (prefix_cache.HostTier:
# KV pieces they share counted once, prefix entries given up first); with it, RESIDENT_PREFIX_CACHE_GB / RESIDENT_SWAP_GB
# only turn their store on (> 0) or off: each store's budget is this one (a larger host raises one setting)
HOST_GB = float(os.environ.get("RESIDENT_HOST_GB", "0"))
# Strata S4-1 (needs the prefix cache; default off): a finished request leaves a prefix-cache entry through its answer
# — at the last ANSWER_BLOCK boundary it decoded past (its recurrent state snapshotted to host as it crossed it, the
# KV read from the pool at the finish) — so a conversation's next turn, whose prompt carries the answer back, restores
# through it and prefills only the rest instead of the previous answer too
ANSWER_CACHE = os.environ.get("RESIDENT_ANSWER_CACHE", "0") == "1"
ANSWER_BLOCK = 1024  # (= the prefix cache's block: hits resume the PP prefill there)
# (the most KV positions an entry reads from the pool at a finish — past its parent entry's — a bound on the finish's
# stall: 65,536 positions ~0.3 GB of host copies)
ANSWER_MAX_KV = int(os.environ.get("RESIDENT_ANSWER_MAX_KV", "65536"))
# (boundary states only while at most this many users are live: each costs ~40 ms of host copies (the GDN states, fp32),
# which at 32 users decoding together cost c32 128/1024 2.8% of its throughput, 2026-11-27; the chat / speculation
# regime is <= 8 users. A boundary skipped leaves the request's entry at its last boundary taken, if any)
ANSWER_MAX_LIVE = int(os.environ.get("RESIDENT_ANSWER_MAX_LIVE", "8"))
# Strata (나): host entries share KV pieces (RESIDENT_HOST_SHARE, default off) — a prefix-cache entry stored past the
# entry its slot was restored from, and a preempted user's swap entry, take that entry's KV pieces as they are and read
# only the positions past it from the pool (a long session's next entry and a long user's swap-out copy the new
# positions instead of all of them); each store counts a piece shared by several of its entries once
HOST_SHARE = os.environ.get("RESIDENT_HOST_SHARE", "0") == "1"


def release_host_memory():
    """(Strata (나)) give the C allocator's freed memory back to the OS (glibc malloc_trim): building the engines frees
    ~9.5 GB of temporaries that malloc keeps otherwise (the batch engine 11.3 -> 1.9 GB RSS, tests/host_rss.py,
    2026-11-28); a no-op where libc has no malloc_trim"""
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _kv_shared(host):
    """(Strata (나)) a host snapshot's KV pieces as a store's shared parts [(piece, bytes)] — none without HOST_SHARE
    (every entry then counts all its bytes, as before)"""
    if not HOST_SHARE:
        return []
    return [(hk, _host_bytes({"k": hk, "v": hv})) for _, _, hk, hv in host.get("kv_host", ())]


def _host_bytes(snap):
    """bytes of a snapshot_to_host result's tensors, every chip's shard: a mesh tensor's volume() is one shard's (the
    host tier's budget counted a quarter of its bytes on the 4-chip mesh until 2026-11-23)"""
    total = 0
    for k, v in snap.items():
        if k == "n_tokens":
            continue
        if k == "kv_host":  # (the KV pieces: (first tile, tiles, K piece, V piece))
            total += sum(_host_bytes({"k": hk, "v": hv}) for _, _, hk, hv in v)
            continue
        if not hasattr(v, "volume"):  # (a fake's entries count 1)
            total += 1
            continue
        try:
            import ttnn

            shards = ttnn.get_device_tensors(v)
        except Exception:
            shards = [v]
        total += sum(int(t.volume() * t.element_size()) for t in shards)
    return total


BLOCK = 64  # KV block (positions): the engine's page
# (prefix caching, S1: vLLM's hybrid KV cache gives the attention group blocks of PAGES_PER_BLOCK engine pages — 13 for
# Qwen3.8, 832 tokens; its block b is engine pages b * PAGES_PER_BLOCK .. + PAGES_PER_BLOCK - 1. 1 = vLLM's block is the
# engine page)
PAGES_PER_BLOCK = int(os.environ.get("RESIDENT_PAGES_PER_BLOCK", "1"))


def expand_blocks(row, pages_per_block):
    """a vLLM block-table row as engine pages: block b -> pages b * k .. b * k + k - 1 (k = pages_per_block)"""
    if pages_per_block == 1:
        return list(row)
    return [int(b) * pages_per_block + j for b in row for j in range(pages_per_block)]


CHUNK_UNIT = 1024  # the PP prefill's largest chunk: a split prompt resumes only at its multiples


def plugin_has_chunk_core():
    """whether the vllm-tt-plugin this process runs has the TT chunk core (branch resident-mu): it keeps one user's
    prompts whole and splits only at the model's unit. A plugin without it acts on supports_chunked_prefill with plain
    token-budget chunking (8192 / 2048-token chunks even at max_num_seqs 1), which the PP prefill cannot resume."""
    try:
        from vllm_tt_plugin import config
    except Exception:
        return False
    return hasattr(config, "get_tt_prefill_chunk_unit")


def resident_capabilities(top_k=32, chunk_core=None):
    """the resident vLLM class's model_capabilities, resolved once against the running plugin: the chunk keys only
    where the plugin has the chunk core, so max_num_seqs 1 resolves as before on any plugin (chunking off, the whole
    prompt in one step) and several users get aligned, exclusive chunks where the plugin can give them"""
    caps = {
        "supports_prefix_caching": False,
        "supports_async_decode": True,
        # the hub samples from the top top_k logits; anything else samples on the host from the logits
        "supports_sample_on_device": True,
        "max_device_top_k": top_k,
        "supports_device_penalties": False,
    }
    if plugin_has_chunk_core() if chunk_core is None else chunk_core:
        caps.update(
            {
                "supports_chunked_prefill": True,
                "tt_prefill_chunk_tokens": CHUNK_UNIT,
                "tt_prefill_exclusive_chunks": True,
            }
        )
    return caps


class DecodeHandle:
    """what decode_forward returns when it does not read: the step's rows and their slots, nothing read yet. A plain
    class, not a tuple: the plugin takes a tuple of tensors for host output and skips the model's processing"""

    def __init__(self, device, rows, row_slot, n):
        self.device, self.rows, self.row_slot, self.n = device, rows, row_slot, n


class DecodeRead:
    """read_decode_output's host-side result: the rows and the engine's read (logits, or the out words' reads)"""

    def __init__(self, device, rows, n, read):
        self.device, self.rows, self.n, self.read = device, rows, n, read


class SlotMap:
    """vLLM state slot -> resident slot, and the free resident slots.

    The plugin's remap is a gather: remap[i] = j means vLLM slot i now holds what vLLM slot j held. Applied to this
    map only (resident state never moves): the new map sends i to the resident slot j was mapped to."""

    def __init__(self, n_slots, row_order=None, rows=ROWS):
        self.n, self.rows = n_slots, rows  # rows: users per launch
        self.res_of = {}
        self.free = set(range(n_slots))
        self.set_row_order(row_order or list(range(rows)))

    def set_row_order(self, row_order):
        """the order a launch's rows fill (contract section 2): every launch's rows in row_order, launch by launch"""
        row_order = [int(u) for u in row_order]
        if sorted(row_order) != list(range(self.rows)):
            raise RuntimeError(f"row order {row_order} is not a permutation of the {self.rows} rows")
        self.order = [k * self.rows + u for k in range(self.n // self.rows) for u in row_order]

    def assign(self, vslot):
        """a fresh resident slot for a request prefilled into vLLM slot vslot: the lowest launch with a free row,
        its first free row in the row order"""
        old = self.res_of.pop(vslot, None)
        if old is not None:
            # the plugin hands a prefill only slots no live request holds: a mapping left here is a dead owner the
            # plugin released without telling us (or a resumed request); its resident slot is free again
            self.free.add(old)
        if not self.free:
            raise RuntimeError(f"no free resident slot for vLLM slot {vslot}: map {self.res_of}")
        r = next(s for s in self.order if s in self.free)
        self.free.remove(r)
        self.res_of[vslot] = r
        return r

    def release(self, vslot):
        r = self.res_of.pop(vslot, None)
        if r is not None:
            self.free.add(r)
        return r

    def remapped(self, remap):
        """the map after the gather remap (a full permutation of the vLLM slots)"""
        remap = [int(j) for j in remap]
        if sorted(remap) != list(range(len(remap))):
            raise RuntimeError(f"slot_remap is not a permutation: {remap}")
        return {i: self.res_of[j] for i, j in enumerate(remap) if j in self.res_of}


class ResidentRowsAdapter:
    """The plugin-facing multi-user model (decode_input_update_contract 1). `engine` provides the device calls (see
    RowsEngine); `emb` is not needed here: token states are built by the engine from token ids."""

    decode_input_update_contract = 1

    def __init__(self, engine, vocab, max_seq_len, max_batch, chunk_unit, mrope=False, rows=ROWS):
        self.engine, self.vocab, self.max_seq_len, self.mrope = engine, vocab, max_seq_len, mrope
        self.launch_rows = rows  # users per launch (8 * row groups)
        self.n_slots = -(-max_batch // rows) * rows
        self.slots = SlotMap(self.n_slots, rows=rows)
        self._row_order = None  # the engine's, at the first prefill (the serving class builds the engine late)
        self.chunk = chunk_unit  # PP resume unit: a split prompt's calls start / end on its multiples
        # resident slots whose state is decode-ready (handed off + first token); a partial prefill's slot is not
        self.live = set()
        # the partial prefill the PP pipeline holds: (resident slot, tokens fed so far) or None
        self.pp_partial = None
        self.tables = [[] for _ in range(self.n_slots)]  # each resident slot's block table (last written)
        self.pages_per_block = PAGES_PER_BLOCK  # (engine pages per vLLM block, see expand_blocks)
        self._expect_moves = None  # the moves note_state_slots_moved must report for the last applied remap
        self._sampling = None  # per resident slot (temperature, top_k, top_p, seed) of the device sampler
        self._fed_launches = None  # launches the last device-sampled step replayed (their token states are fed)
        # (Strata S3) each live slot's last stepped position and whether that step was device-sampled; a resumed split
        # prompt that may replay a swap entry (its spans deferred until the last decides)
        self.pos_of, self.dev_tok, self.swap_pending, self.seen = {}, {}, None, {}

    # ------------------------------------------------------------------ helpers
    def _launch(self, r):
        return r // self.launch_rows

    def _write_tables(self):
        self.engine.set_page_table(self.tables)

    def _blocks_for(self, page_table_row, n_pos):
        """the first ceil(n_pos / BLOCK) engine pages of a page-table row (the rest is padding; vLLM blocks of
        pages_per_block pages each)"""
        k = self.pages_per_block
        need = math.ceil(n_pos / BLOCK)
        row = [int(b) for b in page_table_row[: math.ceil(need / k)]]
        if len(row) * k < need:
            raise RuntimeError(f"block table of {len(row)} blocks does not cover {n_pos} positions")
        return expand_blocks(row, k)[:need]

    # ------------------------------------------------------------------ prefill
    def prefill_forward(
        self,
        tokens,
        page_table,
        kv_cache,
        prompt_lens,
        start_pos=None,
        empty_slots=None,
        prefill_final_mask=None,
        prefill_total_lens=None,
        sampling_params=None,
        **kwargs,
    ):
        self.engine.flush_stores()  # (다-3: the host work a previous prompt left for after its first token)
        n = int(len(prompt_lens))
        ends = [int(x) for x in prompt_lens]
        starts = [0] * n if start_pos is None else [int(x) for x in start_pos[:n]]
        finals = [True] * n if prefill_final_mask is None else [bool(x) for x in prefill_final_mask[:n]]
        if prefill_final_mask is not None and prefill_total_lens is None:
            raise RuntimeError("the TT chunk core passes prefill_total_lens: vllm-tt-plugin resident-mu is out of date")
        # each row's whole sequence (without the chunk core every prompt runs whole: its end)
        totals = ends if prefill_total_lens is None else [int(x) for x in prefill_total_lens[:n]]
        if empty_slots is None:
            raise RuntimeError("a stateful multi-user model needs the plugin's empty_slots (destination slots)")
        if sampling_params is not None:
            raise RuntimeError("prefill logits are sampled on the host: serve with sample_on_device_mode decode_only")
        vslots = [int(s) for s in empty_slots[:n]]
        if prefill_final_mask is None and any(s > 0 for s in starts):
            raise RuntimeError("a resumed prefill chunk without prefill_final_mask: plugin without the TT chunk core")
        conts = [j for j in range(n) if starts[j] > 0]
        firsts = [j for j in range(n) if starts[j] == 0 and not finals[j]]
        wholes = [j for j in range(n) if starts[j] == 0 and finals[j]]
        if conts and n > 1:
            raise RuntimeError(
                "the PP prefill holds one prompt: a continuation chunk must be alone in its step "
                f"(rows {n}, starts {starts}); serve with the TT chunk core's exclusive chunks"
            )
        if len(firsts) + len(conts) > 1:
            raise RuntimeError(f"more than one split prompt in one step (starts {starts}, finals {finals})")
        out = torch.zeros(n, 1, self.vocab)
        trace = [] if SCHED_TRACE else None
        first_ms = []
        t_call = time.time()

        def first_tokens(handed):
            # the handed-off prompts' first-token launches: one replay per launch for all its new rows
            if not handed:
                return
            t0 = time.perf_counter()
            groups = [handed] if FIRST_TOKEN_BATCH else [[h] for h in handed]
            for g, group in enumerate(groups):
                later = {h[1] for later_group in groups[g + 1 :] for h in later_group}
                for j, lg in zip([h[0] for h in group], self._first_tokens([h[1:] for h in group], later)):
                    out[j, 0] = lg
            first_ms.append(round((time.perf_counter() - t0) * 1000, 2))

        # (Strata S3) whole resumed prompts that replay a swap entry: restored, not prefilled (before the others' PP
        # work; their first-token launches go with the others')
        restored = []
        if getattr(self.engine, "swap", None) is not None and len(self.engine.swap):
            keep = []
            for j in wholes:
                hit = self._swap_in(tokens[j, : ends[j]], page_table[j], vslots[j])
                if hit is None:
                    keep.append(j)
                elif hit[0] == "logits":
                    out[j, 0] = hit[1]
                else:
                    restored.append((j,) + hit[1])
            wholes = keep
        # whole prompts first, the first chunk of a split prompt last: a whole prompt restarts the PP pipeline; the
        # whole prompts' first tokens launch before the split prompt's span (its pipeline state stays untouched)
        rows = [(j, tokens[j, : ends[j]], page_table[j], vslots[j], ends[j], totals[j]) for j in wholes]
        first_tokens(restored + self._prefill_wholes(rows, trace))
        handed = []
        for j in conts + firsts:
            ids = tokens[j, : ends[j]]
            t0 = time.perf_counter()
            h = self._prefill_row(ids, page_table[j], vslots[j], starts[j], ends[j], finals[j], totals[j], trace)
            if trace is not None:
                trace[-1]["ms"] = round((time.perf_counter() - t0) * 1000, 2)
            if h is None:
                continue
            if h[0] == "logits":
                out[j, 0] = h[1]
            elif h[0] == "launch":
                handed.append((j,) + h[1])
            else:
                handed.append((j,) + h)
        first_tokens(handed)
        if trace is not None:
            with open(SCHED_TRACE, "a") as f:
                line = dict(
                    t=round(t_call, 4), ms=round((time.time() - t_call) * 1000, 2), first_ms=first_ms, rows=trace
                )
                f.write(json.dumps(line) + "\n")
        return (out, torch.zeros(n, dtype=torch.long)) if self.mrope else out

    def _pp_chunk(self, total):
        """the PP chunk of a sequence of `total` tokens, the same whether the scheduler splits it or not (a prompt run
        at another chunk takes other rounding: its output would depend on the other users' timing)"""
        c = self.engine.pick_chunk(total - 1)
        if self.chunk % c:
            raise RuntimeError(f"PP chunk {c} does not divide the chunk unit {self.chunk}")
        return c

    def _start_prompt(self, vslot):
        """a fresh resident slot for a new prompt in vLLM slot vslot"""
        if self.pp_partial is not None:
            # a new prompt restarts the pipeline: the plugin must not start one while a split prompt is in flight
            raise RuntimeError(f"a new prompt while the split prompt in resident slot {self.pp_partial[0]} is partial")
        if self._row_order is None:
            self._row_order = self.engine.row_order()
            self.slots.set_row_order(self._row_order)
        r = self.slots.assign(vslot)
        self.live.discard(r)
        if hasattr(self.engine, "forget"):
            self.engine.forget(r)  # (S4-1: the slot's former request's bookkeeping)
        return r

    def _prefill_wholes(self, rows, trace=None):
        """the whole prompts of a step, rows = [(row, prompt ids, block table row, vLLM slot, T, sequence total)],
        each into a fresh slot. Prompts of the same PP chunk stream through one PP pass where the PP prefill can
        (engine.prefill_batch: each slot gets what a pass of its prompt alone gives it), the others run one by one.
        Returns what their first-token launches need, [(row, slot, last prompt token, its position, table row)]"""
        handed, by_chunk = [], {}
        for j, ids, table_row, vslot, T, total in rows:
            if T != total:
                raise RuntimeError(f"a whole prompt of {T} tokens in a sequence of {total}")
            r = self._start_prompt(vslot)
            if trace is not None:
                trace.append(dict(start=0, end=T, total=total, final=True))
            if T > 1:
                by_chunk.setdefault(self._pp_chunk(T), []).append((ids[: T - 1], self._blocks_for(table_row, T), r))
            else:
                self.engine.clear_slot(r)
            handed.append((j, r, int(ids[T - 1]), T - 1, table_row))
        for c, items in by_chunk.items():
            t0 = time.perf_counter()
            if len(items) > 1 and self.engine.can_batch:
                self.engine.prefill_batch(items, c)
            else:
                for ids, blocks, r in items:
                    self.engine.prefill_whole(ids, r, blocks, c)
            if trace is not None:
                trace.append(dict(chunk=c, prompts=len(items), batched=len(items) > 1 and self.engine.can_batch))
                trace[-1]["ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return handed

    def _prefill_row(self, ids, table_row, vslot, start, end, final, total, trace=None):
        """one row of a split prompt's PP work; its final chunk (the prompt handed off into its slot) returns what its
        first-token launch needs, (resident slot, last prompt token, its position, block table row), others None"""
        C = self.chunk
        if trace is not None:
            trace.append(dict(start=start, end=end, total=total, final=final))
        if getattr(self.engine, "swap", None) is not None:
            hit = self._prefill_row_swap(ids, table_row, vslot, start, end, final, total)
            if hit is not False:
                return hit
        if getattr(self.engine, "prefix_cache", None) is not None:
            return self._prefill_row_cached(ids, table_row, vslot, start, end, final, total)
        if start == 0:
            if final:
                raise RuntimeError("a whole prompt goes through _prefill_wholes")
            r = self._start_prompt(vslot)
            if end % C:
                raise RuntimeError(f"first chunk ends at {end}, not a multiple of the PP chunk unit {C}")
            c = self._pp_chunk(total)
            self.engine.prefill_begin(r)
            self.engine.prefill_span(ids[:end], 0, end, c)
            self.pp_partial = (r, end, total, c, 1)
            return None
        r = self.slots.res_of.get(vslot)
        if self.pp_partial is None or r is None or self.pp_partial[0] != r:
            raise RuntimeError(f"continuation for vLLM slot {vslot} (resident {r}) but the PP holds {self.pp_partial}")
        _, fed, seq_total, c, calls = self.pp_partial
        if start != fed:
            raise RuntimeError(f"continuation starts at {start}, the PP has {fed} tokens")
        if total != seq_total:
            raise RuntimeError(f"continuation of a sequence of {total} tokens, the PP holds one of {seq_total}")
        if not final:
            if end % C:
                raise RuntimeError(f"chunk ends at {end}, not a multiple of the PP chunk unit {C}")
            self.engine.prefill_span(ids[start:end], start // c, end, c)
            self.pp_partial = (r, end, total, c, calls + 1)
            return None
        T = end
        if T != total:
            raise RuntimeError(f"a final chunk ending at {T} in a sequence of {total}")
        # the PP takes all prompt tokens but the last; the tail may be empty (the final chunk is the last token)
        self.engine.prefill_end(ids[start : T - 1], start // c, T - 1, r, self._blocks_for(table_row, T), c)
        self.pp_partial = None
        # the churn check counts these: split prompts are the ones whose numerics the per-sequence chunk keeps whole
        logger.info(f"split prefill: resident slot {r}, {T} tokens in {calls + 1} calls at PP chunk {c}")
        return r, int(ids[T - 1]), T - 1, table_row

    def _swap_in(self, ids, table_row, vslot, r=None):
        """(Strata S3) a resumed prompt that replays a swap entry (prefix_cache.SwapStore.match): the entry's state into
        a fresh slot (or r) through the request's blocks. Its prompt is the q tokens the state consumed and maybe the
        next one: ("launch", first-token launch args) when the next token is in the prompt (one decode step from the
        state gives the token after it), ("logits", a [vocab] row that samples only the entry's next token) when it is
        not; None if the prompt replays no entry"""
        sw = self.engine.swap
        m = sw.match(ids)
        if m is None:
            return None
        key, q, nxt = m
        fresh = r is None
        if fresh:
            r = self._start_prompt(vslot)
        try:
            self.engine.swap_restore(r, key, self._blocks_for(table_row, q))
        except RuntimeError as e:  # (device memory: the replay prefills as vLLM planned)
            logger.warning(f"swap: restore into resident slot {r} failed ({str(e)[:160]}); prefilling the replay")
            if fresh:
                self.slots.release(int(vslot))
            return None
        logger.info(f"swap: resident slot {r} resumed from host at {q} tokens (prompt {len(ids)}), no prefill")
        if len(ids) >= q + 1:
            # (q + 1: the usual first-token launch of the next token; more: tokens committed after the state was kept — a speculative step in flight at the preemption: each
            # through a one-row decode launch (its logits unused), the prompt's last one as the first-token launch)
            self.tables[r] = expand_blocks([int(b) for b in table_row], self.pages_per_block)
            self._write_tables()
            launch = self._launch(r)
            keep = {launch} if any(self._launch(s) == launch for s in self.live) else set()
            for p in range(q, len(ids) - 1):
                self.engine.first_tokens({r: (int(ids[p]), p)}, [launch], keep)
                keep = {launch}  # (r's own conv history from here on)
            return "launch", (r, int(ids[-1]), len(ids) - 1, table_row)
        self.tables[r] = expand_blocks([int(b) for b in table_row], self.pages_per_block)
        self._write_tables()
        self.live.add(r)
        self.pos_of[r], self.dev_tok[r] = q - 1, False
        self._fed_launches = None  # (the next decode reloads every input: the plugin does after a prefill)
        lg = torch.full((self.vocab,), -1e4)
        lg[nxt] = 0.0
        return "logits", lg

    def _prefill_row_swap(self, ids, table_row, vslot, start, end, final, total):
        """(Strata S3) a split resumed prompt: its first span defers (no PP work) while it may replay a swap entry
        (SwapStore.candidate), the later spans too; the last restores the entry, or (not a replay after all) prefills
        the whole prompt. False: not this path (the usual split prefill)"""
        sw, st = self.engine.swap, self.swap_pending
        if start == 0:
            if final or not len(sw) or not sw.candidate([int(t) for t in ids[:end]], total):
                return False
            r = self._start_prompt(vslot)
            self.swap_pending = dict(r=r, total=total)
            self.pp_partial = (r, end, total, self._pp_chunk(total), 1)
            return None
        if st is None:
            return False
        r = self.slots.res_of.get(vslot)
        _, fed, seq_total, c, calls = self.pp_partial
        if r != st["r"] or start != fed or total != seq_total:
            raise RuntimeError(f"continuation for vLLM slot {vslot} at {start} but the PP holds {self.pp_partial}")
        if not final:
            self.pp_partial = (r, end, total, c, calls + 1)
            return None
        self.pp_partial, self.swap_pending = None, None
        hit = self._swap_in(ids[:end], table_row, vslot, r=r)
        if hit is not None:
            return hit
        logger.info(f"swap: resident slot {r}: {end} tokens replay no swap entry, prefilled whole")
        self.engine.prefill_whole(ids[: end - 1], r, self._blocks_for(table_row, end), self._pp_chunk(end))
        return r, int(ids[end - 1]), end - 1, table_row

    def _prefill_row_cached(self, ids, table_row, vslot, start, end, final, total):
        """_prefill_row through the host-tier prefix cache (RowsEngine.prefix_cache). vLLM allocates a split prompt's
        blocks span by span and the adapter sees its tokens up to the span's end, so: spans are deferred (no PP work)
        while a cached entry's prefix still runs through the tokens seen; then the longest cached prefix h is restored
        into the slot through the blocks so far, the pipeline loaded from it and run from h (non-draining: later spans
        continue it with run_span, never below h); nothing cached: the plain split path from 0. At the final span a
        boundary at its start (RESIDENT_PREFIX_CACHE_STEP past the restored prefix) is stored: the pipeline drains
        there, hands off, the snapshot goes to host, the pipeline reloads from the slot and runs to the end."""
        from qwen36_resident.prefix_cache import block_keys

        eng = self.engine
        pc, model, pp = eng.prefix_cache, eng.model, eng.pp
        if start == 0:
            if final:
                raise RuntimeError("a whole prompt goes through _prefill_wholes")
            r = self._start_prompt(vslot)
            self.pp_cache = dict(r=r, total=total, c=self._pp_chunk(total), chain=b"", nblk=0, live=False, h=0)
            self.pp_partial = (r, 0, total, self.pp_cache["c"], 0)
        st = self.pp_cache
        r, c = st["r"], st["c"]
        _, fed, seq_total, _, calls = self.pp_partial
        if start != fed or total != seq_total or self.slots.res_of.get(vslot) != r:
            raise RuntimeError(f"continuation for vLLM slot {vslot} at {start} but the PP holds {self.pp_partial}")
        if not final and end % self.chunk:
            raise RuntimeError(f"chunk ends at {end}, not a multiple of the PP chunk unit {self.chunk}")
        blocks = self._blocks_for(table_row, end)
        upto = end - 1 if final else end  # (the PP takes every prompt token but the last)
        tokens = [int(t) for t in ids[:end]]
        keys = block_keys(tokens[:upto], pc.block, start=st["nblk"], prev=st["chain"])
        if keys:
            st["chain"], st["nblk"] = keys[-1], st["nblk"] + len(keys)
        if not st["live"]:
            if not final and st["nblk"] and pc.extends(st["chain"]):
                self.pp_partial = (r, end, total, c, calls + 1)  # (deferred: a cached prefix may still cover more)
                return None
            h, snap = pc.lookup(tokens[: upto + 1] if final else tokens)
            st["live"], st["h"] = True, h
            st["parts"] = snap.get("taps") if h else None
            if h:
                try:
                    model.restore_slot(r, model.snapshot_from_host(snap), table=blocks)
                    if hasattr(eng, "entry_of"):
                        eng.entry_of[r] = (h, snap)  # (S4-1: the slot's KV is this entry's below h)
                except RuntimeError as e:  # (device memory: as a miss, from 0)
                    logger.warning(f"prefix cache: restore at {h} tokens failed ({str(e)[:160]}); prefilling from 0")
                    h, st["h"], st["parts"] = 0, 0, None
            if h:
                if h < upto:
                    pp.load_prefix(model, h, slot=r, block_table=blocks)
                    # (a final span: a fresh pipeline to the end, its own chunk; else later spans continue it at c)
                    rc = eng.resume_chunk(upto - h, h, c) if final and hasattr(eng, "resume_chunk") else c
                    pp.run_from(torch.as_tensor(tokens[:upto]), h, chunk=rc, drain=final)
                    if final:
                        pp.handoff(model, upto, block_table=blocks, slot=r, from_tokens=h)
            elif final:
                pp.reset()
                pp.run(torch.as_tensor(tokens[:upto]), chunk=c)
                pp.handoff(model, upto, block_table=blocks, slot=r)
            else:
                pp.reset()
                pp.run_span(torch.as_tensor(tokens[:end]), 0, end, drain=False, chunk=c)
        elif not final:
            eng.prefill_span(tokens[start:end], start // c, end, c)
        else:
            store = start - st["h"] >= PREFIX_CACHE_STEP and start % pc.block == 0
            if store and start < upto and getattr(eng, "can_capture", False):
                # (M1) the final span to the end, the boundary at its start captured on the way; its entry after the
                # final handoff
                pp.run_span(
                    torch.as_tensor(tokens[start:upto]), start // c, upto, drain=True, chunk=c, capture_at=start
                )
                state = eng._captured(r, start, blocks)
                pp.handoff(model, upto, block_table=blocks, slot=r, from_tokens=st["h"])
                if state is not None and DEFER_HOST:
                    eng._pending.append(("store", (tokens, start, r, list(blocks), st.get("parts"), st["h"], state)))
                elif state is not None:
                    eng._store(tokens, start, r, blocks, st.get("parts"), st["h"], state=state)
            elif store:
                # store the final span's start: drain there, hand off, snapshot, reload, on to the end
                pp.run_span(torch.as_tensor(tokens[start:start]), start // c, start, drain=True, chunk=c)
                pp.handoff(model, start, block_table=blocks, slot=r, from_tokens=st["h"])
                eng._store(tokens, start, r, blocks, st.get("parts"), st["h"])
                if start < upto:
                    pp.load_prefix(model, start, slot=r, block_table=blocks)
                    rc = eng.resume_chunk(upto - start, start, c) if hasattr(eng, "resume_chunk") else c
                    pp.run_from(torch.as_tensor(tokens[:upto]), start, chunk=rc)
                    pp.handoff(model, upto, block_table=blocks, slot=r, from_tokens=start)
            else:
                eng.prefill_end(tokens[start:upto], start // c, upto, r, blocks, c, taps=False)
        if not final:
            self.pp_partial = (r, end, total, c, calls + 1)
            return None
        self.pp_partial, self.pp_cache = None, None
        eng._taps(r, st["h"], end - 1, st.get("parts"))
        logger.info(f"split prefill (prefix cache): resident slot {r}, {end} tokens, cached prefix {st['h']}")
        return r, int(ids[end - 1]), end - 1, table_row

    def _first_tokens(self, handed, waiting=()):
        """the first-token launches of resident slots whose prompts were just handed off, handed = [(slot, last prompt
        token, its position, block table row)]: each slot's row active at its position, one replay per launch (rows
        are independent), preserve where the launch has rows outside the batch whose conv history must survive (live
        ones, and `waiting`: handed off, first token still to launch). [len(handed), vocab] logits"""
        new = [r for r, _, _, _ in handed]
        for r, _, _, table_row in handed:
            self.tables[r] = [int(b) for b in table_row]
        self._write_tables()
        launches = sorted({self._launch(r) for r in new})
        keep = (self.live | set(waiting)) - set(new)
        preserve = {self._launch(s) for s in keep if self._launch(s) in launches}
        lg = self.engine.first_tokens({r: (tok, pos) for r, tok, pos, _ in handed}, launches, preserve)
        self.live.update(new)
        for r, _, pos, _ in handed:  # (a first token is sampled on the host)
            self.pos_of[r], self.dev_tok[r] = pos, False
        self._crossings(new, first=True)
        # the launches' token states now run only the new rows: the next decode must rewrite them (the plugin reloads
        # inputs after a prefill), and the device sampler's fed state of these launches is stale
        self._fed_launches = None
        return lg

    def _crossings(self, slots, first=False):
        """(Strata S4-1) slots whose last step consumed position p: those now at a boundary (p + 1 a multiple of
        ANSWER_BLOCK) have their state snapshotted to host there (enqueued after the step: the state is exactly the
        boundary's), for the entry their finish leaves. first: the first-token launch's (a prompt of whole blocks) —
        with DEFER_HOST queued for the next engine call, which runs it before any step moves the slot on (~30 ms off
        the first token)"""
        if not getattr(self.engine, "answer", False) or len(self.live) > ANSWER_MAX_LIVE:
            return
        for r in slots:
            p = self.pos_of.get(r)
            if p is not None and (p + 1) % ANSWER_BLOCK == 0 and first and DEFER_HOST:
                self.engine._pending.append(("cross", (r, p + 1)))
            elif p is not None and (p + 1) % ANSWER_BLOCK == 0:
                t0 = time.perf_counter()
                self.engine.cross_snapshot(r, p + 1)
                self._answer_time(time.perf_counter() - t0)

    def _answer_time(self, seconds):
        """(Strata S4-1) host time the answer cache took between two steps (the adaptive class keeps it out of its
        policy's step times)"""

    # ------------------------------------------------------------------ decode
    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table=None,
        *args,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
        read_from_device=False,
        sampling_params=None,
        slot_remap=None,
        **kwargs,
    ):
        assert "reset_batch" not in kwargs, "contract 1 adapters take the explicit reload commands"
        if not getattr(self, "_step_flushed", False):  # (the adaptive class flushed for this step already)
            self.engine.flush_stores(step=True)  # (다-3: the host work a prompt left for after its first token)
        if reload_inputs and reload_page_table:
            raise RuntimeError("reload_inputs and reload_page_table are exclusive")
        res_of = self.slots.remapped(slot_remap) if slot_remap is not None else dict(self.slots.res_of)
        pos = [int(p) for p in start_pos.reshape(-1)]
        rows = [i for i, p in enumerate(pos) if p >= 0]
        if rows != list(range(len(rows))):
            raise RuntimeError(f"decode rows must be a prefix of the wire batch: positions {pos}")
        row_slot = []
        for i in rows:
            r = res_of.get(i)
            if r is None or r not in self.live:
                raise RuntimeError(f"decode row {i} has no live resident slot (map {res_of}, live {sorted(self.live)})")
            row_slot.append(r)
        launches = sorted({self._launch(r) for r in row_slot})
        device = sampling_params is not None
        if device and not self.engine.device_sampling:
            raise RuntimeError(
                "device sampling needs the rows-mode hub feed (WP7); serve several users without sample_on_device_mode"
            )
        if reload_inputs or reload_page_table:
            if page_table is None:
                raise RuntimeError("a reload without the page table")
            # host sampling reloads every step with the same tables: convert each row in one call (a Python int per
            # element cost ~37 ms a step at 16 users x 4096 blocks) and rewrite the device tables only on a change
            changed = False
            for i, r in zip(rows, row_slot):
                row = expand_blocks(page_table[i].tolist(), self.pages_per_block)
                if row != self.tables[r]:
                    self.tables[r] = row
                    changed = True
            if changed:
                self._write_tables()
        if device and (reload_sampling_params or reset_sampling_state or self._sampling is None):
            self._set_sampling(sampling_params, rows, row_slot)
        if reload_inputs or not device:
            toks = [int(t) for t in tokens.reshape(len(pos), -1)[:, 0]]
            feed = {r: (toks[i], pos[i]) for i, r in zip(rows, row_slot)}
            # a live slot of a replayed launch that this step does not run keeps its conv history only with preserve
            sitting_out = {s for s in self.live if self._launch(s) in launches and s not in feed}
            self.engine.decode(feed, launches, preserve_launches={self._launch(s) for s in sitting_out})
        else:
            if self._fed_launches != launches:
                raise RuntimeError(
                    f"steady device decode over launches {launches}, but the fed token states are of "
                    f"{self._fed_launches}: the plugin should have reloaded the inputs"
                )
            self.engine.decode(None, launches)
        # (Strata S3) each row's stepped position: the wire's on a fed step, one past the last on a steady one (its
        # start_pos lags a step there)
        for i, r in zip(rows, row_slot):
            fed = reload_inputs or not device
            self.pos_of[r] = pos[i] if fed or r not in self.pos_of else self.pos_of[r] + 1
            self.dev_tok[r] = device
        self._crossings(row_slot)
        self._fed_launches = launches if device else None
        # accepted: commit the remap (exactly once) and expect the plugin's note of the same moves
        if slot_remap is not None:
            remap = [int(j) for j in slot_remap]
            self._expect_moves = {j: i for i, j in enumerate(remap) if i != j}
            self.slots.res_of = res_of
        handle = DecodeHandle(device, rows, row_slot, len(pos))
        if read_from_device:
            return self.process_decode_output_host(self.read_decode_output(handle))
        return handle

    def _set_sampling(self, sp, rows, row_slot):
        cur = dict(self._sampling or {})
        for i, r in zip(rows, row_slot):
            seed = sp.seed[i] if sp.seed is not None else None
            cur[r] = (float(sp.temperature[i]), int(sp.top_k[i]), float(sp.top_p[i]), seed)
        self._sampling = cur
        self.engine.set_sampling(cur)

    def read_decode_output(self, out, async_read=False, **kwargs):
        """async scheduling: the runner calls this right after decode_forward, then waits the events and processes"""
        if isinstance(out, torch.Tensor):
            return (out, []) if async_read else out
        if not isinstance(out, DecodeHandle):
            raise TypeError(f"read_decode_output takes decode_forward's handle, not {type(out).__name__}")
        read = (
            self.engine.read_tokens(out.row_slot, async_read) if out.device else self.engine.read_logits(out.row_slot)
        )
        host = DecodeRead(out.device, out.rows, out.n, read)
        # host-sampled logits are read synchronously (as the single-user adapter does); device-sampled tokens are
        # enqueued reads of the launches' out words, complete at the events
        return (host, self.engine.read_events(read) if out.device else []) if async_read else host

    def process_decode_output_host(self, out, is_tokens=True, **kwargs):
        """synchronous scheduling hands decode_forward's handle straight here (no read_decode_output): read it now"""
        if isinstance(out, torch.Tensor):
            return out
        if isinstance(out, DecodeHandle):
            out = self.read_decode_output(out)
        if not isinstance(out, DecodeRead):
            raise TypeError(f"process_decode_output_host takes a decode handle or its read, not {type(out).__name__}")
        if out.device:
            words = self.engine.token_words_from(out.read)  # [len(rows)] (token, position)
            got = [tok for tok, _ in words]
            if (
                getattr(self.engine, "swap", None) is not None
            ):  # (Strata S3: the draws the runner may not have recorded)
                for r, (tok, p) in zip(out.read[0], words):
                    tail = self.seen.setdefault(r, {})
                    tail[p] = tok
                    for old in [k for k in tail if k < p - 3]:
                        del tail[old]
            res = torch.zeros(out.n, 1, dtype=torch.int32)
            res[: len(out.rows), 0] = torch.as_tensor(got, dtype=torch.int32)
            return res
        lg = self.engine.logits_from(out.read)  # [len(rows), vocab]
        res = torch.zeros(out.n, 1, self.vocab)
        res[: len(out.rows), 0] = lg
        return res

    # ------------------------------------------------------------------ lifecycle
    def note_state_slots_moved(self, moves):
        """the plugin's after-acceptance note of the remap decode_forward already applied: check, do not re-apply"""
        moves = {int(a): int(b) for a, b in moves.items()}
        if self._expect_moves is None or moves != self._expect_moves:
            raise RuntimeError(f"slot moves {moves} do not match the applied remap {self._expect_moves}")
        self._expect_moves = None

    def preempt_request(self, vslot, token_ids=None):
        """the plugin's hook for a preempted request (vllm-tt-plugin 0c319a7): with the swap store on (RESIDENT_SWAP_GB),
        a live slot's state goes to host memory keyed by the tokens it consumed (token_ids: prompt + the outputs the
        runner saw), for its resume to restore; then the slot is released as release_request does"""
        self.engine.flush_stores()  # (다-3: its prompt's entry first: the slot's KV is that entry's)
        r = self.slots.res_of.get(int(vslot))
        if (
            getattr(self.engine, "swap", None) is not None
            and r is not None
            and r in self.live
            and r in self.pos_of
            and token_ids is not None
        ):
            q = self.pos_of[r] + 1
            try:
                kept = self.engine.swap_out(
                    r, self.tables[r], q, [int(t) for t in token_ids], self.dev_tok.get(r, False), self.seen.get(r)
                )
                why = f" ({getattr(self.engine, 'swap_why', '')})"
                logger.info(
                    f"swap: resident slot {r} preempted at {q} tokens, state {'kept' if kept else 'dropped'}{why}"
                )
            except Exception as e:  # (a failed swap-out only costs the recompute vLLM planned anyway)
                logger.warning(f"swap: resident slot {r}: swap-out failed ({e!r}); its resume prefills again")
        self._preempting = True  # (S4-1: a preempted request leaves no answer entry; its resume restores the swap)
        try:
            self.release_request(vslot)
        finally:
            self._preempting = False

    def _answer_tokens(self, r):
        """(Strata S4-1) the tokens slot r's request consumed, for its finish's entry; None: unknown (this adapter keeps
        no token history; the adaptive class does)"""
        return None

    def release_request(self, vslot):
        self.engine.flush_stores()  # (다-3: its prompt's entry first, before its blocks can be reused)
        r = self.slots.res_of.get(int(vslot))
        if r is not None and getattr(self.engine, "answer", False):
            toks = None if getattr(self, "_preempting", False) else self._answer_tokens(r)
            if toks:
                try:
                    self.engine.answer_store(r, toks, self.tables[r])
                except Exception as e:  # (the cache is an optimization: never fail a finish over it)
                    logger.warning(f"answer cache: resident slot {r}: no entry ({e!r})")
            self.engine.forget(r)
        r = self.slots.release(int(vslot))
        if r is None:
            return
        self.live.discard(r)
        self.pos_of.pop(r, None)
        self.dev_tok.pop(r, None)
        self.seen.pop(r, None)
        if self.swap_pending is not None and self.swap_pending["r"] == r:
            self.swap_pending = None
        if self.pp_partial is not None and self.pp_partial[0] == r:
            # a split prompt preempted or aborted mid-prefill: its resume starts from the first chunk
            self.pp_partial = None
        if self._sampling is not None:
            self._sampling.pop(r, None)

    def release_persistent_capture(self):
        self.pp_partial = None


class RowsEngine:
    """The device calls of ResidentRowsAdapter on a rows-mode ResidentModel and the PP prefill (the contract of
    .omc/research/resident-multiuser-api.md, as built on qwen38-res-mu-wp7). `model` / `pp` may be fakes with the same
    methods (tests): a fake's out_tensor(k) is already a host tensor."""

    def __init__(self, model, pp, emb, vocab, vocab_chip, n_slots, chunk_unit, mesh=None):
        self.model, self.pp, self.emb = model, pp, emb
        # Strata S1 option C (RESIDENT_PREFIX_CACHE_GB > 0, default off): whole prompts' prefixes at 1,024-token
        # boundaries cached in host memory (prefix_cache.PrefixCache), restored instead of prefilled
        self.prefix_cache = None
        if PREFIX_CACHE_GB > 0 and hasattr(model, "snapshot_slot") and hasattr(pp, "load_prefix"):
            from qwen36_resident.prefix_cache import PrefixCache

            self.prefix_cache = PrefixCache(int(PREFIX_CACHE_GB * 1e9))
        self.swap = None  # (Strata S3, RESIDENT_SWAP_GB > 0)
        # (P2d) on_taps(slot, lo, n): called right after a single prompt's PP pass handed it off — the PP's tap ring then
        # holds that prompt's taps of positions lo .. n - 1 (its last ring-full); a drafter-serving class keeps them
        self.on_taps = None
        # (P2d) entry_taps(parts, lo, H): the taps a prefix-cache entry at boundary H keeps (the window before H, from the
        # restored entry's parts and this pass's ring from lo), or None; a hit hands them to on_taps
        self.entry_taps = None
        if SWAP_GB > 0 and hasattr(model, "snapshot_slot"):
            from qwen36_resident.prefix_cache import SwapStore

            self.swap = SwapStore(int(SWAP_GB * 1e9))
        self.tier = None
        if HOST_GB > 0 and (self.prefix_cache is not None or self.swap is not None):
            from qwen36_resident.prefix_cache import HostTier

            self.tier = HostTier(int(HOST_GB * 1e9))
            for st in (self.prefix_cache, self.swap):  # (the eviction order: prefix entries first)
                if st is not None:  # (its own GB only turns it on: its budget is the tier's, the one setting)
                    st.budget = self.tier.budget
                    self.tier.attach(st)
        self._tier_extra = 0  # (the most bytes an entry carried past its snapshot: the drafter taps it keeps)
        # (Strata S4-1) the answer cache: each slot's prefix-cache entry its KV agrees byte for byte with (restored
        # from / stored at: (prefix length, host snapshot)), the parent of its finish's entry; each slot's latest
        # boundary state (boundary, host snapshot_state)
        self.answer = bool(ANSWER_CACHE and self.prefix_cache is not None and hasattr(model, "entry_from"))
        self.entry_of, self.cross = {}, {}
        self.answer_stats = dict(crossings=0, cross_ms=0.0, entries=0, entry_ms=0.0, skipped=0)
        # (다-3, DEFER_HOST) host work queued after a prompt's first token: ("taps", args) / ("cross", args) / ("store",
        # args); the first _aged of them were queued before the last decode step's dispatch (flush_stores step)
        self._pending, self._aged = [], 0
        if hasattr(pp, "on_reset"):  # (a PP pass overwrites the tap ring: the queue goes first)
            pp.on_reset = self.flush_stores
        self.vocab, self.vocab_chip, self.n_slots = vocab, vocab_chip, n_slots
        self.launch_rows = int(getattr(model, "launch_rows", ROWS))  # users per launch (8 * row groups)
        self.chunk = chunk_unit
        self.mesh = mesh
        # the rows-mode hub draws and feeds each row's next token (WP7: a model built with embed)
        self.device_sampling = bool(getattr(model, "sample", False))

    def sync(self):
        if self.mesh is not None:
            import ttnn

            ttnn.synchronize_device(self.mesh)

    def _token_states(self, feed, launches, preserve_launches=()):
        """one host token state per launch (model.token_state_rows: {row: (x0, position)} active, the rest inactive),
        None for a launch left as it is"""
        by_launch = {k: {} for k in launches}
        for r, (tok, p) in feed.items():
            by_launch[r // self.launch_rows][r % self.launch_rows] = (self.emb[int(tok)].float(), int(p))
        states = {
            k: self.model.token_state_rows(rows, preserve=k in preserve_launches) for k, rows in by_launch.items()
        }
        return [states.get(k) for k in range(self.n_slots // self.launch_rows)]

    def set_page_table(self, tables):
        self.model.set_page_table([t if t else [0] for t in tables])

    def row_order(self):
        """the order a launch's rows fill (contract section 2): model.row_order(), or on builds before it the head-core
        interleave of model.head_groups (core g of a GDN value head runs rows 4g..4g+3 one after another)"""
        try:
            return [int(u) for u in self.model.row_order()]
        except AttributeError:
            G = self.model.head_groups
            return [(i % G) * (ROWS // G) + i // G for i in range(ROWS)]  # (builds before row groups)

    def pick_chunk(self, n_tokens):
        """the PP chunk for a prefill of n_tokens (its fastest; the adapter keeps it for every span of the sequence)"""
        return self.pp.pick_chunk(n_tokens)

    def resume_chunk(self, T, h, chunk):
        """(다-1) the PP chunk of run_from(ids, h) after load_prefix(h), T new tokens: the fastest for that run
        (RESUME_CHUNK, PPPrefill.pick_resume_chunk), else `chunk`, the whole prompt's"""
        if not RESUME_CHUNK or not hasattr(self.pp, "pick_resume_chunk"):
            return chunk
        return self.pp.pick_resume_chunk(T, h)

    @property
    def can_capture(self):
        """(M1) whether a boundary is stored on the way (STORE_CAPTURE and the PP's capture buffers)"""
        return STORE_CAPTURE and bool(getattr(self.pp, "can_capture", False))

    def _load_prefix(self, h, r, blocks, snap=None):
        """the pipeline loaded from slot r's restored prefix h; snap: (다-3) the host snapshot it was restored from (its
        conv history row given as is, not read back from the device), None after a store at h (the slot's own)"""
        if snap is not None and "hist" in snap and HIST_FROM_SNAP and getattr(self.pp, "prefix_hist", False):
            self.pp.load_prefix(self.model, h, slot=r, block_table=blocks, hist=snap["hist"])
        else:
            self.pp.load_prefix(self.model, h, slot=r, block_table=blocks)

    def _captured(self, r, H, blocks):
        """(M1) the boundary H the last pass captured, as snapshot staging (model.snapshot_slot's format, no KV): its
        GDN states and conv history handed into slot r (the KV is the final handoff's), then snapshotted; None when a
        device allocation fails (no entry: the request goes on uncached)"""
        try:
            self.pp.handoff(self.model, H, block_table=blocks, slot=r, from_tokens=H, captured=True)
            return self.model.snapshot_state(r)
        except RuntimeError as e:
            logger.warning(f"prefix cache: no entry at {H} tokens ({str(e)[:160]})")
            return None

    def flush_stores(self, step=False):
        """(다-3) the host work DEFER_HOST queued after first tokens, in order: window taps (on_taps), first-token
        crossings (cross_snapshot), entries (_store). step: at a decode step's dispatch (decode_forward) — under vLLM's
        async scheduling the previous step's outputs, a prompt's first token among them, leave the engine only after
        the next step's dispatch returns, so what was queued since the last dispatch waits one more call (a crossing's
        state is snapshotted on device now, before the step moves its slot on, and read to host then; the tap ring and
        the KV pages below an entry's boundary stay as they are until a PP pass, a release or a preemption, which all
        flush first); the items queued before the last dispatch run. Any other call runs them all"""
        pending = getattr(self, "_pending", None)
        if not pending:
            return
        n = self._aged if step else len(pending)
        for _ in range(n):
            kind, args = self._pending.pop(0)
            if kind == "taps":
                self.on_taps(*args)
            elif kind == "cross":
                self.cross_snapshot(*args)
            else:
                self._store(*args[:6], state=args[6])
        if step:
            for i, (kind, args) in enumerate(self._pending):
                if kind == "cross" and len(args) == 2:
                    self._pending[i] = ("cross", args + (self._snapshot_or_none(*args),))
            self._pending = [it for it in self._pending if it[0] != "cross" or it[1][2] is not None]
        self._aged = len(self._pending)

    def _snapshot_or_none(self, r, B):
        """slot r's recurrent state as device staging now (snapshot_state), None when the allocation fails (no entry
        through boundary B, as cross_snapshot)"""
        try:
            return self.model.snapshot_state(r)
        except RuntimeError as e:
            logger.warning(f"answer cache: no state at {B} tokens for resident slot {r} ({str(e)[:160]})")
            return None

    def prefill_whole(self, ids, r, blocks, chunk):
        self.flush_stores()
        if self.prefix_cache is not None:
            return self._prefill_cached(ids, r, blocks, chunk)
        self.pp.reset()
        self.pp.run(torch.as_tensor(ids), chunk=chunk)
        self.pp.handoff(self.model, len(ids), block_table=blocks, slot=r)
        self._taps(r, 0, len(ids))

    def _taps(self, r, lo, n, parts=None):
        if self.on_taps is not None:
            if DEFER_HOST:
                self._pending.append(("taps", (r, lo, n, parts)))
            else:
                self.on_taps(r, lo, n, parts)

    def _store(self, ids, H, r, blocks, parts, lo, state=None):
        """a prefix-cache entry of slot r's state at H tokens (its KV staged piece by piece); a device allocation that
        fails (memory) skips the entry — the request goes on uncached rather than the server dying (a 250K store on
        batch-dflash2, ~45 MB free next to its two builds, crashed the engine before the pieces, 2026-11-24).
        state: (M1) the boundary's recurrent state as snapshot staging (_captured) — the slot has moved past H, the
        pool's KV below H is the entry's"""
        try:
            t0 = time.perf_counter()
            parent = self._parent(r, H)
            if not self._reserve(self.prefix_cache, H, parent):
                if state is not None:
                    import ttnn

                    for k in ("state", "hist"):
                        ttnn.deallocate(state[k])
                logger.info(f"prefix cache: no entry at {H} tokens (larger than its budget); {self.tier_line()}")
                return
            if state is not None:
                host = self.model.entry_from(self.model.snapshot_to_host(state), blocks, H, parent=parent)
            else:
                host = self.model.snapshot_to_host(self.model.snapshot_slot(r, n_tokens=H, table=blocks, parent=parent))
            nb = self._entry_bytes(host, parts, lo, H)
            self._built(H, nb)
            self.prefix_cache.insert(ids, H, host, nb, shared=_kv_shared(host))
            self.entry_of[r] = (H, host)  # (S4-1: the slot's KV is this entry's below H)
            logger.info(
                f"prefix cache: entry at {H} tokens (resident slot {r}, KV from "
                f"{parent['n_tokens'] if parent else 0}: {(time.perf_counter() - t0) * 1000:.0f} ms); {self.tier_line()}"
            )
        except RuntimeError as e:
            logger.warning(f"prefix cache: no entry at {H} tokens ({str(e)[:160]})")

    def tier_line(self):
        """(Strata (나)) the host tier's state for the log: entries, bytes / budget, evictions, hits"""
        out = []
        if getattr(self, "tier", None) is not None:
            from qwen36_resident.prefix_cache import TRIM

            t = self.tier
            out.append(
                f"total {t.bytes / 1e9:.1f} / {t.budget / 1e9:.0f} GB, {t.stats['evictions']} evicted for it, "
                f"{TRIM.calls} trims"
            )
        for name, st in (("prefix", self.prefix_cache), ("swap", getattr(self, "swap", None))):
            if st is not None:
                out.append(
                    f"{name} {len(st)} entries {st.bytes / 1e9:.1f} / {st.budget / 1e9:.0f} GB, "
                    f"{st.stats['evictions']} evicted, {st.stats['hits']} hits"
                )
        return "host tier: " + "; ".join(out)

    def _parent(self, r, n_tokens):
        """(Strata (나)) the host entry slot r's pool KV agrees with below its length (restored from / stored at), as a
        snapshot parent for a new entry of n_tokens — None without HOST_SHARE or past n_tokens"""
        H, parent = self.entry_of.get(r, (0, None)) if HOST_SHARE else (0, None)
        return parent if parent is not None and 0 < H <= n_tokens else None

    def _reserve(self, store, n_tokens, parent=None):
        """(Strata (나)) room in the host tier for a new entry of a slot's state at n_tokens, made before its host
        copies are (HostTier.reserve: the budget holds while they are made, instead of being passed by an entry's bytes
        until its insert evicts) -> False: larger than the budget, skip it. No tier: True (the stores evict on insert)
        """
        tier = getattr(self, "tier", None)
        if tier is None or not hasattr(self.model, "snapshot_nbytes"):
            return True
        extra = getattr(self, "_tier_extra", 0)
        return tier.reserve(store, self.model.snapshot_nbytes(n_tokens, parent=parent) + extra)

    def _built(self, n_tokens, nbytes):
        """an entry of n_tokens built with nbytes: what it carries past its snapshot (taps) kept for the next reserve"""
        if getattr(self, "tier", None) is not None and hasattr(self.model, "snapshot_nbytes"):
            extra = int(nbytes) - self.model.snapshot_nbytes(n_tokens)
            self._tier_extra = max(getattr(self, "_tier_extra", 0), extra)

    def _entry_bytes(self, host, parts, lo, H):
        """(P2d) a prefix-cache entry's bytes, its window taps attached to it when the class keeps them"""
        nb = _host_bytes(host)
        if self.entry_taps is not None:
            tp = self.entry_taps(parts, lo, H)
            if tp:
                host["taps"] = tp
                nb += sum(_host_bytes(dict(enumerate(p["main"]))) for p in tp)
        return nb

    def _prefill_cached(self, ids, r, blocks, chunk):
        """prefill_whole through the host-tier prefix cache: the longest cached prefix h (a multiple of its block)
        restored into slot r (restore_slot through the request's blocks), the pipeline loaded from it and run from h;
        a prompt's last whole block H past h is snapshotted on the way (its prefill stops at H, hands off, the
        snapshot goes to host, the pipeline resumes from the slot) — then the usual handoff of the whole prompt"""
        pc, model, pp = self.prefix_cache, self.model, self.pp
        laps = getattr(self, "prefix_laps", None)  # (diagnostics: a list -> (part, seconds), synchronized)
        t_lap = [time.perf_counter()]

        def lap(name):
            if laps is not None:
                self.sync()
                now = time.perf_counter()
                laps.append((name, now - t_lap[0]))
                t_lap[0] = now

        ids = [int(t) for t in ids]
        n, ids_t = len(ids), torch.as_tensor(ids)
        self.entry_of.pop(r, None)
        h, snap = pc.lookup(ids)
        if h:
            logger.info(f"prefix cache: hit at {h} of {n} tokens (resident slot {r})")
        h0 = h  # (this pass's taps start at the restored prefix)
        entry_parts = snap.get("taps") if h else None
        H = max(pc.boundaries(n), default=0)
        if h and H - h < PREFIX_CACHE_STEP:
            H = 0
        if h:
            try:
                dev = model.snapshot_from_host(snap)
                lap("restore: host -> device")
                model.restore_slot(r, dev, table=blocks)
                lap("restore: into the slot")
                self.entry_of[r] = (h, snap)
            except RuntimeError as e:  # (device memory: prefill it all instead, the slot is overwritten anyway)
                logger.warning(f"prefix cache: restore at {h} tokens failed ({str(e)[:160]}); prefilling from 0")
                h = h0 = 0
                entry_parts = None
        if H > h and H < n and self.can_capture:
            # (M1) one pass to the end, the boundary captured on the way; its entry after the final handoff
            if h:
                self._load_prefix(h, r, blocks, snap)
                lap("load_prefix (hit)")
                pp.run_from(ids_t, h, chunk=self.resume_chunk(n - h, h, chunk), capture_at=H)
            else:
                pp.reset()
                pp.run(ids_t, chunk=chunk, capture_at=H)
            lap("prefill (the boundary captured)")
            state = self._captured(r, H, blocks)
            lap("captured state: into the slot, snapshot")
            pp.handoff(model, n, block_table=blocks, slot=r, from_tokens=h)  # (the slot holds KV < h: restored)
            lap("handoff")
            self._taps(r, h0, n, entry_parts)
            if state is not None and DEFER_HOST:
                self._pending.append(("store", (ids, H, r, list(blocks), entry_parts, h0, state)))
            elif state is not None:
                self._store(ids, H, r, blocks, entry_parts, h0, state=state)
                lap("entry: to host")
            return
        if H > h and H < n:
            if h:  # (the cached prefix, then on to the new boundary)
                pp.load_prefix(model, h, slot=r, block_table=blocks)
                lap("load_prefix (hit)")
                pp.run_from(ids_t[:H], h, chunk=self.resume_chunk(H - h, h, chunk))
            else:
                pp.reset()
                pp.run(ids_t[:H], chunk=chunk)
            lap("prefill to the new boundary")
            pp.handoff(model, H, block_table=blocks, slot=r, from_tokens=h)  # (the slot holds KV < h: restored)
            lap("handoff at the boundary")
            self._store(ids, H, r, blocks, entry_parts, h0)
            lap("snapshot: slot -> host")
            h = H  # (the slot holds the boundary's state either way)
        if h:
            self._load_prefix(h, r, blocks, snap if h == h0 else None)
            lap("load_prefix")
            pp.run_from(ids_t, h, chunk=self.resume_chunk(n - h, h, chunk))
        else:
            pp.reset()
            pp.run(ids_t, chunk=chunk)
        lap("prefill of the rest")
        pp.handoff(model, n, block_table=blocks, slot=r, from_tokens=h)  # (KV < h: restored / the boundary's handoff)
        lap("handoff")
        self._taps(r, h0, n, entry_parts)
        if H and H == n and H > h:  # (a prompt of whole blocks: its handed-off state is the boundary's)
            self._store(ids, H, r, blocks, entry_parts, h0)

    @property
    def can_batch(self):
        """whether the PP prefill streams several whole prompts through one pass (PPPrefill.run_batch; with the prefix
        cache only the prompts too short to use it, see prefill_batch)"""
        return PP_BATCH and hasattr(self.pp, "run_batch")

    def prefill_batch(self, items, chunk):
        """items [(prompt ids but the last, block table, slot)] at one PP chunk: one PP pass, each prompt handed off
        into its slot as reset + run + handoff of it alone would (run_batch resets the pipeline itself: a split prompt
        the plugin aborted mid-prefill, which the adapter only drops from pp_partial, leaves nothing behind)"""
        self.flush_stores()
        if self.prefix_cache is not None:
            # (a prompt of a whole cache block or more that hits restores its prefix through the cache, one by one; so
            # does a lone miss, which stores its boundary, and a miss of PREFIX_ALONE tokens or more. Two or more
            # shorter misses keep the batched pass with the shorter prompts, storing nothing: a burst of unique
            # prompts prefilled one by one to store each cost c32 2K prompts 2.6x the TTFT (2026-11-24); a
            # conversation's turns, arriving alone, are stored and hit)
            pc, blk = self.prefix_cache, self.prefix_cache.block
            long = [it for it in items if len(it[0]) >= blk]
            hits = [it for it in long if pc.peek([int(t) for t in it[0]])]  # (as _prefill_cached looks up)
            misses = [it for it in long if not any(it is h for h in hits)]
            big = [it for it in misses if PREFIX_ALONE and len(it[0]) >= PREFIX_ALONE]
            misses = [it for it in misses if not any(it is b for b in big)]
            alone = hits + big + (misses if len(misses) == 1 else [])
            for ids, blocks, r in alone:
                self._prefill_cached(ids, r, blocks, chunk)
            items = [it for it in items if len(it[0]) < blk] + (misses if len(misses) > 1 else [])
            if len(items) == 1:
                ids, blocks, r = items[0]
                self.pp.reset()
                self.pp.run(torch.as_tensor(ids), chunk=chunk)
                self.pp.handoff(self.model, len(ids), block_table=blocks, slot=r)
            if len(items) <= 1:
                return
        self.pp.run_batch([(torch.as_tensor(ids), blocks, r) for ids, blocks, r in items], self.model, chunk=chunk)

    def prefill_begin(self, r):
        self.flush_stores()
        self.pp.reset()

    def prefill_span(self, ids, first_chunk, n_seen, chunk):
        self.pp.run_span(torch.as_tensor(ids), first_chunk, n_seen, drain=False, chunk=chunk)

    def prefill_end(self, ids, first_chunk, n_tokens, r, blocks, chunk, taps=True):
        self.pp.run_span(torch.as_tensor(ids), first_chunk, n_tokens, drain=True, chunk=chunk)
        self.pp.handoff(self.model, n_tokens, block_table=blocks, slot=r)
        if taps:  # (the prefix-cache split path reports its own range)
            self._taps(r, 0, n_tokens)

    def swap_out(self, r, table, q, tokens, device_tok, seen=None):
        """Strata S3: slot r's state (positions < q consumed) into the swap store, keyed by those q tokens, with its next
        token: the host's if it saw it (tokens[q]), else the device's draw (device_tok: the slot's last step was
        device-sampled; its out word holds the token for position q), else unknown (None: a replay must carry it).
        tokens: the runner's view (prompt + the outputs it recorded), which lags the device under async scheduling;
        seen {position: token}: the device draws the adapter read for this slot, which fill that lag. False when the
        consumed tokens are not all known."""
        self.sync()
        seen = seen or {}
        toks = [int(t) for t in tokens[:q]]
        while len(toks) < q and len(toks) in seen:
            toks.append(int(seen[len(toks)]))
        nxt = int(tokens[q]) if len(tokens) > q else seen.get(q)
        self.swap_why = (
            f"q {q}, host tokens {len(tokens)}, seen {sorted(seen)[-3:]}, "
            f"device token {bool(device_tok and self.device_sampling)}"
        )
        if nxt is None and device_tok and self.device_sampling:
            k, u = divmod(r, self.launch_rows)
            out = self.model.out_tensor(k)
            if not isinstance(out, torch.Tensor):
                import ttnn

                out = ttnn.to_torch(ttnn.from_device(ttnn.get_device_tensors(out)[0]))
            w = out.reshape(-1)[: self.launch_rows * 4].reshape(self.launch_rows, 4)[u].to(torch.int64)
            self.swap_why += f", out word {w.tolist()}"
            if int(w[2]) == 1 and int(w[1]) == q:  # (active, and its token is for position q)
                nxt = int(w[0])
        if len(toks) < q or q <= 0 or len(tokens) > q + 1:  # (more tokens than the state consumed + 1: inconsistent)
            return False
        t0 = time.perf_counter()
        parent = self._parent(r, q)
        if not self._reserve(self.swap, q, parent):
            self.swap_why += f"; larger than the budget; {self.tier_line()}"
            return False
        host = self.model.snapshot_to_host(self.model.snapshot_slot(r, n_tokens=q, table=table, parent=parent))
        nb = _host_bytes(host)
        self._built(q, nb)
        kept = self.swap.insert(toks, nxt, host, nb, shared=_kv_shared(host))
        self.swap_why += (
            f"; KV from {parent['n_tokens'] if parent else 0}: {(time.perf_counter() - t0) * 1000:.0f} ms; "
            f"{self.tier_line()}"
        )
        return kept

    # ------------------------------------------------------------------ Strata S4-1: entries through answers
    def forget(self, r):
        """slot r's answer-cache bookkeeping dropped (a new prompt / a release)"""
        self.entry_of.pop(r, None)
        self.cross.pop(r, None)

    def cross_snapshot(self, r, B, dev=None):
        """slot r's state reached boundary B (B tokens consumed): its recurrent state to host (dev: a snapshot_state /
        vrows_snapshot result already taken, else the plain build's slot r now), kept as the slot's latest boundary"""
        t0 = time.perf_counter()
        try:
            dev = self.model.snapshot_state(r) if dev is None else dev
            self.cross[r] = (int(B), self.model.snapshot_to_host(dev))
        except RuntimeError as e:  # (device memory: no entry through this boundary)
            logger.warning(f"answer cache: no state at {B} tokens for resident slot {r} ({str(e)[:160]})")
            return
        st = self.answer_stats
        st["crossings"] += 1
        st["cross_ms"] += (time.perf_counter() - t0) * 1000

    def answer_store(self, r, tokens, table):
        """a finished request's entry at its latest boundary B (its state snapshotted there; tokens: what it consumed,
        at least B of them; table: its block table, its KV still in the pool): B past the entry its KV agrees with, at
        most ANSWER_MAX_KV new positions, not cached yet -> inserted with that entry's KV pieces + the pool's past it"""
        c = self.cross.pop(r, None)
        if c is None:
            return False
        B, state = c
        H, parent = self.entry_of.get(r, (0, None))
        pc, st = self.prefix_cache, self.answer_stats
        tokens = [int(t) for t in tokens]
        if B <= H or len(tokens) < B or B - H > ANSWER_MAX_KV or pc.peek(tokens[: B + 1]) >= B:
            st["skipped"] += 1
            return False
        t0 = time.perf_counter()
        if not self._reserve(pc, B, parent):
            st["skipped"] += 1
            return False
        try:
            host = self.model.entry_from(state, table, B, parent=parent)
            nb = _host_bytes(host)
            if state.get("taps"):  # (S4-1b: the drafter ring kept at the boundary, for a hit's promotion)
                host["taps"] = state["taps"]
                nb += sum(_host_bytes({"k": k, "v": v}) for p in state["taps"] for k, v in p.get("ring", ()))
            self._built(B, nb)
            pc.insert(tokens[:B], B, host, nb, shared=_kv_shared(host))
        except RuntimeError as e:
            logger.warning(f"answer cache: no entry at {B} tokens ({str(e)[:160]})")
            return False
        st["entries"] += 1
        st["entry_ms"] += (time.perf_counter() - t0) * 1000
        logger.info(
            f"answer cache: entry at {B} tokens (resident slot {r}, KV from {H}: "
            f"{(time.perf_counter() - t0) * 1000:.0f} ms; {st['crossings']} boundary states "
            f"{st['cross_ms'] / max(1, st['crossings']):.0f} ms each; {st.get('rings', 0)} drafter rings "
            f"{st.get('ring_ms', 0.0) / max(1, st.get('rings', 0)):.0f} ms each; taps {bool(state.get('taps'))})"
        )
        return True

    def swap_restore(self, r, key, table):
        """a swap entry back into slot r (its state, its KV pages into the slot's blocks `table`)"""
        host = self.swap.take(key)
        self.model.restore_slot(r, self.model.snapshot_from_host(host), table=table)
        if HOST_SHARE:  # (Strata (나): the slot's KV is this entry's below its length — a later entry's parent)
            self.entry_of[r] = (int(host.get("n_tokens", 0)), host)

    def clear_slot(self, r):
        self.model.clear_slot(r)

    def first_tokens(self, feed, launches, preserve_launches):
        """the first-token launches of the slots in feed {slot: (token, position)}: [len(feed), vocab] logits"""
        self.model.step(self._token_states(feed, launches, preserve_launches), launches=launches)
        self.sync()
        return self._logits(list(feed))

    def decode(self, feed, launches, preserve_launches=()):
        if feed is None:
            self.model.step(None, launches=launches)
        else:
            self.model.step(self._token_states(feed, launches, preserve_launches), launches=launches)

    def _logits(self, slots):
        """[len(slots), vocab] logits of the given slots, read from their launches only"""
        R = self.launch_rows
        ks = sorted({r // R for r in slots})
        if LOGITS_ROWS and getattr(self.model, "logits_rows", False):
            # (다-3) per launch only the rows asked for (the host's vocab gather of a whole launch cost ~20 ms)
            parts, idx = [], {}
            for k in ks:
                rows = sorted({r % R for r in slots if r // R == k})
                for u in rows:
                    idx[k * R + u] = sum(len(p) for p in parts) + rows.index(u)
                parts.append(rows)
            lg = torch.cat([self.model.logits(launches=[k], rows=rows) for k, rows in zip(ks, parts)])
            lg = lg[:, :, : self.vocab_chip].reshape(lg.shape[0], -1)[:, : self.vocab].float()
            return lg[torch.as_tensor([idx[r] for r in slots], dtype=torch.long)].clone()
        lg = self.model.logits(launches=ks)  # [R * len(ks), n, vocab_chip] in the order of ks
        lg = lg[:, :, : self.vocab_chip].reshape(lg.shape[0], -1)[:, : self.vocab].float()
        idx = [ks.index(r // R) * R + r % R for r in slots]
        return lg[torch.as_tensor(idx, dtype=torch.long)].clone()

    def read_logits(self, slots):
        self.sync()
        return self._logits(slots)

    def logits_from(self, read):
        return read

    def set_sampling(self, per_slot):
        default = (0.0, 1, 1.0, 0)
        self.model.set_sampling(rows=[per_slot.get(r, default) for r in range(self.n_slots)])

    def read_tokens(self, slots, async_read):
        """enqueue the reads of the out words (token, position, active, 0 per row) of the slots' launches: (slots,
        {launch: host read}, events)"""
        ks = sorted({r // self.launch_rows for r in slots})
        reads, events = {}, []
        for k in ks:
            out = self.model.out_tensor(k)
            if isinstance(out, torch.Tensor):  # a fake model's host-side out words
                reads[k] = out.clone()
                continue
            import ttnn

            chip0 = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))
            reads[k] = ttnn.from_device(ttnn.get_device_tensors(out)[0], blocking=not async_read)
            if async_read:
                events.append(ttnn.record_event(self.mesh, 0, device_range=chip0))
        return slots, reads, events

    def read_events(self, read):
        return read[2]

    def tokens_from(self, read):
        return [tok for tok, _ in self.token_words_from(read)]

    def token_words_from(self, read):
        """[(token, its position)] of the read slots (the out words: token, position + 1 of the step's row)"""
        slots, reads, _ = read
        rows = {}
        for k, host in reads.items():
            if not isinstance(host, torch.Tensor):
                import ttnn

                host = ttnn.to_torch(host)
            rows[k] = host.reshape(-1)[: self.launch_rows * 4].reshape(self.launch_rows, 4).to(torch.int64)
        out = []
        for r in slots:
            w = rows[r // self.launch_rows][r % self.launch_rows]
            if int(w[2]) != 1:
                raise RuntimeError(f"slot {r}: its launch's out word is not active ({w.tolist()})")
            out.append((int(w[0]), int(w[1])))
        return out
