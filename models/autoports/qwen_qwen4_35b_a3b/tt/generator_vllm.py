# SPDX-License-Identifier: Apache-2.0
"""vLLM adapter for Qwen4-35B-A3B on a P300 (1x2 mesh, TP=2), loaded by vllm-tt-plugin through
TT_MODEL_CLASS_OVERRIDES="Qwen4MoeForConditionalGeneration=models.autoports.qwen_qwen4_35b_a3b.tt.generator_vllm:Qwen4ForCausalLM"

Contract: vllm-tt-plugin docs/MODEL_INTERFACE.md (+ MODEL_EXECUTION / LIFECYCLE / CAPABILITIES / DECODE_RELOAD_CONTRACT).
Design notes: docs/SERVING_NOTES.md section 2 (interface checklist) and section 7 (this adapter).

State: one tt.prefill.Qwen4State (GDN recurrent + conv state per slot, PLE conv state per slot, paged K/V + indexer
caches of the 10 QSA layers addressed by vLLM block ids, host page table per slot). vLLM's KV allocation
(num_blocks, 1, 64, 256) x 40 layers is mapped onto it: only the 10 QSA layers get paged storage.

Rows vs slots: prefill row i writes state slot empty_slots[i] (preserve_prefill_state_slots keeps a continuing chunk
in its slot); decode row i == slot i after the slot_remap gather that decode_forward applies first.

Prefix caching: vLLM caches only the QSA K/V blocks. GDN/conv/PLE state is snapshotted by the model at 64-token block
boundaries (end of each prefill row's last full block, and in the scaffold decode every time a slot crosses a block
boundary), keyed by a hash of the token prefix, in a small LRU pool of device tensors. vllm_tt_plugin.prefix_hit_clip
(registered at import) clips vLLM's hit to the longest snapshotted prefix. A prefill row with start_pos > 0 is either a
continuation (the slot holds exactly tokens[:start_pos]), a snapshot restore, or - if neither (snapshot evicted between
the clip and the prefill) - a recompute from position 0 (logged; correct, slower).

Decode goes through a DecodeBackend (step / warmup / remap / release):
  - ScaffoldDecodeBackend (QWEN4_DECODE_BACKEND=scaffold, default until the fused decoder runs all 40 layers):
    TEMPORARY SCAFFOLD FOR API BRING-UP. Each active row runs Qwen4Prefill at T=1, logits go back to the host and the
    plugin samples on the host. Untraced, one weight pass per active user. This is NOT the model's decode path and its
    speed says nothing about Qwen4 decode.
  - FusedDecodeBackend (QWEN4_DECODE_BACKEND=fused): tt.fused.decoder.Qwen4Decoder, traced, device-sampled (top_k <= 32).
    Written against the decoder API plus the additions listed in FusedDecodeBackend.REQUIRED; it refuses to start
    while any of them is missing.
The class capabilities depend on the backend (read at import, so set the env var before launching the server).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import sys
import threading
import time
from collections import OrderedDict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.dirname(HERE)
for _p in (os.path.join(MODEL_DIR, "reference"), HERE, MODEL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

log = logging.getLogger("qwen4.vllm")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[qwen4-adapter] %(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False

BACKEND = os.environ.get("QWEN4_DECODE_BACKEND", "scaffold")
if BACKEND not in ("scaffold", "fused"):
    raise ValueError(f"QWEN4_DECODE_BACKEND={BACKEND!r}: expected scaffold or fused")

BLOCK = 64  # Qwen4State paged block size (tt/prefill.py BLOCK); --block-size must match
SLOTS = 32  # Qwen4State slots == fused decoder rows
VOCAB = 248320
N_LAYERS = 40
KV_HEADS, HEAD_DIM, TP = 2, 256, 2
DEVICE_TOP_K = 32  # fused LmHead sampler: top-32 candidates per row (tt/fused/lmhead.py)
# KV pool in tokens (shared by all users). Per token per chip: 10 QSA layers x (K 512 B + V 512 B + raw idx 256 B +
# compressed idx 128 B padded to 1/2 of a tile row ... ) ~= 14 KB. Sized from the DRAM measured free after load
# (SERVING_NOTES section 7); override with QWEN4_KV_TOKENS.
DEFAULT_KV_TOKENS = 262144
SNAPSHOTS = int(os.environ.get("QWEN4_SNAPSHOTS", "48"))  # ~32 MB per snapshot per chip


# Worker-L1 margin (SERVING_NOTES 7.14): every decode bucket adds L1 buffers and global semaphores below the static
# CB regions of the fused programs; a clash only throws when a program is launched. The adapter records the highest
# CB end any fused program's check_l1 reported and, after decode warm-up, reads the allocator's lowest occupied L1
# address (memory view block table, bank-relative + allocator base). warmup_model_decode refuses to serve when the
# margin is below QWEN4_L1_MIN_MARGIN bytes (default 2048); log_stats prints it again.
L1_MIN_MARGIN = int(os.environ.get("QWEN4_L1_MIN_MARGIN", "2048"))
_L1 = {"cb_end": 0, "cb_label": None, "known_low": None}


def _track_check_l1():
    from tt.fused import common as fc

    if getattr(fc.LayoutAlloc.check_l1, "_q4_tracked", False):
        return
    orig = fc.LayoutAlloc.check_l1

    def check_l1(self, md, l1_addrs, label=""):
        r = orig(self, md, l1_addrs, label)
        if r is not None:
            end, lim = r
            if end > _L1["cb_end"]:
                _L1["cb_end"], _L1["cb_label"] = end, label
            if lim is not None and (_L1["known_low"] is None or lim < _L1["known_low"]):
                _L1["known_low"] = lim
        return r

    check_l1._q4_tracked = True
    fc.LayoutAlloc.check_l1 = check_l1


def l1_margin(ttnn, md):
    """(margin bytes, lowest occupied L1, allocator-view lowest, highest CB end, its program); margin None if
    unknown. The lowest occupied address is the min of the allocator view and the addresses check_l1 saw."""
    low_view = None
    try:
        v = ttnn.get_memory_view(md, ttnn.BufferType.L1)
        base = ttnn.get_allocator_base_address(md, ttnn.BufferType.L1)
        rel = [int(b["address"]) for b in v.block_table if b.get("allocated") == "yes"]
        low_view = base + min(rel) if rel else None
    except Exception as e:  # noqa: BLE001
        log.warning("L1 memory view unavailable: %s", e)
    lows = [x for x in (low_view, _L1["known_low"]) if x is not None]
    low = min(lows) if lows else None
    end = _L1["cb_end"] or None
    margin = low - end if (low is not None and end is not None) else None
    return margin, low, low_view, end, _L1["cb_label"]


def _l1_str(m):
    margin, low, low_view, end, label = m
    f = lambda x: f"{x:#x}" if x is not None else None  # noqa: E731
    return (
        f"L1 margin {margin} B ({margin / 1024:.1f} KB): lowest occupied {f(low)} (allocator view {f(low_view)}, "
        f"check_l1 {f(_L1['known_low'])}), highest CB end {f(end)} ({label})"
        if margin is not None
        else f"L1 margin unknown: lowest {f(low)}, CB end {f(end)}"
    )


def _caps(backend):
    caps = {
        "supports_chunked_prefill": True,
        "preserve_prefill_state_slots": True,
        "supports_prefill_sampling_mask": True,
        "supports_prefix_caching": True,
        "prefix_cache_recurrent_state_in_model": True,
        "supports_async_decode": True,
        "supports_device_penalties": False,
        "max_device_top_k": DEVICE_TOP_K,
    }
    # The scaffold has no device sampler: every step returns logits and the plugin samples on the host.
    caps["supports_sample_on_device"] = backend == "fused"
    return caps


# ----------------------------------------------------------------------------------------------------------------
# Recurrent-state snapshots for prefix caching
# ----------------------------------------------------------------------------------------------------------------


def prefix_key(tokens, m):
    a = np.asarray(tokens[:m], dtype=np.int64)
    return hashlib.blake2b(a.tobytes(), digest_size=16).digest() + m.to_bytes(8, "little")


def snap_key(tokkey, blocks):
    """Snapshot identity: token prefix + the physical K/V blocks the state was computed against."""
    return tokkey + hashlib.blake2b(np.asarray(blocks, dtype=np.int64).tobytes(), digest_size=8).digest()


class SnapshotStore:
    """LRU of {snap_key: (m, prefix_key, device tensors)}. Several snapshots of one token prefix can coexist (one per
    block set: concurrent requests that computed the same prefix independently). prefix_hit_clip (scheduler thread)
    reads only the token keys and lengths."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.lock = threading.Lock()
        self.entries = OrderedDict()  # snap_key -> (m, prefix_key, payload)
        self.stats = dict(saved=0, restored=0, evicted=0, clip_calls=0, clip_hits=0, clip_tokens=0)

    def lengths(self):
        with self.lock:
            return sorted({e[0] for e in self.entries.values()}, reverse=True)

    def has(self, skey):
        with self.lock:
            return skey in self.entries

    def has_prefix(self, tokkey):
        """True if any snapshot of this token prefix exists; refreshes them (a clip hit is restored next)."""
        with self.lock:
            hit = [k for k, e in self.entries.items() if e[1] == tokkey]
            for k in hit:
                self.entries.move_to_end(k)
            return bool(hit)

    def get_prefix(self, tokkey):
        """Most recently used snapshot of this token prefix, whatever its K/V blocks (None if none)."""
        with self.lock:
            hit = [k for k, e in self.entries.items() if e[1] == tokkey]
            if not hit:
                return None
            self.entries.move_to_end(hit[-1])
            return self.entries[hit[-1]]

    def get(self, skey):
        with self.lock:
            e = self.entries.get(skey)
            if e is not None:
                self.entries.move_to_end(skey)
            return e

    def put(self, skey, m, tokkey, payload, free):
        evict = []
        with self.lock:
            if skey in self.entries:
                evict.append(self.entries.pop(skey)[2])
            self.entries[skey] = (m, tokkey, payload)
            while len(self.entries) > self.capacity:
                evict.append(self.entries.popitem(last=False)[1][2])
                self.stats["evicted"] += 1
            self.stats["saved"] += 1
        for p in evict:
            free(p)

    def clear(self, free):
        with self.lock:
            items = list(self.entries.values())
            self.entries.clear()
        for e in items:
            free(e[2])

    def clip(self, token_ids, n):
        """Longest snapshotted prefix m <= n (block aligned), else 0."""
        self.stats["clip_calls"] += 1
        toks = list(token_ids)
        for m in self.lengths():
            if m <= n and self.has_prefix(prefix_key(toks, m)):
                self.stats["clip_hits"] += 1
                self.stats["clip_tokens"] += m
                return m
        return 0


_STORE = SnapshotStore(SNAPSHOTS)
# QWEN4_SNAP_DEBUG=1: log the K/V blocks of every snapshot saved and of every block-mismatched lookup (diagnostic)
SNAP_DEBUG = os.environ.get("QWEN4_SNAP_DEBUG", "0") == "1"
_SNAP_BLOCKS = {}


def _prefix_hit_clip(token_ids, n):
    return _STORE.clip(token_ids, n)


try:  # the clip runs in the engine-core process (scheduler); with the uni executor the worker lives there too
    import vllm_tt_plugin

    vllm_tt_plugin.prefix_hit_clip = _prefix_hit_clip
except ImportError:  # offline tests without the plugin
    pass


# ----------------------------------------------------------------------------------------------------------------
# Slot-indexed device state helpers (shared by both backends)
# ----------------------------------------------------------------------------------------------------------------


class SlotState:
    """Snapshot / restore / gather of the slot-indexed tensors of a Qwen4State:
    gdn_rec[li] [32, nv, 128, 128] fp32 (slot dim 0); gdn_conv[li] [3, 1, 32, C], ple_conv[li] [9, 1, 32, C] bf16
    (slot dim 2); ple_ctx (host dict slot -> last 2 tokens)."""

    def __init__(self, ttnn, prefill, state):
        self.ttnn, self.P, self.S = ttnn, prefill, state

    def _slice0(self, t, s):
        sh = list(t.shape)
        return self.ttnn.slice(t, [s, 0, 0, 0], [s + 1] + sh[1:])

    def snapshot(self, slot):
        """Host copy of the slot's state (no device buffer outlives the call: buffers allocated after the decode
        trace capture and alive at replay can be overwritten by it; the plugin's allocation tracker refuses them)."""
        P, S, ttnn = self.P, self.S, self.ttnn

        def host(t):
            h = ttnn.from_device(t)
            del t
            return h

        return dict(
            rec={li: host(ttnn.clone(self._slice0(t, slot))) for li, t in S.gdn_rec.items()},
            conv={li: host(P.read_slot_rows(t, slot, False)) for li, t in S.gdn_conv.items()},
            ple={li: host(P.read_slot_rows(t, slot, False)) for li, t in S.ple_conv.items()},
            ctx=S.ple_ctx.get(slot).clone() if slot in S.ple_ctx else None,
        )

    def free(self, snap):
        snap.clear()  # host tensors

    def restore(self, slot, snap):
        ttnn, P, S = self.ttnn, self.P, self.S
        md = self.P.mesh
        for li, t in S.gdn_rec.items():
            d = ttnn.to_device(snap["rec"][li], md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.fill_cache(t, d, slot)  # the same in-place slot write prefill uses for the GDN state
            del d
        for li, t in S.gdn_conv.items():
            d = ttnn.to_device(snap["conv"][li], md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            P.write_slot_rows(t, d, slot)
            del d
        for li, t in S.ple_conv.items():
            d = ttnn.to_device(snap["ple"][li], md, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            P.write_slot_rows(t, d, slot)
            del d
        if snap["ctx"] is not None:
            S.ple_ctx[slot] = snap["ctx"].clone()
        else:
            S.ple_ctx.pop(slot, None)

    def gather(self, perm):
        """Slot i takes the state of old slot perm[i] (full permutation over the 32 slots)."""
        ttnn, S = self.ttnn, self.S
        RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        for t in S.gdn_rec.values():
            parts = [self._slice0(t, int(p)) for p in perm]
            new = ttnn.concat(parts, dim=0)
            ttnn.copy(new, t)
            del parts, new  # slices may be views of t: freed by refcount, never ttnn.deallocate
        for t in list(S.gdn_conv.values()) + list(S.ple_conv.values()):
            n, _, _, C = t.shape
            r = ttnn.to_layout(t, RM)
            parts = [ttnn.slice(r, [0, 0, int(p), 0], [n, 1, int(p) + 1, C]) for p in perm]
            new = ttnn.to_layout(ttnn.concat(parts, dim=2), TILE)
            ttnn.copy(new, t)
            del parts, new, r
        old = dict(S.ple_ctx)
        S.ple_ctx.clear()
        for i, p in enumerate(perm):
            if int(p) in old:
                S.ple_ctx[i] = old[int(p)]


class _ThreadSampler:
    """QWEN4_PREFILL_PROFILE=1: while a prefill_forward runs, sample the other threads' Python frames every 2 ms (a
    sleeping poller costs the prefill nothing, tests/test_ttft_offline.py) to find threads that compete for the GIL:
    prefill dispatch is GIL-bound (a busy Python thread makes a 128-token prefill 285x slower, same test)."""

    def __init__(self):
        import collections

        self.c = collections.Counter()
        self.n = 0
        self.stop = threading.Event()
        self.me = threading.get_ident()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        names = {t.ident: t.name for t in threading.enumerate()}
        while not self.stop.wait(0.002):
            self.n += 1
            for tid, fr in sys._current_frames().items():
                if tid in (self.me, threading.get_ident()):
                    continue
                co = fr.f_code
                self.c[
                    (names.get(tid, str(tid)), f"{os.path.basename(co.co_filename)}:{fr.f_lineno} {co.co_name}")
                ] += 1

    def report(self):
        self.stop.set()
        self.th.join()
        return self.n, self.c.most_common(12)


def host_sample(logits, sp, rows):
    """Host sampling for the rare device-sampling request on a path that only has logits (prefill under
    sample_on_device_mode=all): temperature, top-k (<= 32), top-p, per row; greedy when temperature == 0."""
    out = torch.zeros(logits.shape[0], 1, dtype=torch.int64)

    def at(v, i, d):
        if v is None:
            return d
        if isinstance(v, (list, tuple)):
            return v[i] if i < len(v) else d
        if isinstance(v, torch.Tensor):
            return v.reshape(-1)[i].item() if v.numel() > 1 else v.item()
        return v

    for i in rows:
        lg = logits[i, -1].float()
        t = float(at(sp.temperature, i, 0.0))
        if t <= 0:
            out[i, 0] = int(lg.argmax())
            continue
        k = int(at(sp.top_k, i, DEVICE_TOP_K))
        k = k if 0 < k <= DEVICE_TOP_K else DEVICE_TOP_K
        v, ix = torch.topk(lg, k)
        p = torch.softmax(v / t, -1)
        tp = float(at(sp.top_p, i, 1.0))
        if tp < 1.0:
            c = torch.cumsum(p, -1)
            keep = (c - p) < tp
            keep[0] = True
            p = torch.where(keep, p, torch.zeros_like(p))
            p = p / p.sum()
        seed = at(sp.seed, i, None)
        g = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF) if seed is not None else None
        out[i, 0] = int(ix[torch.multinomial(p, 1, generator=g)])
    return out


# ----------------------------------------------------------------------------------------------------------------
# Decode backends
# ----------------------------------------------------------------------------------------------------------------


class DecodeBackend:
    """step(tokens[B,1], start_pos[B], page_table[B,W], sampling_params|None, reload flags) -> output handle;
    read(output) -> host [B,1] ids or [B,1,V] logits. Rows are slots (the adapter applied slot_remap already)."""

    device_sampling = False
    decode_batch_sizes = None

    def warmup(self, enable_trace):
        pass

    def remap(self, perm):
        pass

    def after_prefill(self, slot, end):
        pass

    def release(self):
        pass


class ScaffoldDecodeBackend(DecodeBackend):
    """TEMPORARY SCAFFOLD FOR API BRING-UP - not the Qwen4 decode path.
    Every active row runs Qwen4Prefill.prefill([token], slot=row, p0=pos) (one untraced pass over all weights per
    user), returns host logits, and the plugin samples on the host."""

    def __init__(self, ad):
        self.ad = ad
        self.steps = 0
        self.row_steps = 0
        self.t = 0.0

    def step(self, tokens, start_pos, page_table, sampling_params, reload_inputs, **_):
        if sampling_params is not None:
            raise RuntimeError("scaffold decode has no device sampler (supports_sample_on_device=False)")
        if not reload_inputs:
            raise RuntimeError("scaffold decode is host-sampled: every step must reload inputs")
        ad = self.ad
        B = tokens.shape[0]
        out = torch.zeros(B, 1, VOCAB, dtype=torch.float32)
        t0 = time.perf_counter()
        for i in range(B):
            pos = int(start_pos[i])
            if pos < 0:
                continue
            ad.set_page_table(i, page_table[i])
            h = ad.hist[i]
            if h is None or len(h) != pos:
                raise RuntimeError(
                    f"decode row {i}: slot state holds {None if h is None else len(h)} tokens, decode position {pos}"
                )
            tok = int(tokens[i, 0])
            out[i, 0] = ad.P.prefill([tok], i, pos)
            h.append(tok)
            if ad.decode_snapshots and len(h) % BLOCK == 0:
                ad.save_snapshot(i, len(h))
            self.row_steps += 1
        self.steps += 1
        self.t += time.perf_counter() - t0
        return out

    def read(self, out):
        return out


class FusedDecodeBackend(DecodeBackend):
    """Traced, device-sampled decode through tt.fused.decoder.Qwen4Decoder (buckets QWEN4_DECODE_BUCKETS, default
    1,2,8,32).

    Decoder API used (existing): Qwen4Decoder(md, L, state, B), .tokens/.params/.ple_emb,
    write_tokens(toks[32]), read_tokens() -> [32], capture(), exec_a(), exec_b(), run_a(), run_b(), release().
    Additions this backend needs (REQUIRED, checked at construction):
      write_positions(pos[32] int)   host -> device decode positions (qsa_pos and anything position-indexed);
                                     pos < 0 marks an inactive row: it must not write ANY slot state (GDN rec/conv,
                                     PLE conv, K/V/indexer caches, idx_rawbuf) and must not advance its position.
      write_page_table(pt[32, W])    host -> device page table (state.qsa_pt), W <= state.qsa_MB, zero padded.
      remap_slots(perm[32])          gather of decoder-owned per-slot tensors (idx_rawbuf, ...) so slot i takes old slot
                                     perm[i]; Qwen4State gdn_rec / gdn_conv / ple_conv / ple_ctx are gathered here.
      load_prefill_slot(slot, pos)   after a prefill left `slot` at position pos: fill decoder-only per-slot state
                                     (idx_rawbuf = raw indexer keys of the incomplete 4-group from state.idx_raw).
      read_logits() -> [32, V] fp32  full logits of the last step (LmHead dbg_logits), for host-sampled steps
                                     (top_k > 32, penalties, logprobs, structured output).
    """

    REQUIRED = ("write_positions", "write_page_table", "remap_slots", "load_prefill_slot", "read_logits")
    MASKED = ("GdnAttnLayer", "QsaAttnLayer")  # stateful programs that must honour the active mask for B > 1
    device_sampling = True

    def __init__(self, ad):
        from tt.fused.decoder import Qwen4Decoder
        from tt.fused.ple import PleHost

        import ttnn

        _track_check_l1()

        self.ttnn, self.ad = ttnn, ad
        missing = [m for m in self.REQUIRED if not hasattr(Qwen4Decoder, m)]
        if missing:
            raise NotImplementedError(f"Qwen4Decoder lacks {missing} (see FusedDecodeBackend docstring)")
        t0 = time.time()
        # the decoder builds its QSA layers itself (advance=True on the last one); logits_variant: host-sampled steps
        d1 = Qwen4Decoder(ad.mesh, ad.W.L, ad.state, B=1, logits_variant=True)
        self.dec = {1: d1}
        unmasked = [m for m in self.MASKED if m not in d1.mask_layers]
        if unmasked:
            # A B>1 step would also update the GDN/QSA state of slots that are not in the step (empty or mid-prefill
            # requests). Refuse multi-user serving rather than corrupt them.
            if ad.max_batch_size > 1:
                raise RuntimeError(
                    f"fused decode: {unmasked} do not honour the active-slot mask yet (mask_layers={d1.mask_layers}); "
                    f"serve with --max-num-seqs 1 (got {ad.max_batch_size})"
                )
            self.decode_batch_sizes = (1,)
        else:
            # QWEN4_DECODE_BUCKETS: decoder batch sizes (each its own programs + traces on the shared Qwen4State and
            # packed weights). A step runs the smallest bucket >= its batch: QSA splits a user's keys over 43 // B
            # cores, so a 2-user step on B=32 runs each user on one core (1 active: B=1 11.7, B=4 13.1, B=8 14.9,
            # B=32 28.9 ms). Rows are slots 0..B-1 (decode_forward's slot_remap), which every bucket >= B covers.
            # Each decoder instance after the first takes ~12.8 KB of L1 below the CBs (per-layer global semaphores
            # and receive slots; lowest L1 buffer 0x17ef80 -> -0x3200 per instance): the 5th instance overlaps the
            # GDN layer's CBs (end 0x1727c0) by 64 B (logs/val11.log, logs/val12.log), so at most 4 buckets.
            want = sorted({int(v) for v in os.environ.get("QWEN4_DECODE_BUCKETS", "1,2,8,32").split(",")} | {1})
            if want[-1] != SLOTS:
                raise ValueError(f"QWEN4_DECODE_BUCKETS {want} must include {SLOTS}")
            for Bk in want[1:]:
                self.dec[Bk] = Qwen4Decoder(ad.mesh, ad.W.L, ad.state, B=Bk, logits_variant=True)
            self.decode_batch_sizes = tuple(want)
        log.info(
            "fused decoder built in %.1f s: buckets %s, mask_layers %s",
            time.time() - t0,
            self.decode_batch_sizes,
            d1.mask_layers,
        )
        self.ple = PleHost(
            ad.ref,
            li=ad.cfg.ple_layers[0],
            ctx=ad.state.ple_ctx,
            preload=os.environ.get("QWEN4_PLE_PRELOAD", "0") == "1",
        )
        self.step_id = 0
        self.pending = None  # last submitted output handle whose token is still only on device
        self.active = np.zeros(SLOTS, dtype=bool)
        self.counts = dict(device=0, host=0, reload=0, pt_only=0, steady=0)
        self.last_bucket, self.bucket_steps, self.last_perm = None, {}, None
        self.by_ctx = {}  # (bucket, "dev"|"host", context bin in K) -> [steps, call seconds]
        # host time per step (s): inputs upload, token wait/read after exec_a, PLE ids+gather, PLE upload, whole call;
        # gap = wall time between the end of one decode_forward and the start of the next (outside the adapter)
        self.t = dict(inputs=0.0, read=0.0, ple=0.0, emb_up=0.0, call=0.0, gap=0.0)
        self.n_gap = 0
        self._t_end = None
        # QWEN4_FUSED_SYNC=1: host waits for each step's end before the next is enqueued. Was the workaround for the
        # decode hang (a DM RISC exiting with a NOC ack in flight; fixed in the kernels, fb557422f10 / 3f4b190848b /
        # 601c77e4f1e); off by default since (SERVING_NOTES 7.2).
        self.sync_each = os.environ.get("QWEN4_FUSED_SYNC", "0") == "1"
        # diagnosis: every step on the B=32 bucket (batch-invariance check: B=1 and B=32 are different programs)
        self.force_b32 = os.environ.get("QWEN4_FUSED_FORCE_B32", "0") == "1" and SLOTS in self.dec

    def warmup(self, enable_trace):
        for B, d in self.dec.items():
            if enable_trace:
                if d.traces is None:
                    t0 = time.time()
                    d.capture()
                    log.info("decode trace B=%d captured in %.1f s", B, time.time() - t0)
            else:
                d.run_a()
                d.run_b()
                if d.prog_bl:
                    d.run_b_logits()
        self.ttnn.synchronize_device(self.ad.mesh)

    def remap(self, perm):
        # remap_slots permutes Qwen4State.idx_rawbuf, shared by every bucket's decoder: once, not once per decoder
        next(iter(self.dec.values())).remap_slots(perm)

    def after_prefill(self, slot, end):
        """Qwen4Decoder.load_prefill_slot, with the idx_raw page read through the prefill page-copy program (runtime
        page offset) instead of ttnn.slice at the block index: that compiles one program per block id, i.e. after
        the decode capture (the trace allocation tracker refused the replay, logs/serve_qwen4_fused4.log).
        idx_rawbuf is a Qwen4State tensor shared by the decoder buckets: filled once."""
        ttnn, ad = self.ttnn, self.ad
        st = ad.state
        g0 = (end // 4) * 4
        for li, t in getattr(st, "idx_rawbuf", {}).items():
            x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).reshape(32, 4, -1)
            x[slot] = 0
            D = x.shape[-1]
            ppb = BLOCK * D // 1024  # TILE pages per block of idx_raw [nb, 1, BLOCK, D]
            for p in range(g0, end):
                blk = int(st.page_table[slot, p // BLOCK])
                page = ad.P.pc.copy(st.idx_raw[li], blk * ppb, [1, 1, BLOCK, D])
                row = ttnn.to_torch(ttnn.get_device_tensors(page)[0]).reshape(BLOCK, -1)[p % BLOCK]
                del page
                x[slot, p % 4] = row.to(x.dtype)
            host = ttnn.from_torch(
                x.reshape(32, -1).contiguous(),
                dtype=t.dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(ad.mesh),
            )
            ttnn.copy_host_to_device_tensor(host, t)

    def _params(self, sp, start_pos, B):
        from tt.fused.lmhead import make_params

        p = make_params(SLOTS, temperature=0.0)
        rs = np.random.default_rng()

        def col(v, i, d):
            if isinstance(v, (list, tuple)):
                return v[i] if i < len(v) else d
            return v if v is not None else d

        for r in range(min(B, SLOTS)):
            t = float(col(sp.temperature, r, 0.0))
            k = int(col(sp.top_k, r, DEVICE_TOP_K))
            seed = col(sp.seed, r, None)
            s = (int(seed) & 0xFFFFFFFFFFFFFFFF) if seed is not None else int(rs.integers(0, 2**63))
            row = make_params(1, temperature=t, top_k=k, top_p=float(col(sp.top_p, r, 1.0)), seeds=[s] * 32)
            p[r] = row[0]
            # counter from the absolute position: a request's random stream survives remaps and resumes
            p[r, 7] = max(int(start_pos[r]), 0)
        return p

    def step(
        self,
        tokens,
        start_pos,
        page_table,
        sampling_params,
        reload_inputs,
        reload_page_table,
        reload_sampling_params,
        reset_sampling_state,
    ):
        from tt.fused.lmhead import write_params
        from tt.fused.ple import write_emb

        ttnn, ad = self.ttnn, self.ad
        tc0 = time.perf_counter()
        if self._t_end is not None:
            self.t["gap"] += tc0 - self._t_end
            self.n_gap += 1
        B = tokens.shape[0]
        Bk = SLOTS if self.force_b32 else next(k for k in self.decode_batch_sizes if k >= max(B, 1))
        if Bk not in self.dec:
            raise RuntimeError(f"decode batch {B}: no bucket {Bk} (buckets {self.decode_batch_sizes})")
        d = self.dec[Bk]
        if Bk != self.last_bucket and not reload_inputs:
            # the previous step's sampled tokens are resident in the previous bucket's token buffer only
            raise RuntimeError(f"decode bucket {self.last_bucket} -> {Bk} without reload_inputs")
        if Bk != self.last_bucket or self.last_perm is not None:
            # one line per bucket switch or slot remap (served_ds2 hang: SERVING_NOTES 7.11)
            pa = np.asarray(start_pos).reshape(-1)[:B]
            perm = self.last_perm
            log.info(
                "decode switch step %d: bucket %s -> %d, B %d, pos %s, remap %s, reload inputs %s pt %s params %s reset %s",
                self.step_id,
                self.last_bucket,
                Bk,
                B,
                [int(x) for x in pa],
                None if perm is None else perm[: max(B, 8)],
                bool(reload_inputs),
                bool(reload_page_table),
                bool(reload_sampling_params),
                bool(reset_sampling_state),
            )
            self.last_perm = None
        self.last_bucket = Bk
        self.bucket_steps[Bk] = self.bucket_steps.get(Bk, 0) + 1
        if d.traces is None:
            raise RuntimeError(f"decode bucket {Bk} has no captured trace (warmup_model_decode(enable_trace=True))")
        host_sampled = sampling_params is None
        if reload_inputs:
            self.counts["reload"] += 1
            self._resolve_pending()
            pt = np.zeros((SLOTS, page_table.shape[1]), dtype=np.int32)
            pt[:B] = np.asarray(page_table, dtype=np.int32)[:B]
            toks = torch.zeros(SLOTS, dtype=torch.int64)
            toks[:B] = torch.as_tensor(tokens).reshape(-1)[:B].long()
            pos = np.full(SLOTS, -1, dtype=np.int64)
            pos[:B] = np.asarray(start_pos, dtype=np.int64)[:B]
            self.active = pos >= 0
            d.write_tokens(toks)
            d.write_positions(pos)
            d.write_page_table(pt)
            step_tokens = {s: int(toks[s]) for s in range(SLOTS) if self.active[s]}
        else:
            if reload_page_table:
                self.counts["pt_only"] += 1
                pt = np.zeros((SLOTS, page_table.shape[1]), dtype=np.int32)
                pt[:B] = np.asarray(page_table, dtype=np.int32)[:B]
                d.write_page_table(pt)
            else:
                self.counts["steady"] += 1
            step_tokens = None  # resident on device: read after exec_a (sampled by the previous step)
        if not host_sampled and (reload_sampling_params or reset_sampling_state):
            write_params(d.params, self._params(sampling_params, start_pos, B), ad.mesh)
        tc1 = time.perf_counter()
        d.exec_a()
        if step_tokens is None:
            prev = d.read_tokens()  # waits for the previous step's sampler (ordered after exec_a on the queue)
            if self.pending is not None:
                self.pending.host = prev.clone()
                self.pending = None
            step_tokens = {s: int(prev[s]) for s in range(SLOTS) if self.active[s]}
        tc2 = time.perf_counter()
        for s, t in step_tokens.items():
            if ad.hist[s] is not None:
                ad.hist[s].append(t)
        emb = self.ple.emb_step(step_tokens)
        tc3 = time.perf_counter()
        write_emb(d.ple_emb, emb, ad.mesh)
        tc4 = time.perf_counter()
        d.exec_b(logits=host_sampled)
        if self.sync_each:
            ttnn.synchronize_device(ad.mesh)
        self.step_id += 1
        out = _FusedOut(self.step_id, B, Bk, not host_sampled)
        if out.is_tokens:
            self.pending = out
            self.counts["device"] += 1
        else:
            self.counts["host"] += 1
        t_end = time.perf_counter()
        for k, v in (
            ("inputs", tc1 - tc0),
            ("read", tc2 - tc1),
            ("ple", tc3 - tc2),
            ("emb_up", tc4 - tc3),
            ("call", t_end - tc0),
        ):
            self.t[k] += v
        # per-step call time by (bucket, sampling path, context bin of the longest row, 16K bins): the served decode
        # cost at long contexts (host-sampled steps read full logits and sample on the host: not overlapped)
        try:
            cmax = int(np.max(np.asarray(start_pos)[:B])) if B else 0
        except (TypeError, ValueError):
            cmax = 0
        hk = (Bk, "host" if host_sampled else "dev", cmax // 16384 * 16)
        h = self.by_ctx.setdefault(hk, [0, 0.0])
        h[0] += 1
        h[1] += t_end - tc0
        self._t_end = t_end
        return out

    def stats(self):
        n = max(self.step_id, 1)
        ms = {k: round(1e3 * v / (self.n_gap if k == "gap" else n), 3) for k, v in self.t.items() if k != "gap"}
        ms["gap"] = round(1e3 * self.t["gap"] / max(self.n_gap, 1), 3)
        ctx = {f"B{b}/{p}/{c}K": f"{n}x{1e3 * t / n:.1f}ms" for (b, p, c), (n, t) in sorted(self.by_ctx.items())}
        return (
            f"fused: steps {self.step_id} {self.counts} buckets {dict(sorted(self.bucket_steps.items()))} "
            f"host ms/step {ms} by ctx {ctx}"
        )

    def _resolve_pending(self):
        if self.pending is not None:
            self.pending.host = self.dec[self.pending.bucket].read_tokens()
            self.pending = None

    def read(self, out):
        if out.host is None:
            if out.is_tokens:
                if self.pending is not out:
                    raise RuntimeError("decode output read after a later step overwrote its token buffer")
                self._resolve_pending()
            else:
                out.host = self.dec[out.bucket].read_logits()
        if out.is_tokens:
            return out.host[: out.B].reshape(-1, 1).long()
        return out.host[: out.B].reshape(out.B, 1, -1).float()

    def release(self):
        for d in self.dec.values():
            d.release()


class _FusedOut:
    def __init__(self, step_id, B, bucket, is_tokens):
        self.step_id, self.B, self.bucket, self.is_tokens, self.host = step_id, B, bucket, is_tokens, None


# ----------------------------------------------------------------------------------------------------------------
# Adapter
# ----------------------------------------------------------------------------------------------------------------


class Qwen4ForCausalLM:
    model_capabilities = _caps(BACKEND)
    decode_input_update_contract = 1

    def __init__(
        self, hf_config=None, mesh_device=None, max_batch_size=SLOTS, max_seq_len=32768, *, vllm_config=None, prefix=""
    ):
        # vllm_config/prefix, embed_input_ids, forward, compute_logits exist only for vLLM's model-protocol check of the
        # checkpoint architecture (ModelConfig validation runs before the plugin's TT<arch> rewrite). The plugin builds
        # the adapter through initialize_vllm_model.
        if vllm_config is not None:
            raise TypeError("Qwen4ForCausalLM is built by vllm-tt-plugin through initialize_vllm_model")
        from prefill import Qwen4Prefill  # noqa: F401  (import check before the long weight load)
        from qwen4_ref import DEFAULT_CKPT, Qwen4Ref
        from weights import Qwen4Weights, dram_used_per_chip

        import ttnn

        self.ttnn = ttnn
        self.model_capabilities = dict(type(self).model_capabilities)
        self.mesh = mesh_device
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.max_blocks = math.ceil(max_seq_len / BLOCK)
        ckpt = os.environ.get("QWEN4_CKPT_DIR", DEFAULT_CKPT)
        t0 = time.time()
        self.W = Qwen4Weights(mesh_device, ckpt=ckpt)
        self.cfg = self.W.cfg
        c = self.cfg
        if (c.vocab_size, c.n_layers) != (VOCAB, N_LAYERS):
            raise ValueError(f"checkpoint {ckpt}: vocab {c.vocab_size}, layers {c.n_layers}")
        self.W.load_all(verbose=False)
        self.ref = Qwen4Ref(ckpt_dir=ckpt, cache_dense=False)  # host tables (token embedding, PLE)
        used, tot = dram_used_per_chip(mesh_device)
        log.info(
            "backend=%s weights loaded in %.1f s; DRAM/chip %.2f / %.2f GiB (free %.2f)",
            BACKEND,
            time.time() - t0,
            used / 2**30,
            tot / 2**30,
            (tot - used) / 2**30,
        )
        self.state = None
        self.P = None
        self.slots = None
        self.backend = None
        self.hist = [None] * SLOTS  # tokens whose effect the slot's recurrent state holds
        self.decode_snapshots = os.environ.get("QWEN4_DECODE_SNAPSHOTS", "1") == "1"
        self.snapshot_split = os.environ.get("QWEN4_SNAPSHOT_SPLIT", "1") == "1"
        # no snapshot (and no row split for one) below this many tokens: a snapshot costs a host copy of the slot's
        # whole GDN/PLE state on the TTFT path, worth it only when recomputing the prefix costs more
        self.snapshot_min = int(os.environ.get("QWEN4_SNAPSHOT_MIN", "1024"))
        # QWEN4_SNAP_XBLOCK=1 (default): a row whose page table matches no snapshot's K/V blocks restores the newest
        # snapshot of the same token prefix instead of recomputing from 0; 0 = strict block pairing (old behaviour)
        self.snap_xblock = os.environ.get("QWEN4_SNAP_XBLOCK", "1") == "1"
        self.tt = dict(n=0, prefill=0.0, snapshot=0.0, after=0.0, other=0.0)  # prefill_forward host time split (s)
        self.stats = dict(
            prefill_rows=0,
            prefill_tokens=0,
            prefill_s=0.0,
            continuations=0,
            restores=0,
            recompute=0,
            block_mismatch=0,
            restores_xblock=0,
            deferred_tail_tokens=0,
        )
        self.host_decode_steps = 0
        self.decode_steps = 0

    def embed_input_ids(self, input_ids):
        raise NotImplementedError("TT adapter: use prefill_forward / decode_forward")

    def forward(self, input_ids, positions, **kwargs):
        raise NotImplementedError("TT adapter: use prefill_forward / decode_forward")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("TT adapter: use prefill_forward / decode_forward")

    # -- factory / sizing ------------------------------------------------------------------------------------------
    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len=None, tt_data_parallel=1, optimizations=None
    ):
        if tt_data_parallel != 1:
            raise ValueError("Qwen4 P300 adapter: tt_data_parallel must be 1")
        if max_batch_size > SLOTS:
            raise ValueError(f"max_num_seqs {max_batch_size} > {SLOTS} state slots")
        if os.environ.get("QWEN4_SWITCH_INTERVAL"):
            # GIL handoff interval for this process (default 5 ms): the prefill dispatch thread waits up to this long
            # for the GIL whenever another thread runs Python (SERVING_NOTES 7.3)
            sys.setswitchinterval(float(os.environ["QWEN4_SWITCH_INTERVAL"]))
            log.info("sys.setswitchinterval(%s)", os.environ["QWEN4_SWITCH_INTERVAL"])
        tc = getattr(hf_config, "text_config", hf_config)
        if getattr(tc, "vocab_size", VOCAB) != VOCAB or getattr(tc, "num_hidden_layers", N_LAYERS) != N_LAYERS:
            raise ValueError(f"unexpected hf_config: {tc}")
        if max_seq_len is None:
            max_seq_len = 32768
        torch.set_num_threads(int(os.environ.get("QWEN4_HOST_THREADS", "16")))
        return cls(hf_config, mesh_device, max_batch_size, max_seq_len)

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name=None, num_devices=None, tt_data_parallel=1, max_model_len=None, max_num_seqs=None, **_
    ):
        return int(os.environ.get("QWEN4_KV_TOKENS", DEFAULT_KV_TOKENS))

    def allocate_kv_cache(self, shape, dtype, num_layers):
        from prefill import Qwen4Prefill, Qwen4State
        from weights import dram_used_per_chip

        nb, heads, block, hd = shape
        if (heads, block, hd) != (KV_HEADS // TP, BLOCK, HEAD_DIM) or num_layers != N_LAYERS:
            raise ValueError(
                f"unexpected KV spec {tuple(shape)} x {num_layers} (need (*, 1, {BLOCK}, {HEAD_DIM}) x 40)"
            )
        t0 = time.time()
        self.state = Qwen4State(self.mesh, self.cfg, nb, self.max_blocks, slots=SLOTS)
        self.P = Qwen4Prefill(self.mesh, self.W, self.state, ref=self.ref)
        self.slots = SlotState(self.ttnn, self.P, self.state)
        self.backend = FusedDecodeBackend(self) if BACKEND == "fused" else ScaffoldDecodeBackend(self)
        if self.backend.decode_batch_sizes:
            self.tt_supported_decode_batch_sizes = self.backend.decode_batch_sizes
        used, tot = dram_used_per_chip(self.mesh)
        log.info(
            "KV: %d blocks of %d (%d tokens), %d blocks/user; state + backend in %.1f s; DRAM/chip %.2f / %.2f GiB",
            nb,
            BLOCK,
            nb * BLOCK,
            self.max_blocks,
            time.time() - t0,
            used / 2**30,
            tot / 2**30,
        )
        return self.state

    # -- state bookkeeping -----------------------------------------------------------------------------------------
    def set_page_table(self, slot, row):
        pt = self.state.page_table
        w = min(len(row), pt.shape[1])
        pt[slot, :] = 0
        pt[slot, :w] = np.asarray(row[:w], dtype=np.int32)

    def save_snapshot(self, slot, m):
        tokkey = prefix_key(self.hist[slot], m)
        # the K/V blocks this state was computed against: a restore must read the same physical blocks (prefill K/V of
        # a position differs between runs of different lengths, and a state paired with another run's K/V gives wrong
        # output: SERVING_NOTES section 7)
        skey = snap_key(tokkey, self.state.page_table[slot, : m // BLOCK])
        if _STORE.has(skey) or m < self.snapshot_min:
            return
        t0 = time.perf_counter()
        if SNAP_DEBUG:
            blk = [int(x) for x in self.state.page_table[slot, : m // BLOCK]]
            _SNAP_BLOCKS.setdefault(tokkey, []).append(blk)
            log.info("snapdbg save slot %d m %d blocks %s..%s", slot, m, blk[:6], blk[-3:])
        _STORE.put(skey, m, tokkey, self.slots.snapshot(slot), self.slots.free)
        self.tt["snapshot"] += time.perf_counter() - t0

    def _pf(self, toks, slot, p0):
        t0 = time.perf_counter()
        tr = getattr(self, "ptrace", None)
        if tr is not None and tr.eligible(len(toks), p0):
            lg = tr.prefill(toks, slot)
        else:
            lg = self.P.prefill(toks, slot, p0)
        self.tt["prefill"] += time.perf_counter() - t0
        return lg

    def _run(self, toks, slot, p0):
        """Prefill toks at positions p0.. into slot; snapshot at the last block boundary inside the run."""
        e = p0 + len(toks)
        b = e // BLOCK * BLOCK
        # Split a row at its last block boundary so every prompt leaves a snapshot for prefix reuse
        # (QWEN4_SNAPSHOT_SPLIT=0 disables). A split changes bf16 rounding (different padded shapes), not correctness:
        # SERVING_NOTES section 7, failure 1.
        if self.snapshot_split and b > p0 and b < e and b >= self.snapshot_min:
            self._pf(toks[: b - p0], slot, p0)
            self.hist[slot].extend(toks[: b - p0])
            self.save_snapshot(slot, b)
            lg = self._pf(toks[b - p0 :], slot, b)
            self.hist[slot].extend(toks[b - p0 :])
        else:
            lg = self._pf(toks, slot, p0)
            self.hist[slot].extend(toks)
            if b == e and b > p0:
                self.save_snapshot(slot, b)
        return lg

    # -- prefill -----------------------------------------------------------------------------------------------------
    def prefill_forward(
        self,
        tokens,
        start_pos=None,
        prompt_lens=None,
        page_table=None,
        kv_cache=None,
        enable_trace=False,
        empty_slots=None,
        sampling_params=None,
        prefill_sampling_mask=None,
        **kwargs,
    ):
        B = tokens.shape[0]
        starts = [0] * B if start_pos is None else [int(x) for x in np.asarray(start_pos).reshape(-1)]
        ends = [int(x) for x in np.asarray(prompt_lens).reshape(-1)]
        slots = list(range(B)) if empty_slots is None else [int(s) for s in empty_slots]
        mask = [True] * B if prefill_sampling_mask is None else list(prefill_sampling_mask)
        if len(mask) != B or any(not isinstance(m, (bool, np.bool_)) for m in mask):
            raise ValueError(f"prefill_sampling_mask {mask} does not match {B} rows")
        out = torch.zeros(B, 1, VOCAB, dtype=torch.float32)
        t0, w0 = time.perf_counter(), time.time()
        prof = _ThreadSampler() if os.environ.get("QWEN4_PREFILL_PROFILE", "0") == "1" else None
        for i in range(B):
            s, e, slot = starts[i], ends[i], slots[i]
            if not 0 <= s < e <= tokens.shape[1]:
                raise ValueError(f"prefill row {i}: start {s} end {e} tokens {tokens.shape[1]}")
            toks = [int(t) for t in tokens[i, :e].tolist()]
            self.set_page_table(slot, page_table[i])
            h = self.hist[slot]
            if s == 0:
                self.hist[slot] = []
            elif h is not None and s - BLOCK < len(h) <= s and h == toks[: len(h)]:
                # continuation; len(h) < s: the previous chunk's unaligned tail was deferred (below), run it now
                self.stats["continuations"] += 1
                self.stats["deferred_tail_tokens"] += s - len(h)
                s = len(h)
            else:
                tokkey = prefix_key(toks, s)
                snap = _STORE.get(snap_key(tokkey, self.state.page_table[slot, : s // BLOCK]))
                if snap is None and _STORE.has_prefix(tokkey):
                    self.stats["block_mismatch"] += 1  # snapshots of this prefix exist, but for other K/V blocks
                    if SNAP_DEBUG:
                        blk = [int(x) for x in self.state.page_table[slot, : s // BLOCK]]
                        old = _SNAP_BLOCKS.get(tokkey, [])
                        diff = [[j for j in range(len(blk)) if j < len(o) and o[j] != blk[j]][:8] for o in old]
                        log.info(
                            "snapdbg mismatch slot %d s %d req blocks %s..%s row %s; saved %s; differing idx %s",
                            slot,
                            s,
                            blk[:6],
                            blk[-3:],
                            [int(x) for x in np.asarray(page_table[i])[: s // BLOCK + 2][-4:]],
                            [(o[:6], o[-3:]) for o in old],
                            diff,
                        )
                if snap is None and self.snap_xblock:
                    # same tokens, other K/V blocks: vLLM hands a row the blocks of whichever run cached each block
                    # hash first, so after two runs computed a prefix concurrently (or a recompute rewrote it) a row's
                    # page table mixes blocks of several runs of the same tokens and no snapshot matches it exactly.
                    # Their K/V differ from this state's own only at bf16 rounding of other padded shapes (SERVING_NOTES
                    # 7, failure 1: numerics, not a defect), and the row reads those mixed blocks whatever state it
                    # restores; recomputing from 0 instead cost 94% of deepswe-short's prefill (SERVING_NOTES 7.9).
                    snap = _STORE.get_prefix(tokkey)
                    if snap is not None:
                        self.stats["restores_xblock"] += 1
                if snap is not None:
                    self.slots.restore(slot, snap[2])
                    self.hist[slot] = toks[:s]
                    self.stats["restores"] += 1
                    _STORE.stats["restored"] += 1
                else:
                    # neither a continuation nor a snapshot (evicted after the clip): rebuild from position 0. The
                    # cached K/V blocks of the prefix are rewritten with the values they already hold.
                    log.warning("prefill row %d slot %d: no state for start %d; recomputing from 0", i, slot, s)
                    self.stats["recompute"] += 1
                    self.hist[slot] = []
                    s = 0
            if not mask[i] and e % BLOCK:
                # A non-final chunk: run only up to its last block boundary and defer the tail to the next chunk, so
                # every prefill run starts block-aligned (the shape-stable prefill path; an unaligned start compiles
                # a new program after the decode capture). Nothing reads this row's state before its next chunk.
                e_run = e // BLOCK * BLOCK
                if e_run > s:
                    self._run(toks[s:e_run], slot, s)
                self.stats["prefill_rows"] += 1
                self.stats["prefill_tokens"] += max(e_run - s, 0)
                continue
            lg = self._run(toks[s:e], slot, s)
            if mask[i]:
                out[i, 0] = lg
                ta = time.perf_counter()
                self.backend.after_prefill(slot, e)
                self.tt["after"] += time.perf_counter() - ta
            self.stats["prefill_rows"] += 1
            self.stats["prefill_tokens"] += e - s
        self.stats["prefill_s"] += time.perf_counter() - t0
        self.tt["n"] += 1
        self.last_prefill_ms = 1e3 * (time.perf_counter() - t0)
        if prof is not None:
            n, top = prof.report()
            log.info("prefill_forward thread samples (%d): %s", n, top)
        if os.environ.get("QWEN4_LOG_PREFILL", "0") == "1":
            self._log_next_decode = True
            log.info(
                "prefill_forward %d rows %d tokens: %.1f ms, wall %.4f-%.4f (cum s: %s)",
                B,
                sum(ends) - sum(starts),
                self.last_prefill_ms,
                w0,
                time.time(),
                {k: round(v, 4) for k, v in self.tt.items()},
            )
        if sampling_params is not None:  # device-sampling route (sample_on_device_mode=all): sample the logits here
            return host_sample(out, sampling_params, [i for i in range(B) if mask[i]])
        return out

    # -- decode ------------------------------------------------------------------------------------------------------
    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table,
        kv_cache=None,
        enable_trace=True,
        read_from_device=True,
        sampling_params=None,
        slot_remap=None,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
        prompt_tokens=None,
        output_tokens=None,
        **kwargs,
    ):
        if getattr(self, "_log_next_decode", False):
            self._log_next_decode = False
            log.info("decode_forward after prefill: wall %.4f reload_inputs %s", time.time(), reload_inputs)
        if "reset_batch" in kwargs:
            raise TypeError("decode_input_update_contract=1: reset_batch is not accepted")
        if reload_inputs and reload_page_table:
            raise ValueError("reload_inputs and reload_page_table are exclusive")
        if slot_remap is not None:
            perm = [int(x) for x in torch.as_tensor(slot_remap).reshape(-1).tolist()]
            if sorted(perm) != list(range(SLOTS)):
                raise ValueError(f"slot_remap is not a permutation of {SLOTS} slots: {perm}")
            if perm != list(range(SLOTS)):
                self.slots.gather(perm)
                self.backend.remap(perm)
                self.backend.last_perm = perm
                old = list(self.hist)
                self.hist = [old[p] for p in perm]
        self.decode_steps += 1
        if sampling_params is None:
            self.host_decode_steps += 1
        sp = torch.as_tensor(start_pos).reshape(-1)
        out = self.backend.step(
            tokens,
            sp,
            page_table,
            sampling_params,
            reload_inputs=reload_inputs,
            reload_page_table=reload_page_table,
            reload_sampling_params=reload_sampling_params,
            reset_sampling_state=reset_sampling_state,
        )
        if self.decode_steps % 200 == 0:
            self.log_stats()
        if read_from_device:
            return self.backend.read(out)
        return out

    def read_decode_output(self, output, async_read=True, **kwargs):
        return output, []

    def process_decode_output_host(self, output, is_tokens=True, **kwargs):
        if isinstance(output, torch.Tensor):
            return output
        return self.backend.read(output)

    # -- warmup / lifecycle ------------------------------------------------------------------------------------------
    def warmup_model_prefill(self, kv_cache=None, can_sample_on_device=False, enable_trace=False, **kwargs):
        if enable_trace:
            return  # prefill is not traced; the eager pass compiled every program
        t0 = time.time()
        slot = 0
        self.state.page_table[slot, :] = 0  # all rows of the scratch request land in block 0 (vLLM's null block)
        if isinstance(self.backend, FusedDecodeBackend) or os.environ.get("QWEN4_WARMUP_SHAPES") == "1":
            # every program a prefill chunk can run, before the decode trace capture (MODEL_LIFECYCLE: no compile or
            # allocation after capture; the trace allocation tracker refuses the replay otherwise)
            max_ctx = int(os.environ.get("QWEN4_WARMUP_MAX_CTX", self.max_seq_len))
            n0 = self.mesh.num_program_cache_entries()
            self.P.warmup_shapes(max_ctx=max_ctx, max_chunk=self.P.max_chunk, slot=slot, log=log.info)
            what = (
                f"warmup_shapes(max_ctx={max_ctx}, max_chunk={self.P.max_chunk}), "
                f"{self.mesh.num_program_cache_entries() - n0} programs"
            )
            if os.environ.get("QWEN4_PREFILL_TRACE", "0") == "1":
                # traced fresh prefill for short prompts (tt/prefill_trace.py): captured here, after warmup_shapes and
                # before the decode capture (no capture while serving). capture_all writes this idle slot's state
                # and its page-table blocks (block 0: vLLM's null block)
                from prefill_trace import PrefillTrace

                bk = tuple(int(x) for x in os.environ.get("QWEN4_PREFILL_TRACE_BUCKETS", "128,256,512").split(","))
                tc = time.time()
                self.ptrace = PrefillTrace(self.P, buckets=bk)
                self.ptrace.capture_all(slot)
                what += f"; prefill traces {bk} captured in {time.time() - tc:.1f} s"
        else:
            lens = [int(x) for x in os.environ.get("QWEN4_WARMUP_LENS", "100,2048").split(",") if x]
            for n in lens:
                toks = [int(t) for t in torch.randint(0, VOCAB, (n,))]
                self.P.prefill(toks, slot, 0)
                self.P.prefill(toks[:1], slot, n)  # continuation path (T=1 at an unaligned position = scaffold decode)
            what = f"lengths {lens} + T=1 continuation"
        self.ttnn.synchronize_device(self.mesh)
        t1 = time.time()
        n0 = self.mesh.num_program_cache_entries()
        # the slot-state ops (snapshot / restore / remap gather / decoder slot load) compile per slot index: run them
        # for every slot now, before the decode capture (no live state yet: their effect on the junk state is moot)
        for s_ in range(SLOTS):
            snap = self.slots.snapshot(s_)
            self.slots.restore(s_, snap)
            self.slots.free(snap)
            self.backend.after_prefill(s_, BLOCK + 3)
        rev = list(range(SLOTS))[::-1]
        for _ in range(2):
            self.slots.gather(rev)
            self.backend.remap(rev)
        self.ttnn.synchronize_device(self.mesh)
        for s_ in range(SLOTS):
            self.hist[s_] = None
            self.state.ple_ctx.pop(s_, None)
        log.info(
            "prefill warmup (%s) %.1f s; slot-state ops %.1f s, %d programs",
            what,
            time.time() - t0,
            time.time() - t1,
            self.mesh.num_program_cache_entries() - n0,
        )

    def warmup_model_decode(
        self,
        kv_cache=None,
        max_batch_size=None,
        num_blocks=None,
        can_sample_on_device=False,
        enable_trace=False,
        **kwargs,
    ):
        t0 = time.time()
        self.backend.warmup(enable_trace)
        if isinstance(self.backend, ScaffoldDecodeBackend):
            log.warning("decode backend: TEMPORARY SCAFFOLD (prefill at T=1 per user, host-sampled) - not Qwen4 decode")
        log.info("decode warmup (trace=%s) %.1f s", enable_trace, time.time() - t0)
        if isinstance(self.backend, FusedDecodeBackend):
            m = l1_margin(self.backend.ttnn, self.mesh)
            log.info("after decode warmup (trace=%s): %s", enable_trace, _l1_str(m))
            if m[0] is None or m[0] < L1_MIN_MARGIN:
                raise RuntimeError(
                    f"worker L1 margin below QWEN4_L1_MIN_MARGIN={L1_MIN_MARGIN} B after decode warm-up "
                    f"(buckets {self.backend.decode_batch_sizes}): {_l1_str(m)}"
                )

    def release_request(self, slot):
        if 0 <= slot < SLOTS:
            self.hist[slot] = None

    def note_state_slots_moved(self, moves):
        pass  # host bookkeeping was permuted with the device gather in decode_forward

    def release_persistent_capture(self):
        self.log_stats()
        if self.backend is not None:
            self.backend.release()
        if self.slots is not None:
            _STORE.clear(self.slots.free)

    def log_stats(self):
        b = self.backend
        extra = ""
        if isinstance(b, ScaffoldDecodeBackend) and b.row_steps:
            extra = f" scaffold: {b.steps} steps {b.row_steps} row-steps {1e3 * b.t / b.row_steps:.1f} ms/row-step"
        elif isinstance(b, FusedDecodeBackend):
            extra = " " + b.stats()
            now = time.time()
            if now - getattr(self, "_l1_logged", 0) > 60:  # memory view: at most once a minute
                self._l1_logged = now
                m = l1_margin(self.backend.ttnn, self.mesh)
                (log.info if m[0] is not None and m[0] >= L1_MIN_MARGIN else log.warning)("%s", _l1_str(m))
        log.info(
            "stats: %s prefill unaligned %s snapshots %s decode steps %d host-sampled %d%s",
            self.stats,
            f'{self.P.stats["unaligned"] if self.P is not None else None}'
            + (f" prefill traces {self.ptrace.stats}" if getattr(self, "ptrace", None) is not None else ""),
            _STORE.stats,
            self.decode_steps,
            self.host_decode_steps,
            extra,
        )
