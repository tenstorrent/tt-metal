# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""``DS41PrefillAdapter``: the common/prefill engine <-> DeepSeek-V4.1-Flash (text decoder; vision and MTP skipped).

Single rank on a 2D Blackhole mesh (the spec's 2D fabric: FABRIC_2D_TORUS_XY on the Galaxy, FABRIC_2D elsewhere;
SP = mesh rows over axis 0, TP = mesh columns over axis 1, both read from mesh.shape). The model is the all-device tt/model.py:TtDS41Model, the ladder's model (lm_head off). The KV caches
the engine owns (tt/runners/kv_contract.py) are the model's served state: each slot's DS41DeviceState is bound to
its slabs of them, so the window / compressor modules write the served records in place (one format: bf16
ROW_MAJOR, what the ladder runs on).

Served layers: engine layer k = model layer ``layer_ids[k]``, from testing/contract.layer_ids_from_env
(PREFILL_LAYER_IDS when the bring-up contract serves a non-contiguous subset, F100; else
[first_layer_idx, first_layer_idx + num_layers)). Acks, the table and the read-back use the engine index. A subset
with gaps (a partial bring-up's representative layers) starts every run after a gap from the framework's feed
(testing/contract.gap_feed, F102: the golden block input of the run's first layer, as the ladder does); None for a
contiguous range (the served model).

Per chunk (prefill_chunk). PREFILL_END=cap (P.49, the default): the chunk is computed over [actual_start, cap),
cap = decode's cap of actual_end (attention.snapshot_cap: actual_end // KV_BLOCK_SIZE x KV_BLOCK_SIZE, DS41-219);
"actual_end" in steps 1-3 then reads cap (positions >= cap are pad), except the acks, which name the engine's range.
A chunk with cap <= actual_start computes nothing: each layer's snapshot at cap, then its ack (_acks_only).
PREFILL_END=end: P.42's path, everything up to actual_end.
  1. the engine input (uint32 ROW_MAJOR [sp, 1, chunk / sp], sharded over axis 0, replicated over axis 1, the server's
     order for a chunk at actual_start, PAD_ID 0xFFFFFFFF past actual_end) is read back once: the token ids are the
     engram step's host input (components.yaml engram_rows, CPU: hash + memory-mapped lookup), and the model's rows are
     natural blocks (tt/model.py), so the ids are put in natural order with the load-time geometry
     (tt/attention.WindowGeometry.server_rows) and embedded (pad ids clamped into the vocabulary, K-72)
  2. the slot's id history takes [actual_start, actual_end); every engram layer's tail = the compressed ids of the 3
     positions before actual_start (a follow-up starts inside the slot's earlier prompt); begin_chunk sends the rows
  3. layer by layer: the layer writes its records (window rows, compressed / index rows, the last record's pad rows
     zero) through update_padded_kv_cache; WINDOW_KV_KEEP=snapshot128 (P.42): the window rows go to the slot's ring
     and the layer's served 128-row snapshot at cap(actual_end) is rewritten from it; then the ack: host sink = ttnn.synchronize_device, then
     sink.layers_completed(g, g + 1, slot, actual_start, actual_end) with g = first_layer_idx + k (K-71); D2H (d2h_service given) = outbound_socket_service_sync on the same
     command queue, no host sync
No host round trip inside a layer (the ladder gates host_transfers_per_layer at 0).

DECODER_SKIP=decode (P.51, decode's proposal, owner 2026-11-12): every chunk is marked not the request's last, so the
model runs layers 0-19, layer 20's KV / index head (kv_only) and skips layers 21-39; every served layer is still acked
once per chunk (tt-d-gen does not know which layers ran). The chunk's optional ``global_write_start`` (the frontier of
the long-range caches decode / the prefix cache hold; missing = actual_start: no replay) goes to begin_chunk: no
history-cache row below it is written, and a chunk starting below it is an encoder replay (windows truncated at
actual_start). Other DECODER_SKIP values refuse a global_write_start above actual_start (ValueError).

Model load (FIX.29, OWNER 2026-11-13 "LOAD THE MODEL ONLY ONCE"): ``load_model`` is the model's one load path; the
runtime and the bring-up hook (bringup/hooks.py device_model: the ladder, determinism, the model's tests) both call it.
Inside a bring-up batch process (testing/batch.py: one pytest process running several tests) it returns the batch's
model, so the contract tests' adapter path and every other test of a gate share one load; elsewhere (the engine,
a test of its own) it builds the model as asked.

Import-light: all device / model imports happen inside the methods.
"""

from __future__ import annotations

import json
import os
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from models.demos.common.prefill.adapter import KvCaches, PrefillModelAdapter, PrefillRunParams

MODEL_NAME = "deepseek_v41_flash_d_p"
SPEC_PATH = Path(__file__).resolve().parents[2] / "bringup" / "spec.yaml"
PAD_ID = 0xFFFFFFFF


class _FabricPayload(type):
    """``DS41Config.FABRIC_PAYLOAD_SIZE``, read when the runner opens its mesh (runner_utils.open_mesh_device; K-79):
    the payload bringup/hooks.py:device_params gives every bring-up mesh, so the runner's fabric matches the tests':
    the routed experts' weighted combine (P.8) sends one expert row + trailer per packet (weighted_combine.
    FABRIC_PAYLOAD, 10880 B). FIX.8, DS41-94: a fixed 4352 hung the runner in FlatWithProgramDeviceOperation. Lazy, so
    importing the adapter stays light."""

    @property
    def FABRIC_PAYLOAD_SIZE(cls) -> int:
        from models.demos.deepseek_v41_flash_d_p.tt.weighted_combine import fabric_payload

        return int(fabric_payload())  # (MOE_BLOCK_SPLIT_ROWS=on: 6208 B)


class DS41Config(metaclass=_FabricPayload):
    """Static model-dimension constants (the prefill engine's ``model_config``; FABRIC_PAYLOAD_SIZE: _FabricPayload)."""

    NUM_LAYERS = 40
    EMB_SIZE = 5120
    HEAD_DIM = 512
    INDEX_HEAD_DIM = 128
    HC_MULT = 4
    VOCAB_SIZE = 129280
    HF_ID = "deepseek-ai/DeepSeek-V4.1-Flash"


def bringup_spec():
    """The bring-up spec: BRINGUP_SPEC when set and this model's, else this model's own spec.yaml."""
    from models.demos.common.bringup.reference.golden import load_spec

    try:
        s = load_spec()
        if s.model == MODEL_NAME:
            return s
    except SystemExit:  # BRINGUP_SPEC unset
        pass
    return load_spec(str(SPEC_PATH))


def model_path() -> str:
    """The checkpoint the run uses (the spec's: the scaled one in a partial run on a smaller box, F75)."""
    from models.demos.common.bringup.reference.golden import hf_path

    return hf_path(bringup_spec())


def served_layer_ids(first_layer_idx: int, num_layers: int) -> list[int]:
    """Model layer of each engine layer (OV-14 / F100: testing/contract.layer_ids_from_env)."""
    from models.demos.common.bringup.testing.contract import layer_ids_from_env

    ids = layer_ids_from_env(first_layer_idx, num_layers)
    assert ids == sorted(set(ids)) and ids, f"served layers {ids} must be ascending and distinct"
    return ids


def load_model(
    mesh_device, layers, *, max_seq: int, chunk: int, lm_head: bool = False, weight_cache=None, checkpoint=None
):
    """The model's one load path (module docstring "Model load"): TtDS41Model of ``layers`` with RoPE tables for
    ``max_seq`` positions; in a bring-up batch the batch's model (loaded once for the longest sequence its tests need,
    with the LM head when one needs it), else a new model. Never a second copy of the weights in one process.
    ``checkpoint``: the checkpoint directory (default: the run's, model_path())."""
    from models.demos.common.bringup.testing import batch

    ck = str(checkpoint or model_path())

    def load(seq, head):
        from models.demos.deepseek_v41_flash_d_p.tt.model import TtDS41Model

        return TtDS41Model(
            mesh_device, ck, list(layers), max_seq=seq, chunk=chunk, lm_head=head, weight_cache=weight_cache
        )

    return batch.shared_model(
        mesh_device,
        layers,
        seq=int(max_seq),
        lm_head=bool(lm_head),
        load=load,
        config={"chunk": int(chunk), "weight_cache": str(weight_cache), "checkpoint": ck},
        spec=bringup_spec(),
    )


@dataclass
class DS41KvCaches(KvCaches):
    contract: object  # kv_contract.DS41ContractKV
    layer_ids: list = field(default_factory=list)
    by_config: dict = field(default_factory=dict)  # {config name: ttnn.Tensor}, table order


class _HostBook:
    """pone perf-trace: the HOST bookkeeping of one traced chunk, recorded while its capture runs the Python and replayed
    after every replay of that key with the replay's own start / end (a replay runs no Python; later eager work, the
    zone / final chunk or a carry hand-off, reads this state). Recorded per layer's window cache: the host-only calls
    WindowRing.plan (ring and pin: the blocks' positions / owners), TtWindowCache.skip / computed / _after_ring_write,
    with every position argument made relative to the chunk; the positional assignments rtail_end / snap_cap (their
    values relative to the chunk); the compress caches' version bumps (deltas). Positions shift by the replay's start
    minus the capture's: exact for whole chunks (every position the chunk writes moves with it).
    ``partial`` (trace B, audit_trace.md §15.3: a chunk ending before start + chunk): the ring / pin plan calls, _after_ring_write and
    the snapshot state depend on the end; apply() recomputes them from the replay's (start, end) (TtWindowCache.book_own_write /
    book_snapshot) instead of shifting the capture's, and stop() checks that those recompute exactly what the capture recorded
    (``ok`` False otherwise: the key is not replayed)."""

    def __init__(self, st, layers, start: int, end: int, partial: bool = False):
        self.s0, self.e0 = int(start), int(end)
        self.partial, self.ok, self.why = bool(partial), True, None
        self.calls = []  # (layer, ring attr or None, method, args)
        self.assign = {}  # (layer, attr) -> value relative to s0, or None
        self.versions = {}  # (src, cache attr) -> delta
        # the kept tails (TtWindowCache._tail_blocks / _tail: (end position, a persistent buffer)): their positions relative to the
        # chunk, re-keyed after a replay, else the next chunk's _kept() reads the capture's position (a different trace key, §11)
        self.tails = {}  # (layer, attr) -> None (dropped) or (position - s0, the persistent buffer)
        self._tails = []
        self._wrapped = []
        self._before = {}
        for i in layers:
            c = st.window.get(i) if hasattr(st, "window") else None
            if c is None:
                continue
            for name in ("skip", "computed", "_after_ring_write"):
                self._wrap(c, name, i, None)
            for rn in ("ring", "pin"):
                r = getattr(c, rn, None)
                if r is not None:
                    self._wrap(r, "plan", i, rn)
            for a in ("rtail_end", "snap_cap"):
                self._before[(i, a)] = getattr(c, a, None)
            self._tails.append(i)
            if getattr(c, "pin", None) is not None:
                c._pin_direct = (
                    False  # (PONE_P_TRACE_PIN: set by a direct pin copy during the capture -> not replayable)
                )
        self._vbefore = {}
        for src, cc in getattr(st, "compress", {}).items():
            for a in ("ckv", "index_k"):
                x = getattr(cc, a, None)
                if x is not None and hasattr(x, "version"):
                    self._vbefore[(src, a)] = int(x.version)
        self._st, self._layers = st, list(layers)
        self.slot_state = st  # (kept after stop(): the slot this chunk's capture baked; _ptrace_chunk's guard)

    def _wrap(self, obj, name, layer, rn):
        orig = getattr(obj, name)
        calls = self.calls

        def rec(*args):
            calls.append((layer, rn, name, tuple(args)))
            return orig(*args)

        setattr(obj, name, rec)
        self._wrapped.append((obj, name))

    def stop(self) -> None:
        for obj, name in self._wrapped:
            try:
                delattr(obj, name)  # (back to the class method)
            except AttributeError:
                pass
        self._wrapped = []
        st = self._st
        direct = sorted(i for i in self._tails if getattr(st.window[i], "_pin_direct", False))
        if (
            direct and os.environ.get("PONE_P_TRACE_PIN", "0") == "1"
        ):  # (a pin copied at host offsets during the capture)
            self.ok, self.why = (
                False,
                f"layers {direct[:4]}: the pin copied by a direct path (host offsets) during the capture",
            )
        for (i, a), v0 in self._before.items():
            v = getattr(st.window[i], a, None)
            if v != v0:
                self.assign[(i, a)] = None if v is None else int(v) - self.s0
        for (src, a), v0 in self._vbefore.items():
            d = int(getattr(getattr(st.compress[src], a), "version")) - v0
            if d:
                self.versions[(src, a)] = d
        for i in self._tails:
            c = st.window[i]
            for a in ("_tail_blocks", "_tail"):
                v = getattr(c, a, None)
                persistent = (getattr(c, "_tail_buf", None), getattr(c, "_keep_buf", None))
                if v is None:
                    self.tails[(i, a)] = None
                elif any(v[1] is b for b in persistent if b is not None):
                    self.tails[(i, a)] = (int(v[0]) - self.s0, v[1])
                else:  # (a chunk-allocated tail: never re-keyed; the next chunk reads its carry from the cache)
                    self.tails[(i, a)] = None
        if self.partial:
            self._check_partial(st)
        self._st = None

    def _check_partial(self, st) -> None:
        """trace B: the recompute (book_own_write / book_snapshot, idempotent at the capture's own (start, end)) must give exactly the
        plan calls and snapshot state the capture recorded; else not replayable"""
        self.booked = sorted({i for i, rn, name, _ in self.calls if name in ("plan", "_after_ring_write")})
        self.snapped = sorted(i for (i, a), v in self.assign.items() if a == "snap_cap" and v is not None)
        for i in self.booked:
            c = st.window[i]
            rec = [(rn, tuple(args)) for j, rn, name, args in self.calls if j == i and name == "plan"]
            got = [(rn, tuple(args)) for rn, args in c.book_own_write(self.s0, self.e0)]
            if rec != got:
                self.ok, self.why = (
                    False,
                    f"layer {i}: the capture's plan calls {rec[:3]} != book_own_write's {got[:3]}",
                )
                return
        for i in self.snapped:
            c = st.window[i]
            before = (c.snap_cap, c.snap_missing)
            c.book_snapshot(self.e0)
            if (c.snap_cap, c.snap_missing) != before:
                self.ok, self.why = (
                    False,
                    f"layer {i}: snapshot state {before} != book_snapshot's {(c.snap_cap, c.snap_missing)}",
                )
                return

    _POS = {"plan": (1, 3), "skip": (0, 1), "computed": (0, 1), "_after_ring_write": (0,)}

    def apply(self, model, st, start: int, end: int) -> None:
        d = int(start) - self.s0
        booked = set(self.booked) if self.partial else set()
        for i in sorted(
            booked
        ):  # (trace B: a partial chunk's end-dependent ring / pin bookkeeping at this replay's end)
            st.window[i].book_own_write(int(start), int(end))
        pin_ind = os.environ.get("PONE_P_TRACE_PIN", "0") == "1"
        for i, rn, name, args in self.calls:
            if i in booked and name in ("plan", "_after_ring_write"):
                continue
            if (
                pin_ind and rn == "pin"
            ):  # (PONE_P_TRACE_PIN: the pin's bookkeeping at THIS pin position, below; never shifted)
                continue
            c = st.window[i]
            obj = getattr(c, rn) if rn else c
            a = list(args)
            for k in self._POS[name]:
                if k < len(a) and a[k] is not None:
                    a[k] = int(a[k]) + d
            getattr(obj, name)(*a)
        if pin_ind:
            for i in self._layers:
                c = st.window.get(i) if hasattr(st, "window") else None
                if i not in booked and c is not None and getattr(c, "pin", None) is not None:
                    c.book_pin_write(int(start), int(end))
        for (i, a), v in self.assign.items():
            if self.partial and a == "snap_cap" and v is not None:
                st.window[i].book_snapshot(int(end))  # (trace B: the cap and the missing rows follow this replay's end)
                continue
            setattr(st.window[i], a, None if v is None else v + int(start))
        for (src, a), dv in self.versions.items():
            x = getattr(st.compress[src], a)
            x.version += dv
        for (i, a), v in self.tails.items():
            setattr(st.window[i], a, None if v is None else (v[0] + int(start), v[1]))
        model._kpf_start = None  # (P.76: consumed at the chunk's first engram wait)
        eng = getattr(model, "_engram_dev", None)
        share = getattr(model, "_engram_share", None) or {}
        if eng:
            for i in [i for i, t in eng.items() if t is share.get(i)]:
                eng.pop(i)  # (take_engram_rows hands the share buffers out: nothing to free)


def _win_sig(st, start: int):
    """pone perf-trace (audit_trace.md §11, a resume at h): the window caches' host state a chunk's layer code branches on
    before it runs, as a key part: (layers whose carry is masked at ``start`` (``carry_masked``: missing / cut, carry_class 0),
    layers whose carry is a kept tail (``_kept``: rtail / tail blocks ending at ``start``)). A capture bakes the ops these
    choose (index table class, the carry read or not), so a chunk replays only on a trace with the same pattern (a resumed
    chunk, whose carry ST-3 loaded, need not match a normal continued one). None: a cache without these (not traceable).
    """
    masked, kept, pinned = [], [], []
    for i, c in sorted((getattr(st, "window", None) or {}).items()):
        try:
            m_, k_ = c.carry_masked(int(start)), c._kept(int(start))
            if m_:
                masked.append(int(i))
            if k_:
                kept.append(int(i))
        except AttributeError:
            return None
        # (c9 review, coordinator 12-04: a carry read from the PIN, not the ring: attention._carry_ring picks it at start == pin_at when
        #  the ring does not hold the rows; the fixed read (_ring_carry_fixed) bakes the chosen buffer's address into a capture, so a
        #  chunk whose carry comes from the pin must not replay a trace that read the ring, or the reverse)
        pin = getattr(c, "pin", None)
        if pin is not None and int(start) > 0 and not m_ and not k_ and hasattr(c, "_carry_ring"):
            try:
                if c._carry_ring(int(start)) is pin:
                    pinned.append(int(i))
            except Exception:  # noqa: BLE001 (host bookkeeping a stand-in lacks: not pinned)
                pass
    return (tuple(masked), tuple(kept)) + ((tuple(pinned),) if pinned else ())


def _ring_reads(st, start: int) -> tuple:
    """pone perf-trace (audit_trace.md §14.2): the window layers whose chunk at ``start`` reads its carry from the ring
    (start > 0, the carry neither masked nor a kept tail: TtWindowCache._before_ring_write's case), e.g. the full chunk after
    a partial non-final one (a kept tail needs a whole chunk) or the chunk at a resume h (load_ring_device drops the tails).
    """
    if int(start) <= 0:
        return ()
    out = []
    for i, c in sorted((getattr(st, "window", None) or {}).items()):
        if getattr(c, "ring", None) is None:
            continue
        try:
            if not c.carry_masked(int(start)) and not c._kept(int(start)):
                out.append(int(i))
        except AttributeError:  # (_win_sig is None for such a cache: not traceable anyway)
            return ()
    return tuple(out)


def _pin_writes(st, start: int, run_end: int, chunk: int) -> bool:
    """pone perf-trace (audit_trace.md §15.8): the chunk [start, run_end) writes a window cache's snapshot pin (WINDOW_KV_KEEP=snapshot128:
    positions [pin_at - 128, pin_at), pin_at = max_seq - chunk; TtWindowCache._pin_put, as write / write_own call it). The pin's copies
    take host offsets (WindowRing.put's slices) and its host bookkeeping follows them: a trace replayed at another start / end would
    write the capture's rows while the host book (a partial chunk's book_own_write) records this chunk's. Such a chunk is not traced.
    """
    s, b = int(start), -(-int(run_end) // 32) * 32
    for c in (getattr(st, "window", None) or {}).values():
        pin_at = getattr(c, "pin_at", None)
        if getattr(c, "pin", None) is None or pin_at is None:
            continue
        if max(s, int(pin_at) - _WINDOW, 0) < min(s + int(chunk), int(pin_at), b):
            return True
    return False


def _snap_outside(start: int, run_end: int, chunk: int) -> bool:
    """pone perf-trace (audit_trace.md §15.8): a PARTIAL chunk whose served snapshot [cap - 128, cap) (cap = attention.snapshot_cap(run_end))
    starts before the chunk. The snapshot send's indirect codes (chunk_scalars.snap_codes) model only a snapshot of the chunk's own
    rows: outside it the words are zeros and the call site goes direct (host-baked blocks). Either way a zone_p trace replayed across
    that boundary writes the capture's snapshot rows while book_snapshot records this end's cap. Full chunks always hold theirs.
    """
    s, e = int(start), int(run_end)
    if e >= s + int(chunk):
        return False
    from ..settings import settings

    kv = int(settings.get("KV_BLOCK_SIZE"))
    return e // kv * kv - _SNAP < s


_WINDOW = _SNAP = 128  # attention.WINDOW / attention.SNAP (no ttnn import here)


def _short_cap(start: int, run_end: int, chunk: int):
    """DSV41_PFSHORT_TRACE (p_trace_set.pfshort_trace_on): the cap of a COLD partial chunk whose served snapshot starts below position 0
    (``_snap_outside`` at start 0), else None. The snapshot blocks below 0 are zeros at every end with that cap, so a capture of the class
    holds for its replays; a chunk at start > 0 whose snapshot reaches before it reads rows another chunk wrote and stays eager.
    """
    from ..p_trace_set import pfshort_trace_on

    if int(start) != 0 or not _snap_outside(start, run_end, chunk) or not pfshort_trace_on():
        return None
    from ..settings import settings

    kv = int(settings.get("KV_BLOCK_SIZE"))
    return int(run_end) // kv * kv


def _keeps_out(kind) -> bool:
    """a trace key's kind keeps the final chunk's last output ('+out', p_trace_set.chunk_key), whatever suffix follows it ('+pin')"""
    return "out" in str(kind).split("+")[1:]


def _ring_carry_blocked() -> bool:
    """pone perf-trace §14.2: since F-S10 (59f320e77d7) an eager carry read takes the fixed path (_ring_carry_fixed) and a
    capture the page-copy / slice path, whose programs no eager chunk builds: a capture of a chunk that reads its carry from
    the ring stops with 'Cannot load new binaries during trace capture' [M .46 ra_dev 12-04 00:32Z]. Such a chunk is not
    captured (eager) while DS41_RING_CARRY_FIXED=1 (default), unless PONE_P_TRACE_RING_CARRY=1 (trace B step 3, §15.4: the capture
    takes the fixed read too, its carry ids written before each capture / replay: _ring_carry_traced)."""
    if _ring_carry_traced():
        return False
    return os.environ.get("DS41_RING_CARRY_FIXED", "1") == "1"  # (= attention.ring_carry_fixed_on)


def _ring_carry_traced() -> bool:
    """trace B step 3: PONE_P_TRACE_RING_CARRY=1 with F-S10's fixed read on (= attention.ring_carry_trace_on and ring_carry_fixed_on)"""
    return os.environ.get("PONE_P_TRACE_RING_CARRY", "0") == "1" and os.environ.get("DS41_RING_CARRY_FIXED", "1") == "1"


def _prewrite_carry_ids(st, start: int, reads) -> str | None:
    """trace B step 3 (PONE_P_TRACE_RING_CARRY=1): before a traced chunk that reads its window carry from the ring (``reads``: the
    layers, _ring_reads), F-S10's carry id table(s) <- the ids of this start (TtWindowCache.carry_ids_at), so the captured fixed read
    needs no h2d inside the trace and a replay reads this chunk's rows. -> None, or why not (layers sharing a table with other ids:
    the eager path rewrites the table between them, a trace cannot)."""
    import torch

    by_tables = {}
    for i in reads:
        c = st.window[i]
        ids = c.carry_ids_at(int(start))
        hit = by_tables.get(id(c.tables))
        if hit is not None and not torch.equal(hit[1], ids):
            return f"carry ids differ across layers sharing a table (layer {i})"
        by_tables[id(c.tables)] = (c.tables, ids)
    for tb, ids in by_tables.values():
        tb.write_carry_ids(ids)
    return None


def _bsel_at(model, st, start: int) -> bool:
    """pone perf-trace: whether any index-source layer's indexer takes the block-select path for a chunk at ``start`` (a
    graph change: part of the trace key), decided as TtIndexer.__call__ decides it (tt/indexer.use_block_select)."""
    from ..indexer import use_block_select

    for b in model.blocks.values():
        ix = getattr(b, "indexer", None)
        if ix is None or not hasattr(ix, "kv_len_of"):
            continue
        t = ix._capacity(st.compress[b.kv_src].index_k)
        if use_block_select(ix, ix.kv_len_of(start, t), t):
            return True
    return False


class DS41PrefillRuntime:
    """Runtime contract of ADDING_A_PREFILL_MODEL.md section 2 and bringup/serving_contract.md (stateless w.r.t. the
    KV cache: each slot's state is bound to its slabs of the engine's caches)."""

    def __init__(self, *, mesh_device, hf_config, params: PrefillRunParams):
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt.attention import WindowGeometry

        assert params.is_first_rank and params.is_last_rank, "single-rank only"
        assert tuple(params.mesh_shape) == tuple(mesh_device.shape), (params.mesh_shape, tuple(mesh_device.shape))
        c, m = params.chunk_size, params.max_seq_len
        assert m % c == 0, (m, c)
        self.mesh_device, self.config = mesh_device, params
        self.layer_ids = served_layer_ids(params.first_layer_idx, params.num_layers)
        # FIX.29: through the one load path (in a bring-up batch: the batch's model, loaded once)
        self.model = load_model(
            mesh_device, self.layer_ids, max_seq=m, chunk=c, lm_head=False, weight_cache=params.weight_cache_path
        )
        # FIX.17: DEEP_LAYERS=tail skips layers 21-39 until the prompt's end; the engine reads every layer's window KV
        assert not self.model.deep, "DEEP_LAYERS=tail is not served: the engine needs every layer's whole history"
        # P.32: WINDOW_KV_KEEP=ring | none keep a ring, not tt-d-gen's 0_window_kv of every position (its reader pending);
        # P.42: snapshot128 serves the 128-row snapshot at cap (tt-d-gen's snapshot config)
        from ..attention import window_keep

        assert window_keep() in (
            "full",
            "snapshot128",
        ), f"WINDOW_KV_KEEP={window_keep()} is not served: tt-d-gen reads every position or the snapshot at cap"
        self.geo = WindowGeometry(mesh_device, c)
        from models.demos.common.bringup.testing.contract import gap_feed

        self.gap_feed = gap_feed(self.layer_ids, m, c)  # the bring-up's gapped subset only (F102); None when served
        self._ttnn = ttnn
        self._sink = None
        self._d2h = None
        self._states = {}  # (id of the KvCaches, slot) -> DS41DeviceState bound to the slot's slabs
        # pone perf-trace (relpf/pone/audit_trace.md §9.5): P's chunk traces, off unless enable_ptraces() is called
        self.ptraces = None  # tt/p_trace_set.PTraceSet
        self.ptrace_capture = False  # True: an eligible chunk whose key has no trace yet is captured (then replayed)
        self.last_out_traced = (
            False  # (trace B §15.5: last_out is a final-chunk trace's kept output: read it, never free it)
        )
        self._ptrace_ids = None  # the persistent embedding ids input [SP, chunk / SP] uint32 (pinned)
        # (c9z trackgate, coordinator 12-04: a traced final chunk's kept output (keep_last_out) in ONE persistent DevH per chunk size,
        #  allocated by the size's first eager final in the boot warm (before rel7's first capture: F-S10) and written by a copy inside
        #  the trace; a capture allocates nothing that outlives it. Eager finals after the warm hand over their own output as before)
        self._kept = {}  # chunk size -> DevH
        self._kept_bad = set()  # sizes whose warm finals had other specs (their final keys stay eager)
        self.last_out_key = None  # the replayed final's key (the wire's +fin lookup), None after an eager final
        self._ptrace_books = {}  # key -> _HostBook: the host bookkeeping a chunk of that key does (recorded at capture)
        self.ptrace_why = {}  # reason -> count of chunks that ran eager (host bookkeeping)
        # pone M1 (audit_trace.md §10, PONE_P_SIZES): sibling chunk sizes, each a lane of the per-size members (add_size); empty:
        # one size, the path before
        self._lanes = {}  # chunk -> {member: value}
        self._lane = None  # the chunk size whose members are swapped in (as_size), None: the main size

    @staticmethod
    def _kept_spec(h):
        return tuple((tuple(t.shape), str(t.dtype), str(t.layout), str(t.memory_config())) for t in (h.streams, h.pre))

    def _kept_early(self) -> bool:
        """the window where this size's kept buffer may be allocated: P traces on, no P capture yet, not frozen, not inside a capture
        (the boot warm: before rel7's first capture, F-S10)"""
        from ..p_trace_set import capturing

        ts = self.ptraces
        return ts is not None and not ts.traces and not getattr(ts, "frozen", False) and not capturing()

    def _kept_into(self, h):
        """the final layer's output DevH ``h`` -> this size's persistent kept DevH (streams and pre copied in place, ``h`` freed). The
        buffer is allocated at the first call, which must be in the boot warm (_kept_early): never inside a capture, never after one
        """
        ttnn, c = self._ttnn, int(self.config.chunk_size)
        kb = self._kept.get(c)
        if kb is None:
            if not self._kept_early():
                raise RuntimeError(
                    f"P kept output of size {c}: its buffer must be allocated by an eager final in the boot warm"
                )

            def mk(t):
                shape = ttnn.Shape(list(t.shape))
                return ttnn.allocate_tensor_on_device(shape, t.dtype, t.layout, self.mesh_device, t.memory_config())

            kb = self._kept[c] = type(h)(mk(h.streams), mk(h.pre))
        if self._kept_spec(h) != self._kept_spec(kb):
            raise RuntimeError(f"P kept output of size {c}: {self._kept_spec(h)} vs the buffer's {self._kept_spec(kb)}")
        ttnn.copy(h.streams, kb.streams)
        ttnn.copy(h.pre, kb.pre)
        self.model.free(h)
        return kb

    def _keep_eager(self, h) -> None:
        """an eager final chunk's last layer output ``h`` -> ``last_out``. P traces on, in the boot warm (_kept_early), the size's first
        final: its persistent kept DevH allocated and its copy program built here, before any capture (a traced final copies into it:
        c9z trackgate, no kept output allocated inside a capture); ``last_out`` is that DevH (last_out_traced: the caller never frees
        it). A later warm final of the size with other specs marks the size (its final keys stay eager). Otherwise ``h`` itself, the
        caller's to free (as before)"""
        c = int(self.config.chunk_size)
        self.last_out_key = None
        if self._kept_early() and c not in self._kept:
            self.last_out, self.last_out_traced = self._kept_into(h), True
            return
        if self._kept_early() and self._kept_spec(h) != self._kept_spec(self._kept[c]):
            self._kept_bad.add(c)
        self.last_out, self.last_out_traced = h, False

    # ------------------------------------------------------------------ pone M1: multi-size lanes
    _LANE_MEMBERS = ("model", "geo", "config", "gap_feed", "_states", "_ptrace_ids")

    def add_size(self, chunk: int) -> None:
        """pone M1: serve chunk size ``chunk`` too (load time, before rel7's first capture), as a lane: the main model's sibling
        (TtDS41Model.build_size: its own geometry, tables and buffers, every weight shared), its window geometry, run params and
        slot states. A request runs ONE size end to end (its slot state is that size's: stripe-cyclic per chunk); the caller
        passes that size's KV caches (allocate_kv_cache at that chunk) and ``chunk_size`` to prefill_chunk / compile."""
        import dataclasses

        from models.demos.common.bringup.testing.contract import gap_feed

        from ..attention import WindowGeometry

        c, main = int(chunk), int(self.config.chunk_size)
        assert self._lane is None, "add_size inside as_size"
        assert c != main and c not in self._lanes, (c, main, sorted(self._lanes))
        m = int(self.config.max_seq_len)
        assert m % c == 0, (m, c)
        self._lanes[c] = dict(
            model=self.model.build_size(c),
            geo=WindowGeometry(self.mesh_device, c),
            config=dataclasses.replace(self.config, chunk_size=c),
            gap_feed=gap_feed(self.layer_ids, m, c),
            _states={},
            _ptrace_ids=None,
        )
        if self.ptraces is not None:  # (enable_ptraces ran before: this size's pinned ids input too)
            with self.as_size(c):
                self._alloc_ptrace_ids()

    def sizes(self) -> list:
        return [int(self.config.chunk_size)] + sorted(self._lanes, reverse=True)

    def as_size(self, chunk):
        """Context: the per-size members of lane ``chunk`` swapped in for the body (None or the main size: no swap)."""
        import contextlib

        @contextlib.contextmanager
        def ctx():
            c = None if chunk is None else int(chunk)
            if c is None or c == int(self.config.chunk_size):  # (the size already in: the main one, or this lane)
                yield self
                return
            assert self._lane is None, f"as_size({c}) inside as_size({self._lane})"
            if c not in self._lanes:
                raise ValueError(f"chunk size {c}: not served (sizes {self.sizes()}; add_size at load)")
            lane = self._lanes[c]
            saved = {k: getattr(self, k) for k in self._LANE_MEMBERS}
            for k in self._LANE_MEMBERS:
                setattr(self, k, lane[k])
            self._lane = c
            try:
                yield self
            finally:
                for k in self._LANE_MEMBERS:  # (the lane keeps what the body made: slot states, the ids input)
                    lane[k] = getattr(self, k)
                    setattr(self, k, saved[k])
                self._lane = None

        return ctx()

    # ------------------------------------------------------------------ pone perf-trace: P chunk traces
    def enable_ptraces(self, graph_check: bool = False) -> None:
        """Allocate what the traced path needs (load / boot time, before any capture and before rel7's captures: a
        persistent allocation): the trace set and the persistent embedding ids input. Then ``ptrace_capture = True``
        while the boot's capture pass runs (after rel7's last capture), ``ptraces.freeze()`` after it."""
        from .. import chunk_scalars
        from ..p_trace_set import PTraceSet

        if self.ptraces is not None:
            return
        self.ptraces = PTraceSet(self.mesh_device, cs=chunk_scalars.instance(self.mesh_device))
        self.ptraces.graph_check = bool(graph_check)
        self._alloc_ptrace_ids()
        for c in sorted(self._lanes):  # (pone M1: every size's own pinned ids input)
            with self.as_size(c):
                self._alloc_ptrace_ids()

    def _alloc_ptrace_ids(self) -> None:
        """the current size's persistent embedding ids input (pinned; a persistent allocation: load time)"""
        import torch

        from .. import ccl

        model = self.model
        self._ptrace_ids = model._host_emb_ids(torch.zeros(model.chunk, dtype=torch.int64))
        ccl.pin(self.mesh_device, self._ptrace_ids)  # (embed's dealloc leaves it alone)

    def _ptrace_key(self, st, start, run_end, last, sink, d2h, V, ids, dev_ids):
        """The chunk's trace key, or None (eager; the reason counted in ``ptrace_why``)."""
        from .. import store_api
        from ..p_trace_set import chunk_key, vis_rows
        from ..settings import settings

        model = self.model
        try:
            bsel = _bsel_at(model, st, start)
        except Exception:  # noqa: BLE001 (a cache layout the helper does not know: eager)
            bsel = None
        short = _short_cap(start, run_end, self.config.chunk_size)
        key, why = chunk_key(
            self.config.chunk_size,
            self.geo.n,
            start,
            run_end,
            last,
            bsel,
            acks=sink is not None or d2h is not None,
            vis=vis_rows(V),  # (P_VIS: only a chunk with image rows; text chunks under an installed VisionP replay)
            gap_feed=self.gap_feed is not None,
            keep_last_out=bool(getattr(self, "keep_last_out", False)),
            first_layer=int(self.layer_ids[0]) if self.layer_ids else -1,
            host_ids=ids is not None,
            dev_ids=dev_ids is not None,
            trace_safe=settings.get("TRACE_SAFE") == "on",
            engram_ok=(not model.engram_on())
            and (
                not any(getattr(b, "engram_kv", None) is not None for b in model.blocks.values())
                or bool(getattr(model, "_engram_share", None))
            ),
            store_plan=store_api.chunk_plan(start),
            win_sig=_win_sig(st, start),
            ring_carry=_ring_carry_blocked() and bool(_ring_reads(st, start)),
            pin_write=_pin_writes(st, start, run_end, self.config.chunk_size),
            snap_outside=_snap_outside(start, run_end, self.config.chunk_size) and short is None,
            short_cap=short,
        )
        if key is None:
            self.ptrace_why[why] = self.ptrace_why.get(why, 0) + 1
        return key

    def _ptrace_chunk(self, key, st, start, run_end, ids) -> bool:
        """A traced chunk: the ids into the persistent input (the rest of the host half, begin_chunk, ran already),
        then the replay; a missing trace is captured first when ``ptrace_capture`` (and the capture then replayed: a
        capture records, it does not compute). False: no trace and no capture (the caller runs the chunk eager)."""
        import torch

        ttnn, model, ts = self._ttnn, self.model, self.ptraces
        if key not in ts.traces and not (self.ptrace_capture and not ts.frozen):
            self.ptrace_why["no trace"] = self.ptrace_why.get("no trace", 0) + 1
            return False
        if (
            not self.ptrace_capture
            and key in getattr(self, "ph_extra_keys", ())
            and os.environ.get("DSV41_PH_LIVE_DIR") is not None
        ):
            # (lane rf-phost lever c's one-boot A/B: DSV41_PH_KEYS_BASE_ONLY=1 runs the keys the extra hit pairs captured eager, as
            # a boot without them; read per call from the lane's live switches)
            from models.demos.blackhole.deepseek_v41_flash.tt import ph_flags

            if ph_flags.on("DSV41_PH_KEYS_BASE_ONLY"):
                self.ptrace_why["ph base only"] = self.ptrace_why.get("ph base only", 0) + 1
                return False
        if (
            not self.ptrace_capture
            and key in getattr(self, "ph_one_keys", ())
            and os.environ.get("DSV41_PH_LIVE_DIR") is not None
        ):
            # (lane rf-phost DSV41_PH_ONE_KEYS' one-boot A/B: DSV41_PH_ONE_KEYS_OFF=1 runs the keys those items captured eager)
            from models.demos.blackhole.deepseek_v41_flash.tt import ph_flags

            if ph_flags.on("DSV41_PH_ONE_KEYS_OFF"):
                self.ptrace_why["ph one keys off"] = self.ptrace_why.get("ph one keys off", 0) + 1
                return False
        book = self._ptrace_books.get(key)
        if book is not None and not book.ok:  # (trace B: its host bookkeeping cannot be recomputed at another end)
            self.ptrace_why["host book not replayable"] = self.ptrace_why.get("host book not replayable", 0) + 1
            return False
        if book is not None and book.slot_state is not st:  # (a capture bakes its slot's slab / window buffers: §11)
            self.ptrace_why["trace of another slot"] = self.ptrace_why.get("trace of another slot", 0) + 1
            return False
        # (trace B, §15.5: a final-chunk key with keep_last_out keeps the last layer's output; '+out' anywhere after the base kind: '+pin'
        #  (PONE_P_TRACE_PIN) follows it, 'zone_p+out+pin' [M .46 c9 10:30Z: endswith missed it]. c9z trackgate [M .46 g4k2]: the kept
        #  output was allocated inside the capture and outlived it; now the capture copies it into the size's persistent DevH (_kept_into,
        #  allocated by the boot warm's eager final) and frees it in the trace; after every replay ``last_out`` is that DevH: the caller
        #  reads it (tail.finish) and never frees it. A size without that buffer: its final keys run eager)
        keep, c_ = _keeps_out(key.kind), int(self.config.chunk_size)
        if keep and (c_ not in self._kept or c_ in self._kept_bad):
            why = "kept output not preallocated" if c_ not in self._kept else "kept output specs differ across finals"
            self.ptrace_why[why] = self.ptrace_why.get(why, 0) + 1
            return False
        if (
            _ring_carry_traced()
        ):  # (trace B step 3: a ring-carry chunk's carry ids, written before its capture / replay)
            reads = _ring_reads(st, start)
            why = _prewrite_carry_ids(st, start, reads) if reads else None
            if why is not None:
                self.ptrace_why[why] = self.ptrace_why.get(why, 0) + 1
                return False
        host = ttnn.from_torch(
            ids.reshape(-1).long().clamp(0, model.vocab - 1).to(torch.int32).reshape(model.sp, model.chunk // model.sp),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device, mesh_shape=tuple(self.mesh_device.shape), dims=(0, None)
            ),
        )
        ttnn.copy_host_to_device_tensor(host, self._ptrace_ids)
        if hasattr(model, "wait_engram"):  # (ENGRAM_ASYNC: the rows' h2d copy runs on a worker thread; it must land
            model.wait_engram()  # before the capture / replay: no write may happen during a capture)
        buf, layers = self._ptrace_ids, list(self.layer_ids)

        def device_half():
            h = model.embed(None, start, dev_ids=buf)
            for i in layers:
                h2 = model.layer(i, h, start, st, end=run_end)
                model.free(h)
                h = h2
            if keep:
                # (the kept output copied into the size's persistent DevH, h freed: nothing of the capture outlives it)
                self._kept_into(h)
            else:
                model.free(h)
            model.end_chunk(st)  # (TRACE_SAFE: nothing of the chunk outlives it)
            return None

        def kept_out(ok):
            if ok and keep:
                # (the persistent kept DevH: the caller reads it (tail.finish), never frees it; last_out_key: its +fin)
                self.last_out, self.last_out_traced, self.last_out_key = self._kept[c_], True, key
            return ok

        if key not in ts.traces:  # (the capture runs the chunk's Python: its host bookkeeping is done AND recorded)
            book = _HostBook(st, layers, start, run_end, partial=int(run_end) < int(start) + int(key.chunk))
            try:
                ts.capture(key, lambda: None, device_half, graph_check=getattr(ts, "graph_check", False))
            finally:
                book.stop()
            self._ptrace_books[key] = book
            if not book.ok:
                print(f"PONE_PTRACE {key}: host book not replayable ({book.why}); the key runs eager", flush=True)
            return kept_out(ts.run(key, lambda: None))
        ok = ts.run(key, lambda: None)
        if ok:  # (a replay runs no Python: the chunk's host bookkeeping, as its capture recorded it, at this start)
            self._ptrace_books[key].apply(model, st, start, run_end)
        return kept_out(ok)

    # ------------------------------------------------------------------ engine hooks
    def set_layer_completion_sink(self, sink) -> None:
        self._sink = sink

    def set_d2h_ack_service(self, service) -> None:
        self._d2h = service

    def state(self, kv, slot: int):
        """The slot's DS41DeviceState over the engine's caches (built once per slot; no device allocation but the
        index keys' bf16 compute copies under INDEX_K_SERVED=fp8_row192, P.39)."""
        key = (id(kv), int(slot))
        if key not in self._states:
            self._states[key] = self.model.new_state(
                self.config.max_seq_len, slabs=kv.contract.slabs(int(slot)), keep_history=False
            )
        return self._states[key]

    def make_chunk_input(self, token_ids, start: int = 0):
        """The engine's H2D payload for a chunk at ``start`` (server order, PAD_ID tail), host side: compile()
        warm-up only (the engine supplies real inputs)."""
        import torch

        ttnn = self._ttnn
        c, sp, w = self.config.chunk_size, self.geo.sp, self.geo.w
        nat = torch.full((c,), PAD_ID, dtype=torch.int64)
        nat[: len(token_ids)] = torch.as_tensor(list(token_ids), dtype=torch.int64)
        srv = nat[self.geo.server_rows(start).reshape(-1)].reshape(sp, 1, w)
        return ttnn.from_torch(
            srv.to(torch.uint32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.create_mesh_mapper(
                self.mesh_device,
                ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(0), ttnn.PlacementReplicate()]),
            ),
        )

    def _host_ids(self, inp, start: int, end: int):
        """Engine input -> the chunk's ids in natural order [chunk] int64 (PAD_ID past ``end``): one read of mesh
        column 0's rows, un-shuffled with the load-time server order."""
        import torch

        ttnn = self._ttnn
        g = self.geo
        dev = ttnn.get_device_tensors(inp)
        rows = [ttnn.to_torch(dev[r * g.tp]).reshape(-1).to(torch.int64) & 0xFFFFFFFF for r in range(g.sp)]
        srv = torch.stack(rows)  # [SP, W] the server's order
        nat = torch.empty(g.chunk, dtype=torch.int64)
        nat[g.server_rows(start).reshape(-1)] = srv.reshape(-1)
        nat[end - start :] = PAD_ID
        return nat

    def _run(
        self,
        inp,
        kv,
        slot,
        start,
        end,
        acks: bool,
        d2h_service=None,
        metadata_msg=None,
        last: bool | None = None,
        write_start: int | None = None,
        vis=None,
    ):
        ttnn = self._ttnn
        model = self.model
        sink = self._sink if acks else None
        d2h = (d2h_service if d2h_service is not None else self._d2h) if acks else None
        assert d2h is None or metadata_msg is not None, "metadata_msg is required with d2h_service"
        st = self.state(kv, slot)
        model.state = st  # begin_chunk reads (and advances) the active slot's engram tail
        if acks:  # (P.42: the in-process read-back's snapshot cap; host bookkeeping)
            from .kv_contract import SNAPSHOT_ENDS, WINDOW_UNWRITTEN

            SNAPSHOT_ENDS[int(slot)] = int(end)
            # FIX.28: the layers whose window (ring and served snapshot) this chunk never writes: DECODER_SKIP=decode's
            # decoder (20-39); the in-process read-backs judge only what decode is served (host bookkeeping)
            WINDOW_UNWRITTEN[int(slot)] = frozenset(model.decoder) if model.skip_mode == "decode" else frozenset()
        from ..attention import prefill_end
        from ..page_copy import on as pos_dynamic

        # PREFILL_END=cap (P.49): compute only [start, cap), cap = decode's cap of the engine's actual_end
        # (snapshot_cap); positions >= cap are pad (the model's ``end``). The acks still name the engine's range.
        run_end = prefill_end(end)
        if run_end <= start:  # nothing below cap in this chunk: only every layer's snapshot at cap, then the acks
            self._acks_only(st, slot, start, end, run_end, sink, d2h, metadata_msg)
            return
        if model.skip_mode == "decode" and not getattr(
            self, "t1_last", False
        ):  # P.51: the decoder never runs in prefill (decode runs [P, N) itself)
            last = False  # (P1D T1, P_ONLY_PREFILL.md: t1_last=True lets the caller run layer 20 in full on the replay-zone chunks)
        V = getattr(self, "vision", None)  # P_VIS (tt/vision_p.py): this chunk's images (uploads; none for text)
        if V is not None:
            V.begin(vis, start)
        if model.engram_on():  # P.87 (ENGRAM_DEVICE=on): the lookup and the embedding read the device ids: no readback
            ids = None
            model.begin_chunk(None, start, last=last, write_start=write_start, device_ids=inp, valid=run_end - start)
        else:
            ids = self._host_ids(inp, start, run_end)
            if V is not None:  # (image positions -> the Engram sentinel: DEAD, zero rows)
                ids = V.engram_ids(ids, run_end - start)
            st.note_tokens(ids, start, run_end)
            # (P.30 / P.31: False skips the decoder; None = not told, every layer. P.51: write_start = global_write_start)
            # (trace B §15.3: a partial chunk's real end into the chunk scalars' context (valid), as the device-ids path does: without
            #  it every end-dependent Ind word of a partial chunk was computed for start + chunk, so a capture baked direct values)
            from ..p_trace_set import trace_b_on

            vkw = {"valid": int(run_end) - int(start)} if trace_b_on() else {}
            model.begin_chunk(ids, start, last=last, write_start=write_start, **vkw)
        # POS_DYNAMIC=on (MB.2): the embedding's natural-order ids made on the device from the engine's input (no second
        # upload; the readback above stays for the engram hash and the slot's id history)
        if (
            self.ptraces is not None
        ):  # pone perf-trace (§9.5): a keyed chunk replays its trace (end_chunk inside it); its
            # embedding ids come from the host ids into the persistent input (POS_DYNAMIC's device reorder is not used)
            key = self._ptrace_key(st, start, run_end, last, sink, d2h, V, ids, None)
            if key is not None and self._ptrace_chunk(key, st, start, run_end, ids):
                return
        dev_ids = None
        if ids is not None and pos_dynamic() and self.layer_ids and self.layer_ids[0] == 0:
            dev_ids = model.reorder_ids(inp, start, run_end - start)
        h = None
        for k, i in enumerate(self.layer_ids):
            if k == 0 or (self.gap_feed is not None and i in self.gap_feed.starts):
                if h is not None:
                    model.free(h)
                if i == 0:
                    h = model.embed(ids, start, dev_ids=dev_ids)
                    dev_ids = None
                else:
                    h = model.from_host(self.gap_feed.rows(i, start), start)
            h2 = model.layer(i, h, start, st, end=run_end)  # writes the layer's records, the last one's pad rows zero
            model.free(h)
            h = h2
            if d2h is not None:
                # device-op ack on the same command queue, after the layer's cache writes: no host sync
                ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(d2h, metadata=metadata_msg)
            elif sink is not None:
                # the ack promises the layer's KV is in DRAM (the KV Manager reads it out of band): wait for it (K-71)
                ttnn.synchronize_device(self.mesh_device)
                g = self.config.first_layer_idx + k
                sink.layers_completed(g, g + 1, slot, start, end)
        if getattr(
            self, "keep_last_out", False
        ):  # (P1D T1: the caller takes the last layer's output, DevH, and frees it; last_out_traced: it never frees it)
            self._keep_eager(h)
        else:
            model.free(h)
        if V is not None:
            V.end()
        from ..settings import settings

        if (
            settings.get("TRACE_SAFE") == "on"
        ):  # pone D1/D2/D4/D5: nothing of the chunk outlives it (rel7 replays in between)
            model.end_chunk(st)

    def _acks_only(self, st, slot, start, end, cap, sink, d2h, metadata_msg) -> None:
        """PREFILL_END=cap (P.49), a chunk with no position below cap (the request's last chunk, its whole range in
        [cap, actual_end): cap <= start). Nothing is computed or written but each layer's served snapshot, rewritten at
        cap from the layer's ring (window rows the earlier chunks wrote; the same bytes when the previous chunk ended
        at cap; cap 0: zeros), then the layer's ack, as on a computed chunk (the engine still counts layers_per_chunk acks).
        """
        ttnn = self._ttnn
        model = self.model
        for k, i in enumerate(self.layer_ids):
            c = st.window[i]
            # (cap 0, a prompt shorter than a block: all 128 rows zero; DECODER_SKIP=decode, FIX.28: the decoder's
            # snapshots are never written, as on a computed chunk)
            if c.snap is not None and not (model.skip_mode == "decode" and i in model.decoder):
                c.write_snapshot(cap)
            if d2h is not None:
                ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(d2h, metadata=metadata_msg)
            elif sink is not None:
                ttnn.synchronize_device(self.mesh_device)
                g = self.config.first_layer_idx + k
                sink.layers_completed(g, g + 1, slot, start, end)

    def compile(self, kv_cache: DS41KvCaches, chunk_size=None) -> None:
        """Warm the programs once in slot 0 (junk KV there; a request reads only rows it wrote itself): one cold full
        chunk. POS_DYNAMIC=off: other starts compile on first use. POS_DYNAMIC=on (MB.2, rule 20: no program is built
        on the request path after warm-up): every per-chunk value is a runtime value, so the programs depend only on
        the finite set of chunk kinds, all warmed here: a request's continued chunk [c, 2c) (the history prefetched,
        its tail gathered) and its pulled-back partial last chunk (start c + m, not chunk-aligned: two chunk periods,
        the window region path; end 2c + m', its cap below it: the partial masks and the snapshot at a cap; under
        DECODER_SKIP=decode global_write_start 2c: the encoder replay). Kinds that do not fit max_seq are skipped."""
        if chunk_size is not None and int(chunk_size) != int(
            self.config.chunk_size
        ):  # (pone M1: a sibling size's lane)
            with self.as_size(chunk_size):
                return DS41PrefillRuntime.compile(self, kv_cache)
        from ..page_copy import on as pos_dynamic

        ttnn = self._ttnn
        assert kv_cache.layer_ids == self.layer_ids, (kv_cache.layer_ids, self.layer_ids)
        c, m = self.config.chunk_size, self.config.max_seq_len
        chunks = [(0, c, None)]
        if pos_dynamic():
            if 2 * c <= m:
                chunks.append((c, 2 * c, None))
            tail = c * 5 // 16 // 32 * 32  # (a pulled-back last chunk's new rows: 1600 of 5120)
            if 2 * c + tail + 32 <= m and tail >= 64:
                ws = 2 * c if self.model.skip_mode == "decode" else None
                chunks.append((c + tail + 32, 2 * c + tail + 20, ws))  # (end 20 past a block: cap < end)
        from ..indexer import force_block_select

        # PB.BM / MB.6 (INDEXER_BLOCK_SELECT, a host decision on a chunk's length): the first kind on the block path,
        # the second on the plain one, whatever their lengths: both paths' programs (shapes only) are built here
        force = [True, False]
        for n_, (start, end, ws) in enumerate(chunks):
            ids = self.make_chunk_input([0] * (end - start), start)
            with force_block_select(force[n_] if n_ < len(force) else None):
                self._run(ids, kv_cache, 0, start, end, acks=False, write_start=ws)
            ttnn.deallocate(ids)
        if len(chunks) == 1:  # (no second kind fits: the first again on the plain path)
            start, end, ws = chunks[0]
            ids = self.make_chunk_input([0] * (end - start), start)
            with force_block_select(False):
                self._run(ids, kv_cache, 0, start, end, acks=False, write_start=ws)
            ttnn.deallocate(ids)
        ttnn.synchronize_device(self.mesh_device)

    def prefill_chunk(
        self,
        input_tensor,
        kv_cache,
        *,
        slot_id,
        actual_start,
        actual_end,
        request_id=0,
        d2h_service=None,
        metadata_msg=None,
        last=None,
        global_write_start=None,
        vis=None,
        chunk_size=None,
        **_unused,
    ):
        """``last`` (P.30): whether the chunk is the request's last. tt-d-gen's chunk header has no such flag yet, so
        the engine never passes it: None (every layer, today's behaviour). Under DECODER_SKIP=exact a caller passing
        False gets the decoder skipped (layers 20-39 write no window rows for the chunk); under replay128 (P.31) True
        runs the decoder on the chunk's tail only (the tail model's own caches: not the served decoder rows). The
        caller starts the request's last chunk at or before model.last_start(actual_end) (SKIP_TAIL_START, P.43:
        cap: exact min(end - 2688, cap - 2668), replay128 min(end - 128, cap - 128), cap = end // 64 x 64 (P.49); the
        chunk before it ending there); the model refuses a later start (ValueError), it never pulls back. Under
        WINDOW_KV_KEEP=snapshot128 every layer's snapshot is then written on the last chunk.
        ``global_write_start`` (P.51, chunk header field 4; None = actual_start): under DECODER_SKIP=decode no
        history-cache row below it is written and a chunk starting below it replays the encoder (module docstring);
        other DECODER_SKIP values refuse a value above actual_start."""
        if chunk_size is not None and int(chunk_size) != int(
            self.config.chunk_size
        ):  # (pone M1: a sibling size's lane)
            with self.as_size(chunk_size):  # (the class's method: a wrapper installed on the instance already ran)
                return DS41PrefillRuntime.prefill_chunk(
                    self,
                    input_tensor,
                    kv_cache,
                    slot_id=slot_id,
                    actual_start=actual_start,
                    actual_end=actual_end,
                    request_id=request_id,
                    d2h_service=d2h_service,
                    metadata_msg=metadata_msg,
                    last=last,
                    global_write_start=global_write_start,
                    vis=vis,
                    **_unused,
                )
        c, m = self.config.chunk_size, self.config.max_seq_len
        start, end = int(actual_start), int(actual_end)
        assert start % 32 == 0, f"actual_start {start} must be tile (32) aligned"
        assert start < end <= min(start + c, m), (start, end, c, m)
        assert start + c <= m, "chunk overruns the slot (the server pulls the last chunk back)"
        assert 0 <= int(slot_id) < kv_cache.contract.num_users, (slot_id, kv_cache.contract.num_users)
        assert tuple(input_tensor.shape)[-1] * self.geo.sp == c, input_tensor.shape
        gws = start if global_write_start is None else max(start, int(global_write_start))
        self._run(
            input_tensor,
            kv_cache,
            int(slot_id),
            start,
            end,
            acks=True,
            d2h_service=d2h_service,
            metadata_msg=metadata_msg,
            last=None if last is None else bool(last),
            write_start=gws,
            vis=vis,  # (P_VIS: tt/vision_p.VisChunk of this chunk, None for text)
        )
        return None  # last / single rank: the populated cache is the output

    # ------------------------------------------------------------------ migration hooks
    def kv_migration_stages(self, kv_cache, first_layer_idx, num_layers):
        """One stage per table config, in table order (the runner gathers each one's base address and chips)."""
        from models.demos.common.prefill.runners.migration import KvCacheStage

        assert int(num_layers) == len(kv_cache.layer_ids), (num_layers, kv_cache.layer_ids)
        return [KvCacheStage(b, int(first_layer_idx), int(num_layers)) for b in kv_cache.contract.stage_bases()]

    def build_kv_chunk_table(
        self, kv_cache, path: str, *, first_layer_idx=0, num_my_layers=None, stage_layout=None, stage_layouts=None
    ) -> str:
        """Export the address table (tt/runners/kv_contract.py). The runner's migration path passes the rank's layer
        range and the gathered stage layouts (one per config); the mock-only path calls (kv, path=)."""
        import ttnn

        n = len(kv_cache.layer_ids)
        assert num_my_layers in (None, n), (num_my_layers, n)
        if stage_layouts is None and stage_layout is not None:
            stage_layouts = [stage_layout]
        table = kv_cache.contract.address_table(
            seq_len=self.config.max_seq_len, first_layer_idx=int(first_layer_idx), stage_layouts=stage_layouts
        )
        ttnn.experimental.disaggregation.export_to_protobuf_file(table, path)
        return path

    def kv_migration_base_address(self, kv_cache) -> int:
        return kv_cache.contract.base_address()


class DS41PrefillAdapter(PrefillModelAdapter):
    """DeepSeek-V4.1-Flash prefill adapter on a 2D Blackhole mesh (CSA window / compressed sparse attention with a
    shared indexer, engram, mHC 4-stream residual, fp4 routed experts as bfp8 + a shared expert)."""

    name = MODEL_NAME
    model_config = DS41Config
    hf_model_default = ""  # the bring-up spec's checkpoint (model_path)
    ttnn_cache_default = ""
    prefill_trace_default = ""  # the bring-up golden dir; PREFILL_TRACE_DIR overrides
    default_gate_mode = "DEVICE_FP32"
    l1_small_size = 24576  # the spec's device_params
    hf_repo_id = DS41Config.HF_ID

    def load_hf_config(self):
        """The checkpoint's text config as attributes (the runner sets max_seq_len on it)."""
        raw = json.loads((Path(model_path()) / "config.json").read_text())
        return types.SimpleNamespace(**raw.get("text_config", raw))

    def weight_cache_path(self, mesh_shape: tuple) -> Optional[Path]:
        """The routed experts' laid-out weight cache (tt/experts.py:expert_cache_dir, EXPERTS_WEIGHT_CACHE); every
        other weight loads from the checkpoint."""
        from models.demos.deepseek_v41_flash_d_p.tt.experts import expert_cache_dir

        return expert_cache_dir(bringup_spec())

    def num_kv_cache_layers(self, num_layers: int) -> int:
        """Acks per chunk: one per served layer (every layer owns 0_window_kv)."""
        return int(num_layers)

    def allocate_kv_cache(self, *, mesh_device, hf_config, params: PrefillRunParams) -> KvCaches:
        from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import Config
        from models.demos.deepseek_v41_flash_d_p.tt.runners.kv_contract import DS41ContractKV

        layer_ids = served_layer_ids(params.first_layer_idx, params.num_layers)
        contract = DS41ContractKV(
            mesh_device,
            Config.from_dir(model_path()),
            layer_ids,
            max_seq=params.max_seq_len,
            chunk=params.chunk_size,
            num_users=params.num_users,
        )
        return DS41KvCaches(contract=contract, layer_ids=layer_ids, by_config=dict(contract.by_config))

    def build_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams):
        return DS41PrefillRuntime(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def read_slot_kv_and_check_pcc(self, table, device_map, slot_id, real_len, trace_dir, num_layers):
        """The producer's read-back (K-73): every served cache through the table vs the bring-up golden,
        {window_kv, compress_kv, index_k: min PCC}."""
        from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import Config
        from models.demos.deepseek_v41_flash_d_p.tt.runners.kv_contract import read_slot_kv_and_check_pcc

        return read_slot_kv_and_check_pcc(
            table,
            device_map,
            slot_id,
            real_len,
            trace_dir,
            Config.from_dir(model_path()),
            served_layer_ids(0, int(num_layers)),
        )


def contract_state_pcc(spec, runtime, kv, slot, length, golden) -> dict:
    """Bring-up contract hook (testing/contract.py; bringup/hooks.py re-exports it): the slot's fixed-size state
    (spec state.fixed: the window ring, the compressor's partial group, the engram tail) after a request of
    ``length`` tokens vs the golden snapshot at ``length``; {name: min PCC over the served layers} for the float
    states, which testing/contract.py gates on calib x their drift. An integer state (the engram tail: the last token
    ids, no rounding anywhere) has no drift entry (reference/drift.py keeps only float states, F134) and no margin:
    it must equal the golden exactly; any difference fails here (FIX.8, DS41-93), the result recorded as
    ``contract_state_exact_<name>`` (1 = equal on every served layer)."""
    import torch
    from loguru import logger

    from models.demos.common.bringup.core import metrics
    from models.demos.deepseek_v41_flash_d_p.tt.runners.kv_contract import WINDOW_UNWRITTEN, _pcc

    st = runtime.state(kv, slot)
    out, exact, bad = {}, {}, []
    # FIX.28: DECODER_SKIP=decode never computes the decoder's windows (layers 20-39; decode rebuilds them from P):
    # their window ring is not judged; every other fixed state is (layer 20's compressor partial: its kv_only head)
    unwritten = WINDOW_UNWRITTEN.get(int(slot), frozenset())
    if unwritten:
        logger.info(f"  window_kv of layers {sorted(unwritten)} not judged: DECODER_SKIP=decode never writes it")
    for layer in runtime.layer_ids:
        gold = golden.state(layer, at=length)
        dev = st.to_torch(layer, length)
        for name in spec.state_fixed:
            if name not in gold or name not in dev or (name == "window_kv" and layer in unwritten):
                continue
            if not gold[name].is_floating_point():
                eq = torch.equal(dev[name].long().flatten(), gold[name].long().flatten())
                exact[name] = exact.get(name, True) and eq
                if not eq:
                    bad.append(
                        f"layer {layer} {name} at {length}: {dev[name].flatten().tolist()} != golden "
                        f"{gold[name].flatten().tolist()}"
                    )
                logger.info(f"  layer {layer:>2} {name} at {length}: {'equal' if eq else 'DIFFERS'}")
                continue
            p = _pcc(dev[name].float(), gold[name].float().reshape(dev[name].shape))
            out[name] = min(out.get(name, 1.0), p)
            logger.info(f"  layer {layer:>2} {name} at {length}: {p:.6f}")
    for name, eq in exact.items():
        metrics.record(f"contract_state_exact_{name}", int(eq))
    assert not bad, "integer fixed state differs from the golden (must be exact):\n" + "\n".join(bad)
    return out
