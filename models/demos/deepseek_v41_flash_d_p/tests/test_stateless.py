# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ST.1 (OWNER 2026-12-02): the bounded-replay path is STATELESS. TEST ONLY: no model code, no default changed
(stateless is not the default; the steady path still reads the slot's carries).

tt-d-gen (jazpur/dsv4-disag: replay_window / handoff_tail, prefill_token_window) will send every continuing chunk of a
request as its 128-row bounded replay: chunk k + 1 = [P - 128, P') with global_write_start P (P = where the request's
served history ends), plus the engram tail ids (the ids of the 3 positions before the chunk's start). On that path
no per-slot carry should be read: the chunk's result must depend only on the served caches below P (the KV Manager's
records) and the chunk header. This test checks it bit for bit on the serving entry (tt/runners/adapter.py:
runtime.prefill_chunk / prefill_packed, the engine's KV cache, the ack sink; DECODER_SKIP=decode, the served mode,
through tests/packed/isolation_common.Bench over the gate's one model load).

(1) test_stateless. A request R runs N_CHUNKS chunks on the replay path (chunk 0 = [0, L); chunk k >= 1 = [P_k - 128,
P_k - 128 + L) with global_write_start P_k; P_1 = L, P_{k+1} = P_k + L - 128), in three worlds, in the SAME slot(s):
    intact   nothing between R's chunks (the reference world).
    other    between R's chunks another request Q runs in R's slot (the same slot state object): Q shares R's prefix
             [0, P_k) (a prefix-cache hit on R's records), its own text after it, and the boundaries R's next chunk
             has ([P_k - 128, P_{k+1}), global_write_start P_k). Q overwrites every per-slot carry with another
             request's values: the window rings (device rows + host bookkeeping: positions, ends, owners), the pinned
             carry, the region tail (rtail), the GLUE / CKV tail buffers, the engram tails, the slot's id history at
             [P_k - 128, P_{k+1}), the top-k / candidate stores, the ChunkMemo, the served snapshots, and the served
             history rows >= P_k (rewritten by R's next chunk itself).
    wiped    as other, then the slot's state object is freed and dropped (runtime._states): the runtime builds a new
             one at R's next call (every host carry empty: no id history, engram tails new, ring / pin bookkeeping
             empty, origin / cut / missing / snap_cap None, empty top-k stores and memo), and before R's chunk every
             device carry tensor of the new state (each layer's ring, pin, rtail, tail buffer: ``carry_tensors``) is
             overwritten with random bytes (fresh rings are zeros; random is the stronger wipe).
The engram tail ids (as tt-d-gen will send them) go to the slot before each continuing chunk, in every world, through
``DS41DeviceState.note_tokens(ids[s - 3, s), s - 3, s)`` (host: the one call a header field would map to; the adapter
has no such input on this branch; DS41-294: without them the tail differs).
Compared per chunk, world vs intact: every computed layer's output (each segment's rows of streams and pre, raw bytes,
layers 0-19; layer 20 is kv_only under decode) and every served record of the slot over [0, cap(end)) after the chunk
(isolation_common.Bench.served: compressed KV and index keys of every KV source, layer 20's included, the window rows /
served 128-row snapshot of the encoder layers 0-19, the host engram tails); the decoder layers' window rows and
snapshots are never written under decode and never served (DS41-240, DS41-366), so they are not compared.
Metrics (gated): stateless_mismatch_<case>_<world> (== 0: differing digests), stateless_compared_<case>_<world> (> 0).
Recorded: stateless_scrambled_<case> (device carry tensors overwritten in the wiped world), stateless_first_<...>.
Cases (smallest first): lanes8x1k (8 requests of 1024 rows, packed), lanes4x2k (4 x 2048, packed), single (one request,
chunk L = target.chunk). The packed cases run only at chunk 8192 with the packed gate's call-time switches
(PACKED_SWITCHES); the single case runs the shipped single path (no packed switch).

(2) test_replay_accuracy (chunk 8192, every layer): one continuing chunk on the replay path vs the golden, with the
limits of test_chunk8192_reference's ``last`` case (drift-last.json: err_layer_L<i>, final_hidden, top5): the golden
state at 51200 loaded (its id history too, so the engram tail is the real ids), then ONE chunk [51072, 59264)
(51200 - 128, 8192 rows) with global_write_start 51200 and actual_end 56320: every window truncated at 51072 (the
replay's 128 rows recompute it), no history row below 51200 written. The model runs as DECODER_SKIP=decode (what
makes a global_write_start legal) but with ``last`` not given, so the decoder runs too (its windows truncated at the
replay start as the encoder's; serving never runs it in prefill: this measures the path's accuracy at the output);
the state holds every source's history-gather buffer (decode mode drops layer 20's, whose readers never run there).
Rows [51200, 56320) vs golden chunk_10: err_layer_L<i>_replay, err_final_hidden_replay, top5_overlap_replay,
top1_match_replay, pcc_final_hidden_replay (each gated quantity with <metric>_limit); recorded, not gated by this
task (replay_accuracy_fails counts the limits exceeded).

    PYTHONPATH=$PWD BRINGUP_CHUNK=8192 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/test_stateless.py
"""

from __future__ import annotations

import hashlib
import importlib
import sys
import time
from contextlib import ExitStack

import pytest
import torch

import ttnn
from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec


def _fresh(mod):
    """The helper module as this file sees it now (the resident runner keeps helper modules of an earlier request)."""
    if sys.modules.get(mod.__name__) is mod:
        return importlib.reload(mod)
    return importlib.import_module(mod.__name__)


S = spec()
pytestmark = device_timeout(S)
BATCH_SHARED = True  # (the gate's one model load: testing/batch.device_model through adapter.load_model)
ISOLATION_TEST = ("test_stateless",)  # F339: another request's carries never leak into a request (prompt leakage)
# the engine cache's slot capacity: runtime.compile's packed warm-up (tt/packed_device.warm_glued_chunks) needs
# >= 139712 positions (test_packed_fast_tier MAX_SEQ); a literal, the gate's batch plan reads it (DS41-450)
BATCH_MAX_SEQ = 147456
MAX_SEQ = 147456
REPLAY = 128
N_CHUNKS = 3
Q_OFFSET = 30000  # Q's own text (after the shared prefix) starts here in the golden prompt
PACKED_CHUNK = 8192
PACKED_SWITCHES = {  # the packed gate's call-time switches (bringup/hooks.batch_call_settings; test_cl1_layer_identity)
    "PACKED": "on",
    "PACKED_MOE": "on",
    "PACKED_GATHER_HIDE": "on",
    "PACKED_ATTN_ONECALL": "on",
    "PACKED_HOST_FAST": "on",
    "PACKED_LANE_BALANCE": "on",
    "PACKED_LONG_HIDE": "on",
    "PACKED_GLUED": "on",
    "PACKED_GLUED_ONECALL": "on",
    "PACKED_GLUED_DYNAMIC": "on",
    "POS_DYNAMIC": "on",
}
# case: (requests, rows a request a chunk, first slot); slots 0-7 hold runtime.compile's warm-up junk
CASES = {
    "lanes8x1k": (8, 1024, 8),
    "lanes4x2k": (4, 2048, 16),
    "single": (1, None, 20),
}
SLOTS = 21
WORLDS = ("intact", "other", "wiped")
CONTROLS = ("lanes8x1k", "single")  # the cases that also run the negative controls


def _packed_ok(chunk: int) -> bool:
    if chunk != PACKED_CHUNK:
        return False
    try:
        importlib.import_module("models.demos.deepseek_v41_flash_d_p.tt.packed_device")
        importlib.import_module("models.demos.deepseek_v41_flash_d_p.tests.packed.isolation_common")
    except ImportError:
        return False
    return True


def _ic():
    from models.demos.deepseek_v41_flash_d_p.tests.packed import isolation_common

    return _fresh(isolation_common)


def boundaries(L: int, steady: bool = False) -> list:
    """[(start, end, global_write_start)] of a request's N_CHUNKS chunks of L rows on the replay path (``steady``:
    the carry path, chunk k = [k L, (k + 1) L), no global_write_start: the controls)."""
    if steady:
        return [(k * L, (k + 1) * L, None) for k in range(N_CHUNKS)]
    out, p = [(0, L, None)], L
    for _ in range(N_CHUNKS - 1):
        out.append((p - REPLAY, p - REPLAY + L, p))
        p = p - REPLAY + L
    return out


def tail_len(model) -> int:
    return max((int(r.new_tail().shape[0]) for r in model.engram.values()), default=0)


def feed_tail(st, ids: torch.Tensor, start: int, T: int) -> None:
    """The engram tail ids of a continuing chunk at ``start`` (tt-d-gen's prefill_token_window): the slot's id
    history of [start - T, start) (host; note_tokens, as the adapter's chunk then reads them)."""
    if start <= 0 or T <= 0:
        return
    a = max(0, start - T)
    st.note_tokens(ids[a:start].clone(), a, start)


def carry_tensors(st) -> list:
    """(name, device tensor) of every per-slot device carry of ``st`` (not an engine slab): each layer's window ring,
    pinned carry, region tail and tail buffer."""
    out = []
    for i, c in st.window.items():
        ring = getattr(c, "ring", None)
        cands = [
            ("ring", ring.t if ring is not None and getattr(c, "ring_owned", False) else None),
            ("pin", getattr(getattr(c, "pin", None), "t", None)),
            ("rtail", getattr(c, "rtail", None)),
            ("tail_buf", getattr(c, "_tail_buf", None)),
        ]
        for n, t in cands:
            if isinstance(t, ttnn.Tensor) and t.is_allocated():
                out.append((f"L{int(i):02d}.{n}", t))
    return out


def scramble(st, seed: int) -> list:
    """Every carry_tensors(st) overwritten with random bytes (host -> device copy of a replicated random tensor)."""
    g = torch.Generator().manual_seed(seed)
    names = []
    for n, t in carry_tensors(st):
        shape = [int(x) for x in t.shape]
        if t.dtype == ttnn.uint8:
            x = torch.randint(0, 256, shape, generator=g, dtype=torch.int32).to(torch.uint8)
        elif t.dtype == ttnn.uint32:
            x = torch.randint(0, 2**31 - 1, shape, generator=g, dtype=torch.int64).to(torch.int32)
        else:
            x = (torch.randn(shape, generator=g) * 4).to(torch.bfloat16)
        mesh = t.device()
        src = ttnn.from_torch(x, dtype=t.dtype, layout=t.layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        ttnn.copy_host_to_device_tensor(src, t)
        names.append(n)
    return names


class Case:
    """One case's requests (R_j and their Q_j) over the bench."""

    def __init__(self, bench, text: torch.Tensor, name: str, n: int, L: int, slot0: int, packed: bool, steady=False):
        self.b, self.name, self.n, self.L, self.packed = bench, name, n, L, packed
        self.slots = [slot0 + j for j in range(n)]
        self.bounds = boundaries(L, steady)
        self.feed = True  # (False: the control without the engram tail ids)
        end = self.bounds[-1][1]
        self.r_ids = [text[2000 * j : 2000 * j + end].clone() for j in range(n)]
        self.q_ids = [text[Q_OFFSET + 1000 * j : Q_OFFSET + 1000 * j + end].clone() for j in range(n)]
        for ids in self.r_ids + self.q_ids:
            assert ids.numel() == end, (name, ids.numel(), end)
        self.T = tail_len(bench.model)
        self.decoder = frozenset(int(i) for i in bench.model.decoder)

    # -------------------------------------------------------------- one serving call
    def _single(self, slot, s, e, ws, ids, record: bool = True) -> dict:
        """runtime.prefill_chunk (the single path): ({layer: digest}, served digests)."""
        ic = _ic()
        rt, model = self.b.runtime, self.b.model
        outs = {}
        layer = model.layer

        def wrapped(i, h, *a, **k):
            out = layer(i, h, *a, **k)
            if record and out is not h and getattr(out, "streams", None) is not None:
                st_b = b"".join(p.contiguous().view(torch.uint8).numpy().tobytes() for p in ic.chips(out.streams))
                pr_b = b"".join(p.contiguous().view(torch.uint8).numpy().tobytes() for p in ic.chips(out.pre))
                outs[int(i)] = hashlib.sha256(st_b + pr_b).hexdigest()
            return out

        inp = rt.make_chunk_input(ids.tolist(), s)
        model.layer = wrapped
        try:
            rt.prefill_chunk(inp, self.b.kv, slot_id=slot, actual_start=s, actual_end=e, global_write_start=ws)
            model.sync()
        finally:
            del model.layer
        ttnn.deallocate(inp)
        return outs

    def run(self, ids_of, k: int, slots=None, record: bool = True) -> list:
        """Chunk ``k`` of every request (ids ``ids_of[j]``) -> [(outs, served)] per request (``record`` False: the
        call only, nothing read back)."""
        from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

        s, e, ws = self.bounds[k]
        slots = slots or self.slots
        for j, slot in enumerate(slots if self.feed else ()):  # (tt-d-gen's tail ids: the 3 ids before the chunk)
            feed_tail(self.b.runtime.state(self.b.kv, slot), ids_of[j], s, self.T)
        segs = [Segment(slot, s, e, ws) for slot in slots]
        if self.packed:
            recs, _ = self.b.run(segs, [ids_of[j][s:e] for j in range(self.n)], capture=True if record else ())
            outs = [r.out for r in recs]
        else:
            outs = [self._single(slots[0], s, e, ws, ids_of[0][s:e], record)]
        if not record:
            return []
        res = []
        for seg, o in zip(segs, outs):
            served = {
                key: v
                for key, v in self.b.served(seg).items()
                if not (key[0] in self.decoder and key[1] in ("0_window_kv", "snapshot"))
            }
            res.append((dict(o), served))
        return res

    def world(self, name: str, seed: int) -> tuple:
        """R's chunks in world ``name`` -> ([per chunk [(outs, served)]], scrambled tensor names)."""
        got, scr = [], []
        for k in range(len(self.bounds)):
            if k > 0 and name in ("other", "wiped"):
                p = self.bounds[k][2] or self.bounds[k][0]  # (the steady control: Q shares [0, start))
                q = [qi.clone() for qi in self.q_ids]
                for j in range(self.n):  # (Q shares R's prefix [0, P_k): a prefix-cache hit on R's records)
                    q[j][:p] = self.r_ids[j][:p]
                self.run(q, k, record=False)
                if name == "wiped":
                    rt = self.b.runtime
                    for slot in self.slots:
                        old = rt._states.pop((id(self.b.kv), int(slot)), None)
                        if old is not None:
                            old.free()
                        st = rt.state(self.b.kv, slot)  # (a new state: every host carry empty)
                        scr += scramble(st, seed + 7919 * k + slot)
                    self.b.model.sync()
            got.append(self.run(self.r_ids, k))
        return got, scr


def _compare(ref: list, got: list) -> tuple:
    """(mismatches, compared, first differences)."""
    bad, n, first = 0, 0, []
    for k, (rc, gc) in enumerate(zip(ref, got)):
        for j, ((ro, rs), (go, gs)) in enumerate(zip(rc, gc)):
            for i in sorted(set(ro) | set(go)):
                n += 1
                if ro.get(i) != go.get(i):
                    bad += 1
                    first.append(f"chunk {k} req {j} layer {i} output")
            for key in sorted(set(rs) | set(gs)):
                n += 1
                if rs.get(key) != gs.get(key):
                    bad += 1
                    first.append(f"chunk {k} req {j} served {key}")
    return bad, n, first


@mesh_parametrize(timeout_s=3600)
def test_stateless(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    t0 = time.time()
    chunk = int(S.data["target"]["chunk"])
    packed = _packed_ok(chunk)
    ic = _ic()
    text = Golden.for_rung(S, "s56320").tokens().reshape(-1).long()
    cases = {k: v for k, v in CASES.items() if packed or k == "single"}
    print(f"[stateless] chunk {chunk}, cases {list(cases)} (packed {'on' if packed else 'skipped'})", flush=True)
    stack = ExitStack()
    if packed:
        from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as pc

        for key, v in PACKED_SWITCHES.items():  # (the engine's warm-up then includes the packed kinds)
            stack.enter_context(pc.switch(key, v))
    with stack:  # (the runtime needs whole chunks: 147456 at 8192, 143360 at 5120)
        bench = ic.Bench(mesh_device, S, MAX_SEQ // chunk * chunk, SLOTS)
    results, fails = {}, []
    try:
        T = tail_len(bench.model)
        assert T > 0, "no engram layer: the tail ids are not exercised"
        for name, (n, L, slot0) in cases.items():
            is_packed = name != "single"
            L = chunk if L is None else L
            c = Case(bench, text, name, n, L, slot0, is_packed)
            print(f"[stateless] {name}: {n} x {L}, chunks {c.bounds}, slots {c.slots}", flush=True)
            stack = ExitStack()
            if is_packed:
                from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as pc

                for key, v in PACKED_SWITCHES.items():
                    stack.enter_context(pc.switch(key, v))
            with stack:
                tc = time.time()
                ref, _ = c.world("intact", 0)
                for w in WORLDS[1:]:
                    got, scr = c.world(w, 1000)
                    bad, cnt, first = _compare(ref, got)
                    results[(name, w)] = (bad, cnt, first)
                    metrics.record(f"stateless_mismatch_{name}_{w}", int(bad), first=first[:8])
                    metrics.record(f"stateless_compared_{name}_{w}", int(cnt))
                    if w == "wiped":
                        metrics.record(f"stateless_scrambled_{name}", len(scr), first=scr[:4])
                    print(
                        f"[stateless] {name} {w}: {bad} of {cnt} differ"
                        + (f" (first: {first[:6]})" if bad else "")
                        + (f"; scrambled {len(scr)} carry tensors" if w == "wiped" else ""),
                        flush=True,
                    )
                    if bad:
                        fails.append(f"{name} {w}: {bad} of {cnt} differ, first {first[:6]}")
                # (the comparison is live: two requests' chunk-0 outputs differ)
                if c.n > 1:
                    assert ref[0][0][0] != ref[0][1][0], f"{name}: two requests gave identical outputs"
                if name in CONTROLS:  # negative controls (recorded, never gated): the comparison sees a state read
                    c.feed = False  # (1) the replay path without the engram tail ids, state wiped
                    got, _ = c.world("wiped", 2000)
                    c.feed = True
                    bad, cnt, first = _compare(ref, got)
                    metrics.record(f"stateless_control_noids_{name}", int(bad), first=first[:8])
                    print(f"[stateless] {name} CONTROL no tail ids (wiped): {bad} of {cnt} differ {first[:4]}")
                    st = Case(bench, text, name, n, L, slot0, is_packed, steady=True)  # (2) the steady carry path
                    sref, _ = st.world("intact", 0)
                    got, _ = st.world("other", 3000)
                    bad, cnt, first = _compare(sref, got)
                    metrics.record(f"stateless_control_carry_{name}", int(bad), first=first[:8])
                    print(
                        f"[stateless] {name} CONTROL steady carry path, other request between: {bad} of {cnt} differ "
                        f"{first[:4]}"
                    )
                    if not bad:
                        print(f"[stateless] WARNING {name}: the steady control shows no state read", flush=True)
                print(f"[stateless] {name} done in {time.time() - tc:.1f} s", flush=True)
    finally:
        bench.close()
    metrics.record("stateless_test_s", round(time.time() - t0, 1))
    assert not fails, "\n".join(fails)


# ------------------------------------------------------------------------------------------------ (2) accuracy
GOLDEN_RUNG = "s56320"
PAD_ID = 0xFFFFFFFF


@mesh_parametrize(timeout_s=3600)
def test_replay_accuracy(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.common.bringup.testing import e2e_limits as E
    from models.demos.common.bringup.testing.ladder import rel, sampled_rows

    chunk = int(S.data["target"]["chunk"])
    if chunk != PACKED_CHUNK:
        pytest.skip(f"replay accuracy at 8192 only (chunk {chunk})")
    g = Golden.for_rung(S, GOLDEN_RUNG)
    layers = [i for i in S.layers() if i in g.layers]
    assert layers == list(range(S.num_layers)), f"needs every layer: {layers}"
    gchunk, seq = g.chunk, g.seq  # 5120, 56320
    last_c = seq // gchunk - 1
    g0 = last_c * gchunk  # 51200: the golden's fixed-size state snapshot
    s0 = g0 - REPLAY
    max_seq = g0 + chunk
    model = S.hooks().device_model(mesh_device, S, layers, lm_head=False)
    assert model.max_seq >= s0 + chunk, (model.max_seq, s0 + chunk)
    tokens = g.tokens().reshape(-1).long()
    loaded = model.skip_mode
    sfx = "_replay"
    failed = []
    if loaded != "decode":
        model.use_decoder_skip("decode")
    state = None
    try:
        state = model.new_state(max_seq)
        # (decode mode holds no history buffer for layer 20, whose readers never run in decode prefill: hold every
        # source's, the decoder runs here)
        for i, c in state.compress.items():
            if i not in state.shared_compress:
                c.ckv.hold_history(True, i)
        for i in layers:
            state.load_prefix(i, g.state(i, at=g0), g0)
        state.load_tokens(tokens[:g0])  # (the id history: the replay's engram tail = the real ids before s0)
        if hasattr(model, "steady_state"):
            model.steady_state(None)
        ids = torch.full((chunk,), PAD_ID, dtype=torch.long)
        ids[: seq - s0] = tokens[s0:seq]
        t0 = time.time()
        model.state = state
        state.note_tokens(ids, s0, seq)
        model.begin_chunk(ids, s0, write_start=g0)  # (``last`` not given: the decoder runs)
        assert model._write_from == g0, model._write_from
        h = model.embed(ids, s0)
        trail = {}
        for i in layers:
            h2 = model.layer(i, h, s0, state, seq)
            model.free(h)
            h = h2
            trail[i] = model.to_host(h).float()
        hidden = model.final_norm(h)
        model.free(h)
        final = model.to_host(hidden).float()
        model.free(hidden)
        model.sync()
        print(f"[replay accuracy] chunk [{s0}, {s0 + chunk}) gws {g0} end {seq}: {time.time() - t0:.2f} s", flush=True)
    finally:
        if state is not None:
            state.free()
        if loaded != "decode":
            model.use_decoder_skip(loaded)
    a, b = g0 - s0, seq - s0  # chunk rows of golden chunk_10
    drift = E.load(g.dir, "last")
    for i in layers:
        want = g.layer(last_c, i)["out"].float()
        e = rel(trail[i][a:b], want)
        metrics.record(f"err_layer_L{i:02d}" + sfx, e)
        metrics.record(f"err_layer_L{i:02d}" + sfx + "_limit", E.err_limit(drift, f"layer_L{i:02d}"))
        E.check(drift, f"layer_L{i:02d}", f"err_layer_L{i:02d}" + sfx, e, failed)
    gm = g.model(last_c)
    e = rel(final[a:b], gm["final_norm"])
    metrics.record("pcc_final_hidden" + sfx, metrics.pcc(final[a:b], gm["final_norm"].float()))
    metrics.record("err_final_hidden" + sfx, e)
    metrics.record("err_final_hidden" + sfx + "_limit", E.err_limit(drift, "final_hidden"))
    E.check(drift, "final_hidden", "err_final_hidden" + sfx, e, failed)
    rows = sampled_rows(gchunk)
    head_w = getattr(model, "head_w", None)
    if head_w is None:
        head_w = model.ck.weight("head.weight", torch.float32)
    lg = torch.nn.functional.linear(final[rows + a], head_w).float()
    del head_w
    tt5 = lg.topk(5, dim=-1).indices
    gtop = gm["top32_ids"][rows].long()
    top1 = (tt5[:, 0] == gtop[:, 0]).float().mean().item()
    top5 = (tt5 == gtop[:, :1]).any(-1).float().mean().item()
    metrics.record("top1_match" + sfx, top1)
    metrics.record("top5_overlap" + sfx, top5)
    metrics.record("top5_overlap" + sfx + "_limit", E.overlap_limit(drift, "top5"))
    E.check(drift, "top5", "top5_overlap" + sfx, top5, failed)
    metrics.record("replay_accuracy_fails", len(failed), first=failed[:6])
    print(f"[replay accuracy] final hidden rel {e:.5f} top5 {top5:.4f} top1 {top1:.4f}; over limit: {failed}")
