# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""TWO prefill stacks in one process: the ladder of goal50/short/NOTES.md section 2 (rungs R1 .. R3) on
PrefillDecodeModel(prefill_short=) in the serving form at 6 layers. Each rung is ONE job, alone, and needs the lead's
go before it touches the board (a second stack's first replay stopped every chip on 2026-11-27).

    HY4_SP_RUNG=R1   a second stack of the SAME geometry (4,096 rows), caches of its own   HY4_PREFILL_SHORT=4096 HY4_SHORT_CACHES=own
    HY4_SP_RUNG=R2   the short geometry beside the long, caches of its own                 HY4_PREFILL_SHORT=1024 HY4_SHORT_CACHES=own
    HY4_SP_RUNG=R3   the short stack on the long stack's caches                            HY4_PREFILL_SHORT=1024

In every rung both stacks are built before either capture, the second has a TT_CCL of its own and a capture work
range of its own (the model's build asserts that nothing allocated after the captures lies where a capture's
temporaries can be: check (a)). Then, in order, each step logged BEFORE it runs:
  (c)  the first stack's cache rows, hashed between the two builds, are what they were after the second's build
       (R1 / R2; in R3 the second's warm pass writes them by design)
  (b)  every device tensor the second stack holds (its runtime's and its TT_CCL's; its caches when its own), hashed
       after the build, is unchanged after 29 passes of the FIRST stack (the passes of 11-27: 23 full passes to
       94,208, 3 of 4,096 and 3 of 1,024 tokens behind them)
  the second stack's FIRST replay, with a wait behind every segment (the segment's number is logged before the wait)
  A B A B: the same prompt by passes of the first and of the second stack in turn, behind contexts each wrote; the
       caches read back: R1 equal in every value, R2 row by row (no row displaced), R3 the mixed prompt (the first
       turn by the long stack, the second turn's delta by the short one) against the long stack's own
  the model at rest, its work-area books empty.
On the mock no stack is built: the test says so. Lines start with HY4_SP2.
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import reserve as RS
from models.experimental.hy4_preview.fused.model.prefill_decode_model import TRACE_REGION_TWO, PrefillDecodeModel
from models.experimental.hy4_preview.fused.model.program import is_mock, worker_l1_size
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.tt import prefill_bridge as pb

RUNG = os.environ.get("HY4_SP_RUNG", "R1")
MAX_SEQ = int(os.environ.get("HY4_SP_MAX_SEQ", "131072"))
POOL = int(os.environ.get("HY4_SP_POOL", "40"))
SHARED = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
PROMPT, DELTA = int(os.environ.get("HY4_SP_PROMPT", "5000")), int(os.environ.get("HY4_SP_DELTA", "900"))
CTX = 94208

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [
        (
            dict(
                pb.device_params(),
                trace_region_size=TRACE_REGION_TWO,
                worker_l1_size=worker_l1_size(int(os.environ.get("HY4_RING_EXTRA", "0"))),
            ),
            TD.MESH,
        )
    ],
    indirect=True,
    ids=["8x4"],
)


def stack_tensors(roots: dict, depth: int = 9) -> dict:
    """{path: tensor} of every allocated device tensor reachable from ``roots`` ({name: object}) through attributes,
    lists, tuples and dicts of objects defined under ``models.``, one path a buffer (the first found)."""
    found, seen, by_buffer = {}, set(), set()

    def walk(obj, path, level):
        if obj is None or isinstance(obj, (int, float, str, bytes, bool, torch.Tensor)) or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, ttnn.Tensor):
            try:
                if obj.storage_type() != ttnn.StorageType.DEVICE or not obj.is_allocated():
                    return
                key = (str(obj.memory_config().buffer_type), int(ttnn.get_device_tensors(obj)[0].buffer_address()))
            except Exception:
                return
            if key not in by_buffer:
                by_buffer.add(key)
                found[path] = obj
            return
        if level >= depth:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path}[{k!r}]", level + 1)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]", level + 1)
        elif type(obj).__module__.startswith("models.") and hasattr(obj, "__dict__"):
            for k, v in vars(obj).items():
                walk(v, f"{path}.{k}", level + 1)

    for name, root in roots.items():
        walk(root, name, 0)
    return found


def hashed(mesh, tensors: dict) -> dict:
    """RS.snapshot's checksums of the tensors a host read takes ({path: per-chip sha}); the ones it refuses (a
    packed FP8 cache read chip by chip) are left out and counted."""
    out, refused = {}, 0
    for path, t in tensors.items():
        try:
            out[path] = RS.snapshot(mesh, {path: t}, keep=False, max_elements=1 << 22)[path]
        except Exception:
            refused += 1
    return out, refused


def changed(before: dict, after: dict) -> list:
    return [p for p in before if p in after and before[p]["sha"] != after[p]["sha"]]


def cache_hash(bridge) -> dict:
    """sha1 of a stack's two cache tensors, whole, as the stack's own reader returns them (it reads the packed FP8
    tensor, which a chip-by-chip host read refuses)."""
    import hashlib

    out = {}
    for name, tensor in (("kvpe", bridge.kv_caches.kvpe.storage), ("index", bridge.kv_caches.index)):
        slabs = bridge.read_slabs(tensor)
        raw = slabs.view(torch.uint8) if slabs.dtype != torch.bool else slabs.to(torch.uint8)
        out[name] = hashlib.sha1(raw.contiguous().numpy().tobytes()).hexdigest()
    return out


def cache_rows(bridge, tokens):
    """Both caches of a stack in token order: ({layer slot: latent rows}, {full layer slot: index keys})."""
    bridge.lengths[0] = tokens
    host = bridge.read_host()
    latent = {layer: host.latent(0, layer, tokens) for layer in range(bridge.cache_layers)}
    index = {layer: host.index_key(0, layer, tokens) for layer in range(bridge.cache_layers) if host.is_full(layer)}
    return latent, index


def segments_replay(stack, ids, start, end, say):
    """One pass of ``stack`` with a wait for the device behind every segment of its trace; ``say`` is told the
    segment's number before its wait (the line is in the log if the wait never returns)."""
    bridge, pf = stack["bridge"], stack["pf"]
    c = bridge.runtime._controller
    replay, done = c.replay, []

    def by_segment(variant=None):
        def steps(program):  # (SubDeviceTraceController._replay_steps, with a wait behind every trace segment)
            for kind, payload in program:
                if kind == c._TRACE:
                    say(f"segment {len(done)} of the second stack's pass [{start}, {end}): replaying")
                    ttnn.execute_trace(bridge.mesh_device, payload, cq_id=c.cq_id, blocking=False)
                    ttnn.synchronize_device(bridge.mesh_device)
                    done.append(len(done))
                elif kind == c._LOAD:
                    bridge.mesh_device.load_sub_device_manager(payload)
                elif kind == c._CLEAR:
                    bridge.mesh_device.clear_loaded_sub_device_manager()
                elif kind == c._VARIANTS:
                    steps(payload[variant])

        steps(c._program)

    c.replay = by_segment
    try:
        pf(0, start, end, ids)
    finally:
        c.replay = replay
    return len(done)


@galaxy
@pytest.mark.timeout(0)
def test_two_stacks_build_on_the_mock(mesh_device):
    """The mock's part of two stacks in one process: the long stack and the short one built in turn on one set of
    weights (the memo, the routed experts too) and one pair of cache tensors, the short one under a TT_CCL of its
    own; both warm passes compile. No capture, nothing runs (and no sub-device window: the mock cannot load one)."""
    if not is_mock():
        pytest.skip("the mock's test; on the board two stacks are the ladder's (test_ladder)")
    import contextlib

    from models.demos.deepseek_v3_d_p.tt.mla.mla import ttMLA
    from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl

    mesh, n = mesh_device, TD.LAYERS
    rows = int(os.environ.get("HY4_PREFILL_SHORT", "1024"))
    mtp = {"mtp_levels": 1} if os.environ.get("HY4_PROMPT_ENTRIES", "0") == "1" else {}
    keep = ttMLA._sub_device_manager
    ttMLA._sub_device_manager = contextlib.contextmanager(lambda self, manager_id: (yield))
    os.environ["TT_SPARSE_MLA_OVERLAP_PROFILE"] = "off"
    shared = first = second = None
    try:
        if SHARED:
            from models.experimental.hy4_preview.fused.moe.shared import SharedLayers

            shared = SharedLayers(mesh, SHARED)
            shared.register()
        memo = pb.WeightMemo()
        common = dict(
            num_layers=n,
            num_users=1,
            max_seq_len=MAX_SEQ,
            use_trace=True,
            layout="tp32",
            overlap_dispatch=False,
            memo=memo,
            **mtp,
        )
        d0 = pb.dram(mesh)
        l1_reserve = RS.L1Reserve(mesh)  # (as PrefillDecodeModel: held while the first stack's programs compile)
        first = pb.PrefillBridge(mesh, **common).build()
        l1_reserve.open()
        d1, after_first = pb.dram(mesh), (memo.hits, memo.misses, memo.routed_hits, memo.routed_misses)
        l1_before, small_before = set(RS.buffers(mesh, "L1")), pb.l1_small(mesh)["allocated"]
        scratch = os.environ.get("HY4_SHORT_SCRATCH", "own") == "shared"
        second = pb.PrefillBridge(
            mesh, chunk=rows, cache_chunk=pb.CHUNK, own_ccl=True, caches_from=first, share_scratch=scratch, **common
        ).build()
        d2 = pb.dram(mesh)
        now = RS.buffers(mesh, "L1")
        kept = sorted(set(now) - l1_before)
        outside = l1_reserve.outside(kept)
        logger.info(
            f"HY4_SP2 two stacks on the mock: main-L1 buffers the short stack holds after its build: {len(kept)} "
            f"({sorted({now[k] for k in kept})} B each; addresses {kept[0][1] if kept else '-'} .. {kept[-1][1] if kept else '-'}), "
            f"{len(kept) - len(outside)} inside the range held while the long stack's programs were compiled "
            f"({l1_reserve.size} B a core at {l1_reserve.address}), outside {outside[:6] or 'none'}; the lowest main-L1 "
            f"buffer before the short stack's build at {min((a for _, a in l1_before), default=None)}; L1_SMALL in use "
            f"{small_before} -> {pb.l1_small(mesh)['allocated']} of {pb.l1_small(mesh)['bytes']} B a core"
        )
        assert (
            not outside
        ), f"the short stack holds main-L1 buffers a pass of the long stack can write over: {outside[:6]}"
        mine, theirs = second._ccl, get_tt_ccl(mesh)
        logger.info(
            f"HY4_SP2 two stacks on the mock [{n} layers, shared {SHARED or 'none'}, {4096} and {rows} rows]: the long "
            f"stack + {1e3 * (d1['allocated_gb'] - d0['allocated_gb']):.0f} MB a chip (mock books), the short one + "
            f"{1e3 * (d2['allocated_gb'] - d1['allocated_gb']):.0f} MB (its cache-sized scratch buffers "
            f"{'the long stack own' if scratch else 'its own'}; {MAX_SEQ} positions); weight files: the first build loaded "
            f"{after_first[1]} (routed-expert layers {after_first[3]}), the second took {memo.hits - after_first[0]} from "
            f"the memo and loaded {memo.misses - after_first[1]} (routed-expert layers taken {memo.routed_hits - after_first[2]}, "
            f"loaded {memo.routed_misses - after_first[3]}); the short stack's TT_CCL is its own: {mine is not None and mine is not theirs}"
        )
        assert mine is not None and mine is not theirs, "the short stack has no TT_CCL of its own"
        assert mine.cache_restripe is not None and theirs.cache_restripe is None
        assert second.kv_caches is first.kv_caches and second.stripe.block == first.stripe.block == 128
        assert (
            memo.hits > after_first[0] and memo.routed_misses == after_first[3]
        ), "the second build loaded routed experts of its own"
        assert (
            memo.misses - after_first[1] <= 3
        ), f"the short stack loaded {memo.misses - after_first[1]} weight files of its own"
    finally:
        ttMLA._sub_device_manager = keep
        os.environ.pop("TT_SPARSE_MLA_OVERLAP_PROFILE", None)
        for bridge in (second, first):
            if bridge is not None:
                bridge.close()
        if shared is not None:
            shared.close()


@galaxy
@pytest.mark.timeout(0)
def test_ladder(mesh_device):
    if is_mock():
        pytest.skip("the prefill stack does not run on the mock: the ladder is the board's")
    assert RUNG in ("R1", "R2", "R3"), RUNG
    want = {
        "R1": ("4096", "own"),
        "R2": ("1024", "own"),
        "R3": (os.environ.get("HY4_PREFILL_SHORT", "1024"), "shared"),
    }[RUNG]
    assert (
        os.environ.get("HY4_PREFILL_SHORT") == want[0] and os.environ.get("HY4_SHORT_CACHES", "shared") == want[1]
    ), f"rung {RUNG}: HY4_PREFILL_SHORT={want[0]} HY4_SHORT_CACHES={want[1]}"
    mesh, n = mesh_device, TD.LAYERS
    label = f"two stacks, rung {RUNG} [{n} layers, shared {SHARED or 'none'}, {MAX_SEQ} positions]"
    say = lambda text: logger.info(f"HY4_SP2 {label}: {text}")
    ids = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    ids = (ids * ((CTX + 3 * pb.CHUNK) // len(ids) + 1))[: CTX + 3 * pb.CHUNK]
    between = {}

    def on_stack_built(model, i):
        between[i] = cache_hash(model.stacks[0]["bridge"])

    PrefillDecodeModel.on_stack_built = staticmethod(on_stack_built)  # (a plain function on the class would bind)
    try:
        model = PrefillDecodeModel(
            mesh,
            layers=n,
            max_positions=MAX_SEQ,
            shared_layers=SHARED,
            pool_frames=POOL,
            draft_steps=2,
            shard_tables=True,
            prefill_grid=512,
        )
    finally:
        PrefillDecodeModel.on_stack_built = None
    try:
        first, second = model.stacks
        own = second["bridge"].kv_caches is not first["bridge"].kv_caches
        say(
            f"built: stacks of {first['rows']} and {second['rows']} rows, the second's caches "
            f"{'its own' if own else 'the first stack own'}; (a) held in the build; work area "
            f"{model.work_area_built['stack']}"
        )
        # (c) the first stack's caches across the second's build
        moved = [name for name in between[0] if between[0][name] != between[1][name]]
        say(f"(c) the first stack's caches across the second stack's build: changed {moved or 'none'}")
        if own:
            assert not moved, f"the second stack's build wrote the first stack's caches: {moved}"
        # (b) what the second holds, across 29 passes of the first
        roots = {"runtime": second["bridge"].runtime, "ccl": second["bridge"]._ccl}
        held = stack_tensors(roots)
        if not own:  # (R3: the caches are shared and the first writes them)
            shared_addr = {
                int(ttnn.get_device_tensors(t)[0].buffer_address())
                for t in (first["bridge"].kv_caches.kvpe.storage, first["bridge"].kv_caches.index)
            }
            held = {
                p: t for p, t in held.items() if int(ttnn.get_device_tensors(t)[0].buffer_address()) not in shared_addr
            }
        if (
            os.environ.get("HY4_SHORT_SCRATCH", "own") == "shared"
        ):  # (the walk reaches the FIRST stack's TT_CCL through tt_ccl.scratch_from;
            # its buffers are the first stack's own, which its passes write)
            lent = [p for p in held if ".scratch_from." in p]
            held = {p: t for p, t in held.items() if ".scratch_from." not in p}
            say(f"(b) {len(lent)} tensors reached through tt_ccl.scratch_from are the first stack's own: not hashed")
        before, refused = hashed(mesh, held)
        say(
            f"(b) {len(before)} device tensors of the second stack hashed ({refused} unreadable); now 29 passes of the FIRST stack"
        )
        t0 = time.perf_counter()
        for start in range(0, CTX, pb.CHUNK):
            first["pf"](0, start, start + pb.CHUNK, ids)
        for tokens in (pb.CHUNK,) * 3 + (1024,) * 3:
            first["pf"](0, CTX, CTX + tokens, ids)
        ttnn.synchronize_device(mesh)
        after, _ = hashed(mesh, held)
        hit = changed(before, after)
        say(
            f"(b) after 29 passes of the first stack ({time.perf_counter() - t0:.1f} s): tensors of the second that changed: {hit[:8] or 'none'} ({len(hit)})"
        )
        assert not hit, f"the first stack's passes wrote tensors of the second: {hit[:8]}"
        # the second stack's first replay, a wait behind every segment
        rows2 = second["rows"]
        s0 = 0 if own else CTX  # (its own caches: behind nothing; the first's caches: behind the context)
        say(f"NOW the second stack's first replay: [{s0}, {s0 + min(rows2, 1024)}), a wait behind every segment")
        done = segments_replay(second, ids, s0, s0 + min(rows2, 1024), say)
        say(f"the second stack's first replay returned ({done} segments, a wait behind each)")
        # A B A B on one prompt
        total, restart = PROMPT + DELTA, (PROMPT - 1) // 512 * 512
        if own:
            for stack in (first, second, first, second):  # A B A B: each writes the whole prompt into ITS caches
                for s in range(0, PROMPT, stack["rows"]):
                    stack["pf"](0, s, min(s + stack["rows"], PROMPT), ids)
                for s in range(restart, total, stack["rows"]):
                    stack["pf"](0, s, min(s + stack["rows"], total), ids)
            ttnn.synchronize_device(mesh)
            a, b = cache_rows(first["bridge"], total), cache_rows(second["bridge"], total)
        else:

            def turn(stack_of):  # the first turn by the long stack; the second turn by stack_of(tokens)
                for s in range(0, PROMPT, pb.CHUNK):
                    first["pf"](0, s, min(s + pb.CHUNK, PROMPT), ids)
                stack = stack_of(total - restart)
                for s in range(restart, total, stack["rows"]):
                    stack["pf"](0, s, min(s + stack["rows"], total), ids)
                ttnn.synchronize_device(mesh)
                return cache_rows(first["bridge"], total)

            a = turn(lambda tokens: first)
            b = turn(lambda tokens: second)
            a2 = turn(lambda tokens: first)  # A B A: the long stack again over rows the short one wrote
            again = all(bool(torch.equal(a[0][k], a2[0][k])) for k in a[0])
            say(f"A B A: the long stack's rows after the short stack's turn are its rows of before: {again}")
            assert again
        bad = []
        for kind, x, y in (("latent", a[0], b[0]), ("index keys", a[1], b[1])):
            for layer in x:
                u, v = x[layer].float()[: total - 1], y[layer].float()[: total - 1]
                r = pb.row_report(u, v)
                equal = bool(torch.equal(u, v))
                say(f"slot {layer} {kind}: {pb.format_report(r)}; equal in every value: {equal}")
                if r["misplaced"] or r["min_row"] < 0.98 or (RUNG == "R1" and not equal):
                    bad.append((layer, kind, r["misplaced"], round(r["min_row"], 4), equal))
        assert not bad, bad
        # the decode step's L1 state back, the model at rest, its books
        ttnn.execute_trace(mesh, model.restore_trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        status = model.status()
        books = model.work_area_books("asked")
        say(
            f"status {status or 'at rest'}; work area {books['stack']}; passes by stack {[s.get('passes', 0) for s in model.stacks]}"
        )
        assert not status and books["stack"]["buffers"] == 0, (status, books["stack"])
    finally:
        model.close()
