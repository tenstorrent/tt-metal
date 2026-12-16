# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MB.2 (OWNER 2026-11-20, rule 20: serving never rebuilds): PERMANENT check that the single-request serving path
builds no program after its warm-up and uploads the chunk's ids only once (the engine's own H2D).

The serving runtime exactly as prefill_runner builds it (adapter.build_runtime over the gate's executed layers 0-20,
DECODER_SKIP=decode; through the model's one load path, adapter.load_model: in a batch the held model), the engine's
KV cache (adapter.allocate_kv_cache, NO_REBUILD_SLOTS slots at the deployment context), ``runtime.compile`` (the
engine's warm-up at startup) and NOTHING else before the count. Then fresh chunks, every one at positions, slots and
ends never seen before (AgentX history draws, seeds fixed), each request's real previous chunk first:

    aligned    a chunk at a chunk-aligned start
    steady     a chunk at a 64-aligned start (two chunk periods)
    resumed    a resumed request: global_write_start = start + 128 (the encoder replay)
    partial    a request's last chunk, end = start + m (m from AgentX new tokens), its cap below end
    pulled     a pulled-back last chunk: start = ceil32(end - chunk) below the previous chunk's end, global_write_start
               = that end (the replay offset a per-request value)
    acks_only  a last chunk with no position below its cap (only the snapshots at the cap and the acks)

each through ``runtime.prefill_chunk`` with the engine's payload made before the count (C.payload_tensor). Metrics
(gated): program_builds_after_warmup_serving (program-cache entries added + ttnn.bringup.prepare_program calls in the
fresh chunks; == 0) and ids_uploads_per_chunk (host -> device writes of a chunk's worth of integer ids inside
prefill_chunk, a chunk; == 0 under POS_DYNAMIC=on: the ids are reordered on the device). On a build, the BuildProbe
(tests/fresh_common.py) names the op, its call site and the argument that changed. Also (recorded, asserted): the
pulled-back chunk run again in two fresh slots with POS_DYNAMIC off and on gives bit-identical final streams
(no_rebuild_on_off_max_abs_diff == 0).

PB.9C (OWNER 2026-11-21: the no-rebuild check per path, PASS / FAIL only): at BRINGUP_CHUNK=8192 with PACKED=on it
also checks the packed paths through ``runtime.prefill_packed``, every chunk at fresh slots (a pool of PACKED_SLOTS
slots no single draw and no warm-up used; each draw's slots a new subset in a new order) and fresh histories (AgentX
draws, 64-aligned), each request's real previous chunk first, kinds steady / resumed (write_start = start + 128) /
steady (PB.9G: chip-aligned lanes, every chunk through the one-call path; a resumed segment of fewer than 192 tokens
stays steady):
    lanes4x2k     four 2048-token segments (8 chips each)
    lanes4x1600s  four 1600-token segments (7 chips each) + a 1024-row split piece (4 chips)
    lanes6mix     segments of 200 (1 chip), 1 (1 token, its chip idle), 2048, 777, 40 (cap <= start: acks only), 1500
    one4k         PB.FX (DS41-373): ONE 4096-token segment (a lone segment runs today's single path in prefill_packed)
                  at a continuing, non-chunk-aligned start after a partial chunk of its slot: the window carry read
                  from the slot's ring (attention._ring_carry_pages)
    one1600       the same, 1600 tokens (a partial chunk end)
    lanes2x3k     the sibling kind: two 3072-token segments (12 chips each) at such starts
    lanes8x1k     PK8.1: eight 1024-token segments (4 chips each)
    lanes8mix     PK8.1: eight segments of 200, 1, 1024, 777, 40, 1500, 256, 1000 tokens (1-chip, 1-token, acks-only and
                  padded segments; 22 chips)
Metrics: no_rebuild_pass_<path> (1 / 0; also single<chunk> for the single-request check above) and
program_builds_after_warmup_<path> (program-cache entries + prepare_program calls in the path's fresh chunks),
packed_ids_uploads_<path>, no_rebuild_rows_<path>, no_rebuild_probe_<path> (the ops that built).

ND.1 (OWNER 2026-12-16: the long-history paths always covered): the AgentX draws (14k..534k) reach the single gather
engine (from SINGLE_GATHER_ENGINE_MIN_HIST 917504, chunk >= SINGLE_GATHER_MIN_CHUNK 8192) never and the block top-k
(INDEXER_BLOCK_SELECT_MIN 262144 keys, from end 524288 single) only by chance, so FIXED long draws run next to them,
each with its real previous chunk first; the single ones in slots no other draw writes (LONG_SLOTS), long4x2k in a
random subset of the packed pool (PACKED_SLOTS: the other packed paths write those slots too, as serving reuses
slots):
    long_steady / long_resumed   a single request at histories 786432 and 1024000 (LONG_SINGLE; resumed:
                                 write_start = start + 128), counted with the single draws (builds == 0)
    long4x2k                     one packed 4x2k draw, every segment history >= 393216 (GATHER_ENGINE_MIN_HIST, the
                                 packed engine rule; LONG_PACKED), counted as its own packed path
and the paths are ASSERTED to have run (the counters tests/packed/test_long_paths_consistency.py uses: indexer
BSEL_CHECK calls = block top-k calls; single_gather.STATS["chunks"], gather_hide.STATS["engine_chunks"] = chunks the
engine took), PER CHUNK (OV-156): the block top-k on every chunk of every long draw, the single engine on both
chunks of the 1M draws (at chunk 8192; at other chunks as single_gather.use says) and none at 786432 unless the rule
says so, the packed engine on both chunks of long4x2k. Metrics: no_rebuild_long_paths (1 / 0), no_rebuild_long_rows (block / engine counts a draw and a
chunk), no_rebuild_long_s.

PB.NR (OWNER 2026-11-21): asserted always: the single-request path builds nothing (no_rebuild_pass_single<chunk> == 1).
The packed paths (PACKED_PATHS) are RECORDED (PASS / FAIL, their build count and the probe's ops, and
packed_fallback_chunks_<path>: chunks that did not run the one call, 0 by construction since PB.9G), and asserted only
with NO_REBUILD_PACKED_STRICT=1 (then every packed path must build nothing); a packed path that raises on a fresh chunk
is a recorded FAIL unless strict (a hang always raises).

WHY COLD (F297, BATCH_COLD = True): this test counts program-cache entries and prepare_program calls after the
engine's own warm-up (runtime.compile). Its draws are fixed-seed, so in a held process (the resident runner, a batch
after test_skip_positions / walls, or this test's own earlier run) every program its fresh chunks need may already be
cached by EARLIER traffic, and the count reads 0 although serving, which only gets runtime.compile, would build:
PB.9C saw 153 / 16 builds in a fresh process and 0 in the held one on the same code. So the batch runs it in a fresh
process (a cold program cache: only runtime.compile before the count), first after the determinism check.

    PYTHONPATH=$PWD DS41_ENGRAM_TABLE=resident DS41_POS_DYNAMIC=on DS41_DECODER_SKIP=decode \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_no_rebuild.py
"""

from __future__ import annotations

import functools
import os
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.common.bringup.testing.profile import cache_entries
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

S = spec()
BATCH_SHARED = True  # FIX.29: takes the model of a bring-up batch process (core/batch.shareable)
BATCH_LAYERS = "executed"  # F285: the layers a decode chunk executes (0-20), as test_skip_positions
# F279 / F283: the chunk this run measures at (spec target.chunk, F271's BRINGUP_CHUNK when set). Declared per-run so
# the gate's unit (no BRINGUP_CHUNK: the spec's 5120) and test_skip_positions' (BRINGUP_CHUNK=5120) share the one
# executed-layers load; a run at another chunk still gets its own model (testing/batch.shared_model compares the
# load's chunk: a fresh process, or a failure under one_load), never another chunk's model.
# PB.NR: NO_REBUILD_PACKED_STRICT=1 asserts the packed paths too (default: recorded only); a per-run test switch
BATCH_ITEM_VARS = ("BRINGUP_CHUNK", "NO_REBUILD_PACKED_STRICT")
# F297 (PB.NR): a build counter needs a cold program cache (module docstring, WHY COLD): a fresh process, first in its
# batch after the determinism check
BATCH_COLD = True
REPLAY = 128
SLOTS = 11  # (slot 0: compile's; 1-8: the fresh draws; 9, 10: the on / off comparison, never written before it)
KINDS = ("aligned", "steady", "resumed", "partial", "pulled", "acks_only", "steady", "partial")
# PB.9C: the packed paths' pool (slots SLOTS .. SLOTS + PACKED_SLOTS - 1: compile's glued warm-up takes 0..5, the single
# draws 1..8, the on / off comparison 9, 10)
PACKED_SLOTS = 9
# PB.9G (chip-aligned lanes): one path a layout; every chunk runs the one-call glued path
PACKED_PATHS = (
    ("lanes4x2k", (2048,) * 4),  # four 2048-token requests, 8 chips each
    ("lanes4x1600s", (1600,) * 4 + (1024,)),  # four 1600 (7 chips each) + a 1024-row split piece (4 chips)
    ("lanes6mix", (200, 1, 2048, 777, 40, 1500)),  # 1-chip, 1-token, idle (cap <= start) and padded segments
    # PB.FX (DS41-373): one segment at a continuing, non-chunk-aligned start after a partial chunk of its slot (today's
    # single path inside prefill_packed, its window carry from the slot's ring), whole and partial; and the sibling
    # two-segment kind at such starts
    ("one4k", (4096,)),
    ("one1600", (1600,)),
    ("lanes2x3k", (3072, 3072)),
    # PK8.1 (OWNER 2026-12-01): eight requests a chunk (GLUED_MAX 8): eight 1024-token requests (4 chips each), and
    # eight mixed: 1-chip (200, 40, 256), 1-token (its chip idle), cap <= start (40: acks only) and padded segments
    ("lanes8x1k", (1024,) * 8),
    ("lanes8mix", (200, 1, 1024, 777, 40, 1500, 256, 1000)),
)
PACKED_KINDS = ("steady", "resumed", "steady")
# ND.1 (OWNER 2026-12-16): FIXED long draws (module docstring), slots LONG_SLOTS after every other slot
LONG_SINGLE = ((786432, "long_steady"), (786432, "long_resumed"), (1024000, "long_steady"), (1024000, "long_resumed"))
LONG_SLOTS = len(LONG_SINGLE)
LONG_PACKED = ("long4x2k", (2048,) * 4, (393216, 655424, 852032, 1015808))  # (64-aligned, all >= 393216)


class PathCount:
    """ND.1: the long-history paths' "ran" counters while installed (test_long_paths_consistency's): ``block`` the
    block top-k calls (indexer BSEL_CHECK, called after every block top-k; no device op, no host read), ``engine()`` the
    chunks the single (single_gather.STATS["chunks"]) and packed (gather_hide.STATS["engine_chunks"]) engines took."""

    def __init__(self, model):
        import importlib

        tt = "models.demos.deepseek_v41_flash_d_p.tt"
        self.SG = importlib.import_module(f"{tt}.single_gather")
        self.GH = importlib.import_module(f"{tt}.gather_hide")
        IX = importlib.import_module(f"{tt}.indexer")
        # (DS41-380 / DS41-311: a held model's indexers may keep an earlier module object's globals after an in-place
        # reload: hook BSEL_CHECK in the held type's block_topk globals AND the current module's, in place, DS41-590)
        lists = [vars(IX)["BSEL_CHECK"]] + [
            type(b.indexer).block_topk.__globals__["BSEL_CHECK"]
            for b in model.blocks.values()
            if getattr(b, "indexer", None) is not None and hasattr(type(b.indexer), "block_topk")
        ]
        self.lists = list({id(x): x for x in lists}.values())
        self.block, self.undo = 0, []

    def __call__(self, ix, logits, out, keys_vl):
        self.block += 1

    def engine(self) -> tuple[int, int]:
        return int(self.SG.STATS.get("chunks", 0)), int(self.GH.STATS.get("engine_chunks", 0))

    def __enter__(self):
        for x in self.lists:
            self.undo.append((x, x[0]))
            x[0] = self
        return self

    def __exit__(self, *exc):
        for x, old in reversed(self.undo):
            x[0] = old
        self.undo.clear()
        return False


class Uploads:
    """Host -> device writes of a chunk's worth of integer ids (ttnn.from_torch of an int torch tensor of ``chunk``
    values; copy_host_to_device_tensor of an int32 / uint32 host tensor of that volume) while installed."""

    def __init__(self, chunk: int):
        self.chunk, self.n, self.undo = int(chunk), 0, []

    def _ids(self, t) -> bool:
        if isinstance(t, torch.Tensor):
            return not t.is_floating_point() and t.numel() == self.chunk
        import ttnn

        try:
            return t.dtype in (ttnn.uint32, ttnn.int32) and int(t.logical_volume()) == self.chunk
        except Exception:  # noqa: BLE001
            return False

    def __enter__(self):
        import ttnn

        me = self
        for name in ("from_torch", "copy_host_to_device_tensor"):
            f = getattr(ttnn, name)

            def g(*a, _f=f, **k):
                if a and me._ids(a[0]):
                    me.n += 1
                return _f(*a, **k)

            functools.update_wrapper(g, f)
            setattr(ttnn, name, g)
            self.undo.append((name, f))
        return self

    def __exit__(self, *exc):
        import ttnn

        for name, f in reversed(self.undo):
            setattr(ttnn, name, f)
        self.undo.clear()
        return False


def _draws(chunk: int, hi: int) -> list:
    """The fresh chunks (module docstring): [(kind, slot, [(start, end, write_start), ...] the request's chunks)]."""
    from models.demos.deepseek_v41_flash_d_p.tests import fresh_common as F

    out = []
    for n, kind in enumerate(KINDS):
        d = F.Draw(424200 + n)
        p = d.history(lo=chunk, hi=hi)
        slot = 1 + n % (SLOTS - 3)  # (slot 0: compile's; every slot new to this test until it wraps)
        if kind == "aligned":
            p = max(chunk, p // chunk * chunk)
        if kind in ("aligned", "steady"):
            chunks = [(p - chunk, p, None), (p, p + chunk, None)]
        elif kind == "resumed":
            chunks = [(p - chunk, p, None), (p, p + chunk, p + REPLAY)]
        elif kind == "partial":
            m = max(64, (d.new_tokens() - 1) % chunk + 1)
            chunks = [(p - chunk, p, None), (p, p + m, None)]
        elif kind == "pulled":
            m = max(64, (d.new_tokens() - 1) % chunk + 1)
            if m % 32 == 0:
                m += 7  # (an end off the 32 grid: a start strictly inside the previous chunk)
            e = p + m
            s = -(-(e - chunk) // 32) * 32
            chunks = [(p - chunk, p, None), (s, e, p)]
        else:  # acks_only: no position below the cap (cap = end // 64 x 64 = start)
            p = p // 64 * 64
            chunks = [(p - chunk, p, None), (p, p + 20, None)]
        out.append((kind, slot, chunks))
    return out


def _long_draws(chunk: int, base: int) -> list:
    """ND.1: the fixed long single draws (LONG_SINGLE), slots base .. base + LONG_SLOTS - 1, previous chunk first."""
    out = []
    for n, (h, kind) in enumerate(LONG_SINGLE):
        ws = h + REPLAY if kind == "long_resumed" else None
        out.append((kind, base + n, [(h - chunk, h, None), (h, h + chunk, ws)]))
    return out


def _payload(mesh, text, s: int, e: int, chunk: int, sp: int):
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R

    return C.payload_tensor(mesh, R.server_payload(text[s:e].tolist(), s, e, chunk=chunk, sp=sp))


def _final_streams(runtime, inp, kv, slot: int, s: int, e: int, ws) -> torch.Tensor:
    """prefill_chunk with the last executed layer's output streams kept (a device clone a layer, the previous freed)
    -> host, every chip's rows stacked."""
    import ttnn

    model = runtime.model
    keep = {}
    layer = model.layer

    def wrapped(i, h, *a, **k):
        out = layer(i, h, *a, **k)
        if getattr(out, "streams", None) is not None:
            old = keep.pop("t", None)
            if old is not None:
                ttnn.deallocate(old)
            keep["t"] = ttnn.clone(out.streams, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return out

    model.layer = wrapped
    try:
        runtime.prefill_chunk(inp, kv, slot_id=slot, actual_start=s, actual_end=e, global_write_start=ws)
    finally:
        del model.layer
    t = keep["t"]
    host = torch.stack([ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(t)])
    ttnn.deallocate(t)
    return host


@mesh_parametrize(timeout_s=3600)
def test_no_rebuild(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import fresh_common as F
    from models.demos.deepseek_v41_flash_d_p.tests.test_skip_positions import _runtime

    assert settings.get("DECODER_SKIP") == "decode", "run with DS41_DECODER_SKIP=decode (the gate's serving mode)"
    # PB.8R (OV-61, F283): the shipped ENGRAM_TABLE as test_skip_positions sets it, so the gate's perf units share one
    # load (unset, a test process reads F222's test value mmap and the one-load rule refused this unit)
    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    print(f"ENGRAM_TABLE={settings.get('ENGRAM_TABLE')}")
    pos = settings.get("POS_DYNAMIC")
    print(f"POS_DYNAMIC={pos}")
    chunk = int(S.get("target.chunk"))
    full = list(S.layers())
    layers = batch.run_layers(S, full, last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = max(-(-deploy // chunk) * chunk, int(S.data["target"]["seq"]))  # (test_skip_positions' fresh load)
    monkeypatch.setitem(S.data["target"], "seq", cap)
    packed_check = chunk == 8192 and settings.get("PACKED") == "on"  # PB.9C (module docstring)
    strict = os.environ.get("NO_REBUILD_PACKED_STRICT", "0") == "1"  # PB.NR: assert the packed paths too
    print(f"NO_REBUILD_PACKED_STRICT={int(strict)}")
    long_base = SLOTS + (PACKED_SLOTS if packed_check else 0)  # ND.1: the long single draws' slots, after every other
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(long_base + LONG_SLOTS))
    t_test = time.time()
    t0 = time.time()
    runtime, adapter, hf, params = _runtime(mesh_device, layers, chunk, cap)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    print(f"model ready in {time.time() - t0:.1f} s")
    sp = int(tuple(mesh_device.shape)[0])
    hi = min(cap, model.max_seq) - chunk
    text = torch.randint(0, int(model.vocab), (hi + chunk,), generator=torch.Generator().manual_seed(7))
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    try:
        t0 = time.time()
        runtime.compile(kv)  # (the engine's warm-up at startup: the only warm-up before the count)
        model.sync()
        print(f"runtime.compile in {time.time() - t0:.1f} s")
        draws = _draws(chunk, hi)
        assert hi >= max(h for h, _ in LONG_SINGLE), f"the slot's last chunk start {hi} < the long draws' histories"
        draws += _long_draws(chunk, long_base)  # ND.1: fixed long histories, counted with the random ones
        for _, slot, _ in draws:  # (a serving process holds every slot's state after its first request: untimed)
            runtime.state(kv, slot)
        uploads = Uploads(chunk)
        pc = F.PrepCount()
        n_chunks, rows = 0, []
        e0 = cache_entries(mesh_device)
        paths = PathCount(model)
        t_long = 0.0
        with F.BuildProbe(mesh_device) as pb, paths:
            for kind, slot, chunks in draws:
                b0, p0, u0 = cache_entries(mesh_device), pc.n, uploads.n
                k0, (g0, _), t1 = paths.block, paths.engine(), time.time()
                per_block, per_engine = [], []  # (OV-156: each chunk's block top-k calls and engine chunks)
                for s, e, ws in chunks:
                    kc, (gc, _) = paths.block, paths.engine()
                    inp = _payload(mesh_device, text, s, e, chunk, sp)  # (the engine's H2D: before the count)
                    with pc, uploads:
                        runtime.prefill_chunk(
                            inp, kv, slot_id=slot, actual_start=s, actual_end=e, global_write_start=ws
                        )
                    model.sync()
                    ttnn.deallocate(inp)
                    n_chunks += 1
                    per_block.append(paths.block - kc)
                    per_engine.append(paths.engine()[0] - gc)
                row = {
                    "kind": kind,
                    "slot": slot,
                    "chunks": chunks,
                    "builds": cache_entries(mesh_device) - b0,
                    "prepared": pc.n - p0,
                    "ids_uploads": uploads.n - u0,
                    "block_topk_calls": paths.block - k0,
                    "engine_chunks": paths.engine()[0] - g0,
                    "block_topk_per_chunk": per_block,
                    "engine_per_chunk": per_engine,
                }
                if kind.startswith("long_"):
                    t_long += time.time() - t1
                rows.append(row)
                print(f"NO_REBUILD {row}", flush=True)
        built = cache_entries(mesh_device) - e0
        pb.print("no_rebuild")
        builds = built + pc.n
        F._record_gate_name("program_builds_after_warmup_serving", int(builds))
        F._record_gate_name(f"no_rebuild_pass_single{chunk}", int(builds == 0))
        F._record_gate_name(f"program_builds_after_warmup_single{chunk}", int(builds))
        F._record_gate_name("ids_uploads_per_chunk", round(uploads.n / max(1, n_chunks), 3))
        metrics.record("no_rebuild_cache_entries", int(built))
        metrics.record("no_rebuild_prepares", int(pc.n))
        metrics.record("no_rebuild_chunks", int(n_chunks))
        metrics.record("no_rebuild_rows", rows)
        metrics.record("no_rebuild_probe", pb.summary(20))

        packed = {}
        if packed_check:  # PB.9C / PB.9G: the packed paths (one a layout); ND.1: LONG_PACKED last (fixed histories)
            for path, lens, fixed in [(p, l, None) for p, l in PACKED_PATHS] + [LONG_PACKED]:
                try:
                    t1 = time.time()
                    with paths:
                        packed[path] = _packed_path(runtime, kv, mesh_device, text, path, lens, hi, fixed, paths)
                    if fixed is not None:
                        t_long += time.time() - t1
                except Exception as e:  # noqa: BLE001 (a path that fails on fresh chunks: recorded FAIL, not hidden)
                    if F.is_hang(e) or strict:
                        raise
                    msg = f"{type(e).__name__}: {str(e).strip().splitlines()[0] if str(e).strip() else ''}"[:300]
                    print(f"NO_REBUILD {path}: FAIL (error on a fresh chunk: {msg})", flush=True)
                    F._record_gate_name(f"no_rebuild_pass_{path}", 0)
                    metrics.record(f"no_rebuild_error_{path}", msg)
                    packed[path] = {"builds": -1, "pass": 0, "error": msg}

        # bit-identity of the two paths on the pulled-back chunk: two slots nothing wrote before (the same zero history
        # below the request's chunks), its previous chunk first
        kind, _, chunks = next(d for d in draws if d[0] == "pulled")
        got = {}
        snap = settings.snap
        for side, slot in (("off", SLOTS - 1), ("on", SLOTS - 2)):
            if snap is not None:
                snap["POS_DYNAMIC"] = side
            else:
                monkeypatch.setenv(settings.env_name("POS_DYNAMIC"), side)
            try:
                for j, (s, e, ws) in enumerate(chunks):
                    inp = _payload(mesh_device, text, s, e, chunk, sp)
                    if j + 1 < len(chunks):
                        runtime.prefill_chunk(
                            inp, kv, slot_id=slot, actual_start=s, actual_end=e, global_write_start=ws
                        )
                    else:
                        got[side] = _final_streams(runtime, inp, kv, slot, s, e, ws)
                    ttnn.deallocate(inp)
            finally:
                if snap is not None:
                    snap["POS_DYNAMIC"] = pos
        diff = float((got["on"] - got["off"]).abs().max())
        # ND.1: the long paths ran where the draws were meant to reach them (module docstring)
        long_bad = []
        for row in rows:
            if not row["kind"].startswith("long_"):
                continue
            starts = [s for s, _, _ in row["chunks"]]
            h = starts[-1]
            # OV-156: per chunk, so one chunk silently dropping a path fails (every chunk of a long draw ends past
            # the single block top-k rule, 524288)
            for c, (s, nb) in enumerate(zip(starts, row["block_topk_per_chunk"])):
                if nb <= 0:
                    long_bad.append(f"single {row['kind']}@{h} chunk {c} (start {s}): the block top-k did not run")
            for c, (s, ne) in enumerate(zip(starts, row["engine_per_chunk"])):
                want = int(paths.SG.use(s, chunk))
                if chunk >= 8192 and h >= 1024000 and not want:  # (the gate's chunk: the 1M draws take it every chunk)
                    long_bad.append(f"single {row['kind']}@{h} chunk {c} (start {s}): single_gather.use declines it")
                    want = 1
                if ne != want:
                    long_bad.append(
                        f"single {row['kind']}@{h} chunk {c} (start {s}): the gather engine took {ne} chunks, want {want}"
                    )
        lp = packed.get(LONG_PACKED[0])
        if packed_check:
            if lp is None or "rows" not in lp:
                long_bad.append(f"{LONG_PACKED[0]}: did not run ({lp})")
            else:
                for row in lp["rows"]:  # OV-156: every chunk (the previous and the draw's own)
                    if len(row["engine_per_chunk"]) != 2:
                        long_bad.append(f"{LONG_PACKED[0]}: {len(row['engine_per_chunk'])} chunks, want 2")
                    for c, (nb, ne) in enumerate(zip(row["block_topk_per_chunk"], row["engine_per_chunk"])):
                        if nb <= 0:
                            long_bad.append(f"{LONG_PACKED[0]} chunk {c}: the block top-k did not run")
                        if ne != 1:
                            long_bad.append(f"{LONG_PACKED[0]} chunk {c}: the packed gather engine took {ne} chunks")
        metrics.record("no_rebuild_long_paths", int(not long_bad), why="; ".join(long_bad)[:500])
        metrics.record(
            "no_rebuild_long_rows",
            [r for r in rows if r["kind"].startswith("long_")] + (lp["rows"] if lp and "rows" in lp else []),
        )
        metrics.record("no_rebuild_long_s", round(t_long, 1))
        print(f"NO_REBUILD long draws: {t_long:.1f} s; paths {'ran' if not long_bad else long_bad}", flush=True)
        metrics.record("no_rebuild_on_off_max_abs_diff", diff)
        print(f"NO_REBUILD on vs off (pulled-back chunk {chunks[-1]}): max |diff| {diff}", flush=True)
    finally:
        for key in [k for k in runtime._states if k[0] == id(kv)]:
            try:
                runtime._states.pop(key).free()
            except Exception as e:  # noqa: BLE001
                print(f"state free: {e}")
        for t in kv.contract.by_config.values():
            if t.is_allocated():
                ttnn.deallocate(t)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
    for path, v in packed.items():  # PB.NR: the per-path verdict, recorded above; asserted only when strict
        print(f"NO_REBUILD VERDICT {path}: {'PASS' if v['pass'] else 'FAIL'} ({v['builds']} builds)", flush=True)
    print(f"NO_REBUILD VERDICT single{chunk}: {'PASS' if builds == 0 else 'FAIL'} ({builds} builds)", flush=True)
    print(f"NO_REBUILD test wall after load: {time.time() - t_test:.1f} s (long draws {t_long:.1f} s)", flush=True)
    assert builds == 0, f"{builds} programs built after warm-up on fresh serving chunks: {pb.summary(8)}"
    if strict:
        bad = {k: v for k, v in packed.items() if v["builds"] != 0}
        assert not bad, f"packed paths built programs after warm-up on fresh chunks: {bad}"
    if pos == "on":
        assert uploads.n == 0, f"{uploads.n} ids uploads in {n_chunks} chunks (POS_DYNAMIC=on reorders on the device)"
    assert diff == 0, f"POS_DYNAMIC on vs off differ: max |diff| {diff}"
    assert not long_bad, f"the long-history paths did not run where the fixed long draws need them: {long_bad}"


def _packed_path(runtime, kv, mesh, text, path: str, lens, hi: int, fixed=None, paths=None) -> dict:
    """PB.9C: one packed path's fresh chunks through runtime.prefill_packed (module docstring) -> {"builds", "pass",
    "rows"}; ND.1: ``fixed`` (segment histories) one steady draw at them instead of the AgentX draws; ``paths`` a
    PathCount (each row's block top-k calls and packed engine chunks); records no_rebuild_pass_<path>, program_builds_after_warmup_<path>, packed_ids_uploads_<path>.
    """
    import random

    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import fresh_common as F
    from models.demos.deepseek_v41_flash_d_p.tests.packed.packed_common import switch
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import GluedChunk, Segment

    model = runtime.model
    chunk = int(model.chunk)
    pool = list(range(SLOTS, SLOTS + PACKED_SLOTS))
    n = len(lens)
    draws = []
    for j, kind in enumerate(PACKED_KINDS if fixed is None else ("steady",)):
        d = F.Draw(525200 + 100 * j + 10 * n + sum(lens) % 7 + (0 if fixed is None else 31))
        rnd = random.Random(d.seed)
        slots = rnd.sample(pool, n)  # (a new subset of the pool in a new order every draw)
        if fixed is None:
            hs = [d.history(lo=max(lens), hi=hi - max(lens)) for _ in range(n)]
        else:
            hs = [int(h) for h in fixed]
            assert len(hs) == n and all(h % 64 == 0 and max(lens) <= h <= hi - max(lens) for h in hs), (hs, hi)
        draws.append((kind, slots, hs))
    uploads = Uploads(chunk)
    pc = F.PrepCount()
    rows = []
    PD.STATS["fallback"] = 0
    with switch("PACKED_GLUED", "on"):
        e0, p0, u0, nch = cache_entries(mesh), pc.n, uploads.n, 0
        with F.BuildProbe(mesh) as pb:
            for kind, slots, hs in draws:
                b0, q0, v0 = cache_entries(mesh), pc.n, uploads.n
                k0, (_, g0) = (paths.block, paths.engine()) if paths is not None else (0, (0, 0))
                per_block, per_engine = [], []  # (OV-156: each chunk's block top-k calls and engine chunks)
                for prev in (True, False):
                    kc, (_, gc) = (paths.block, paths.engine()) if paths is not None else (0, (0, 0))
                    segs, ids = [], []
                    for k in range(n):
                        m = -(-lens[k] // 64) * 64 if prev else lens[k]  # (the previous chunk: whole kv blocks)
                        s = hs[k] - (m if prev else 0)
                        ws = s + REPLAY if (kind == "resumed" and not prev and lens[k] >= REPLAY + 64) else None
                        segs.append(Segment(slots[k], s, s + m, ws))
                        ids.append(text[s : s + m].long())
                    desc = GluedChunk(chunk, tuple(segs))
                    inp = runtime.make_packed_input(desc, ids)  # (the engine's H2D: before the count)
                    with pc, uploads:
                        runtime.prefill_packed(inp, kv, desc)
                    model.sync()
                    ttnn.deallocate(inp)
                    nch += 1
                    if paths is not None:
                        per_block.append(paths.block - kc)
                        per_engine.append(paths.engine()[1] - gc)
                row = {
                    "kind": kind,
                    "slots": slots,
                    "histories": hs,
                    "builds": cache_entries(mesh) - b0,
                    "prepared": pc.n - q0,
                    "ids_uploads": uploads.n - v0,
                }
                if paths is not None:
                    row["block_topk_calls"] = paths.block - k0
                    row["engine_chunks"] = paths.engine()[1] - g0
                    row["block_topk_per_chunk"] = per_block
                    row["engine_per_chunk"] = per_engine
                rows.append(row)
                print(f"NO_REBUILD {path} {row}", flush=True)
        pb.print(f"no_rebuild {path}")
        builds = (cache_entries(mesh) - e0) + (pc.n - p0)
    ok = int(builds == 0)
    F._record_gate_name(f"no_rebuild_pass_{path}", ok)
    F._record_gate_name(f"program_builds_after_warmup_{path}", int(builds))
    metrics.record(f"packed_ids_uploads_{path}", round((uploads.n - u0) / max(1, nch), 3))
    F._record_gate_name(f"packed_fallback_chunks_{path}", int(PD.STATS["fallback"]))
    metrics.record(f"no_rebuild_rows_{path}", rows)
    metrics.record(f"no_rebuild_probe_{path}", pb.summary(20))
    print(
        f"NO_REBUILD {path}: {'PASS' if ok else 'FAIL'} ({builds} builds after warm-up in {nch} fresh chunks); "
        f"probe {pb.summary(8)}",
        flush=True,
    )
    return {"builds": int(builds), "pass": ok, "rows": rows}
