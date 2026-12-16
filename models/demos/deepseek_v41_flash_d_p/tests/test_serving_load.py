# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DL.1 (OWNER 2026-12-16): the serving load (SERVING_LOAD=auto -> prefill under DECODER_SKIP=decode) leaves out the
weights decode-mode prefill never runs: layers 21-39 entirely, layer 20 all but its KV head (attn_hc, attn_norm, the
compressor). This test loads the serving runtime exactly as prefill_runner builds it (adapter.build_runtime over all
40 layers, DECODER_SKIP=decode, the engine's KV cache of SLOTS slots at the deployment context, 1048576 at chunk 8192)
TWICE, one load a side, through the model's one load path (adapter.load_model):

    full     SERVING_LOAD=full: every layer's whole block (today's serving load)
    prefill  the shipped default: layers 0-19 + layer 20's KV head

and on each the same chunks at one long history (1M: the block top-k and the gather engines on), each request's real
previous chunk first:

    steady   one 8192-token request at [H, H + 8192), slot 0
    resumed  the same at [H, H + 8192) with global_write_start H + 128 (the encoder replay), slot 1
    packed   eight 1024-token requests (PK8.1's 8 x 1k, the glued one-call path) at histories PACKED_H, slots 0..7

Checks (asserted):
    (1) byte identity, prefill vs full: every executed layer's output (layers 0-19: every chip's streams / pre bytes,
        sha256) of each case's chunk and every served cache write of layers 0-20 (window ring rows and the served
        snapshot, compressed KV and index-key records; tests/packed/test_long_paths_consistency._served_writes) of
        both of its chunks, every slot of the case. Metric serving_load_max_abs_diff (0; 1e-30 = bytes differ with
        equal sampled values).
    (2) DRAM a chip (the allocator's view, tests/bringup/test_dram.Dram; the walls' peak sampler,
        tests/packed/test_packed_walls._peak_run): after the load + the KV cache + the slots' states, and the peak
        over the chunks, per side: serving_load_dram_{load,free,peak,peak_free}_gib_<side>, the freed GiB
        (serving_load_dram_freed_gib), the capacity-sized part (served caches of SLOTS slots, index keys / maxima,
        RoPE tables, history buffers: serving_load_dram_cap_gib_<side>) and the context SLOTS slots fit
        (serving_load_dram_max_ctx_<side>, that part scaled linearly, as test_packed_walls' ladder probe).
    (3) the raise: the prefill load refuses what it left out (use_decoder_skip off / exact, a chunk not marked
        not-last, the left-out blocks, layer 20's whole block), and SERVING_LOAD=prefill with DECODER_SKIP=off
        refuses at load (tt/settings.serving_load).
    (4) coverage, both sides (OV-157): the block top-k ran on every case's compared chunk (indexer BSEL_CHECK calls)
        and the gather engine took it (the single engine on steady / resumed, the packed engine on packed:
        tests/test_no_rebuild.PathCount); the layer outputs compared are layers 0-19 and the served writes compared
        are layers 0-20 (layer 20 included: its KV head is what this change keeps) for every case, on both sides.
    runtime.compile is not run here: test_no_rebuild (same gate, same environment) compiles on the same default
    (SERVING_LOAD=auto -> prefill) load and asserts 0 rebuilds after it.

WHY TWO LOADS (one run, not two batch runs): a bring-up batch process holds one model and refuses a run that asks for
two (testing/batch.run_plan, F269); the comparison needs both loads in one process (DRAM figures and outputs on the
same mesh), so the full side is released before the prefill side loads. The DRAM the released side leaves is
recorded (serving_load_dram_residual_gib) and the prefill side's figures are also given relative to the DRAM before
its load.
WHY A PROCESS OF ITS OWN (not BATCH_SHARED, DL.1 attempt 3): in the gate's shared process the determinism unit's
model (F285: loaded at this unit's configuration, seq 524288) did not give its DRAM back on release, and the full
side then ran out of DRAM allocating the KV cache (free 2.8 MB of 31.8 GiB a chip after the 40-layer load, ~12 GiB
over the full serving figure of results/PK8.1_report.md). A run that needs two model loads cannot share a process
with another run's model (F269), so this test opens its own mesh and both sides are its own loads.

    PYTHONPATH=$PWD BRINGUP_CHUNK=8192 DS41_PACKED=on <the gate's packed env> DS41_ENGRAM_TABLE=resident \\
        DS41_POS_DYNAMIC=on DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/test_serving_load.py
"""

from __future__ import annotations

import gc
import os
import re
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

S = spec()

# F339: an isolation test of DL.1's load-time change (byte identity of every served write and layer output, slim
# vs full load; the refusals): it runs both loads, so it reaches model / adapter / host_alloc / settings' changed code
ISOLATION_TEST = True
BATCH_SHARED = False  # its own process: two loads of its own (module docstring, WHY A PROCESS OF ITS OWN; F269)
CHUNK = 8192
SLOTS = 8  # (the owner's figure: 8 slots at 1M)
H = 1024000  # the single cases' history (>= SINGLE_GATHER_ENGINE_MIN_HIST 917504: the single gather engine)
REPLAY = 128
SEG = 1024
PACKED_H = tuple(999424 - 8192 * k for k in range(SLOTS))  # (64-aligned, all >= 393216: the packed gather engine)
GIB = float(1 << 30)
SERVED_LAYERS = 21  # layers 0-20: every served write prefill makes under DECODER_SKIP=decode


def _digest(t: torch.Tensor) -> str:
    from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

    return _pc.digest(t)


class Record:
    """One side's digests {key: sha256} and small samples {key: float tensor} (the diff value where bytes differ)."""

    def __init__(self):
        self.dig, self.smp = {}, {}

    def add(self, key, parts: list) -> None:
        flat = torch.cat([p.contiguous().reshape(-1).view(torch.uint8) for p in parts]) if parts else torch.zeros(0)
        self.dig[key] = _digest(flat)
        self.smp[key] = [p.reshape(-1)[:4096].float().clone() for p in parts[:4]]


def _compare(a: Record, b: Record) -> tuple[float, list]:
    """(max abs diff over the differing keys' samples, at least 1e-30 where bytes differ; the differing keys)."""
    worst, bad = 0.0, []
    for k in sorted(set(a.dig) | set(b.dig), key=str):
        if a.dig.get(k) == b.dig.get(k):
            continue
        bad.append(k)
        if k not in a.smp or k not in b.smp:
            worst = float("inf")
            continue
        d = 0.0
        for x, y in zip(a.smp[k], b.smp[k]):
            if x.shape == y.shape and x.numel():
                d = max(d, float(torch.nan_to_num((x - y).abs(), nan=float("inf")).max()))
        worst = max(worst, d, 1e-30)
    return worst, bad


def _host_parts(h) -> list | None:
    import ttnn

    if not hasattr(h, "tensors"):  # (layer 20's KV head and 21-39 under decode: no output)
        return None
    return [ttnn.to_torch(dt) for t in h.tensors() for dt in ttnn.get_device_tensors(t)]


def _cap_model_bytes(model, mesh) -> int:
    """The model's capacity-sized DRAM a chip (index keys / maxima, RoPE tables, the history buffers), as
    test_packed_walls' ladder probe counts it."""
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.test_dram import _dram_tensors
    from models.demos.deepseek_v41_flash_d_p.tt import history_gather as _hg

    scale_re = re.compile(r"_kbuf|_bmax|rope\.(sin|cos)")
    held = _dram_tensors({f"L{i}": b for i, b in model.blocks.items()} | {"model": model})
    n = sum(b for b, p in held.values() if scale_re.search(p))
    hit = _hg._BUF.get(id(mesh))
    for key, buf in hit[1].items() if hit is not None and hit[0] is mesh else ():
        if isinstance(key, tuple) and len(key) == 2 and all(isinstance(x, int) for x in key):
            n += int(buf.rows) * int(buf.width)
    return n


def _side(mesh, side: str, text: torch.Tensor, cap: int, dram, monkeypatch) -> dict:
    """One load (SERVING_LOAD=``side``'s value) and the cases (module docstring) -> its records and DRAM figures."""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests.packed.test_long_paths_consistency import _served_writes
    from models.demos.deepseek_v41_flash_d_p.tests.packed.test_packed_walls import _peak_run
    from models.demos.deepseek_v41_flash_d_p.tests.test_no_rebuild import PathCount, _payload
    from models.demos.deepseek_v41_flash_d_p.tests.test_skip_positions import _runtime
    from models.demos.deepseek_v41_flash_d_p.tt.packed import GluedChunk, Segment

    if side == "full":
        monkeypatch.setenv(settings.env_name("SERVING_LOAD"), "full")
    else:
        monkeypatch.delenv(settings.env_name("SERVING_LOAD"), raising=False)
    full = list(S.layers())
    sp = int(tuple(mesh.shape)[0])
    out = {"side": side}
    before = dram.max() if dram is not None else 0
    t0 = time.time()
    runtime, adapter, hf, params = _runtime(mesh, full, CHUNK, cap)
    model = runtime.model
    out["load_s"] = round(time.time() - t0, 1)
    print(f"SERVING_LOAD {side}: loaded in {out['load_s']} s (model.serving_load {model.serving_load})", flush=True)
    assert model.skip_mode == "decode", model.skip_mode
    want = "full" if side == "full" else "prefill"
    assert model.serving_load == want, (model.serving_load, want)
    out["blocks"] = {i: b.part for i, b in model.blocks.items()}
    out["left_out"] = sorted(model.left_out)
    kv = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=hf, params=params)
    rec, runs = Record(), []
    try:
        for slot in range(SLOTS):
            runtime.state(kv, slot)  # (a serving process holds every slot's state after its first request)
        model.sync()
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.test_dram import _dram_tensors

        served = sum(b for b, _p in _dram_tensors({f"s.{k}": v for k, v in kv.contract.by_config.items()}).values())
        if dram is not None:
            out["before_b"], out["load_b"] = before, dram.max()
        out["served_slot_b"] = served / SLOTS
        out["cap_b"] = _cap_model_bytes(model, mesh) + served

        def packed(prev: bool):
            segs, ids = [], []
            for k in range(SLOTS):
                s = PACKED_H[k] - (SEG if prev else 0)
                segs.append(Segment(k, s, s + SEG, None))
                ids.append(text[s : s + SEG].long())
            desc = GluedChunk(CHUNK, tuple(segs))
            inp = runtime.make_packed_input(desc, ids)
            runtime.prefill_packed(inp, kv, desc)
            model.sync()
            ttnn.deallocate(inp)

        layer = model.layer
        cur = {"case": None, "on_layer": None, "executed": []}
        paths = PathCount(model)
        out["paths"] = {}

        def counts():
            return paths.block, paths.engine()

        def wrapped(i, h, *a, **k):
            o = layer(i, h, *a, **k)
            if cur["on_layer"] is not None:
                cur["on_layer"](i, o)
            if cur["case"] is not None:
                parts = _host_parts(o)
                if parts is not None:
                    cur["executed"].append(int(i))
                    rec.add(("out", cur["case"], int(i)), parts)
            return o

        def run_all(on_layer):
            cur["on_layer"] = on_layer
            for case, slot in (("steady", 0), ("resumed", 1)):
                cur["case"] = None
                t1 = time.time()
                ws = H + REPLAY if case == "resumed" else None
                for j, (s, e, w) in enumerate(((H - CHUNK, H, None), (H, H + CHUNK, ws))):
                    cur["case"] = case if j == 1 else None
                    cur["executed"] = []
                    inp = _payload(mesh, text, s, e, CHUNK, sp)
                    k0, (g0, _) = counts()
                    runtime.prefill_chunk(inp, kv, slot_id=slot, actual_start=s, actual_end=e, global_write_start=w)
                    model.sync()
                    ttnn.deallocate(inp)
                    k1, (g1, _) = counts()
                    if j == 1:  # (the compared chunk: block top-k calls, single gather engine chunks)
                        out["paths"][case] = (k1 - k0, g1 - g0)
                rec.dig[("executed", case)] = ",".join(map(str, cur["executed"]))
                runs.append((case, round(time.time() - t1, 1)))
            t1 = time.time()
            for prev in (True, False):
                cur["case"] = None if prev else "packed"
                cur["executed"] = []
                k0, (_, g0) = counts()
                packed(prev)
                k1, (_, g1) = counts()
                if not prev:  # (the compared chunk: block top-k calls, packed gather engine chunks)
                    out["paths"]["packed"] = (k1 - k0, g1 - g0)
            rec.dig[("executed", "packed")] = ",".join(map(str, cur["executed"]))
            runs.append(("packed", round(time.time() - t1, 1)))
            cur["case"] = None

        model.layer = wrapped
        try:
            with paths:
                if dram is not None:
                    peak, where = _peak_run(dram, run_all)
                    out["peak_b"], out["peak_where"] = peak, where
                else:
                    run_all(None)
        finally:
            del model.layer
        out["runs"] = runs
        print(f"SERVING_LOAD {side}: chunks {runs}; (block top-k calls, engine chunks) {out['paths']}", flush=True)
        # served writes of layers 0-20: both chunks of each case, every slot of the case
        lay = [i for i in full if i < SERVED_LAYERS]
        for case, slot in (("steady", 0), ("resumed", 1)):
            st = runtime.state(kv, slot)
            for (i, name), (raw, _val) in _served_writes(st, lay, H - CHUNK, H + CHUNK).items():
                rec.add(("served", case, i, name), raw)
        for k in range(SLOTS):
            st = runtime.state(kv, k)
            for (i, name), (raw, _val) in _served_writes(st, lay, PACKED_H[k] - SEG, PACKED_H[k] + SEG).items():
                rec.add(("served", "packed", k, i, name), raw)
        if side != "full":
            _raises(model, runtime, kv)
    finally:
        for key in [k for k in runtime._states if k[0] == id(kv)]:
            try:
                runtime._states.pop(key).free()
            except Exception as e:  # noqa: BLE001
                print(f"state free: {e}")
        for t in kv.contract.by_config.values():
            if t.is_allocated():
                ttnn.deallocate(t)
    out["rec"] = rec
    del runtime, model, kv, layer, paths
    if side == "full":
        _release()
    if dram is not None:
        out["after_release_b"] = dram.max()
        print(
            f"SERVING_LOAD {side}: DRAM after the side {out['after_release_b'] / GIB:.3f} GiB a chip "
            f"(before its load {before / GIB:.3f})",
            flush=True,
        )
    return out


def _release() -> None:
    """Drop the batch's shared model and (a resident process, F281) the device weights its registry keeps for the next
    build, so the next load's DRAM figures count every weight it holds (outside a batch / resident: nothing held)."""
    from models.demos.common.bringup.testing import weights

    batch.release()
    if weights.active():
        weights.clear()
    gc.collect()


def _coverage(side: str, v: dict) -> None:
    """(4), OV-157: each case's compared chunk took the block top-k and the gather engine, and its compared records
    cover layers 0-19 (outputs) and 0-20 (served writes), so two empty sides cannot pass."""
    for case in ("steady", "resumed", "packed"):
        nb, ne = v["paths"].get(case, (0, 0))
        assert nb > 0, f"{side} {case}: no block top-k call on the compared chunk ({v['paths']})"
        assert ne > 0, f"{side} {case}: the gather engine did not take the compared chunk ({v['paths']})"
    dig = v["rec"].dig
    want_out = list(range(SERVED_LAYERS - 1))
    for case in ("steady", "resumed", "packed"):
        assert dig.get(("executed", case)) == ",".join(map(str, want_out)), (side, case, dig.get(("executed", case)))
        got = sorted(k[2] for k in dig if k[0] == "out" and k[1] == case)
        assert got == want_out, (side, case, "outputs", got)
    for case in ("steady", "resumed"):
        got = sorted({k[2] for k in dig if k[0] == "served" and k[1] == case})
        assert got == list(range(SERVED_LAYERS)), (side, case, "served layers", got)
    for slot in range(SLOTS):
        got = sorted({k[3] for k in dig if k[0] == "served" and k[1] == "packed" and k[2] == slot})
        assert got == list(range(SERVED_LAYERS)), (side, "packed", slot, "served layers", got)


def _raises(model, runtime, kv) -> None:
    """(3): the prefill load refuses every way of running what it left out, before any device work."""
    import contextlib

    @contextlib.contextmanager
    def refused(what: str):
        try:
            yield
        except RuntimeError as e:
            assert "SERVING_LOAD=prefill" in str(e), (what, str(e))
            print(f"SERVING_LOAD refused {what}: {str(e)[:160]}", flush=True)
            return
        raise AssertionError(f"SERVING_LOAD=prefill: {what} ran instead of raising")

    left = sorted(model.left_out)
    assert left == list(range(20, 40)), left
    assert model.blocks[20].part == "kv" and model.blocks[20].moe_block is None and model.blocks[20].attention is None
    assert all(model.blocks[i].part == "full" for i in range(20))
    assert all(model.blocks.get(i) is None for i in range(21, 40))
    with refused("use_decoder_skip('off')"):
        model.use_decoder_skip("off")
    with refused("use_decoder_skip('exact')"):
        model.use_decoder_skip("exact")
    assert model.skip_mode == "decode"
    with refused("blocks[21]"):
        model.blocks[21]
    with refused("blocks[39]"):
        model.blocks[39]
    with refused("layer 20's whole block"):
        model.blocks[20](None, 0, None)
    with refused("layer 20's whole block, packed"):
        model.blocks[20].packed(None, None)
    model.state = runtime.state(kv, 2)
    for last in (None, True):
        with refused(f"begin_chunk(last={last})"):
            model.begin_chunk(torch.zeros(CHUNK, dtype=torch.int64), 0, last=last)
    model.use_decoder_skip("decode")  # (a no-op: the value it holds)
    metrics.record("serving_load_raises", 1)


@mesh_parametrize(timeout_s=3 * 3600)
def test_serving_load(mesh_device, monkeypatch, expect_error):
    from models.demos.deepseek_v41_flash_d_p.tt.settings import serving_load

    # (3, host): SERVING_LOAD=prefill with another DECODER_SKIP refuses at load; auto follows DECODER_SKIP
    monkeypatch.setenv(settings.env_name("SERVING_LOAD"), "prefill")
    with expect_error(ValueError, "SERVING_LOAD=prefill leaves out the decoder layers"):
        serving_load("off", read=settings._read)
    monkeypatch.delenv(settings.env_name("SERVING_LOAD"))
    assert serving_load("decode", read=settings._read) == "prefill"
    assert serving_load("off", read=settings._read) == "full"
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import fresh_common as F
    from models.demos.deepseek_v41_flash_d_p.tests.packed.test_packed_walls import _dram

    assert settings.get("DECODER_SKIP") == "decode", "run with DS41_DECODER_SKIP=decode (the serving mode)"
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:  # (the shipped table, as test_no_rebuild)
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = max(-(-deploy // CHUNK) * CHUNK, int(S.data["target"]["seq"]))
    assert cap >= H + CHUNK and cap >= max(PACKED_H) + SEG, cap
    monkeypatch.setitem(S.data["target"], "seq", cap)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(SLOTS))
    t_test = time.time()
    from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import Config
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import model_path

    vocab = int(Config.from_dir(str(model_path())).vocab_size)
    text = torch.randint(0, vocab, (cap,), generator=torch.Generator().manual_seed(41))
    dram = _dram(mesh_device)
    _release()  # (a model an earlier run left held: each side's load is this test's own, measured from the same base)
    sides = {}
    for side in ("full", "prefill"):
        sides[side] = _side(mesh_device, side, text, cap, dram, monkeypatch)
    a, b = sides["full"], sides["prefill"]
    diff, bad = _compare(a["rec"], b["rec"])
    n_keys = len(a["rec"].dig)
    F._record_gate_name("serving_load_max_abs_diff", diff)
    metrics.record("serving_load_records", n_keys)
    metrics.record("serving_load_diff_records", len(bad), first=[str(k) for k in bad[:10]])
    metrics.record("serving_load_executed", {k[1]: v for k, v in b["rec"].dig.items() if k[0] == "executed"})
    metrics.record("serving_load_blocks_prefill", {str(i): p for i, p in b["blocks"].items()})
    metrics.record("serving_load_s", {s: {"load": v["load_s"], "runs": v["runs"]} for s, v in sides.items()})
    metrics.record("serving_load_paths", {s: {c: list(x) for c, x in v["paths"].items()} for s, v in sides.items()})
    print(f"SERVING_LOAD byte identity: {n_keys} records, {len(bad)} differ, max |diff| {diff}", flush=True)
    if dram is not None:
        capg = dram.capacity / GIB
        base0 = a[
            "before_b"
        ]  # (the mesh's own DRAM before any load; a side's figures net of what an earlier side left)
        for s, v in sides.items():
            adj = v["before_b"] - base0
            load, peak = (v["load_b"] - adj) / GIB, (v["peak_b"] - adj) / GIB
            capb = v["cap_b"]
            max_ctx = int(cap * (1 + (dram.capacity - (v["peak_b"] - adj)) / capb)) if capb > 0 else 0
            v["fig"] = dict(
                load=round(load, 3),
                free=round(capg - load, 3),
                peak=round(peak, 3),
                peak_free=round(capg - peak, 3),
                rel_load=round((v["load_b"] - v["before_b"]) / GIB, 3),
                cap=round(capb / GIB, 3),
                max_ctx=max_ctx,
            )
            for k, x in v["fig"].items():
                metrics.record(
                    f"serving_load_dram_{k}_gib_{s}" if k != "max_ctx" else f"serving_load_dram_max_ctx_{s}", x
                )
            print(
                f"SERVING_LOAD DRAM {s}: before the load {v['before_b'] / GIB:.3f} GiB, after the load + {SLOTS} slots "
                f"at {cap} {load:.3f} GiB (free {capg - load:.3f} of {capg:.3f}), peak over the chunks {peak:.3f} GiB "
                f"({v['peak_where']}; free {capg - peak:.3f}); capacity-sized {capb / GIB:.3f} GiB -> {SLOTS} slots "
                f"fit ~{max_ctx} tokens; after release {v['after_release_b'] / GIB:.3f} GiB",
                flush=True,
            )
        freed = (a["load_b"] - a["before_b"]) - (b["load_b"] - b["before_b"])
        metrics.record("serving_load_dram_freed_gib", round(freed / GIB, 3))
        # (each side's peak net of the DRAM before its load: a released side's DRAM does not come back, DS41-593)
        peak_freed = (a["peak_b"] - a["before_b"]) - (b["peak_b"] - b["before_b"])
        metrics.record("serving_load_dram_peak_freed_gib", round(peak_freed / GIB, 3))
        metrics.record("serving_load_dram_residual_gib", round((a["after_release_b"] - a["before_b"]) / GIB, 3))
        print(
            f"SERVING_LOAD DRAM: the prefill load holds {freed / GIB:.3f} GiB a chip less (relative to the DRAM before "
            f"each load); the peak over the chunks {peak_freed / GIB:.3f} GiB lower; the released "
            f"full side left {(a['after_release_b'] - a['before_b']) / GIB:.3f} GiB",
            flush=True,
        )
    print(f"SERVING_LOAD test wall: {time.time() - t_test:.1f} s", flush=True)
    for s, v in sides.items():
        _coverage(s, v)
    assert diff == 0, f"prefill vs full load: {len(bad)} records differ (max |diff| {diff}): {bad[:8]}"
