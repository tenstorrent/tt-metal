# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""NP.1 (OWNER 2026-12-21, bringup/NATIVE_PORT_RULES.md): the fused KV compressor op (dnijemcevic/ds41_kv_compressor_fused
@ f5bc86643e3) ported to a native C++ TTNN device op by tt_ops_code_gen native_migrate. The entry the model will call,
ttnn.operations.ds41_kv_compressor.ds41_kv_compressor, now calls the C++ op; the pre-port Python generic route
(ProgramDescriptor built in Python every call + ttnn.generic_op, the same three kernels) is kept for this test only
(ttnn.operations.ds41_kv_compressor.generic). Op level on the resident runner's held mesh (no model load), at the
model's real per-chip shapes (FUSED_COMPRESSOR_SPEC.md section 5: one SP row's tokens a chip):

    r<ratio>_<rows>_<tail>   p fp32 TILE [1, 1, rows, 512 * ratio] (ratio 2: [kv | gate] a token), rows 640 (a 5120
                             chunk over SP 8) and 1024 (an 8192 chunk), norm weight bf16 ROW_MAJOR [1, 1, 1, 512], cos /
                             sin bf16 TILE [1, 1, rows / ratio, 64]; valid = rows / ratio (full) or a partial last group
                             (valid < rows / ratio: the chip holding the chunk's tail)

Every chip gets its own data (the mesh's chips run the same program on their own bytes). Per case:
    kvc_native_mismatch_<case> (gated == 0): C++ vs Python, latent max abs diff + records bytes that differ, over every
        chip, two data sets and a third with another valid.
    kvc_native_repeat_<case> (gated == 0): the C++ op again on fresh buffers from the same bytes (same measure).
    kvc_native_cache_growth_<case> (gated == 0): program-cache entries added by a C++ call after warm-up, on fresh
        buffers (an allocation shifted in between) with new data and a new valid (valid is a runtime arg).
    kvc_native_host_us_<route>_<case>: host us a warm call (median of rounds alternating the routes): native (the
        model's entry ttnn.operations.ds41_kv_compressor.ds41_kv_compressor = ttnn.ds41_kv_compressor, the C++ op),
        native_direct (its nanobind function without ttnn's FastOperation wrapper), generic (the pre-port Python route).
    kvc_native_device_us_<route>_<case>: device us a call (real-time profiler, slowest chip), native and generic.

Writes results/NP.1_layer.md.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/kvc/test_kvc_native_layer.py"
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.bringup.core.metrics import record
from models.demos.common.bringup.testing import profiler
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh, 0 model loads)
BATCH_LAYERS = "none"  # (F309: no model)
ITERS = 20
HOST_ITERS = 40
HOST_ROUNDS = 5
DRAM = ttnn.DRAM_MEMORY_CONFIG
D, ROPE, RECORD_BYTES = 512, 64, 320
EPS = 1e-6
REPORT = Path(__file__).resolve().parents[2] / "bringup" / "ledgers" / "galaxy_8x4-full" / "results" / "NP.1_layer.md"
# calls a chunk once KC.1 integrates the op: one call a KV source (layers 2 / 8 / 14 / 20 under DECODER_SKIP=decode)
CALLS_A_CHUNK = 4

# (name, rows a chip, ratio, valid offset from rows / ratio: 0 = full, > 0 = a partial last group)
CASES = [
    ("r2_640_full", 640, 2, 0),
    ("r2_640_partial", 640, 2, 37),
    ("r1_640_full", 640, 1, 0),
    ("r1_640_partial", 640, 1, 61),
    ("r2_1024_full", 1024, 2, 0),
    ("r2_1024_partial", 1024, 2, 5),
    ("r1_1024_full", 1024, 1, 0),
    ("r1_1024_partial", 1024, 1, 300),
]


def _routes() -> dict:
    from ttnn.operations import ds41_kv_compressor as pkg
    from ttnn.operations.ds41_kv_compressor import generic

    entry = pkg.ds41_kv_compressor
    assert entry is ttnn.ds41_kv_compressor and getattr(entry, "is_cpp_operation", False), "the entry is not the C++ op"
    # (native_direct: the nanobind function itself, without ttnn's FastOperation wrapper)
    return {"native": entry, "native_direct": entry.function, "generic": generic.ds41_kv_compressor_generic}


def _per_chip(mesh, x: torch.Tensor, dtype, layout):
    sp, tp = tuple(mesh.shape)
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=DRAM,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, 1)),
    )


def _replicated(mesh, x: torch.Tensor, dtype, layout):
    return ttnn.from_torch(
        x, dtype=dtype, layout=layout, device=mesh, memory_config=DRAM, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )


class Case:
    def __init__(self, mesh, name, rows, ratio, off):
        self.mesh, self.name, self.rows, self.ratio = mesh, name, rows, ratio
        self.n = rows // ratio
        self.valid = self.n - off
        # the cache-growth call's other valid (a runtime arg): another partial tail, or full for a partial case
        self.valid2 = self.n if off else self.n - 3
        sp, tp = tuple(mesh.shape)
        self.chips = sp * tp

    @property
    def shape(self) -> str:
        return f"p [{self.rows}, {D * self.ratio}] fp32 -> latent [{self.n}, {D}] bf16 + records [{self.n}, {RECORD_BYTES}] u8"

    def build(self, seed: int) -> tuple:
        """p, norm weight, cos, sin on the mesh, every chip its own p / cos / sin (seeded)."""
        sp, tp = tuple(self.mesh.shape)
        g = torch.Generator().manual_seed(seed)
        p = torch.randn(sp, tp, self.rows, D * self.ratio, generator=g) * 2.0
        w = (1.0 + 0.1 * torch.randn(1, 1, 1, D, generator=g)).bfloat16()
        # RoPE pair tables at each chip's own positions (each group's first token), bf16
        base = torch.randint(0, 1 << 19, (sp, tp, 1, 1), generator=g).double()
        pos = base + torch.arange(self.n, dtype=torch.float64).reshape(1, 1, -1, 1) * self.ratio
        freqs = 10000.0 ** (-torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE)
        ang = pos * freqs.reshape(1, 1, 1, -1)
        cos = torch.cos(ang).float().repeat_interleave(2, dim=-1).bfloat16()
        sin = torch.sin(ang).float().repeat_interleave(2, dim=-1).bfloat16()
        return (
            _per_chip(self.mesh, p, ttnn.float32, ttnn.TILE_LAYOUT),
            _replicated(self.mesh, w, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            _per_chip(self.mesh, cos, ttnn.bfloat16, ttnn.TILE_LAYOUT),
            _per_chip(self.mesh, sin, ttnn.bfloat16, ttnn.TILE_LAYOUT),
        )


def _chips(t) -> list:
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def _diff(a: tuple, b: tuple) -> float:
    """latent max abs diff + records bytes that differ, over every chip (0 = byte-identical outputs)."""
    lat = 0.0
    for x, y in zip(_chips(a[0]), _chips(b[0])):
        x, y = x.float(), y.float()
        if torch.isnan(x).any() or torch.isnan(y).any():
            lat = max(lat, float(int(not torch.equal(torch.isnan(x), torch.isnan(y)))))
            x, y = torch.nan_to_num(x), torch.nan_to_num(y)
        lat = max(lat, float((x - y).abs().max()))
    rec = 0
    for x, y in zip(_chips(a[1]), _chips(b[1])):
        rec += int((x.to(torch.uint8) != y.to(torch.uint8)).sum())
    return lat + rec


def _free(*ts):
    for t in ts:
        if t is not None and t.is_allocated():
            ttnn.deallocate(t)


def _call(f, io, valid):
    return f(*io, valid=valid, eps=EPS)


def _host_us(mesh, fn, iters=HOST_ITERS) -> float:
    fn()
    ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    ttnn.synchronize_device(mesh)
    return (t1 - t0) / iters * 1e6


def _dev_us(mesh, cands: list) -> dict:
    for _, fn in cands:
        fn()
    ttnn.synchronize_device(mesh)
    profiler.enable(mesh, rt=True)
    try:
        for tag, fn in cands:
            profiler.signpost(tag)
            for _ in range(ITERS):
                fn()
            profiler.signpost("gap")
            ttnn.synchronize_device(mesh)
        profiler.signpost("end")
        profiler.finish_rt()
        prof = profiler.result()
    finally:
        profiler.disable()
    return {tag: prof["kernel_ns"].get(tag, float("nan")) / ITERS / 1e3 for tag, _ in cands}


def _check_case(mesh, C: Case, routes: dict) -> dict:
    nat, gen = routes["native"], routes["generic"]
    seed0 = sum(map(ord, C.name)) * 10
    # warm-up: both routes (the first call of a configuration builds its program)
    for f in (nat, gen):
        io = C.build(seed0)
        _free(*_call(f, io, C.valid))
        ttnn.synchronize_device(mesh)
        _free(*io)
    # mismatch: two data sets, each side from the same bytes
    mismatch = 0.0
    for i in range(2):
        a_io, b_io = C.build(seed0 + i), C.build(seed0 + i)
        a, b = _call(nat, a_io, C.valid), _call(gen, b_io, C.valid)
        mismatch = max(mismatch, _diff(a, b))
        _free(*a, *b, *a_io, *b_io)
    # cache growth on fresh buffers (an allocation shifted in between), new data, another valid
    ttnn.synchronize_device(mesh)
    pad = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 64, 1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, DRAM)
    x_io, g_io = C.build(seed0 + 7), C.build(seed0 + 7)
    ttnn.synchronize_device(mesh)
    before = mesh.num_program_cache_entries()
    y = _call(nat, x_io, C.valid2)
    ttnn.synchronize_device(mesh)
    growth = mesh.num_program_cache_entries() - before
    g = _call(gen, g_io, C.valid2)
    mismatch = max(mismatch, _diff(y, g))
    # repeat: the C++ op again on fresh buffers from the same bytes and valid
    r_io = C.build(seed0 + 7)
    y2 = _call(nat, r_io, C.valid2)
    repeat = _diff(y, y2)
    _free(*y, *g, *y2, *x_io, *g_io, *r_io, pad)
    # host us a warm call, rounds alternating the routes (each call allocates its two outputs, as the op does)
    io = C.build(seed0 + 9)
    held = []

    def mk(f):
        def run():
            held.extend(_call(f, io, C.valid))

        return run

    calls = {name: mk(f) for name, f in routes.items()}
    samples = {k: [] for k in calls}
    for _ in range(HOST_ROUNDS):
        for k, fn in calls.items():
            samples[k].append(_host_us(mesh, fn))
            ttnn.synchronize_device(mesh)
            _free(*held)
            held.clear()
    host = {k: round(statistics.median(v), 1) for k, v in samples.items()}
    dev = _dev_us(mesh, [(k, calls[k]) for k in ("native", "generic")])
    ttnn.synchronize_device(mesh)
    _free(*held, *io)
    held.clear()
    return dict(
        mismatch=mismatch, repeat=repeat, growth=growth, host=host, dev={k: round(v, 2) for k, v in dev.items()}
    )


def _report(res: dict, cases: list, mesh) -> str:
    sp, tp = tuple(mesh.shape)
    lines = [
        "# NP.1 layer check: the fused KV compressor op as a native C++ op vs its Python generic route",
        "",
        "Written by `models/demos/deepseek_v41_flash_d_p/tests/kvc/test_kvc_native_layer.py` (op level on the held "
        f"{sp}x{tp} mesh, no model load; fixed-seed data of the model's per-chip shapes, every chip its own data). The "
        "model does not call the op yet (KC.1 integrates it): the per-chunk saving is the estimate at "
        f"{CALLS_A_CHUNK} calls a chunk (one a KV source).",
        "",
        "| case | call | valid | mismatch | repeat | cache growth (C++) | host us generic (before) | host us native "
        "(after) | host us native_direct | device us generic | device us native | calls a chunk | host ms a chunk "
        "saved |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for C in cases:
        r = res[C.name]
        h, d = r["host"], r["dev"]
        saved = CALLS_A_CHUNK * (h["generic"] - h["native"]) / 1e3
        lines.append(
            f"| {C.name} | {C.shape} | {C.valid} / {C.n} (then {C.valid2}) | {r['mismatch']} | {r['repeat']} | "
            f"{r['growth']} | {h['generic']} | {h['native']} | {h['native_direct']} | {d['generic']} | {d['native']} "
            f"| {CALLS_A_CHUNK} | {saved:.3f} |"
        )
    lines += [
        "",
        "mismatch / repeat: latent max abs diff + records bytes that differ, summed over every chip (0 = identical "
        "bytes). Host us: a warm call (both outputs allocated by the call, as the op does), perf_counter over "
        f"{HOST_ITERS} calls, the median of {HOST_ROUNDS} rounds alternating the routes. native = "
        "ttnn.operations.ds41_kv_compressor.ds41_kv_compressor = ttnn.ds41_kv_compressor (the model's entry, the C++ "
        "op), native_direct = its nanobind function (no FastOperation wrapper), "
        "generic = the pre-port Python route (ProgramDescriptor built in Python + ttnn.generic_op). Device us: "
        f"real-time profiler, slowest chip, {ITERS} calls a section.",
        "",
    ]
    return "\n".join(lines)


@mesh_parametrize(timeout_s=1800)
def test_kvc_native_layer(mesh_device):
    mesh = mesh_device
    if mesh is None:
        pytest.skip("device test")
    routes = _routes()
    cases = [Case(mesh, *c) for c in CASES]
    res = {}
    for C in cases:
        r = _check_case(mesh, C, routes)
        res[C.name] = r
        case = C.name
        record(f"kvc_native_mismatch_{case}", r["mismatch"])
        record(f"kvc_native_repeat_{case}", r["repeat"])
        record(f"kvc_native_cache_growth_{case}", r["growth"])
        for route, us in r["host"].items():
            record(f"kvc_native_host_us_{route}_{case}", us)
        for route, us in r["dev"].items():
            record(f"kvc_native_device_us_{route}_{case}", us)
        print(f"[np1] {case}: {r}", flush=True)
    REPORT.write_text(_report(res, cases, mesh))
    bad = {
        c: (r["mismatch"], r["repeat"], r["growth"])
        for c, r in res.items()
        if (r["mismatch"], r["repeat"], r["growth"]) != (0.0, 0.0, 0)
    }
    assert not bad, f"(mismatch, repeat, cache growth) not 0: {bad}"
