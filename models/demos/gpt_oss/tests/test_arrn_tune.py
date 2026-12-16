# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_AR_RN tuning micro-benchmark (dflash/batched.py _TPAllReduceResNorm, kernels arrn_*.cpp): one fused
all-reduce + residual add + RMSNorm boundary on a 1 x 4 ring (FABRIC_1D_RING, 15232 B fabric payload, the serve's
worker L1 size: dflash/vllm.py), for the lane row counts 32 / 64 / 128 / 256.

Per row count:
  1. AR share: traced us per boundary (CALLS boundaries per trace, receive buffers alternating as in the serve,
     averaged over ITERS replays) for each variant the passes use (router: verify post-attention, BF16 residual ->
     BF8 norm + router logits; bf16: verify post-MoE; f32: drafter, FP32 residual + bias -> FP32 norm), in three modes:
     full, noar (DFLASH_ARRN_DIAG=noar: no fabric traffic, the rest unchanged) and aronly (DFLASH_ARRN_DIAG=aronly: the
     all-reduce alone, no resnorm). AR cost ~ full - noar; resnorm cost ~ full - aronly.
  2. Knob sweep (SWEEP_VARIANT, default router; a comma-separated list sweeps each): every DFLASH_ARRN_* config, timed
     full and aronly (resnorm-side configs, keys rn_*: full, noar and aronly), and checked bit for bit against the
     default config (every output, every device, eager pair + after the traced replays; aronly: the all-reduce sum).
     The knobs must not change bits (the sum's ring order is fixed in arrn_compute.cpp); a mismatch is reported (BITS
     DIFFER) and fails the test (rn_p1=acc is expected to be able to: diagnostic).

    Resnorm-side sweep (DFLASH_ARRN_RN_*; ARRN_TUNE_SWEEP=rn expands to RN_SWEEP below):
    ARRN_TUNE_SHARE=0 ARRN_TUNE_SWEEP=rn ARRN_TUNE_SWEEP_VARIANT=router,bf16,f32 ARRN_TUNE_ROWS=32,64 \
        TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest models/demos/gpt_oss/tests/test_arrn_tune.py -s

    TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest models/demos/gpt_oss/tests/test_arrn_tune.py -s
    python3 -m models.demos.gpt_oss.tests.test_arrn_tune [--devices a,b,c,d]

env: DFLASH_ARRN_DEVICES=a,b,c,d (physical chip ids of a closed 4-chip ring; else the default mesh, e.g. a Galaxy ring
picked with TT_VISIBLE_DEVICES + TT_MESH_GRAPH_DESC_PATH=.../p300_x2_mesh_graph_descriptor.textproto),
ARRN_TUNE_ROWS (32,64,128,256), ARRN_TUNE_VARIANTS (router,bf16,f32), ARRN_TUNE_ITERS (200), ARRN_TUNE_CALLS (16, even),
ARRN_TUNE_SWEEP_VARIANT (router; comma-separated: several), ARRN_TUNE_SWEEP ("|"-separated configs of
key=value[,key=value]: keys links, tp, hops, snoc, snd (cores as x.y/x.y), rn_prog (1), rn_p1 (init / acc), rn_xch
(faces / mcast), rn_f32b (1), rn_lsum (1); "rn": RN_SWEEP; default: the list in SWEEP below), ARRN_TUNE_SHARE (1: run
part 1).
"""

import os
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

import models.demos.gpt_oss.tt.dflash.batched as B
import ttnn
from models.demos.gpt_oss.tt.fused_decode.config import width_sharded_memory_config

HIDDEN, EPS = 2880, 1e-5
FABRIC_PAYLOAD = 15232  # (dflash/vllm.py, demo/dflash_demo.py)
WORKER_L1_SIZE = 1461120 - 48 * 1024
ROWS = [int(r) for r in os.environ.get("ARRN_TUNE_ROWS", "32,64,128,256").split(",")]
VARIANTS = os.environ.get("ARRN_TUNE_VARIANTS", "router,bf16,f32").split(",")
ITERS = int(os.environ.get("ARRN_TUNE_ITERS", "200"))
CALLS = int(os.environ.get("ARRN_TUNE_CALLS", "16"))
SWEEP_VARIANTS = os.environ.get("ARRN_TUNE_SWEEP_VARIANT", "router").split(",")
SHARE = os.environ.get("ARRN_TUNE_SHARE", "1") == "1"
# per lane round: drafter 8 layers x 2 (f32), verify 24 x (router + bf16)
ROUND_MIX = {"f32": 16, "router": 24, "bf16": 24}
SWEEP = (
    "links=1|tp=1|tp=2|tp=3|tp=5|tp=7|hops=bal|hops=12|snoc=10|snoc=00|snoc=11|snd=11.0/11.1|snd=10.8/10.9|"
    "hops=bal,tp=3|hops=bal,tp=5|hops=bal,snoc=10"
)
# the resnorm-side knobs one at a time, then the bit-exact ones together; rn_p1=acc last (bits unverified)
RN_SWEEP = (
    "rn_prog=1|rn_p1=init|rn_xch=faces|rn_xch=mcast|rn_f32b=1|rn_lsum=1|"
    "rn_prog=1,rn_p1=init,rn_xch=faces,rn_f32b=1,rn_lsum=1|rn_prog=1,rn_p1=init,rn_xch=mcast,rn_f32b=1,rn_lsum=1|"
    "rn_p1=acc"
)
KEYS = {"links": "DFLASH_ARRN_LINKS", "tp": "DFLASH_ARRN_TP", "hops": "DFLASH_ARRN_HOPS", "snoc": "DFLASH_ARRN_SNOC",
        "snd": "DFLASH_ARRN_SND", "diag": "DFLASH_ARRN_DIAG", "rn_prog": "DFLASH_ARRN_RN_PROG",
        "rn_p1": "DFLASH_ARRN_RN_P1", "rn_xch": "DFLASH_ARRN_RN_XCH", "rn_f32b": "DFLASH_ARRN_RN_F32B",
        "rn_lsum": "DFLASH_ARRN_RN_LSUM"}  # fmt: skip
assert CALLS % 2 == 0 and CALLS > 0


def parse(spec):
    """'hops=bal,tp=3' -> {DFLASH_ARRN_HOPS: bal, DFLASH_ARRN_TP: 3} (snd: x.y/x.y -> x,y;x,y)."""
    env = {}
    for kv in (p for p in spec.split(",") if p):
        k, v = kv.split("=")
        env[KEYS[k]] = v.replace(".", ",").replace("/", ";") if k == "snd" else v
    return env


@contextmanager
def knobs(env):
    old = {k: os.environ.get(k) for k in KEYS.values()}
    for k in KEYS.values():
        os.environ.pop(k, None)
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _bits(t):
    out = []
    for x in ttnn.get_device_tensors(t):
        x = ttnn.to_torch(x).contiguous().reshape(-1)
        if x.dtype == torch.float32:
            out.append(x.view(torch.int32).clone())
        elif x.dtype == torch.bfloat16:
            out.append(x.view(torch.int16).clone())
        else:
            out.append(x.float().view(torch.int32).clone())
    return out


def _diff(a, b):
    """Entries differing between two _bits lists (summed over devices)."""
    return sum(int((x != y).sum()) for x, y in zip(a, b))


class Case:
    """Inputs of one (rows, variant) boundary, shared by every config."""

    def __init__(self, mesh, rows, variant, seed=0):
        self.mesh, self.rows, self.variant = mesh, rows, variant
        D = mesh.shape[1]
        g = torch.Generator().manual_seed(seed + rows)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        shard = ttnn.ShardTensor2dMesh(mesh, mesh.shape, dims=(None, 0))
        self.res_mc = B._residual_mc(rows, HIDDEN)
        self.rn = B._ResNorm(mesh, rows, HIDDEN, self.res_mc,
                             width_sharded_memory_config(mesh, HIDDEN, B._TPAllReduce.cores_for(rows), rows=rows))  # fmt: skip
        self.w = ttnn.from_torch(1 + 0.1 * torch.randn(1, 1, HIDDEN // 32, 32, generator=g), dtype=ttnn.bfloat16,
                                 device=mesh, mesh_mapper=rep)  # fmt: skip
        self.x = ttnn.from_torch(0.5 * torch.randn(D, 1, rows, HIDDEN, generator=g), dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard,
                                 memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
        rdt = ttnn.float32 if variant == "f32" else ttnn.bfloat16
        self.res = ttnn.from_torch(torch.randn(1, 1, rows, HIDDEN, generator=g), dtype=rdt, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, mesh_mapper=rep, memory_config=self.res_mc)  # fmt: skip
        self.kw = dict(eps=EPS)
        if variant == "router":
            router = SimpleNamespace(
                weight=ttnn.from_torch(0.05 * torch.randn(1, 1, HIDDEN, 32, generator=g), dtype=ttnn.bfloat16,
                                       layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep,
                                       memory_config=ttnn.DRAM_MEMORY_CONFIG),
                bias=ttnn.from_torch(0.1 * torch.randn(1, 32, generator=g), dtype=ttnn.bfloat16,
                                     layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep,
                                     memory_config=ttnn.DRAM_MEMORY_CONFIG))  # fmt: skip
            self.kw.update(out_bf16=False, x8=True, router=router)
        elif variant == "f32":
            bias = ttnn.from_torch(0.1 * torch.randn(1, 1, 1, HIDDEN, generator=g), dtype=ttnn.bfloat16, device=mesh,
                                   mesh_mapper=rep)  # fmt: skip
            self.kw.update(bias=bias, out_dtype=ttnn.float32)
        else:
            assert variant == "bf16", variant

    def make(self, env):
        with knobs(env):
            return B._TPAllReduceResNorm(self.mesh, self.rows, HIDDEN, self.res_mc, self.rn)

    def call(self, inst):
        return inst(self.x, self.res, self.w, **self.kw)

    def eager_pair(self, inst):
        """Two calls (buffers 0, 1): per call, per output, per device bits."""
        B._TPAllReduceResNorm.reset()
        got = []
        for _ in range(2):
            outs = self.call(inst)
            got.append([_bits(o) for o in outs])
            for o in outs:
                o.deallocate(True)
        B._TPAllReduceResNorm.reset()
        return got

    def traced(self, inst):
        """us per boundary (CALLS per trace, ITERS replays) and the last boundary's output bits after the replays."""
        B._TPAllReduceResNorm.reset()

        def run(keep):
            last = None
            for c in range(CALLS):
                outs = self.call(inst)
                if keep and c + 1 == CALLS:
                    last = outs
                else:
                    for o in outs:
                        o.deallocate(True)
            return last

        run(False)  # (compile, eager)
        ttnn.synchronize_device(self.mesh)
        tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        last = run(True)
        ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
        ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(ITERS):
            ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh)
        us = (time.perf_counter() - t0) / (ITERS * CALLS) * 1e6
        bits = [_bits(o) for o in last]
        ttnn.release_trace(self.mesh, tid)
        for o in last:
            o.deallocate(True)
        B._TPAllReduceResNorm.reset()
        return us, bits


def _same_devices(bits):
    return all(all(torch.equal(dev[0], d) for d in dev[1:]) for dev in bits)


def check_rows(mesh, rows):
    """Parts 1 and 2 for one row count; returns {(variant, config, mode): us} and the list of bit mismatches."""
    times, bad = {}, []
    variants = list(VARIANTS) if SHARE else []
    variants += [v for v in SWEEP_VARIANTS if v not in variants]
    for variant in variants:
        case = Case(mesh, rows, variant)
        # the default config (reference bits) and the diagnostic modes
        ref_inst = case.make({})
        ref = case.eager_pair(ref_inst)
        assert all(_same_devices(c) for c in ref), f"rows {rows} {variant}: devices differ"
        assert all(_diff(a, b) == 0 for a, b in zip(ref[0], ref[1])), f"rows {rows} {variant}: buffer 0 vs 1 differ"
        us, bits = case.traced(ref_inst)
        times[(variant, "default", "full")] = us
        n = sum(_diff(a, b) for a, b in zip(bits, ref[0]))
        if n:
            bad.append((rows, variant, "default traced", n))
        modes = ("noar", "aronly") if (SHARE and variant in VARIANTS) or variant in SWEEP_VARIANTS else ()
        ar_ref = None
        for mode in modes:
            inst = case.make({KEYS["diag"]: mode})
            if mode == "aronly":
                ar_ref = case.eager_pair(inst)[0][0]  # (the new residual = the all-reduce sum)
            times[(variant, "default", mode)], _ = case.traced(inst)
        if SHARE and variant in VARIANTS:
            f, na, ao = (times[(variant, "default", m)] for m in ("full", "noar", "aronly"))
            print(f"rows {rows:3d} {variant:6s}: full {f:6.2f} us  noar {na:6.2f}  aronly {ao:6.2f}  ->  AR ~{f - na:5.2f} "
                  f"({100 * (f - na) / f:3.0f}%), resnorm ~{f - ao:5.2f}")  # fmt: skip
        if variant not in SWEEP_VARIANTS:
            continue
        # the knob sweep
        sweep = os.environ.get("ARRN_TUNE_SWEEP", SWEEP)
        specs = [s for s in (RN_SWEEP if sweep == "rn" else sweep).split("|") if s]
        base = times[(variant, "default", "full")]
        base_ar = times[(variant, "default", "aronly")]
        base_na = times[(variant, "default", "noar")]
        print(
            f"rows {rows:3d} {variant}: default full {base:6.2f} us, noar {base_na:6.2f} us, aronly {base_ar:6.2f} us"
        )
        for spec in specs:
            env = parse(spec)
            try:
                inst = case.make(env)
            except AssertionError as e:
                print(f"rows {rows:3d} {spec:22s}: not applicable ({e})")
                continue
            got = case.eager_pair(inst)
            n = sum(_diff(a, b) for ca, cb in zip(got, ref) for a, b in zip(ca, cb))
            us, bits = case.traced(inst)
            n += sum(_diff(a, b) for a, b in zip(bits, ref[0]))
            ar_inst = case.make({**env, KEYS["diag"]: "aronly"})
            ar_got = case.eager_pair(ar_inst)[0][0]
            n_ar = _diff(ar_got, ar_ref)
            us_ar, _ = case.traced(ar_inst)
            times[(variant, spec, "full")], times[(variant, spec, "aronly")] = us, us_ar
            na = ""
            if any(k.startswith("rn_") for k in (kv.split("=")[0] for kv in spec.split(",") if kv)):
                # (resnorm-side knob: + the resnorm without fabric traffic; noar outputs are not deterministic: no bits)
                us_na, _ = case.traced(case.make({**env, KEYS["diag"]: "noar"}))
                times[(variant, spec, "noar")] = us_na
                na = f"  noar {us_na:6.2f} ({us_na - base_na:+6.2f})"
            tag = "bit-exact" if n == 0 and n_ar == 0 else f"BITS DIFFER ({n} outputs, {n_ar} AR sum entries)"
            if n or n_ar:
                bad.append((rows, variant, spec, n, n_ar))
            print(f"rows {rows:3d} {variant:6s} {spec:22s}: full {us:6.2f} us ({us - base:+6.2f}){na}  aronly {us_ar:6.2f} "
                  f"({us_ar - base_ar:+6.2f})  {tag}")  # fmt: skip
    if SHARE and all(v in VARIANTS for v in ROUND_MIX):
        rnd = sum(k * times[(v, "default", "full")] for v, k in ROUND_MIX.items())
        ar = sum(k * (times[(v, "default", "full")] - times[(v, "default", "noar")]) for v, k in ROUND_MIX.items())
        print(f"rows {rows:3d}: per lane round {sum(ROUND_MIX.values())} boundaries ~{rnd / 1000:.3f} ms, of which AR "
              f"~{ar / 1000:.3f} ms")  # fmt: skip
    return times, bad


def _open(ids=None):
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = FABRIC_PAYLOAD
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricReliabilityMode.STRICT_INIT, None,
                           ttnn.FabricTensixConfig.DISABLED, ttnn.FabricUDMMode.DISABLED, ttnn.FabricManagerMode.DEFAULT,
                           cfg)  # fmt: skip
    kw = dict(physical_device_ids=ids) if ids else {}
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=16384, trace_region_size=32 << 20,
                                 worker_l1_size=WORKER_L1_SIZE, **kw)  # fmt: skip


def _close(mesh):
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _ids():
    e = os.environ.get("DFLASH_ARRN_DEVICES")
    return [int(x) for x in e.split(",")] if e else None


@pytest.fixture(scope="module")
def mesh():
    m = _open(_ids())
    yield m
    _close(m)


@pytest.mark.parametrize("rows", ROWS)
def test_arrn_tune(mesh, rows):
    _, bad = check_rows(mesh, rows)
    assert not bad, f"configs that change bits: {bad}"


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--devices", default=None, help="comma-separated physical chip ids of a closed 4-chip ring")
    a = p.parse_args()
    m = _open([int(x) for x in a.devices.split(",")] if a.devices else _ids())
    bad_all = []
    try:
        for r in ROWS:
            bad_all += check_rows(m, r)[1]
    finally:
        _close(m)
    print("ALL BIT-EXACT" if not bad_all else f"BITS DIFFER: {bad_all}")
