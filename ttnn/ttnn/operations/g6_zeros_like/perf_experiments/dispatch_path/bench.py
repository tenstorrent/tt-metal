# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""dispatch_path stage 2: the op's real call path (memo hit) with its cached program swapped for a variant.

Per case and variant: correctness (into a NaN/one-filled optional_tensor and into a new output: every element's
bits are 0), then host clocks like the operator bench (pipelined = 11 calls + 1 synchronize, / 11; call_to_done =
1 call + synchronize), medians over REPS reps, variants interleaved and their order alternated per rep.
Lines: 'DPB <case> <variant> <clock> <us>'. Env: DP_CASES (comma list), DP_VARIANTS, DP_REPS.
"""

import dataclasses
import importlib
import importlib.util
import os
import statistics
import time
from pathlib import Path

import ttnn

M = importlib.import_module("ttnn.operations.g6_zeros_like.g6_zeros_like")
_spec = importlib.util.spec_from_file_location("dp_programs", Path(__file__).parent / "programs.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def _hs8(shape):
    return ttnn.create_sharded_memory_config(
        shape, core_grid=ttnn.CoreGrid(y=1, x=8), strategy=ttnn.ShardStrategy.HEIGHT
    )


L1I = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG
# id -> (shape, input dtype, layout, memory config, kwargs, into optional_tensor?)
CASES = {
    "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, DRAM, {}, False),
    "rm_bf16_opt": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, DRAM, {}, True),
    "L2": ((5, 1, 32, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, DRAM, {}, False),
    "L0": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, DRAM, {}, False),
    "L1": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, DRAM, {}, True),
    # domain sweep
    "u16": ((1, 1, 32, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM, {"dtype": ttnn.uint16}, False),
    "bf4b": ((64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM, {"dtype": ttnn.bfloat4_b}, False),
    "rm_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, DRAM, {}, False),
    "l1i_bf16": ((1, 1, 256, 512), ttnn.bfloat16, ttnn.TILE_LAYOUT, L1I, {}, False),
    "hs_l1_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, _hs8, {}, False),
    "big_bf16": ((8, 1, 1024, 1024), ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM, {}, False),
}
VARIANTS = ["base", "common_table", "ct_table", "ct_memo", "ct_mpd_memo"]
REPS = int(os.environ.get("DP_REPS", "7"))


def _bits_zero(t):
    import torch

    v = ttnn.to_torch(t)
    if v.dtype in (torch.float32, torch.int32, torch.uint32):
        return bool((v.contiguous().view(torch.int32) == 0).all())
    if v.dtype in (torch.bfloat16, torch.int16, torch.uint16, torch.float16):
        return bool((v.contiguous().view(torch.int16) == 0).all())
    return bool((v == 0).all())


def _filled(shape, dtype, layout, mem, dev):
    import torch

    fill = float("nan") if dtype in (ttnn.float32, ttnn.bfloat16) else 1.0
    return ttnn.from_torch(torch.full(shape, fill), dtype=dtype, layout=layout, device=dev, memory_config=mem)


def _clocks(fn, dev):
    t0 = time.perf_counter()
    for _ in range(11):
        out = fn()
    ttnn.synchronize_device(dev)
    pipelined = (time.perf_counter() - t0) / 11 * 1e6
    del out
    done = []
    for _ in range(11):
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(dev)
        done.append((time.perf_counter() - t0) * 1e6)
    return pipelined, statistics.median(done)


def run(dev):
    import torch

    wanted = [c for c in os.environ.get("DP_CASES", "").split(",") if c] or list(CASES)
    variants = [v for v in os.environ.get("DP_VARIANTS", "").split(",") if v] or VARIANTS
    for case in wanted:
        shape, dt, lay, mem, kw, opt = CASES[case]
        mem = mem(shape) if callable(mem) else mem
        x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=mem)
        out_dt = kw.get("dtype", dt)
        M._call_cache.clear()
        first = M.g6_zeros_like(x, **kw)  # populates the memo with the op's own program
        ttnn.synchronize_device(dev)
        (key,) = M._call_cache
        (entry_spec, call0) = M._call_cache[key][0]
        programs = {v: (call0.program if v == "base" else P.make(first, v)) for v in variants}
        calls = {v: dataclasses.replace(call0, program=programs[v]) for v in variants}
        target = _filled(shape, out_dt, lay, mem, dev) if opt else None
        okw = dict(kw, optional_tensor=target) if opt else kw
        print(
            f"DPB === {case} cores={getattr(programs.get('common_table') or programs.get('ct_table'), 'num_cores', '?')}",
            flush=True,
        )

        def use(v):
            M._call_cache[key] = [(entry_spec, calls[v])]

        # correctness
        for v in variants:
            use(v)
            tgt = _filled(shape, out_dt, lay, mem, dev)
            r = M.g6_zeros_like(x, optional_tensor=tgt, **kw)
            ok_opt = r.buffer_address() == tgt.buffer_address() and _bits_zero(r)
            ok_new = _bits_zero(M.g6_zeros_like(x, **kw))
            print(f"DPB {case} {v} correct optional={ok_opt} new={ok_new}", flush=True)
            assert ok_opt and ok_new, (case, v)

        # host clocks
        outd = ttnn.allocate_tensor_on_device(call0.spec, dev)
        res = {v: {"dispatch": [], "pipelined": [], "call_to_done": []} for v in variants}
        for v in variants:  # warm
            use(v)
            for _ in range(5):
                M.g6_zeros_like(x, **okw)
                ttnn.generic_op([outd], programs[v].descriptor_for(outd))
        ttnn.synchronize_device(dev)
        for rep in range(REPS):
            order = variants if rep % 2 == 0 else variants[::-1]
            for v in order:
                use(v)
                prog = programs[v]
                pd_pipe, _ = _clocks(lambda: ttnn.generic_op([outd], prog.descriptor_for(outd)), dev)
                res[v]["dispatch"].append(pd_pipe)
                p, d = _clocks(lambda: M.g6_zeros_like(x, **okw), dev)
                res[v]["pipelined"].append(p)
                res[v]["call_to_done"].append(d)
        for v in variants:
            r = {k: statistics.median(vals) for k, vals in res[v].items()}
            print(
                f"DPB {case:12s} {v:13s} dispatch_pipelined={r['dispatch']:6.1f} full_pipelined={r['pipelined']:6.1f} "
                f"full_call_to_done={r['call_to_done']:6.1f}",
                flush=True,
            )
        use("base")
