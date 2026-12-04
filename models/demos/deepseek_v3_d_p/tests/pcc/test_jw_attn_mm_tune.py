# jw: device-time sweep of program configs for the V4.1 prefill attention linears (per chip: S_l = 512 tokens,
# TP4 shards), default ttnn.linear vs MatmulMultiCoreReuseMultiCast configs. Needs TT_METAL_DEVICE_PROFILER=1.
import itertools
import json
import math
import os

import pytest
import torch
import ttnn
from loguru import logger

KER = "DEVICE KERNEL DURATION [ns]"
# (name, batch, M, K, N): batch > 1 = the grouped wo_a (per-group weights)
SHAPES = [
    ("wq_a", 1, 512, 1280, 1280),
    ("wq_b", 1, 512, 1280, 8192),
    ("wkv", 1, 512, 1280, 512),
    ("wo_a", 2, 512, 4096, 1024),
    ("wo_b", 1, 512, 2048, 5120),
]
ITERS = 5
if os.environ.get("JW_MM_SHAPES"):
    SHAPES = [tuple(x) for x in json.loads(os.environ["JW_MM_SHAPES"])]


def _dev_ns(device, n):
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    data = ttnn.get_latest_programs_perf_data()
    progs = []
    for chip, plist in data.items():
        for p in plist:
            r = p.program_analyses_results.get(KER)
            if r is not None:
                progs.append((int(p.program_execution_uid.runtime_id), int(r.duration), int(p.core_count)))
    progs.sort()
    last = progs[-n:]
    if not last:
        return None, None
    durs = sorted(d for _, d, _ in last)
    return durs[len(durs) // 2], last[-1][2]


def _divs(n, cap):
    return [d for d in range(1, min(n, cap) + 1) if n % d == 0]


def _configs(M, K, N, grid):
    gx, gy = grid
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    seen = set()
    for gyy in range(1, gy + 1):
        for gxx in range(1, gx + 1):
            if Mt % gyy or Nt % gxx:
                continue
            pM, pN = Mt // gyy, Nt // gxx
            if gxx * gyy < 16:
                continue
            for ibw in _divs(Kt, 16):
                for sh in _divs(pM, 8):
                    for sw in _divs(pN, 8):
                        if sh * sw > 8 or (sh * sw < 4 and sh * sw != pM * pN):
                            continue
                        key = (gxx, gyy, ibw, sh, sw)
                        if key in seen:
                            continue
                        seen.add(key)
                        yield key, ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                            compute_with_storage_grid_size=ttnn.CoreCoord(gxx, gyy),
                            in0_block_w=ibw,
                            out_subblock_h=sh,
                            out_subblock_w=sw,
                            per_core_M=pM,
                            per_core_N=pN,
                            transpose_mcast=False,
                            fused_activation=None,
                            fuse_batch=False,
                        )


@pytest.mark.parametrize("shape", SHAPES, ids=[x[0] for x in SHAPES])
def test_jw_attn_mm_tune(device, shape):
    name, B, M, K, N = shape
    torch.manual_seed(0)
    a = ttnn.from_torch(torch.randn(1, B, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w = ttnn.from_torch(torch.randn(1, B, K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if B == 1:
        w = ttnn.reshape(w, [K, N])
    hifi2 = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                   math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True)
    grid = device.compute_with_storage_grid_size()
    ref = ttnn.to_torch(ttnn.linear(a, w, memory_config=ttnn.DRAM_MEMORY_CONFIG)).float()
    _dev_ns(device, 1)
    for _ in range(ITERS):
        ttnn.deallocate(ttnn.linear(a, w, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    base, base_cores = _dev_ns(device, ITERS)
    res = []
    for key, pc in _configs(M, K, N, (grid.x, grid.y)):
        try:
            o = ttnn.linear(a, w, program_config=pc, compute_kernel_config=hifi2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ok = torch.allclose(ttnn.to_torch(o).float(), ref, rtol=0.05, atol=0.05 * ref.abs().max().item())
            ttnn.deallocate(o)
            _dev_ns(device, 1)
            for _ in range(ITERS):
                ttnn.deallocate(ttnn.linear(a, w, program_config=pc, compute_kernel_config=hifi2,
                                            memory_config=ttnn.DRAM_MEMORY_CONFIG))
            ns, cores = _dev_ns(device, ITERS)
            res.append((ns, key, cores, ok))
        except Exception as e:  # noqa: BLE001
            res.append((None, key, None, repr(e)[:80]))
    good = sorted([r for r in res if r[0] is not None and r[3] is True])
    logger.info(f"JWMM {name} B{B} M{M} K{K} N{N}: default {base/1e3:.1f} us ({base_cores} cores); "
                f"{len(good)}/{len(res)} configs ok")
    for ns, key, cores, ok in good[:5]:
        logger.info(f"JWMM {name}   {ns/1e3:7.1f} us cores {cores} grid {key[0]}x{key[1]} in0_bw {key[2]} sub {key[3]}x{key[4]}")
    with open(os.environ.get("JW_MM_OUT", "/tmp/jw_mm_tune.jsonl"), "a") as f:
        f.write(json.dumps(dict(name=name, B=B, M=M, K=K, N=N, default_us=base / 1e3, default_cores=base_cores,
                                best=[dict(us=ns / 1e3, cfg=list(key), cores=c) for ns, key, c, _ in good[:5]])) + "\n")
