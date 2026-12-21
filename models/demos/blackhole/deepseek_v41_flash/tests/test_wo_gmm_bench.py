# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One-chip microbench of P's attention wo_a programs at the served shapes (rf-pstep lane, rel11).

Cases (WB_CASES, default all): the rel7 dense TP layers' wo_a (G=1, x [1280 | 256, 4096] bfp8, w [512 zero rows + 4096, 1024]
bfp8, out bfp8) at the 5120 / 1024 call classes, and the 8-group sp32 layers' wo_a (G=8, x [160 | 32, 4096]) as a reference.
Arms per case:
  gmm_d<depth>   ttnn.bringup.grouped_matmul as served (one grid row a group, 11 x 10 grid cap, w_k0 = 512 on G=1, bw 4)
  stock<gx>      the path _out_wo takes when _tp_gmm_fit returns None: concat [zero head | x] + ttnn.matmul with the
                 mm_configs rule config on a gx x 10 grid (G=1 only; gx 11 = the release cap, 10 = A4's cap 100)
  extra arms from WB_EXTRA (python kwargs dicts for grouped_matmul, e.g. later variants)
Each arm: REPS calls captured in one trace, replayed REPLAYS times (host wall per call: min / median); outputs compared bit for
bit against gmm_d2 and against float64. Outputs: WB_OUT/wo_gmm_bench.json; the device profiler digest when profiled."""

import json
import os
import time

import pytest
import torch

import ttnn

OUT = os.environ.get("WB_OUT", "/out")
REPS = int(os.environ.get("WB_REPS", "20"))
REPLAYS = int(os.environ.get("WB_REPLAYS", "5"))
K0 = 512
# (name, G, M, K, N)
CASES = {
    "tp5120": (1, 1280, 4096, 1024),
    "tp1024": (1, 256, 4096, 1024),
    "sp5120": (8, 160, 4096, 1024),
    "sp1024": (8, 32, 4096, 1024),
}


def _ckc(md):
    return ttnn.init_device_compute_kernel_config(
        md.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _dev(t, md):
    return ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=md, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _host(t):
    return ttnn.to_torch(t).double()


def _time(md, fn):
    fn()
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(REPS):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.synchronize_device(md)
    ws = []
    for _ in range(REPLAYS):
        t = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
        ws.append((time.perf_counter() - t) * 1e6 / REPS)
    ttnn.release_trace(md, tid)
    if os.environ.get("TT_METAL_DEVICE_PROFILER") == "1":
        ttnn.ReadDeviceProfiler(md)
    ws.sort()
    return round(ws[0], 2), round(ws[len(ws) // 2], 2)


def _stock_cfg(M, K, N, gx):
    from models.demos.deepseek_v41_flash_d_p.tt import mm_configs

    pc = mm_configs.rule(M, K, N, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat8_b, True, ttnn.CoreCoord(gx, 10))
    assert pc is not None and pc[0] == "mm", pc
    return pc[1]


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384, "trace_region_size": 200_000_000}], indirect=True)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_wo_gmm_bench(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    ckc = _ckc(md)
    names = os.environ.get("WB_CASES", ",".join(CASES)).split(",")
    extra = json.loads(os.environ.get("WB_EXTRA", "{}"))  # arm name -> grouped_matmul kwargs
    gs = md.compute_with_storage_grid_size()
    res = dict(reps=REPS, replays=REPLAYS, grid=[gs.x, gs.y], cases={})
    path = os.path.join(OUT, "wo_gmm_bench.json")
    for name in names:
        G, M, K, N = CASES[name]
        k0 = K0 if G == 1 else 0
        g = torch.Generator().manual_seed(1000 + G * 7 + M)
        xt = torch.randn(1, G, M, K, generator=g)
        wt = torch.randn(1, G, k0 + K, N, generator=g) / K**0.5
        wt[:, :, :k0] = 0
        x, w = _dev(xt, md), _dev(wt, md)
        truth = _host(x) @ _host(w)[:, :, k0:]
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, G, M, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
        )
        grid = ttnn.CoreCoord(11, 10)
        arms = {}
        for d in (2, 4):
            arms[f"gmm_d{d}"] = dict(block_w=4, depth=d)
        arms.update(extra)
        rec = res["cases"][name] = dict(G=G, M=M, K=K, N=N, k0=k0, arms={})
        ref = None
        for arm, kw in arms.items():
            kw = dict(kw)
            mg = kw.pop("max_grid", None)
            mg = grid if mg is None else ttnn.CoreCoord(*mg)

            def fn(kw=kw, mg=mg):
                return ttnn.bringup.grouped_matmul(
                    x,
                    w,
                    dtype=ttnn.bfloat8_b,
                    compute_kernel_config=ckc,
                    output_tensor=out,
                    max_grid=mg,
                    w_k0=k0,
                    **kw,
                )

            try:
                tmin, tmed = _time(md, fn)
            except Exception as e:  # noqa: BLE001 (an arm that does not fit is a result)
                rec["arms"][arm] = dict(error=str(e)[:300])
                print(f"WB {name} {arm}: ERROR {str(e)[:200]}", flush=True)
                continue
            got = _host(out)
            if ref is None:
                ref = got.clone()
            d = (got - ref).abs()
            rel = float((got - truth).norm() / truth.norm())
            rec["arms"][arm] = dict(
                kw={k: v for k, v in kw.items()},
                us_min=tmin,
                us_med=tmed,
                rel_fp64=rel,
                equal_ref=bool(torch.equal(got, ref)),
                ndiff=int((d > 0).sum()),
                maxdiff=float(d.max()),
            )
            print(f"WB {name} {arm}: {tmin} / {tmed} us, rel {rel:.4e}, equal {torch.equal(got, ref)}", flush=True)
            json.dump(res, open(path, "w"), indent=1)
        if G == 1:
            zt = torch.zeros(1, 1, M, k0)
            zh = _dev(zt, md)
            # (concat takes no output tensor: the matmul reads one concat made here, the timed concat frees its own)
            xz = ttnn.concat([zh, x], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for gx in (11, 10):
                pc = _stock_cfg(M, k0 + K, N, gx)

                def cat():
                    ttnn.deallocate(ttnn.concat([zh, x], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG))

                def mm(pc=pc):
                    return ttnn.matmul(
                        xz,
                        w,
                        dtype=ttnn.bfloat8_b,
                        compute_kernel_config=ckc,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        program_config=pc,
                        optional_output_tensor=out,
                    )

                arm = f"stock{gx}"
                try:
                    cmin, cmed = _time(md, cat)
                    tmin, tmed = _time(md, mm)
                except Exception as e:  # noqa: BLE001
                    rec["arms"][arm] = dict(error=str(e)[:300])
                    print(f"WB {name} {arm}: ERROR {str(e)[:200]}", flush=True)
                    continue
                got = _host(out)
                ref = got.clone() if ref is None else ref
                d = (got - ref).abs()
                rel = float((got - truth).norm() / truth.norm())
                rec["arms"][arm] = dict(
                    cfg=str(pc),
                    concat_us_min=cmin,
                    concat_us_med=cmed,
                    us_min=tmin,
                    us_med=tmed,
                    rel_fp64=rel,
                    equal_ref=bool(torch.equal(got, ref)),
                    ndiff=int((d > 0).sum()),
                    maxdiff=float(d.max()),
                )
                print(
                    f"WB {name} {arm}: concat {cmin} + mm {tmin} us, rel {rel:.4e}, equal {torch.equal(got, ref)} "
                    f"({int((d > 0).sum())} of {d.numel()} differ, max {float(d.max()):.3e})",
                    flush=True,
                )
                json.dump(res, open(path, "w"), indent=1)
    print("WB_DONE", flush=True)
