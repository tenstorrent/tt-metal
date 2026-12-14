"""Task 1874 fixture driver for control (a): a multi-merge carried sum on one core.

Runs tt-project/t1874/fx_carried_stats.cpp through ttnn.generic_op, one arm per call, with the compute
kernel compiled with fp32_dest_acc_en off, and compares each stored state with the exact values (fp32
holds them) and with what bf16 keeps. No weights, no model; one chip.

Arms (FX1874_ARMS, "mode:expb" list): 0:0 bf16 state; 2:0 Float32 state, storage only; 1:0 Float32 state,
SFPU rescale inside the run-time fp32 bracket; 1:1 the same with the exp accumulation inside it too.
"""

import glob
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch

import ttnn

M, E = 4, 4
N_IN = 1 + M * (E + 1) + 1
N_OUT = M + 5
EXPS = [1.0, 2.0**-9, 2.0**-9, 2.0**-10]
FACS = [1.0, 0.5, 0.75, 0.625]
SCALES = [0.25, 0.5, 1.0, 2.0, 4.0, 2.0**-60, 0.0]
KERNEL = "tests/tt_metal/tt_metal/test_kernels/compute/fx1874_carried_stats.cpp"
READER = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_situ_glu.cpp"
WRITER = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp"
OUT = Path(os.environ.get("FX1874_OUT", "."))


def host_state():
    clocks = []
    for f in sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            clocks.append(int(Path(f).read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return {
        "load1": float(Path("/proc/loadavg").read_text().split()[0]),
        "aiclk": {"chips": len(clocks), "min": min(clocks, default=None), "max": max(clocks, default=None)},
    }


def scale_tile():
    r = torch.arange(32).view(32, 1)
    c = torch.arange(32).view(1, 32)
    return torch.tensor(SCALES, dtype=torch.float64)[(3 * r + c) % len(SCALES)]


def inputs():
    S = scale_tile()
    x = torch.zeros(N_IN, 32, 32, dtype=torch.float64)
    x[0] = 1.0 + (torch.arange(1024, dtype=torch.float64).view(32, 32) + 1.0) * 2.0**-12
    b = torch.zeros(N_IN, 32, 32, dtype=torch.float64)
    b[0] = 1.25 * S
    b[-1] = 1.25 * S
    p = 1
    for m in range(M):
        for e in range(E):
            b[p] = EXPS[e] * S
            p += 1
        b[p] = FACS[m]
        p += 1
    assert p == N_IN - 1
    b32 = b.to(torch.float32)
    assert torch.equal(b32.to(torch.bfloat16).to(torch.float32), b32), "an input is not exact in bf16"
    return x.to(torch.float32), b32, S


def expected(S):
    """Exact states in float64 (fp32 holds each), and the states a bf16 sum keeps."""
    exact, bf = [], []
    s = sum(EXPS)
    le, lb = 0.0, 0.0
    for m in range(M):
        le = (FACS[m] * le if m else 0.0) + s
        acc = 0.0
        for e in EXPS:
            acc = float(torch.tensor(acc + e, dtype=torch.float32).to(torch.bfloat16))
        lb = float(torch.tensor((FACS[m] * lb if m else 0.0) + acc, dtype=torch.float32).to(torch.bfloat16))
        exact.append(le)
        bf.append(lb)
    as32 = lambda v: (v * S).to(torch.float32)
    for v in exact:
        assert torch.equal(as32(v).to(torch.float64), v * S), "an exact state does not fit fp32"
    return [as32(v) for v in exact], [as32(v) for v in bf], exact, bf


def bits_equal(a, b):
    return int((a.contiguous().view(torch.int32) == b.contiguous().view(torch.int32)).sum())


def run_arm(device, mode, expb):
    x, b, S = inputs()
    ex32, bf32, ex, bf = expected(S)
    f32, bf16 = ttnn.DataType.FLOAT32, ttnn.DataType.BFLOAT16
    to_dev = lambda t, dt: ttnn.from_torch(
        t.reshape(1, 1, 32 * N_IN, 32),
        dtype=dt,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tx, tb = to_dev(x, f32), to_dev(b, bf16)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32 * N_OUT, 32]), f32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    state_fmt, state_page = (bf16, 2048) if mode == 0 else (f32, 4096)
    cb = lambda idx, fmt, page: ttnn.CBDescriptor(
        total_size=2 * page,
        core_ranges=core,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
    )
    cbs = [
        cb(0, f32, 4096),
        cb(1, bf16, 2048),
        cb(2, state_fmt, state_page),
        cb(3, state_fmt, state_page),
        cb(16, f32, 4096),
    ]
    cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    if mode == 1:
        for i in (0, 2, 3):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    rrt, wrt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rrt[0][0] = [tx.buffer_address(), tb.buffer_address(), N_IN, 0]
    wrt[0][0] = [out.buffer_address(), N_OUT, 0]
    rcta = ttnn.TensorAccessorArgs(tx).get_compile_time_args() + ttnn.TensorAccessorArgs(tb).get_compile_time_args()
    wcta = [16] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=READER,
            core_ranges=core,
            compile_time_args=rcta,
            runtime_args=rrt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=WRITER,
            core_ranges=core,
            compile_time_args=wcta,
            runtime_args=wrt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=core, compile_time_args=[mode, M, E, expb], runtime_args=[], config=cfg
        ),
    ]
    ttnn.generic_op([tx, tb, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    got = ttnn.to_torch(out).to(torch.float32).reshape(N_OUT, 32, 32)

    S32 = S.to(torch.float32)
    probe = (0, 2)  # an element with scale 1.0
    row = {
        "mode": mode,
        "expb": expb,
        "elements": 1024,
        "non_finite": int((~torch.isfinite(got)).sum()),
        "pre_copy_ok": bits_equal(got[0], 1.25 * S32),
        "pre_add_ok": bits_equal(got[1], 2.5 * S32),
        "post_copy_ok": bits_equal(got[-2], 1.25 * S32),
        "post_add_ok": bits_equal(got[-1], 2.5 * S32),
        "round_trip": {
            "fp32_exact": bits_equal(got[2], x[0]),
            "bf16_nearest": bits_equal(got[2], x[0].to(torch.bfloat16).to(torch.float32)),
            "bf16_truncated": bits_equal(got[2], (x[0].view(torch.int32) & ~0xFFFF).view(torch.float32)),
            "probe": float(got[2][probe]),
            "probe_in": float(x[0][probe]),
        },
        "states": [],
    }
    for m in range(M):
        g = got[3 + m]
        nz = ex32[m] != 0
        rel = ((g.to(torch.float64) - ex32[m].to(torch.float64)).abs()[nz] / ex32[m].to(torch.float64)[nz]).max()
        row["states"].append(
            {
                "merge": m,
                "exact": ex[m],
                "bf16_model": bf[m],
                "eq_exact": bits_equal(g, ex32[m]),
                "eq_bf16_model": bits_equal(g, bf32[m]),
                "max_rel_err": float(rel),
                "probe": float(g[probe]),
            }
        )
    for t in (tx, tb, out):
        ttnn.deallocate(t)
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve()
    kpath = Path(os.environ.get("TT_METAL_KERNEL_PATH", ".")) / KERNEL
    receipt = {
        "driver_sha256": hashlib.sha256(here.read_bytes()).hexdigest(),
        "kernel_sha256": hashlib.sha256(kpath.read_bytes()).hexdigest() if kpath.exists() else None,
        "build": os.environ.get("TT_METAL_HOME"),
        "tree": os.environ.get("TT_METAL_KERNEL_PATH"),
        "op_timeout_s": os.environ.get("TT_METAL_OPERATION_TIMEOUT_SECONDS"),
        "start": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "host": host_state(),
        "rows": [],
    }
    arms = [tuple(int(v) for v in a.split(":")) for a in os.environ.get("FX1874_ARMS", "0:0,2:0,1:0,1:1").split(",")]
    res = OUT / os.environ.get("FX1874_NAME", "fx-rows.json")

    def stop(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    rc = 0
    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        for mode, expb in arms:
            t0 = time.time()
            try:
                row = run_arm(device, mode, expb)
            except KeyboardInterrupt as e:
                row = {"mode": mode, "expb": expb, "stopped": str(e)}
                rc = 7
            except Exception as e:  # a compile error or a device timeout is the arm's result
                row = {"mode": mode, "expb": expb, "failed": f"{type(e).__name__}: {str(e)[-2500:]}"}
            row["wall_s"] = round(time.time() - t0, 1)
            receipt["rows"].append(row)
            res.write_text(json.dumps(receipt, indent=1))
            print("FXROW " + json.dumps(row), flush=True)
            if "failed" in row or "stopped" in row:
                break  # nothing more on a device whose last program failed
    finally:
        receipt["end_host"] = host_state()
        res.write_text(json.dumps(receipt, indent=1))
        ttnn.close_mesh_device(device)
    return rc


if __name__ == "__main__":
    sys.exit(main())
