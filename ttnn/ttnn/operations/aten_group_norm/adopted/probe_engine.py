# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Adoption probe (Phase 0, 2026-12-04): the adopted engine (aten_group_norm_engine.gen_group_norm, native API, packed
weight / bias) on the channels-last form, against torch's native_group_norm in float64 rounded once to the dtype.
Prints error statistics per case (bf16: exact share, ULP counts, abs error, torch-tt's own check; float32: relative
error), with NaN or zero tile padding; `perf` mode prints the engine's device kernel time (real-time profiler) on the
SDXL shapes, and stock ttnn.permute NCHW <-> NHWC for reference. The numbers in op_requirements.md come from here.

usage (from the clone root, one chip through the chip tool):
    python3 $CHIP_TOOL run <chip> --runtime metal -- python_env/bin/python \
        ttnn/ttnn/operations/aten_group_norm/adopted/probe_engine.py [case ...]
    ... probe_engine.py perf unet_128_320:engine_aff vae_1024_128:engine_aff unet_128_320:permute_nchw_nhwc ...
"""

import math
import sys

import ttnn

from ttnn.operations.aten_group_norm import aten_group_norm_engine as E


def torch_dtype(dtype):
    """The torch dtype of a ttnn dtype (torch is imported where it is used: ttnn has no global torch import)."""
    import torch

    return {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}[dtype]


def cfg():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
        dst_full_sync_en=False,
    )


def ulp_bf16(v):
    """ULP of bfloat16 value(s) v (float64 tensor)."""
    import torch

    a = v.abs().clamp(min=2.0**-126)
    e = torch.floor(torch.log2(a))
    return torch.pow(2.0, e - 7)


def ulp_f32(v):
    import torch

    a = v.abs().clamp(min=2.0**-126)
    e = torch.floor(torch.log2(a))
    return torch.pow(2.0, e - 23)


CASES = {
    # name: (logical shape, G, eps, dtype, affine, values, pad)
    "unet32_bf16_none": ((2, 320, 32, 32), 32, 1e-5, ttnn.bfloat16, False, "randn", "nan"),
    "unet32_bf16_aff": ((2, 320, 32, 32), 32, 1e-5, ttnn.bfloat16, True, "randn", "nan"),
    "unet32_f32_none": ((2, 320, 32, 32), 32, 1e-5, ttnn.float32, False, "randn", "nan"),
    "unet32_f32_aff": ((2, 320, 32, 32), 32, 1e-5, ttnn.float32, True, "randn", "nan"),
    "odd_bf16_none_nan": ((2, 48, 9, 9), 4, 1e-5, ttnn.bfloat16, False, "randn", "nan"),
    "odd_bf16_none_zero": ((2, 48, 9, 9), 4, 1e-5, ttnn.bfloat16, False, "randn", "zero"),
    "hodd_bf16_none_nan": ((1, 64, 10, 10), 8, 1e-5, ttnn.bfloat16, False, "randn", "nan"),
    "hodd_bf16_none_zero": ((1, 64, 10, 10), 8, 1e-5, ttnn.bfloat16, False, "randn", "zero"),
    "codd_bf16_none_nan": ((2, 40, 8, 8), 5, 1e-5, ttnn.bfloat16, False, "randn", "nan"),
    "vae128_bf16_aff": ((1, 512, 128, 128), 32, 1e-6, ttnn.bfloat16, True, "randn", "nan"),
    "unet32_bf16_offset": ((2, 320, 32, 32), 32, 1e-5, ttnn.bfloat16, False, "offset", "nan"),
    "unet32_bf16_offset_aff": ((2, 320, 32, 32), 32, 1e-5, ttnn.bfloat16, True, "offset", "nan"),
    "unet32_bf16_const": ((2, 320, 32, 32), 32, 1e-5, ttnn.bfloat16, True, "const", "nan"),
    "g1_bf16_none": ((2, 64, 32, 32), 1, 1e-5, ttnn.bfloat16, False, "randn", "nan"),
    "gC_bf16_none": ((2, 64, 32, 32), 64, 1e-5, ttnn.bfloat16, False, "randn", "nan"),
    "unet128_bf16_aff": ((2, 320, 128, 128), 32, 1e-5, ttnn.bfloat16, True, "randn", "nan"),
}


def make(shape, dtype, values, seed=0):
    import torch

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float64)
    if values == "randn":
        x = 2 * x + 0.5
    elif values == "offset":
        x = 40 + 2 * x
    elif values == "const":
        x = 2 * x + 0.5
        x[0, :10] = 2.5  # group 0 of sample 0 constant
    C = shape[1]
    w = torch.randn(C, generator=g, dtype=torch.float64)
    b = torch.randn(C, generator=g, dtype=torch.float64)
    return x.to(torch_dtype(dtype)), w.to(torch_dtype(dtype)), b.to(torch_dtype(dtype))


def to_cl(t):
    N, C = t.shape[:2]
    hw = math.prod(t.shape[2:])
    return t.reshape(N, C, hw).permute(0, 2, 1).reshape(N, 1, hw, C).contiguous()


def run(dev, name):
    import torch

    shape, G, eps, dtype, affine, values, pad = CASES[name]
    N, C = shape[:2]
    HW = math.prod(shape[2:])
    x, w, b = make(shape, dtype, values)
    if not affine:
        w = b = None
    ref, mean, rstd = torch.native_group_norm(
        x.double(), None if w is None else w.double(), None if b is None else b.double(), N, C, HW, G, eps
    )
    # term magnitude: |(x - m) * rstd * w| + |b|
    xn = ((x.double().reshape(N, G, -1) - mean.reshape(N, G, 1)) * rstd.reshape(N, G, 1)).reshape(N, C, HW)
    ww = (w.double() if w is not None else torch.ones(C, dtype=torch.float64)).reshape(1, C, 1)
    bb = (b.double() if b is not None else torch.zeros(C, dtype=torch.float64)).reshape(1, C, 1)
    terms = (xn * ww).abs() + bb.abs()
    e = to_cl(ref.to(torch_dtype(dtype)).double().reshape(N, C, HW)).reshape(-1)
    terms = to_cl(terms).reshape(-1)
    xc = to_cl(x)
    kw = {}
    if pad == "nan":
        kw = dict(pad_value=float("nan"), preserve_nan_values=True)
    tx = ttnn.from_torch(
        xc, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw
    )
    tw = tb = None
    if affine:

        def pack(v):
            p = ttnn.create_group_norm_weight_bias_rm(v.float(), C, 1)
            return ttnn.from_torch(
                p.to(torch_dtype(dtype)),
                dtype=dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        tw, tb = pack(w), pack(b)
    out = E.gen_group_norm(
        tx,
        num_groups=G,
        epsilon=eps,
        weight=tw,
        bias=tb,
        core_grid=ttnn.CoreGrid(x=1, y=1),
        inplace=False,
        output_layout=ttnn.TILE_LAYOUT,
        compute_kernel_config=cfg(),
    )
    a = ttnn.to_torch(out).double().reshape(-1)
    padded = out.cpu().to_torch_with_padded_shape()
    inside = torch.zeros(padded.shape, dtype=torch.bool)
    inside[tuple(slice(0, d) for d in xc.shape)] = True
    padv = padded[~inside]
    pad_nonzero = int((padv != 0).sum()) if padv.numel() else 0
    err = (a - e).abs()
    finite = torch.isfinite(a)
    ac, ec = a - a.mean(), e - e.mean()
    pcc = float((ac * ec).sum() / (ac.norm() * ec.norm()))
    relrms = float((a - e).pow(2).mean().sqrt() / e.std())
    msg = (
        f"{name}: shape={tuple(xc.shape)} G={G} nonfinite={int((~finite).sum())} pad_nonzero={pad_nonzero}/{padv.numel()}"
        f" pcc={pcc:.7f} relrms={relrms:.5f} max_abs={float(err.max()):.3e} p999_abs={float(torch.quantile(err[:1000000].float(), 0.999)):.3e}"
    )
    if dtype == ttnn.bfloat16:
        u = err / ulp_bf16(e)
        exact = float((err == 0).double().mean())
        msg += (
            f" exact={exact:.4f} >1ulp={int((u > 1).sum())} >2ulp={int((u > 2).sum())} maxulp={float(u.max()):.2f}"
            f" max_err/terms={float((err / terms).max()):.3e} p999_err/terms={float(torch.quantile((err / terms)[:1000000].float(), 0.999)):.3e}"
        )
        # torch-tt check: rtol 1.6e-2 atol 1e-5
        ttfail = int((err > 1e-5 + 1.6e-2 * e.abs()).sum())
        msg += f" torchtt_fail={ttfail}/{e.numel()}"
    else:
        rel = err / e.abs().clamp(min=1e-30)
        msg += (
            f" max_rel={float(rel.max()):.3e} p999_rel={float(torch.quantile(rel[:1000000].float(), 0.999)):.3e}"
            f" max_err/terms={float((err / terms).max()):.3e} maxulp32={float((err / ulp_f32(e)).max()):.1f}"
        )
        ttfail = int((err > 1e-5 + 1.3e-6 * e.abs()).sum())
        msg += f" torchtt_fail={ttfail}/{e.numel()}"
    print("PROBE", msg, flush=True)


def main():
    names = sys.argv[1:] or list(CASES)
    dev = ttnn.open_device(device_id=0)
    try:
        for n in names:
            try:
                run(dev, n)
            except Exception as ex:  # noqa: BLE001
                print("PROBE", n, "ERROR", type(ex).__name__, str(ex).replace("\n", " | ")[:600], flush=True)
    finally:
        ttnn.close_device(dev)


# ---------------- timing (device kernel time via the real-time profiler) ----------------
PERF = {
    # name: (logical shape, G, eps)
    "unet_128_320": ((2, 320, 128, 128), 32, 1e-5),
    "unet_64_640": ((2, 640, 64, 64), 32, 1e-5),
    "unet_32_1280": ((2, 1280, 32, 32), 32, 1e-5),
    "unet_64_960": ((2, 960, 64, 64), 32, 1e-5),
    "vae_128_512": ((1, 512, 128, 128), 32, 1e-6),
    "vae_256_512": ((1, 512, 256, 256), 32, 1e-6),
    "vae_512_256": ((1, 256, 512, 512), 32, 1e-6),
    "vae_1024_128": ((1, 128, 1024, 1024), 32, 1e-6),
}


class RT:
    def __init__(self):
        self.records = []
        self.handle = None

    def __enter__(self):
        import ttnn as _t

        self.active = _t.device.IsProgramRealtimeProfilerActive()

        def cb(batch):
            for r in batch.records:
                self.records.append(
                    ((r.end_timestamp - r.start_timestamp) / r.frequency, int(r.core_count), int(r.runtime_id))
                )

        self.handle = _t.device.RegisterProgramRealtimeProfilerCallback(cb)
        return self

    def __exit__(self, *a):
        import ttnn as _t

        _t.device.UnregisterProgramRealtimeProfilerCallback(self.handle)


def timeit(dev, fn, reps=5):
    import time

    out = fn()  # compile + first run
    ttnn.synchronize_device(dev)
    ttnn.deallocate(out if not isinstance(out, tuple) else out[0])
    with RT() as rt:
        for _ in range(reps):
            o = fn()
            ttnn.synchronize_device(dev)
            ttnn.deallocate(o if not isinstance(o, tuple) else o[0])
        time.sleep(0.2)
        ttnn.synchronize_device(dev)
        time.sleep(0.2)
    d = sorted(r[0] for r in rt.records)
    return d, [r[1] for r in rt.records], rt.active


def perf(dev, name, mode):
    import torch

    shape, G, eps = PERF[name]
    N, C = shape[:2]
    HW = math.prod(shape[2:])
    g = torch.Generator().manual_seed(0)
    if mode in ("engine_aff", "engine_none"):
        xc = (torch.randn((N, 1, HW, C), generator=g) * 2 + 0.5).to(torch.bfloat16)
        tx = ttnn.from_torch(
            xc, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        tw = tb = None
        if mode == "engine_aff":

            def pack(v):
                p = ttnn.create_group_norm_weight_bias_rm(v.float(), C, 1)
                return ttnn.from_torch(
                    p.to(torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

            tw, tb = pack(torch.randn(C, generator=g)), pack(torch.randn(C, generator=g))
        fn = lambda: E.gen_group_norm(
            tx,
            num_groups=G,
            epsilon=eps,
            weight=tw,
            bias=tb,  # noqa: E731
            core_grid=ttnn.CoreGrid(x=1, y=1),
            inplace=False,
            output_layout=ttnn.TILE_LAYOUT,
            compute_kernel_config=cfg(),
        )
    elif mode == "permute_nchw_nhwc":
        x = (torch.randn(shape, generator=g) * 2 + 0.5).to(torch.bfloat16)
        tx = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        fn = lambda: ttnn.permute(tx, (0, 2, 3, 1))  # noqa: E731
    elif mode == "permute_nhwc_nchw":
        xc = (torch.randn((N, shape[2], shape[3], C), generator=g) * 2 + 0.5).to(torch.bfloat16)
        tx = ttnn.from_torch(
            xc, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        fn = lambda: ttnn.permute(tx, (0, 3, 1, 2))  # noqa: E731
    else:
        raise ValueError(mode)
    d, cores, active = timeit(dev, fn)
    med = d[len(d) // 2] / 1000 if d else float("nan")
    print(
        f"PERF {name} {mode} median_us={med:.1f} all_us={[round(v / 1000, 1) for v in d]} cores={sorted(set(cores))} "
        f"rt_active={active}",
        flush=True,
    )


def perf_main(args):
    dev = ttnn.open_device(device_id=0)
    try:
        for spec in args:
            name, mode = spec.split(":")
            try:
                perf(dev, name, mode)
            except Exception as ex:  # noqa: BLE001
                print("PERF", name, mode, "ERROR", type(ex).__name__, str(ex).replace("\n", " | ")[:600], flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "perf":
        perf_main(sys.argv[2:])
    else:
        main()
