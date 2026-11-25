"""b54 (hy4opt2): device-profiler timing of the prefill iHC programs on a 1x8 slot. Env: HY4_B49_MERGE / HY4_B54_* variant flags, NIT (default 5).
Run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1; per-program kernel durations are in generated/profiler/.logs/cpp_device_perf_report.csv (parse with b54_kparse.py)."""
import json
import os

import torch

import ttnn
from models.demos.blackhole.hy4_preview.tests.dm_block import close_row, open_row
from models.demos.blackhole.hy4_preview.tt.hy4_chain import Hy4IHCGen
from models.demos.blackhole.hy4_preview.tt.hy4_common import upload
from models.demos.blackhole.hy4_preview.tt.hy4_ihc_pf import Hy4IHCPF

N, D = 512, 6144


def main():
    full, md = open_row()
    try:
        g = torch.Generator().manual_seed(1)
        fn8 = torch.randn(8, 4 * D, generator=g) * 0.02
        base8 = torch.randn(8, generator=g) * 0.3
        wn = (1.0 + 0.2 * torch.randn(D, generator=g)).bfloat16().float()
        ihc = Hy4IHCGen(md, fn8, base8, torch.tensor([0.7, 0.4]), 1e-6, 1e-6)
        pf = Hy4IHCPF(md, ihc.w, base8, torch.tensor([0.7, 0.4]), wn, 1e-6, 1e-6)
        x = upload(md, torch.randn(1, 4, N, D, generator=g) * 2.0, ttnn.float32)
        y = upload(md, torch.randn(1, 1, N, D, generator=g) * 0.5, ttnn.bfloat16)
        h, st = pf.pre(x)
        o = pf.expand(x, y, st)
        ttnn.synchronize_device(md)
        ttnn.ReadDeviceProfiler(md)
        if os.environ.get("HOSTT") == "1":
            import time

            for nm, fn in (("pre", lambda: pf.pre(x)), ("expand", lambda: pf.expand(x, y, st))):
                ts = []
                for _ in range(20):
                    t0 = time.perf_counter()
                    fn()
                    ts.append(time.perf_counter() - t0)
                    ttnn.synchronize_device(md)
                print(
                    "RES " + json.dumps(dict(event="host_ms", op=nm, median=round(sorted(ts)[10] * 1e3, 3))), flush=True
                )
        for _ in range(int(os.environ.get("NIT", "5"))):
            h, st = pf.pre(x)
            o = pf.expand(x, y, st)
        ttnn.synchronize_device(md)
        ttnn.ReadDeviceProfiler(md)
        import hashlib

        md5 = lambda t: hashlib.md5(ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().numpy().tobytes()).hexdigest()[
            :12
        ]
        print("RES " + json.dumps(dict(event="done", h=md5(h), st=md5(st), x_out=md5(o))), flush=True)
    finally:
        close_row(full, md)


if __name__ == "__main__":
    main()
