# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""M4a unit test: tt/spec_mtp.MtpFuseDev (the MTP input fusion on device) on the GR stream of a B-row layer-40 +
MTP-head DecodeStack (the L1 the stack holds is live: the ttnn ops' CBs must fit beside it).
  1. save: rows(r) == GrStream.get (bf16 gather: relative error <= 2^-8)
  2. fuse: r == spec_mtp.mtp_stream_in(h, e) on the host (PCC; bf16 matmuls)
  3. the stack's programs still run after the ttnn ops; traced save/fuse replays == eager; replay time
    python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_mtp_fuse_dev [--B 3]
"""

import argparse
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tt import spec_mtp as SM
from models.autoports.qwen_qwen4_35b_a3b.tt.decode import DecodeStack
from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import MTP_LAYER, DeviceState
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache import default_dir


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--min-pcc", type=float, default=0.999)
    a = ap.parse_args()
    B = a.B
    torch.manual_seed(0)
    hw = SM.MtpHeadWeights.load(Checkpoint())
    mesh = open_mesh("torus", trace_region_size=64 << 20)
    ok = True
    try:
        cache_dir = default_dir("v1")
        st = DeviceState(mesh, B=B, max_ctx=4096, layers=[MTP_LAYER], cache_dir=cache_dir)
        ds = DecodeStack(mesh, B, st, cache_dir=cache_dir, layers=[MTP_LAYER], tiny=True, head=True,
                         head_dir=SM.head_dir())  # fmt: skip
        F = SM.MtpFuseDev(mesh, ds.stream, hw)
        print(f"[m4a] B={B} R={F.R} n16={F.n16}", flush=True)
        h0 = torch.randn(B, 8192) * 3
        e0 = torch.randn(B, 2048) * 0.05
        ref = SM.mtp_stream_in(hw, e0, h0, 4, 1e-6)

        def check(tag):
            nonlocal ok
            ds.stream.set(h0)
            F.replay("save") if tag == "trace" else F.save("h")
            got = ttnn.to_torch(ttnn.get_device_tensors(F.buf["h"])[0]).float().reshape(-1, 8192)[:B]
            d = float(((got - h0).abs() / h0.abs().clamp_min(1e-3)).max())  # bf16 gather: relative <= 2^-8
            ds.stream.set(e0.repeat(1, 4))
            F.replay("fuse") if tag == "trace" else F.fuse("h")
            out = ds.stream.get(0)[:B].float()
            p = pcc(out, ref)
            ok &= d <= 2**-8 and p >= a.min_pcc and bool(torch.isfinite(out).all())
            print(f"[m4a] {tag}: save max rel err {d:.3g}; fuse pcc {p:.6f} (max|ref| {float(ref.abs().max()):.3g})",
                  flush=True)  # fmt: skip

        check("eager")
        # the stack's own programs after the ttnn ops (CB / L1 coexistence), then again the fusion
        st.decode.set(torch.zeros(32, 16, dtype=torch.int64))
        ds.run()
        ttnn.synchronize_device(mesh)
        print("[m4a] stack programs ran after the ttnn ops", flush=True)
        F.capture("save", lambda: F.save("h"))
        F.capture("fuse", lambda: F.fuse("h"))
        check("trace")
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(50):
            F.replay("save")
            F.replay("fuse")
        ttnn.synchronize_device(mesh)
        print(f"[m4a] traced save + fuse: {(time.perf_counter() - t0) / 50 * 1e3:.3f} ms", flush=True)
        ds.capture()
        ds.replay(blocking=True)
        print("[m4a] stack trace replays beside the fusion traces", flush=True)
        F.release()
    finally:
        close_mesh(mesh)
    print("ALL PASS" if ok else "SOME FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
