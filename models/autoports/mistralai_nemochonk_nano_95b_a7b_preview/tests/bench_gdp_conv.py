"""Times the GDP prefill conv (ttnn.experimental.kda.qkv_causal_conv1d_silu, per chip: q 768 + k 2304 + v 1152 channels
from the [T, 4640] projection) by channel_chunk_size, and checks every chunk size gives the outputs of the default (384)
bit for bit. Synchronized wall time per op over N reps. Run only through tools/snapjob.sh (imports ttnn)."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import ttnn  # noqa: E402

QW, KW, VW, PROJ_W = 768, 2304, 1152, 4640
CHUNKS = [int(c) for c in os.environ.get("CONV_CHUNKS", "384,192,704,1056,1408,2112").split(",")]


def main():
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x2").split("x"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    rep = ttnn.ReplicateTensorToMesh(mesh)
    dram = ttnn.DRAM_MEMORY_CONFIG
    torch.manual_seed(0)
    C = QW + KW + VW
    taps = [ttnn.from_torch(torch.randn(1, 1, C) * 0.3, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                            mesh_mapper=rep) for _ in range(4)]
    hist = ttnn.from_torch(torch.zeros(1, 3, C), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           mesh_mapper=rep)
    start0 = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                             device=mesh, mesh_mapper=rep)
    ok = True
    try:
        for T in (2048, 8192):
            proj = ttnn.from_torch(torch.randn(1, T, PROJ_W), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, mesh_mapper=rep)

            def run(cc):
                return ttnn.experimental.kda.qkv_causal_conv1d_silu(
                    proj, hist, *taps, QW, KW, VW,
                    program_config=ttnn.QkvCausalConv1dSiluProgramConfig(channel_chunk_size=cc),
                    actual_start=start0, predecessor_carry=hist, memory_config=dram)

            ref = None
            for cc in CHUNKS:
                try:
                    outs = run(cc)
                except Exception as e:  # noqa: BLE001  (TT_FATAL: chunk does not fit L1 / divide the width)
                    print(f"[conv] T={T:5d} chunk={cc:5d} unsupported: {str(e).splitlines()[0][:160]}", flush=True)
                    continue
                host = [ttnn.to_torch(ttnn.get_device_tensors(o)[0]) for o in outs]
                for o in outs:
                    ttnn.deallocate(o)
                if ref is None:
                    ref = host
                same = all(torch.equal(a, b) for a, b in zip(host, ref))
                ok &= same
                ttnn.synchronize_device(mesh)
                n = 20 if T < 8192 else 8
                t0 = time.time()
                for _ in range(n):
                    for o in run(cc):
                        ttnn.deallocate(o)
                ttnn.synchronize_device(mesh)
                ms = 1e3 * (time.time() - t0) / n
                gbs = (T * C * 2 * 2) / (ms * 1e-3) / 1e9  # q/k/v read + written, bf16
                print(f"[conv] T={T:5d} chunk={cc:5d} {ms:7.3f} ms  {gbs:6.1f} GB/s (read+write)  "
                      f"{'bit-identical' if same else 'DIFFERS'} vs chunk {CHUNKS[0]}", flush=True)
            ttnn.deallocate(proj)
    finally:
        ttnn.close_mesh_device(mesh)
    print(f"[conv] RESULT {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
