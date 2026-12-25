"""One layer's static weight stream on all W cores of all chips: DRAM -> ring -> matmul in place. Values against numpy on
the decoded image, and the stream rate. Random activations. python test_w_stream.py [layer] [fidelity]"""
import sys, time
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.tests.test_image import decode
from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, mesh
from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I, layout as L

import os
KD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt/kernels/")
SLOTS, APRON, BURST = 24, 4352, 16384
# readers per bank on NoC0 / NoC1, bursts in flight on NoC0 / NoC1: "n0,n1,f0,f1"
N0, N1, F0, F1 = map(int, (sys.argv[3] if len(sys.argv) > 3 else "3,1,3,3").split(","))
W = w_cores(N0, N1)
W_LIST = [c for bank in W for c, _ in bank]


def l1(m, a):
    """uint32 [chips, cores, words] -> L1, one row per W core"""
    a = torch.from_numpy(np.ascontiguousarray(a).view(np.int32))[:, None]
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(W_LIST), [1, a.shape[-1]], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.from_torch(a, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))


def back(t):
    return np.stack([ttnn.to_torch(x).numpy().reshape(len(W_LIST), -1).astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(t)])


def bf16(x):
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def main(layer, fid):
    img, off = I.load(layer)
    segs = L.static(layer, 0, 0, 0)
    rng = np.random.default_rng(0)
    # in0: one user. 32-wide tiles of 1 row (64 B); 16x16 tiles (512 B) with the user in row 0
    ioff, ooff, ni, no, rows = [], [], 0, 0, []
    for s in segs:
        nr, nc = s.shape
        ioff.append(ni); ooff.append(no)
        ni += nr * (64 if s.th == 32 else 512)
        no += nc * (128 if s.th == 32 else 2048)
        rows += [nr, nc, s.ct, int(s.th == 16), int(s.fmt == "bfp4"), ioff[-1], ooff[-1], s.bytes]
    x = [bf16(rng.standard_normal((4, 32, len(s.ins)))) for s in segs]
    in0 = np.zeros((4, 32, ni // 2), np.uint16)
    for s, v, o in zip(segs, x, ioff):
        if s.th == 32:
            in0[..., o // 2 : o // 2 + v.shape[-1]] = v
        else:
            for k in range(s.shape[0]):
                in0[..., o // 2 + k * 256 : o // 2 + k * 256 + 16] = v[..., k * 16 : k * 16 + 16]
    with mesh() as m:
        t0 = time.time()
        w = ttnn.from_torch(torch.from_numpy(np.array(img).reshape(4, 1, -1, BURST).view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))  # fmt: skip
        print(f"RES upload {img.nbytes / 1e9:.2f} GB in {time.time() - t0:.1f} s")
        ti, to = l1(m, in0.view(np.uint32)), l1(m, np.zeros((4, 32, no // 4), np.uint32))
        ring, res = l1(m, np.zeros((4, 32, (SLOTS * BURST + APRON) // 4), np.uint32)), l1(m, np.zeros((4, 32, 64), np.uint32))
        T = ttnn.Tile
        cores = crs(W_LIST)
        cb = lambda i, dt, t: ttnn.CBDescriptor(total_size=T(t).get_tile_size(dt) * 2, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=T(t).get_tile_size(dt), tile=ttnn.TileDescriptor(T(t)))])  # fmt: skip
        SYNC = 8
        cbs = [cb(0, ttnn.bfloat8_b, (32, 32)), cb(1, ttnn.bfloat8_b, (16, 32)), cb(2, ttnn.bfloat4_b, (32, 32)), cb(3, ttnn.bfloat4_b, (16, 32)),
               cb(4, ttnn.bfloat16, (1, 32)), cb(5, ttnn.bfloat16, (16, 16)), cb(6, ttnn.float32, (1, 32)), cb(7, ttnn.float32, (16, 32)),
               ttnn.CBDescriptor(total_size=16 * SLOTS, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=SYNC, data_format=ttnn.uint32, page_size=16)])]  # fmt: skip
        total = sum(s.bytes for s in segs)
        ks = []
        for noc in (0, 1):
            mine = [(k, b, r) for k, (b, r) in enumerate((b, r) for b in range(8) for r in range(4)) if W[b][r][1] == noc]
            ra = ttnn.RuntimeArgs()
            for k, b, r in mine:
                cx, cy = W_LIST[k]
                ra[cx][cy] = [b, w.buffer_address() + off["streams"][r][0], -(-total // BURST), ring.buffer_address(), r, res.buffer_address(), k]
            P, N = ttnn.DataMovementProcessor, ttnn.NOC
            ks.append(ttnn.KernelDescriptor(kernel_source=KD + "w_reader.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs([W_LIST[k] for k, _, _ in mine]),
                compile_time_args=[SYNC, SLOTS, APRON, F1 if noc else F0], runtime_args=ra, config=ttnn.DataMovementConfigDescriptor(processor=P.RISCV_0 if noc else P.RISCV_1, noc=N.NOC_1 if noc else N.NOC_0)))  # fmt: skip
        ks.append(ttnn.KernelDescriptor(kernel_source=KD + "w_compute.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
            compile_time_args=[SYNC, SLOTS, len(segs)], runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[ring.buffer_address(), ti.buffer_address(), to.buffer_address(), res.buffer_address()] + rows,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False, fp32_dest_acc_en=True)))  # fmt: skip
        for _ in range(2):
            ttnn.generic_op([w, ti, to, ring, res], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        ttnn.synchronize_device(m)
        got, r = back(to).view(np.float32), back(res)
        assert (r[..., 0] == np.arange(32)).all(), "shard order is not the core order"
        t = r[..., 1:2 + 2 + 1 + len(segs)].astype(np.int64)
        start = t[..., 0].min(1)
        end = t[..., 3 + len(segs) - 1].max(1)
        us = (end - start) / 1350
        rd = (t[..., 1].max(1) - start) / 1350
        print(f"RES readers done after {np.round(rd, 1)} us")
        print(f"RES layer {layer} {fid}: {total * 32 / 1e6:.1f} MB per chip in {np.round(us, 1)} us = {np.round(total * 32 / us / 1e3)} GB/s")
        g = [s.name for s in segs].index("gate")
        ge = ((t[..., 3 + g] - start[:, None]) / 1350).reshape(4, 8, 4)
        ideal = sum(s.bytes for s in segs[: g + 1]) * 32 / 512e3
        print(f"RES end of gate by reader, mean over banks (even split: {ideal:.1f} us), chips x readers: {np.round(ge.mean(1), 1).tolist()}")
        print(f"RES SUMMARY layer {layer} {N0}+{N1} in flight {F0}/{F1}: total {us.max():.1f} us, slowest core at end of gate {ge.max():.1f} us, even split {ideal:.1f}")
        prev = t[..., 0]
        for j, s in enumerate(segs):
            e = t[..., 3 + j]
            print(f"RES   {s.name:12s} ends {(e.max(1) - start).max() / 1350:6.1f} us, longest {(e - prev).max() / 1350:5.1f} us, reads alone {s.bytes * 32 / 512e3:5.1f} us")
            prev = e
    worst = {}
    for c in range(4):
        for k in range(32):
            at = off["streams"][k % 4][0]
            bank = img[c, :, k // 4].reshape(-1)
            for j, s in enumerate(L.static(layer, c, k // 4, k % 4)):
                nr, nc = s.shape
                d, _ = decode(np.array(bank[at : at + nr * nc * L.TILE[s.fmt, s.th]]).reshape(nr * nc, -1), s.fmt, s.th)
                full, n = np.zeros((nr * s.th, nc * 32)), 0
                for c0 in range(0, nc, s.ct):
                    cc = min(s.ct, nc - c0)
                    full[:, c0 * 32 : (c0 + cc) * 32] = d[n : n + nr * cc].reshape(nr, cc, s.th, 32).transpose(0, 2, 1, 3).reshape(nr * s.th, cc * 32)
                    n += nr * cc
                v = (x[j][c, k].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                want = v @ full
                g = got[c, k, ooff[j] // 4 :][: nc * (32 if s.th == 32 else 512)]
                if s.th == 16:  # 16x32 tiles of two faces: row 0 of each
                    g = np.concatenate([g.reshape(nc, 2, 16, 16)[:, 0, 0], g.reshape(nc, 2, 16, 16)[:, 1, 0]], 1).reshape(-1)
                assert np.isfinite(g).all(), s.name
                worst[s.name] = max(worst.get(s.name, 0), np.linalg.norm(g - want) / np.linalg.norm(want))
                at += s.bytes
    print("RES worst relative error per segment:", {k: f"{v:.1e}" for k, v in worst.items()})
    bad = {k: v for k, v in worst.items() if not v < 0.02}
    print("RES", "FAIL " + str(bad) if bad else "PASS")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2, sys.argv[2] if len(sys.argv) > 2 else "HiFi2")
