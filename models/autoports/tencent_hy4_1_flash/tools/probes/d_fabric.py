"""Fabric collectives on the 1x4 ring from inside one program, chained (iteration i+1 needs iteration i's result)."""
import sys
from models.autoports.tencent_hy4_1_flash.tools.probes.common import *

N = 4


def connect(m, prog, core, c, link, ki):
    """right then left connection of chip c's `core` on ethernet link `link`, appended to kernel ki's args"""
    nid = lambda i: m.get_fabric_node_id(ttnn.MeshCoordinate(0, i % N))
    for d in (1, N - 1):
        a = ttnn.setup_fabric_connection(m, nid(c), nid(c + d), link, prog, ttnn.CoreCoord(*core))
        prog.kernels[ki].runtime_args[core[0]][core[1]].extend(a)


def ag(m, S, lanes, mode=0, iters=400, pkt=4096, sig=1, calls=2, lane_cores=((5, 0), (6, 0))):
    pkt = min(pkt, S)
    cores = list(lane_cores)[:lanes]
    t = l1(m, cores, (256 + 8 * S) // 4)
    base = t.buffer_address()
    for k in range(calls):
        np_ = -(-S // pkt)
        def build(r, c):
            ks = [kernel("d_ag.cpp", cores, {co: [base, base + 256, S, c, 2 if h == 0 else 1, iters, k * iters * (np_ if sig or np_ < 2 else 2)] for h, co in enumerate(cores)},
                         [mode, pkt, sig], risc=0, noc_id=1)]
            p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[])
            for h, co in enumerate(cores):
                connect(m, p, co, c, h, 0)
            return p
        run(m, build, [t, t])
    us = [[round(float(v) / 1350 / (iters - 20), 3) for v in w.reshape(len(cores), -1)[:, 32]] for w in read(t)]
    print(f"{['all-gather', 'one hop', 'two hops'][mode]:12s} {S:6d} B per chip and lane, {lanes} lanes, packets {pkt:5d} signal {sig}: us per step, chip x lane {us}", flush=True)
    ttnn.deallocate(t)


def ar(m, rows, lanes=2, iters=300, pkt_tiles=2, fp32=True, check=False, K=1, lane_cores=((5, 0), (6, 0), (5, 1), (6, 1)), links=2):
    """all-reduce of rows x 3072 bf16; 1 row: 6 KB = lanes x 3 half tiles (16x32); 16 rows: 96 KB"""
    cores = list(lane_cores)[:lanes]
    total = rows * 6144 // lanes
    if total % 2048 == 0 and total >= 4096:
        tb, th = 2048, 32
    else:
        tb, th = 1024, 16
    if total == 3072:
        PT, NP = 3, 1
    else:
        PT = pkt_tiles; NP = total // tb // PT
    pkt = PT * tb
    assert pkt * NP == total, (pkt, NP, total)
    words = (256 + 8 * total) // 4
    t = l1(m, cores, words)
    if check:
        host = torch.zeros(N, 1, len(cores), words * 2, dtype=torch.bfloat16)
        for c in range(N):
            o = 128 + c * total  # generation 0 of slot c, in bf16 elements
            host[c, 0, :, o:o + total // 2] = c + 1 + torch.arange(total // 2).remainder(7)
        hi = host.reshape(N, 1, len(cores), words * 2).view(torch.int16).to(torch.int32) & 0xFFFF
        hu = (hi[..., 0::2] | (hi[..., 1::2] << 16))
        ttnn.deallocate(t)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(cores), [1, words], ttnn.ShardOrientation.ROW_MAJOR))
        t = ttnn.from_torch(hu, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0))
    base = t.buffer_address()

    def build(r, c):
        ct = [pkt, NP, PT, K]
        ks = [kernel("d_ar_send.cpp", cores, {co: [base, base + 256 + c * 2 * total, c, 2 if (h // links) % 2 == h % 2 else 1, iters] for h, co in enumerate(cores)}, ct, risc=0, noc_id=1),
              kernel("d_ar_recv.cpp", cores, {co: [base, c, iters] for co in cores}, ct, risc=1, noc_id=0)]
        ra = ttnn.RuntimeArgs()
        for x, y in cores:
            ra[x][y] = [c, iters]
        ks.append(ttnn.KernelDescriptor(kernel_source=open(f"{HERE}/kernels/d_ar_add.cpp").read(), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                                        core_ranges=crs(cores), compile_time_args=ct, runtime_args=ra,
                                        config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=fp32)))
        cbs = []
        f = lambda i: ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=tb, tile=ttnn.TileDescriptor(th, 32, False))
        for q in range(N):
            d = ttnn.cb_descriptor_from_sharded_tensor(q, t, address_offset=256 + q * 2 * total, total_size=2 * total)
            d.format_descriptors = [f(8), f(9)] if q == c else [f(q)]
            cbs.append(d)
        p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
        for h, co in enumerate(cores):
            connect(m, p, co, c, h % links, 0)
        return p
    run(m, build, [t, t])
    raw = read(t)
    us = [[round(float(v) / 1350 / (iters - 20), 3) for v in w.reshape(len(cores), -1)[:, 40]] for w in raw]
    tl = []
    for w in raw:
        w = w.reshape(len(cores), -1)[0]
        s = int(w[41])
        tl.append([round((int(v) - s) / 1350, 2) for v in (w[42], w[45], w[46], w[47], w[43])])
    ok = ""
    if check:
        bad = 0
        for c, w in enumerate(raw):
            u = w.reshape(len(cores), -1)
            b = torch.stack([u & 0xFFFF, u >> 16], -1).reshape(len(cores), -1).to(torch.int32)
            v = (b << 16).to(torch.int32).contiguous().view(torch.float32)
            o = 128 + c * total + (iters & 1) * total // 2
            got = v[:, o:o + total // 2]
            exp = (10 + 4 * torch.arange(total // 2).remainder(7)).float() * 4 ** (iters - 1)
            bad += int((got != exp).sum())
        ok = f" CHECK wrong values {bad}"
    print(f"all-reduce {rows}x3072 bf16, {lanes} lanes, {NP} packets of {pkt} B, K {K}: us per step, chip x lane {us if not check else '-'}; last step (sent, arrivals 1 / 1 / 2 hops, result) {tl}{ok}", flush=True)
    ttnn.deallocate(t)


if __name__ == "__main__":
    pl = int(sys.argv[1]) if len(sys.argv) > 1 else None
    with mesh("FABRIC_1D_RING", payload=pl) as m:
        P = ttnn.get_tt_fabric_max_payload_size_bytes()
        print("max payload", P)
        big = [p for p in (4096, 8192, 14336) if p <= P]
        if not pl:
            for mode in (1, 2):
                for S in (64, 4096):
                    ag(m, S, 1, mode)
            for S in (256, 512, 1024, 2048, 4096):
                ag(m, S, 1)
            for S in (1024, 2048):
                ag(m, S, 2)
        for p in big:
            for sig in (1, 0):
                ag(m, 114688, 1, 1, iters=100, pkt=p, sig=sig)
                ag(m, 49152, 2, iters=100, pkt=p, sig=sig)
        ar(m, 1, iters=3, check=True)
        ar(m, 1)
        for t, ks in ((2, (1, 2, 3, 6)), (4, (1, 3))):
            for K in ks:
                if t * 2048 <= P:
                    ar(m, 16, iters=2, check=True, pkt_tiles=t, K=K)
                    ar(m, 16, iters=100, pkt_tiles=t, K=K)
