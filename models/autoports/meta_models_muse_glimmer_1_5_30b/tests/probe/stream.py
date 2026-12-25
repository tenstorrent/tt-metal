"""The decode step's weight streams for 52 layers (8 real layers, cycled) with the matmuls consuming them: DRAM
utilization, and the last layer's five products against the checkpoint."""
import os, sys, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.placement import place, banks_of
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

KD = "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/probe/"
CACHE = os.path.expanduser("~/bringup-muse-opus56/work/tt_cache")
CC = ttnn.CoreCoord
crs = lambda cs: ttnn.CoreRangeSet([ttnn.CoreRange(CC(*c), CC(*c)) for c in cs])
REAL, LAYERS, ROWS = 8, 52, 16


def run(mesh, w, da, dm, fid, window, ring, math, act, ck):
    P = place(); st = P["streams"]; cores = [st[s] for s in range(26)]
    sh = lambda h, wd: ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(cores), [h, wd], ttnn.ShardOrientation.ROW_MAJOR))
    order = [(int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(crs(cores), None, True)]
    rep = ttnn.ReplicateTensorToMesh(mesh)
    res = ttnn.from_torch(torch.zeros(26, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=sh(1, 16), mesh_mapper=rep)
    tile = ttnn.Tile((ROWS, 32))
    a = ttnn.from_torch(act.repeat(1, 1, 26, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, tile=tile, memory_config=sh(ROWS, 208 * 32), mesh_mapper=rep)
    o = ttnn.from_torch(torch.zeros(1, 1, ROWS * 26, 31 * 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, tile=tile, memory_config=sh(ROWS, 31 * 32), mesh_mapper=rep)
    tb = {t: L.TILE_BYTES[d] for t, d in (("A", da), ("M", dm))}
    lens = {t: [L.stream_len(t, s) for s in range(26)] for t in "AM"}
    rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for s in range(26):
        c = st[s]; bk = [b for b, _ in banks_of(s)]
        ent = []
        for l in range(LAYERS):
            for t in "AM":
                _, row = L.place(lens[t], s, torch.tensor([0]))
                ent += [w[l % REAL][t].buffer_address() + int(row[0]) * tb[t], lens[t][s] // 24, 24 * tb[t]]
        rw[c[0]][c[1]] = [res.buffer_address(), s & 3, window, len(bk)] + (bk + [0] * 4)[:4] + [2 * LAYERS] + ent
        rc[c[0]][c[1]] = [res.buffer_address(), int(s < 24)]
    F = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
    fd = lambda i, d, p: ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=p)
    cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, a), ttnn.cb_descriptor_from_sharded_tensor(4, o),
           ttnn.CBDescriptor(total_size=ring, core_ranges=crs(cores), format_descriptors=[fd(1, ttnn.uint8, 64), fd(2, F[da], tb["A"]), fd(3, F[dm], tb["M"])])]
    FP = ttnn.KernelDescriptor.SourceType.FILE_PATH
    ks = [ttnn.KernelDescriptor(kernel_source=KD + "stream_w.cpp", source_type=FP, core_ranges=crs(cores), compile_time_args=[], runtime_args=rw,
                                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default)),
          ttnn.KernelDescriptor(kernel_source=KD + "stream_c.cpp", source_type=FP, core_ranges=crs(cores), compile_time_args=[LAYERS, math, 24 * tb["A"] // 64, 24 * tb["M"] // 64], runtime_args=rc,
                                config=ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, fid), fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False))]
    ttnn.generic_op([a, res, o], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)); ttnn.synchronize_device(mesh)
    nbytes = LAYERS * sum(sum(lens[t]) * tb[t] for t in "AM")
    us = []
    for t in ttnn.get_device_tensors(res):
        d = ttnn.to_torch(t).to(torch.int64).reshape(26, 16) & 0xFFFFFFFF
        us.append((int((d[:, 1].max() - d[:, 0].min()) & 0xFFFFFFFF) / 1350, int((d[:, 3].max() - d[:, 0].min()) & 0xFFFFFFFF) / 1350))
    floor = nbytes / 512e3
    rd, fin = max(u[0] for u in us), max(u[1] for u in us)
    msg = f"STREAM A={da} M={dm} {fid} win={window} ring={ring//1024}K math={math}: read {rd/LAYERS:6.1f} us/layer, done {fin/LAYERS:6.1f}, floor {floor/LAYERS:6.1f} -> util {floor/fin:.3f}, {nbytes/rd/1e3:.0f} GB/s"
    if math:
        l = (LAYERS - 1) % REAL; x = act[0, 0].double(); err = {}
        ref = w[l]["ref"]
        for c, t in enumerate(ttnn.get_device_tensors(o)):
            y = ttnn.to_torch(t).double().reshape(26, ROWS, 31, 32)
            for ph, off, n, cols, k in (("qkvg", 0, 24, 3, 208), ("o", 3, 26, 8, 32), ("gate", 11, 26, 6, 208), ("up", 17, 26, 6, 208), ("down", 23, 26, 8, 156)):
                g = torch.cat([y[order.index(st[s]), :, off:off + cols].reshape(ROWS, -1) for s in range(n)], 1)
                e = x[:, :32 * k] @ ref[ph][c].double()
                err.setdefault(ph, []).append((g - e).norm().item() / e.norm().item())
        msg += "  rel err " + " ".join(f"{p} {max(v):.1e}" for p, v in err.items())
    print(msg, flush=True)
    for t in (a, o, res): ttnn.deallocate(t)


def refs(ck, l):
    """per chip: the [K, N] matrix of each phase, straight from the checkpoint"""
    ni, nf = 1 + ck.layer(l, "input_layernorm"), 1 + ck.layer(l, "pre_feedforward_layernorm")
    P = {p: ck.layer(l, f"self_attn.{p}_proj").T for p in ("q", "k", "v", "gate", "o")}
    G = {p: ck.layer(l, f"mlp.{p}_proj").T for p in ("gate", "up", "down")}
    out = {p: [] for p in ("qkvg", "o", "gate", "up", "down")}
    for c in range(4):
        q, f, k = slice(1024 * c, 1024 * c + 1024), slice(4992 * c, 4992 * c + 4992), slice(128 * (c // 2), 128 * (c // 2) + 128)
        out["qkvg"].append(torch.cat([P["q"][:, q], P["gate"][:, q], P["k"][:, k], P["v"][:, k]], 1) * ni[:, None])
        out["o"].append(P["o"][q]); out["down"].append(G["down"][f])
        for p in ("gate", "up"): out[p].append(G[p][:, f] * nf[:, None])
    return out


if __name__ == "__main__":
    ck = L.Checkpoint(); torch.manual_seed(1)
    act = torch.randn(1, 1, ROWS, 6656).to(torch.bfloat16).float()
    mesh = open_mesh()
    try:
        quick = "quick" in sys.argv  # bfp8 with matmuls only
        for da, dm in (("bfp8", "bfp8"), ("bfp8", "bfp4"), ("bfp4", "bfp4"))[: 1 if quick else 3]:
            w = []
            for l in range(REAL):
                host = {}
                mk = lambda t: (host or host.update(L.layer_tensors(ck, l))) or host[t]
                w.append({t: L.upload(mesh, lambda t=t: (host.update(L.layer_tensors(ck, l)) if not host else None, host[t])[1], d, f"{CACHE}/l{l:02d}.{t}") for t, d in (("A", da), ("M", dm))})
            w[(LAYERS - 1) % REAL]["ref"] = refs(ck, (LAYERS - 1) % REAL)
            for fid, win, ring, math in (("HiFi2", 4, 112, 1), ("HiFi4", 4, 112, 1), ("HiFi4", 4, 40, 1)) if quick else (("LoFi", 4, 112, 0), ("LoFi", 8, 112, 0), ("LoFi", 4, 112, 1), ("HiFi2", 4, 112, 1), ("HiFi2", 4, 40, 1), ("HiFi4", 4, 112, 1)):
                run(mesh, w, da, dm, fid, win, ring * 9792, math, act, ck)
            for x in w:
                for t in "AM": ttnn.deallocate(x[t])
    finally:
        close_mesh(mesh)
