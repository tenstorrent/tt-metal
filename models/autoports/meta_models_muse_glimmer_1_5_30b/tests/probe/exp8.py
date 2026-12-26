"""The attention's exp(a + b) on the device against LLK's exact exp of the same sums: bf16 results that differ, error against fp64, cycles
of 4 tiles; then inputs out of range (stale KV rows), which must stay in their own lanes."""
import torch, ttnn
KD = "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/probe/exp_c.cpp"
N = 256
m = ttnn.open_device(device_id=0, l1_small_size=0)
CC = ttnn.CoreCoord; cs = ttnn.CoreRangeSet([ttnn.CoreRange(CC(0, 0), CC(0, 0))])
sh = lambda h, w: ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(cs, [h, w], ttnn.ShardOrientation.ROW_MAJOR))
res = ttnn.from_torch(torch.zeros(1, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=sh(1, 16))
g = torch.Generator().manual_seed(0)
def run(v, x):
    """v: EXPV of the kernel, 1 = LLK; x: [N, 16, 32], rows 0-7 a, 8-15 b"""
    mk = lambda x, d, h: ttnn.from_torch(x, dtype=d, layout=ttnn.TILE_LAYOUT, device=m, tile=ttnn.Tile((h, 32)), memory_config=sh(*x.shape[-2:]))
    a = mk(x.reshape(1, 1, 16 * N, 32), ttnn.float32, 16); o = mk(torch.zeros(1, 1, 8 * N, 32), ttnn.bfloat16, 8)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False)
    um = [ttnn.UnpackToDestMode.Default] * 64; um[0] = ttnn.UnpackToDestMode.UnpackToDestFp32; cfg.unpack_to_dest_mode = um
    rt = ttnn.RuntimeArgs(); rt[0][0] = [res.buffer_address()]
    k = ttnn.KernelDescriptor(kernel_source=KD, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cs, compile_time_args=[v, N], defines=[("EXPV", str(v))], runtime_args=rt, config=cfg)
    ttnn.generic_op([a, res, o], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[ttnn.cb_descriptor_from_sharded_tensor(i, t) for i, t in enumerate((a, o))]))
    ttnn.synchronize_device(m)
    y = ttnn.to_torch(o)[0, 0].reshape(N, 8, 32); d = ttnn.to_torch(res).to(torch.int64).flatten() & 0xFFFFFFFF
    ttnn.deallocate(a); ttnn.deallocate(o)
    return y, int(d[1] - d[0]) / 64
bits = lambda y: y.to(torch.bfloat16).view(torch.int16).int()
try:
    out = {}
    for name, s in (("|x| < 44", 44 * (2 * torch.rand(N, 8, 32, generator=g) - 1)), ("normal, sigma 6", 6 * torch.randn(N, 8, 32, generator=g))):
        a = s * torch.rand(N, 8, 32, generator=g); x = torch.cat([a, s - a], 1); e = (x[:, :8] + x[:, 8:]).double().exp(); llk, c1 = run(1, x)
        near = e.float().to(torch.bfloat16); down = (e.float().view(torch.int32) >> 16 << 16).view(torch.float32)
        print(f"OUT {name}: LLK {c1:.0f} cycles; differs from exp rounded to nearest in {(bits(llk) != bits(near)).float().mean() * 100:.3f} %, from truncation in {(bits(llk) != bits(down)).float().mean() * 100:.3f} %", flush=True)
        for v in (3, 5):
            y, c = run(v, x); r = y.double() / e - 1; d = (bits(y) - bits(llk)).abs()
            print(f"OUT {name}: EXPV {v}: {c:.0f} cycles; differs from LLK in {(d > 0).float().mean() * 100:.4f} % of {d.numel()}, at most {d.max().item()} ulp; error mean {r.mean():+.2e} rms {r.std():.3e} max {r.abs().max():.2e}", flush=True)
            out[name, v] = y
    bad = torch.tensor([100., -100., 1e3, -1e3, 1e9, -1e9, 1e30, -1e30, 3e38, -3e38, float("inf"), -float("inf"), float("nan")])
    at = torch.rand(N, 8, 32, generator=g) < 0.1; x2 = x.clone(); x2[:, :8][at] = bad[torch.randint(0, len(bad), (int(at.sum()),), generator=g)]
    y, _ = run(5, x2); same = bits(y) == bits(out[name, 5])
    print(f"OUT out of range in {int(at.sum())} places: other places changed {int((~same & ~at).sum())}; results there: not finite {int((~y[at].isfinite()).sum())}", flush=True)
    for b in bad: print("OUT   in", b.item(), "->", sorted({v.item() for v in y[at & (x2[:, :8] == b)][:4]}) if b == b else "", flush=True)
finally:
    ttnn.close_device(m)
