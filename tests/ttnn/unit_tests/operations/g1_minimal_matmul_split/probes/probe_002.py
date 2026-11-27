import torch, ttnn
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split
from ttnn.operations.g1_minimal_matmul_split.g1_minimal_matmul_split_program_descriptor import plan, regime

dev = ttnn.open_device(device_id=0)


def q(t, d):
    if d == ttnn.bfloat8_b:
        return ttnn.to_torch(ttnn.from_torch(t, dtype=d, layout=ttnn.TILE_LAYOUT)).float()
    return t.to(torch.bfloat16).float()


def run(M, K, N, bdt, acc, fid=ttnn.MathFidelity.HiFi4):
    torch.manual_seed(0)
    a = torch.randn(1, M, K)
    b = torch.randn(K, N) / K**0.5
    ref = q(a, ttnn.bfloat16) @ q(b, bdt)
    at = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    bt = ttnn.from_torch(b, dtype=bdt, layout=ttnn.TILE_LAYOUT, device=dev)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=acc, math_approx_mode=False)
    outs = g1_minimal_matmul_split(at, bt, chunks=3, compute_kernel_config=cfg)
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1)
    g, gr, blk, _ = plan(at, bt, outs, acc, dev, math_fidelity=fid)
    m = ref.abs() > 0.1 * ref.std()
    r = (got[m] / ref[m]).double()
    # signed error relative to |ref|: bias of magnitude
    e = ((got - ref) * ref.sign())[m]
    print(
        "R",
        M,
        K,
        N,
        bdt,
        acc,
        fid,
        regime(g, gr, blk),
        "bk",
        blk.block_k_tiles,
        "nkb",
        blk.num_k_blocks,
        "med %.5f p5 %.4f p95 %.4f"
        % tuple(torch.quantile(r[: 1 << 20], torch.tensor([0.5, 0.05, 0.95]).double()).tolist()),
        "mean signed mag err %.5f rms %.5f" % (e.mean().item(), ((got - ref).pow(2).mean().sqrt() / ref.std()).item()),
    )


for bdt in (ttnn.bfloat16, ttnn.bfloat8_b):
    for acc in (True, False):
        run(256, 1536, 3072, bdt, acc)
run(256, 256, 3072, ttnn.bfloat16, False)
run(256, 4096, 3072, ttnn.bfloat16, False)
run(512, 1024, 1536, ttnn.bfloat16, False)
ttnn.close_device(dev)
