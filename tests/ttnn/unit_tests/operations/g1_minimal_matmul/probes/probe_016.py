import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
orig_cs = PD.choose_subblock


def run(M, K, N, adt, sb, od=ttnn.bfloat16, mk=None):
    a = torch.randn(M, K)
    b = torch.randn(K, N)
    ta = ttnn.from_torch(a, dtype=adt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=adt, layout=ttnn.TILE_LAYOUT, device=device)
    aq = ttnn.to_torch(ta).float()
    bq = ttnn.to_torch(tb).float()
    refq = aq @ bq
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = False
    PD.choose_subblock = (
        lambda bm, bn, dl, geom=None: sb if (sb and bm % sb[0] == 0 and bn % sb[1] == 0) else orig_cs(bm, bn, dl, geom)
    )
    if mk:
        PD.DEST16_BLOCK_K_MAX = mk
    outt = ttnn.allocate_tensor_on_device(ttnn.Shape([M, N]), od, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    g, grid, blk, _ = PD.plan(ta, tb, outt, False, device)
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).float()
    PD.choose_subblock = orig_cs
    PD.DEST16_BLOCK_K_MAX = 8
    print(
        "R",
        M,
        K,
        N,
        adt,
        "mk",
        mk,
        "grid",
        grid.grid_m,
        grid.grid_n,
        "blk",
        blk.block_m_tiles,
        blk.block_n_tiles,
        "sb",
        blk.sb_h,
        blk.sb_w,
        "kb",
        blk.block_k_tiles,
        blk.num_k_blocks,
        "vsq",
        round(((refq - o).pow(2).mean().sqrt() / refq.std()).item(), 5),
    )


for adt in [ttnn.bfloat8_b]:
    for K in [256, 1024]:
        for sb in [(4, 2), (2, 2)]:
            run(512, K, 512, adt, sb)
    for mk in [2, 4]:
        for sb in [(4, 2), (2, 2)]:
            run(512, 512, 512, adt, sb, mk=mk)
for M, N in [(1024, 256), (512, 256), (256, 512)]:
    for sb in [(4, 2), (2, 4), (2, 2)]:
        run(M, 512, N, ttnn.bfloat16, sb)
ttnn.close_device(device)
