import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
orig_cs = PD.choose_subblock
orig_split = PD.choose_split if hasattr(PD, "choose_split") else None


def run(M, K, N, adt, bdt, sb, od=ttnn.bfloat16):
    a = torch.randn(M, K)
    b = torch.randn(K, N)
    ta = ttnn.from_torch(a, dtype=adt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=bdt, layout=ttnn.TILE_LAYOUT, device=device)
    aq = ttnn.to_torch(ta).float()
    bq = ttnn.to_torch(tb).float()
    refq = aq @ bq
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = False
    PD.choose_subblock = (
        lambda bm, bn, dl, geom=None: sb if (sb and bm % sb[0] == 0 and bn % sb[1] == 0) else orig_cs(bm, bn, dl, geom)
    )
    outt = ttnn.allocate_tensor_on_device(ttnn.Shape([M, N]), od, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    g, grid, blk, _ = PD.plan(ta, tb, outt, False, device)
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od)).float()
    PD.choose_subblock = orig_cs
    print(
        "R",
        M,
        K,
        N,
        adt,
        bdt,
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


B16, B8, B4, F32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32
for adt, bdt in [(B16, B8), (B8, B16), (B4, B4), (B16, B4), (B16, F32), (B8, F32)]:
    for sb in [(4, 2), (2, 2)]:
        run(512, 1024, 512, adt, bdt, sb)
# bf16 with 4x2 blocks: force grid via a smaller budget? try tall shapes
for sb in [(4, 2), (2, 2)]:
    run(4096, 1024, 256, B16, B16, sb)
    run(2048, 1024, 512, B16, B16, sb)
ttnn.close_device(device)
