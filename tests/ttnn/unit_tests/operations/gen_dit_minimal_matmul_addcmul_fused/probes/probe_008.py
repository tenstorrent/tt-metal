import torch, ttnn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
M = K = N = 4096
a = torch.randn(1, M, K)
b = torch.randn(K, N) / 64
r = torch.randn(1, M, N)
g = torch.randn(1, 1, N)
ref = r + 1.0 * (a @ b) * g
to = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
A, B, R, G = to(a), to(b), to(r), to(g)
ckc = ttnn.init_device_compute_kernel_config(
    device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True
)
base = {n: getattr(pd, n) for n in dir(pd) if n.isupper()}
for knobs in [
    {},
    {"RESIDUAL_FIRST_K_FLOOR": 3},
    {"R1A_PREFETCH_RAW_WALK": True, "R1A_SPLIT_LINES": False},
    {"MIN_M_BLOCKS": 2},
]:
    for n, v in base.items():
        setattr(pd, n, v)
    for n, v in knobs.items():
        setattr(pd, n, v)
    pd._split_memo.clear()
    out = ttnn.to_torch(gen_dit_minimal_matmul_addcmul_fused(A, B, 1.0, R, G, compute_kernel_config=ckc)).float()
    geom, grid, blk, _ = pd.plan(A, B, A, True, device, R, G, None, ttnn.MathFidelity.LoFi)
    pcc = torch.corrcoef(torch.stack([out.flatten(), ref.flatten()]))[0, 1].item()
    rr = ((out - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    print(
        f"KNOB {knobs} pcc={pcc:.6f} relrms={rr:.5f} blk={blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} rows={blk.rows_resident} split={pd.r1a_split(geom,grid,blk)} pf={pd.r1a_prefetch(geom,grid,blk)}"
    )
ttnn.close_device(device)
