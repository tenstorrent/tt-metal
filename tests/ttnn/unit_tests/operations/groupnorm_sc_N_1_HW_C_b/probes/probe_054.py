# R13 debug: reproduce test_op[1x1x32x128_g4 ... FLOAT32 ... bf8b gamma_only] inputs; decompose the error.
import zlib, torch, ttnn
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import pytorch_groupnorm_sc_N_1_HW_C
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b
nid = "test_op[1x1x32x128_g4-affine=gamma_only-affine_dtype=BFLOAT8_B-affine_layout=TILE-alignment=tile_aligned-dtype=FLOAT32-in_buffer=DRAM-in_place=False-layout=TILE-memory_layout=INTERLEAVED-out_mem=L1_INTERLEAVED-shard_fit=none]"
torch.manual_seed(zlib.crc32(f"0:{nid}".encode()))
shape=(1,1,32,128); G=4; C=128
x = torch.randn(shape, dtype=torch.float32)
g = torch.randn(1,1,1,C, dtype=torch.float32).to(torch.bfloat16)
exp = pytorch_groupnorm_sc_N_1_HW_C(x, G, gamma=g, eps=1e-5)
device = ttnn.open_device(device_id=0)
try:
    tg = ttnn.from_torch(g, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    gq = ttnn.to_torch(tg).float().reshape(1,1,1,C)
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(tx, G, gamma=tg, eps=1e-5, memory_config=ttnn.L1_MEMORY_CONFIG)).float()
finally:
    ttnn.close_device(device)
def rrms(a,b): return ((a-b).double().pow(2).mean().sqrt()/b.double().std()).item()
print("rms device", rrms(out, exp))
# floor: exact fp64 normalize with the bf8b gamma
ideal = pytorch_groupnorm_sc_N_1_HW_C(x.double(), G, gamma=gq.double(), eps=1e-5, compute_dtype=torch.float64).float()
print("rms ideal(bf8b gamma, exact stats)", rrms(ideal, exp))
print("rms device vs ideal", rrms(out, ideal))
# per-group implied a,b: y = a*x - b per channel
xg = x.reshape(32, C); yg = out.reshape(32, C)
xd = x.double().reshape(32,G,C//G)
mean = xd.mean(dim=(0,2)); var = xd.var(dim=(0,2), unbiased=False); rstd = (var+1e-5).rsqrt()
for gi in range(G):
    cs = slice(gi*32,(gi+1)*32)
    A = torch.stack([xg[:,cs].double(), -torch.ones(32,32,dtype=torch.float64)], -1)  # per-channel lstsq
    errs_a=[]; errs_b=[]
    for c in range(gi*32,(gi+1)*32):
        M = torch.stack([xg[:,c].double(), -torch.ones(32,dtype=torch.float64)],1)
        sol = torch.linalg.lstsq(M, yg[:,c].double().unsqueeze(1)).solution.squeeze()
        a_true = rstd[gi]*gq[0,0,0,c].double(); b_true = mean[gi]*rstd[gi]*gq[0,0,0,c].double()
        if abs(a_true)>1e-3: errs_a.append((sol[0]/a_true-1).item())
        errs_b.append((sol[1]-b_true).item())
    import statistics
    print(f"group {gi}: mean {mean[gi]:.4f} var {var[gi]:.4f} a_rel_err median {statistics.median(errs_a):+.2e} (min {min(errs_a):+.2e} max {max(errs_a):+.2e}); b err median {statistics.median(errs_b):+.2e}")
