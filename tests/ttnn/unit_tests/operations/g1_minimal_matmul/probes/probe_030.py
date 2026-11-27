import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)


def run(M, K, N, dt, fid, nr, od=None, act=None, bias=False, acc=False):
    device.disable_and_clear_program_cache()
    PD.DEST16_NO_RELOAD = nr
    torch.manual_seed(0)
    a = torch.randn(M, K)
    b = torch.randn(K, N)
    bb = torch.randn(1, N)
    ta = ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fid
    cfg.fp32_dest_acc_en = acc
    kw = {}
    if bias:
        kw["bias"] = ttnn.from_torch(bb, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    if act:
        kw["activation"] = act
    outt = ttnn.allocate_tensor_on_device(
        ttnn.Shape([M, N]), od or dt, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    g, grid, blk, _ = PD.plan(ta, tb, outt, acc, device)
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od, **kw)).float()
    PD.DEST16_NO_RELOAD = True
    aq, bq = ttnn.to_torch(ta).float(), ttnn.to_torch(tb).float()
    ref, refq = a @ b, aq @ bq
    if bias:
        bq_ = ttnn.to_torch(kw["bias"]).float()
        ref = ref + bb
        refq = refq + bq_
    f = {"silu": torch.nn.functional.silu, "gelu": torch.nn.functional.gelu, None: lambda x: x}[act]
    ref, refq = f(ref), f(refq)
    rel = torch.nn.functional.mse_loss(ref, o).sqrt().item() / ref.std().item()
    vsq = ((refq - o).pow(2).mean().sqrt() / refq.std()).item()
    return f"rel {rel:.4f} vsq {vsq:.4f}", (blk.sb_h, blk.sb_w, blk.block_k_tiles, blk.num_k_blocks)


F = ttnn.MathFidelity
cases = [
    ("bf8b 512^3 HiFi2 (test cell)", (512, 512, 512, ttnn.bfloat8_b, F.HiFi2)),
    ("bf8b 512^3 HiFi4 (test cell)", (512, 512, 512, ttnn.bfloat8_b, F.HiFi4)),
    ("bf8b 512^3 HiFi2 fp32out", (512, 512, 512, ttnn.bfloat8_b, F.HiFi2, ttnn.float32)),
    ("bf8b 512^3 HiFi4 fp32out", (512, 512, 512, ttnn.bfloat8_b, F.HiFi4, ttnn.float32)),
    ("bf16 512^3 HiFi2", (512, 512, 512, ttnn.bfloat16, F.HiFi2)),
    ("bf16 512^3 HiFi4", (512, 512, 512, ttnn.bfloat16, F.HiFi4)),
    ("bf16 512^3 HiFi4 fp32out", (512, 512, 512, ttnn.bfloat16, F.HiFi4, ttnn.float32)),
    ("bf8b 2048x4096x2048 HiFi2", (2048, 4096, 2048, ttnn.bfloat8_b, F.HiFi2)),
    ("bf8b 2048x4096x2048 HiFi2 fp32out", (2048, 4096, 2048, ttnn.bfloat8_b, F.HiFi2, ttnn.float32)),
    ("bf16 2048x4096x2048 HiFi2", (2048, 4096, 2048, ttnn.bfloat16, F.HiFi2)),
]
for name, c in cases:
    print("R", name, "before", run(*c, nr=False), "after", run(*c, nr=True))
for act in ["silu", "gelu"]:
    c = (512, 512, 512, ttnn.bfloat8_b, F.HiFi2)
    print("R", act, "bf8b 512^3 HiFi2", "before", run(*c, nr=False, act=act), "after", run(*c, nr=True, act=act))
c = (512, 512, 512, ttnn.bfloat8_b, F.HiFi2)
print("R bias bf8b 512^3 HiFi2", "before", run(*c, nr=False, bias=True), "after", run(*c, nr=True, bias=True))
print("R fp32acc bf8b 512^3 HiFi2", "before", run(*c, nr=False, acc=True), "after", run(*c, nr=True, acc=True))
ttnn.close_device(device)
