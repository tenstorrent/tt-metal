import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
captured = {}
orig_cpd = PD.create_program_descriptor


def spy(*a, **k):
    d = orig_cpd(*a, **k)
    captured["defs"] = sorted(
        {n for kd in d.kernels for n, _ in kd.defines if n in ("GM_DEST16_NO_RELOAD", "GM_NONE_RAW_WALK")}
    )
    return d


import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul as OPM

OPM.create_program_descriptor = spy


def run(M, K, N, dt, fid, od=None, nr=True, act=None, bias=False, acc=False):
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
        kw["bias_tensor"] = ttnn.from_torch(bb, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    if act:
        kw["fused_activation"] = {"silu": ttnn.UnaryOpType.SILU, "gelu": ttnn.UnaryOpType.GELU}[act]
    o = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=od, **kw)).float()
    PD.DEST16_NO_RELOAD = True
    aq, bq = ttnn.to_torch(ta).float(), ttnn.to_torch(tb).float()
    ref, refq = a @ b, aq @ bq
    if bias:
        bq_ = ttnn.to_torch(kw["bias_tensor"]).float()
        ref = ref + bb
        refq = refq + bq_
    f = {"silu": torch.nn.functional.silu, "gelu": torch.nn.functional.gelu, None: lambda x: x}[act]
    ref, refq = f(ref), f(refq)
    rel = torch.nn.functional.mse_loss(ref, o).sqrt().item() / ref.std().item()
    vsq = ((refq - o).pow(2).mean().sqrt() / refq.std()).item()
    return o, f"rel {rel:.4f} vsq {vsq:.4f} {captured['defs']}"


F = ttnn.MathFidelity
c = (512, 512, 512, ttnn.bfloat8_b)
for name, kw in [
    ("LoFi", dict(fid=F.LoFi)),
    ("HiFi2", dict(fid=F.HiFi2)),
    ("silu HiFi2", dict(fid=F.HiFi2, act="silu")),
    ("gelu HiFi2", dict(fid=F.HiFi2, act="gelu")),
    ("bias HiFi2", dict(fid=F.HiFi2, bias=True)),
    ("bias+silu HiFi2", dict(fid=F.HiFi2, bias=True, act="silu")),
    ("fp32acc HiFi2", dict(fid=F.HiFi2, acc=True)),
    ("fp32acc silu HiFi2", dict(fid=F.HiFi2, acc=True, act="silu")),
]:
    o0, s0 = run(*c, nr=False, **kw)
    o1, s1 = run(*c, nr=True, **kw)
    print("R bf8b 512^3", name, "before", s0, "after", s1, "bit-identical", torch.equal(o0, o1))
ttnn.close_device(device)
