import sys, json, numpy as np, torch
from log_model import log_fp32, f2b, b2f, ulp_rank, rne_bf16
from refit import design
sys.path.insert(0, "/localdev/ncvetkovic/regen/runs/rung1a-log/ws/trees/u01-log/tt-metal/tt_metal/tt-llk/tests/python_tests")
from helpers.stimuli_generator.strategies.structured import _enumerate_representable
from helpers.format_config import DataFormat
v = _enumerate_representable(DataFormat.Float32, -float("inf"), float("inf"), 2**16, stride=2**16, normal_only=True).numpy()
sweep32 = v[v > 0].view(np.uint32)
bf = (np.arange(0x0080, 0x7F80, dtype=np.uint32) << 16)
rng = np.random.default_rng(11)
rnd = np.concatenate([rng.integers(0x00800000, 0x7F800000, 1_500_000, dtype=np.uint64).astype(np.uint32),
                      f2b((1.0 + rng.uniform(-0.3, 0.42, 1_000_000)).astype(np.float32))])
def pack_bf16(b):
    b = b.astype(np.uint64); mag = b & np.uint64(0x7FFFFFFF)
    mag = mag + np.where(((mag >> np.uint64(8)) & np.uint64(0xFF)) >= 0x80, np.uint64(1 << 16), np.uint64(0))
    return (((b & np.uint64(0x80000000)) | mag) >> np.uint64(16)).astype(np.uint32)
def gold(xb, bf16):
    g = torch.tensor(np.log(b2f(xb).astype(np.float64)))
    return (g.to(torch.bfloat16).view(torch.int16).numpy().astype(np.uint16).astype(np.uint32) if bf16 else g.to(torch.float32).numpy().view(np.uint32))
def report(c):
    qc = [int(f2b(np.float32(x))) for x in c]
    out = []
    for name, xb in (("sweep32", sweep32), ("bf16", bf), ("rand", rnd)):
        y = log_fp32(xb, qc)
        d32 = np.abs(ulp_rank(gold(xb, False)) - ulp_rank(y))
        d16 = np.abs(ulp_rank(gold(xb, True), 16) - ulp_rank(pack_bf16(y), 16))
        out.append(f"{name}: fp32 max {d32.max()} mean {d32.mean():.4f}; bf16(pack) max {d16.max()} n {np.count_nonzero(d16)}")
    return out
if __name__ == "__main__":
    deg, n16 = int(sys.argv[1]), int(sys.argv[2]); c0h = len(sys.argv) > 3
    c, e = design(deg, n16, c0_half=c0h)
    print(deg, n16, c0h, "fit %.2e" % e, c)
    for l in report(c): print("  ", l)
