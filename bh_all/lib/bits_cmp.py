# The ttnn ops that reach the comparison-to-zero compute APIs, over exhaustive / large stimuli. Writes one JSON
# line per (op, dtype): sha256 of the output bits, the 1 count, and the lanes that differ from an IEEE / integer
# golden (count and first few), for a main-vs-branch diff.  bitexact.py <out.json> [quick]
import hashlib
import json
import sys

import torch
import ttnn

out_path = sys.argv[1]
quick = len(sys.argv) > 2 and sys.argv[2] == "quick"
gen = torch.Generator().manual_seed(1234)
N = 64 * 1024 if quick else 1024 * 1024

EDGE = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000, 0x3F800000, 0xBF800000,
        0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7F800001, 0xFF800001, 0x7FC00000, 0xFFC00000,
        0x7FFFFFFF, 0xFFFFFFFF, 0x7FFFFFFE, 0xFFFFFFFE, 2, 5, 0x80000002]


def words(n):
    w = torch.cat([torch.tensor(EDGE, dtype=torch.int64), torch.zeros(4096, dtype=torch.int64),
                   torch.randint(0, 2**32, (n - len(EDGE) - 4096,), dtype=torch.int64, generator=gen)])
    return w


def shape_of(n):
    return (1, 1, n // 1024, 1024)


def bits_of(t):
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return t.to(torch.int64) & 0xFFFFFFFF


def unary_stimuli():
    yield "bf16", torch.arange(0, 2**16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(1, 1, 256, 256), ttnn.bfloat16
    yield "fp32", words(N).to(torch.int32).view(torch.float32).reshape(shape_of(N)), ttnn.float32
    x = torch.randn(shape_of(N // 4), generator=gen)
    x.view(-1)[::3] = 0.0
    x.view(-1)[1::7] = -0.0
    yield "bfp8", x.to(torch.bfloat16), ttnn.bfloat8_b
    yield "int32", words(N).to(torch.int32).reshape(shape_of(N)), ttnn.int32
    yield "uint32", words(N).to(torch.int32).reshape(shape_of(N)), ttnn.uint32
    yield "uint16", torch.arange(0, 2**16, dtype=torch.int32).reshape(1, 1, 256, 256), ttnn.uint16


UNARY = {  # op -> (golden on the value, dtypes it accepts)
    "eqz": (lambda v: v == 0, {"bf16", "fp32", "bfp8", "int32", "uint32", "uint16"}),
    "nez": (lambda v: v != 0, {"bf16", "fp32", "bfp8", "int32", "uint32", "uint16"}),
    "gtz": (lambda v: v > 0, {"bf16", "fp32", "bfp8", "int32", "uint32"}),
    "gez": (lambda v: v >= 0, {"bf16", "fp32", "bfp8", "int32", "uint32"}),
    "ltz": (lambda v: v < 0, {"bf16", "fp32", "bfp8", "int32", "uint32"}),
    "lez": (lambda v: v <= 0, {"bf16", "fp32", "bfp8", "int32", "uint32"}),
}


def host_value(host, name):
    if name == "uint32":
        return host.to(torch.int64) & 0xFFFFFFFF
    if name in ("int32", "uint16"):
        return host.to(torch.int64)
    return host.to(torch.float64)


def record(f, op, name, res, golden, inputs):
    bits = bits_of(res).flatten()
    got = (bits != 0)
    golden = golden.flatten()
    bad = torch.nonzero(got != golden).flatten()
    rec = {"op": op, "dtype": name, "out_dtype": str(res.dtype), "n": bits.numel(),
           "sha": hashlib.sha256(bits.numpy().tobytes()).hexdigest(), "ones": int(got.sum()),
           "golden_mismatch": int(bad.numel()),
           "first": [[int(i)] + [hex(int(b)) for b in inputs(int(i))] + [hex(int(bits[i]))] for i in bad[:6].tolist()]}
    f.write(json.dumps(rec) + "\n")
    f.flush()
    print(f"{op:12} {name:7} out={rec['out_dtype']:15} n={rec['n']:8} ones={rec['ones']:8} vs_golden={rec['golden_mismatch']:6} sha={rec['sha'][:12]}", flush=True)


device = ttnn.open_device(device_id=0)
try:
    with open(out_path, "w") as f:
        for name, host, dtype in unary_stimuli():
            tin = ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
            back = ttnn.to_torch(tin)  # what the device holds, e.g. bfp8 shared exponents applied
            value = host_value(back, name) if name != "uint32" else host_value(host, name)
            in_bits = bits_of(back).flatten()
            for op, (golden, dtypes) in UNARY.items():
                if name not in dtypes:
                    continue
                res = ttnn.to_torch(getattr(ttnn, op)(tin))
                record(f, op, name, res, golden(value), lambda i: [in_bits[i]])
            tin.deallocate()
        # The logical ops run NEZ on both inputs, an add / mul, and NEZ again.
        n = 1024 * 1024 if not quick else 64 * 1024
        for name, dtype in (("bf16", ttnn.bfloat16), ("fp32", ttnn.float32), ("int32", ttnn.int32)):
            if name == "int32":
                a = words(n).to(torch.int32)
                b = torch.cat([a[n // 2:], a[:n // 2]])
                b[::5] = 0
            else:
                a = torch.cat([torch.arange(0, 2**16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(torch.float32)] * (n // 2**16)) if name == "bf16" else words(n).to(torch.int32).view(torch.float32)
                b = a.roll(12345)
                b[::5] = 0.0
                b[1::11] = -0.0
            a, b = a.reshape(shape_of(n)), b.reshape(shape_of(n))
            ta = ttnn.from_torch(a, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
            tb = ttnn.from_torch(b, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
            va, vb = host_value(ttnn.to_torch(ta), name), host_value(ttnn.to_torch(tb), name)
            ba, bb = bits_of(ttnn.to_torch(ta)).flatten(), bits_of(ttnn.to_torch(tb)).flatten()
            na, nb = (va != 0), (vb != 0)
            for op, golden in (("logical_and", na & nb), ("logical_or", na | nb), ("logical_xor", na ^ nb)):
                res = ttnn.to_torch(getattr(ttnn, op)(ta, tb))
                record(f, op, name, res, golden, lambda i: [ba[i], bb[i]])
            if name == "bf16":
                for op, g in (("eq", va == vb), ("ne", va != vb), ("gt", va > vb), ("lt", va < vb), ("ge", va >= vb), ("le", va <= vb)):
                    res = ttnn.to_torch(getattr(ttnn, op)(ta, tb))
                    record(f, op, name, res, g, lambda i: [ba[i], bb[i]])
            ta.deallocate()
            tb.deallocate()
finally:
    ttnn.close_device(device)
