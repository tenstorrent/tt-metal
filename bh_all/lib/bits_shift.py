# The binary shifts over large stimuli, every dtype (and dtype pair) ttnn accepts, tensor-tensor, broadcast and
# scalar; saves each output's raw bits for a main-vs-branch diff. bitexact.py <out_dir> [small]
import sys
from pathlib import Path

import torch
import ttnn

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
small = len(sys.argv) > 2 and sys.argv[2] == "small"
gen = torch.Generator().manual_seed(4321)
N = 256 if small else 1024  # rows/cols of the 32-bit stimuli

# Amounts at and beyond the edges, as 32-bit words: in range, >= 32, negative (as int32), huge.
EDGE_AMOUNTS = [0, 1, 2, 7, 15, 16, 30, 31, 32, 33, 40, 63, 64, 100, 1000, 2**16 - 1, 2**16,
                2**31 - 1, 2**31, 2**32 - 1, 2**32 - 5, 2**32 - 31, 2**32 - 32, 2**32 - 33, 2**32 - 1000]
EDGE_VALUES = [0, 1, 2, 7, 255, 0xFFFF, 0x10000, 0x40000000, 0x55555555, 0x7FFFFFFF, 0x80000000, 0x80000001,
               0xAAAAAAAA, 0xC0000000, 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFF0000, 0x12345678, 0x87654321]


def words(n, hi=2**32):
    return torch.randint(0, hi, (n,), dtype=torch.int64, generator=gen)


def as_dtype(w, dtype):
    """32-bit words (int64 holding 0..2^32-1) as a host tensor ttnn.from_torch accepts for *dtype*."""
    if dtype == "int32":
        return w.to(torch.int32)  # two's complement wrap
    if dtype == "uint32":
        return w.to(torch.int64)
    return (w & 0xFFFF).to(torch.int32)  # uint16


def amounts32(n):
    # Half small amounts on both sides of [0, 32), a quarter edge amounts, a quarter any word.
    a = torch.randint(-40, 72, (n,), dtype=torch.int64, generator=gen) & 0xFFFFFFFF
    q = n // 4
    a[:q] = torch.tensor(EDGE_AMOUNTS, dtype=torch.int64)[torch.randint(0, len(EDGE_AMOUNTS), (q,), generator=gen)]
    a[q : 2 * q] = words(q)
    return a[torch.randperm(n, generator=gen)]


def values32(n):
    v = words(n)
    v[: len(EDGE_VALUES)] = torch.tensor(EDGE_VALUES, dtype=torch.int64)
    return v


def pair_grid32(shape):
    """Every edge value against every edge amount, then random values against random amounts."""
    n = shape[-1] * shape[-2]
    vals, amts = values32(n), amounts32(n)
    ev, ea = torch.tensor(EDGE_VALUES), torch.tensor(EDGE_AMOUNTS)
    k = len(EDGE_VALUES) * len(EDGE_AMOUNTS)
    vals[:k] = ev.repeat_interleave(len(EDGE_AMOUNTS))
    amts[:k] = ea.repeat(len(EDGE_VALUES))
    return vals.reshape(shape), amts.reshape(shape)


def uint16_all():
    """Every uint16 word against 16 amounts, in a 1x1x1024x1024 tile layout."""
    amts16 = [0, 1, 2, 7, 15, 16, 17, 30, 31, 32, 33, 63, 100, 0x7FFF, 0x8000, 0xFFFF]
    reps = 4 if small else 16
    vals = torch.arange(0, 2**16, dtype=torch.int64).repeat(reps)
    amts = torch.tensor(amts16[:reps], dtype=torch.int64).repeat_interleave(2**16)
    side = 512 if small else 1024
    return vals.reshape(1, 1, side, side), amts.reshape(1, 1, side, side)


OPS = {
    "lshift": ttnn.bitwise_left_shift,
    "rshift": ttnn.bitwise_right_shift,
    "lrshift": ttnn.logical_right_shift,
}


def cases():
    shape = (1, 1, N, N)
    v, a = pair_grid32(shape)
    for dt in ("int32", "uint32"):
        yield f"{dt}", (as_dtype(v, dt), dt), (as_dtype(a, dt), dt)
    # Mixed dtype pairs; the left operand's dtype picks the kernel format.
    for da, db in (("int32", "uint32"), ("uint32", "int32"), ("int32", "uint16"), ("uint16", "int32"),
                   ("uint32", "uint16"), ("uint16", "uint32")):
        yield f"{da}_{db}", (as_dtype(v, da), da), (as_dtype(a, db), db)
    v16, a16 = uint16_all()
    yield "uint16_all", (v16.to(torch.int32), "uint16"), (a16.to(torch.int32), "uint16")
    # Broadcast: row, column and scalar-tile right operands.
    for dt in ("int32", "uint32"):
        ar = as_dtype(amounts32(N).reshape(1, 1, 1, N), dt)
        ac = as_dtype(amounts32(N).reshape(1, 1, N, 1), dt)
        yield f"{dt}_rowbcast", (as_dtype(v, dt), dt), (ar, dt)
        yield f"{dt}_colbcast", (as_dtype(v, dt), dt), (ac, dt)


def bits_of(res, _dt):
    return res.to(torch.int64) & 0xFFFFFFFF


device = ttnn.open_device(device_id=0)
summary = []
try:
    for name, (ha, da), (hb, db) in cases():
        ta = ttnn.from_torch(ha, dtype=getattr(ttnn, da), layout=ttnn.TILE_LAYOUT, device=device)
        tb = ttnn.from_torch(hb, dtype=getattr(ttnn, db), layout=ttnn.TILE_LAYOUT, device=device)
        for op, fn in OPS.items():
            key = f"{op}_{name}"
            try:
                res = ttnn.to_torch(fn(ta, tb))
                bits = bits_of(res, da)
                torch.save({"dtype": str(res.dtype), "bits": bits.flatten()}, out_dir / f"{key}.pt")
                summary.append(f"{key}: out {res.dtype} {tuple(res.shape)} nonzero={int((bits != 0).sum())}")
            except Exception as e:  # noqa: BLE001 -- a combination ttnn rejects is recorded, not fatal
                torch.save({"dtype": "rejected", "bits": torch.tensor([]), "error": str(e).splitlines()[0][:200]}, out_dir / f"{key}.pt")
                summary.append(f"{key}: rejected: {str(e).splitlines()[0][:120]}")
            print(summary[-1], flush=True)
        ta.deallocate()
        tb.deallocate()
    # Tensor-scalar: every op against amounts at and beyond the edges.
    v, _ = pair_grid32((1, 1, 64, 64))
    for dt in ("int32", "uint32", "uint16"):
        host = as_dtype(v, dt)
        ta = ttnn.from_torch(host, dtype=getattr(ttnn, dt), layout=ttnn.TILE_LAYOUT, device=device)
        for s in (0, 1, 5, 31, 32, 33, 63, 100, -1, -5, -32):
            for op, fn in OPS.items():
                key = f"{op}_{dt}_scalar{s}"
                try:
                    res = ttnn.to_torch(fn(ta, s))
                    bits = bits_of(res, dt)
                    torch.save({"dtype": str(res.dtype), "bits": bits.flatten()}, out_dir / f"{key}.pt")
                    summary.append(f"{key}: out {res.dtype} nonzero={int((bits != 0).sum())}")
                except Exception as e:  # noqa: BLE001
                    torch.save({"dtype": "rejected", "bits": torch.tensor([]), "error": str(e).splitlines()[0][:200]}, out_dir / f"{key}.pt")
                    summary.append(f"{key}: rejected: {str(e).splitlines()[0][:120]}")
        ta.deallocate()
finally:
    ttnn.close_device(device)
(out_dir / "summary.txt").write_text("\n".join(summary) + "\n")
print("DONE", len(summary))
