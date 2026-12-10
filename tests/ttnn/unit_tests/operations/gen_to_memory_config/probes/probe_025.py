import torch, ttnn
from ttnn.operations.gen_to_memory_config import gen_to_memory_config

dev = ttnn.open_device(device_id=0)
D = [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32, ttnn.int32, ttnn.float32, ttnn.uint16, ttnn.uint8]
torch.manual_seed(0)


def src(s, shape):
    if s == ttnn.int32:
        x = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    elif s == ttnn.uint32:
        x = torch.randint(0, 2**31 - 1, shape, dtype=torch.int32)
    elif s == ttnn.uint16:
        x = torch.randint(0, 65535, shape, dtype=torch.int32)
    elif s == ttnn.uint8:
        x = torch.randint(0, 255, shape, dtype=torch.uint8)
    elif s == ttnn.bfloat16:
        x = (torch.randn(shape) * 1000).to(torch.bfloat16)
    else:
        x = torch.randn(shape) * 1000
    return ttnn.from_torch(x, dtype=s, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def bits(t):
    # raw bytes: convert to uint32 container regardless (typecast-free) via to_torch
    return ttnn.to_torch(t)


bad = 0
for s in D:
    t = src(s, (2, 64, 96))
    for d in D:
        if d == s:
            continue
        a = ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG, dtype=d)
        try:
            b = gen_to_memory_config(t, ttnn.L1_MEMORY_CONFIG, dtype=d)
        except Exception as e:
            print(f"P {s}->{d} OURS ERR {e}")
            bad += 1
            continue
        A, B = bits(a), bits(b)
        same = A.dtype == B.dtype and (
            torch.equal(
                A.view(torch.uint8) if A.dtype != torch.uint8 else A,
                B.view(torch.uint8) if B.dtype != torch.uint8 else B,
            )
        )
        meta = (a.dtype, a.layout, a.memory_config(), list(a.padded_shape)) == (
            b.dtype,
            b.layout,
            b.memory_config(),
            list(b.padded_shape),
        )
        if not (same and meta):
            bad += 1
            ne = A.view(-1).double() != B.view(-1).double()
            print(
                f"P {s}->{d} MISMATCH meta={meta} n={int(ne.sum())}/{ne.numel()} A={A.view(-1)[ne][:4].tolist()} B={B.view(-1)[ne][:4].tolist()}"
            )
        else:
            print(f"P {s}->{d} ok")
print("P bad", bad)
ttnn.close_device(dev)
