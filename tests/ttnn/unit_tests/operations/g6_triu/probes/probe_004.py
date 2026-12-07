import torch, ttnn

dev = ttnn.open_device(device_id=0)
N = 96
x = torch.ones(1, 1, N, N, dtype=torch.bfloat16)
t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
i = torch.arange(N).view(N, 1)
j = torch.arange(N).view(1, N)


def wrap(v):
    return ((v + 2**31) % 2**32) - 2**31


for d in [
    2**31 - 1,
    2**31 - 2,
    2**31 - 30,
    2**31 - 31,
    2**31 - 32,
    2**31 - 33,
    2**31 - 60,
    2**31 - 95,
    2**31 - 96,
    2**31 - 97,
    2**31 - 200,
    -(2**31),
    -(2**31) + 1,
    -(2**31) + 50,
]:
    g = ttnn.to_torch(ttnn.triu(t, diagonal=d))[0, 0] != 0
    hA = wrap(j - i - d) >= 0
    hB = j >= wrap(i + d)
    hC = wrap(j - i) >= d
    print(
        "D",
        d,
        "kept",
        int(g.sum()),
        "A",
        torch.equal(g, hA),
        "B",
        torch.equal(g, hB),
        "C",
        torch.equal(g, hC),
        "torch",
        torch.equal(g, torch.triu(torch.ones(N, N), d) != 0),
    )
    if not (torch.equal(g, hA) or torch.equal(g, hB)):
        print("P rows kept counts", g.sum(1)[:40].tolist())
