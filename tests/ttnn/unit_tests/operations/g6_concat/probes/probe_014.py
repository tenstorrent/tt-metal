# Refinement 4: which side is wrong at the 4 special-value positions of Qwen 109 —
# the op (vs torch.cat on bf16 bits) or the golden oracle (float32 round trip)?
import torch, ttnn
from ttnn.operations.g6_concat import g6_concat
from eval.golden_tests.g6_concat.helpers import pytorch_g6_concat, place_special_values

dev = ttnn.open_device(device_id=0)
try:
    gen = torch.Generator().manual_seed(5)
    xs = [
        torch.randn(s, generator=gen, dtype=torch.float32).to(torch.bfloat16) for s in ([1, 6, 31, 64], [1, 6, 31, 192])
    ]
    xs = place_special_values(xs)
    tt = [ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for x in xs]
    for k, (x, t) in enumerate(zip(xs, tt)):
        print(f"input {k} round-trips bit-exact:", torch.equal(ttnn.to_torch(t).view(torch.int16), x.view(torch.int16)))
    out = ttnn.to_torch(g6_concat(tt, -1)).view(torch.int16)
    ref = torch.cat(xs, -1).view(torch.int16)
    ora = pytorch_g6_concat(xs, -1).view(torch.int16)
    h = lambda v: hex(v & 0xFFFF)
    for pos in [(0, 0, 0, 0), (0, 0, 0, 64), (0, 5, 30, 63), (0, 5, 30, 255), (0, 0, 0, 1), (0, 5, 30, 62)]:
        print(pos, "op", h(out[pos].item()), "torch.cat", h(ref[pos].item()), "oracle", h(ora[pos].item()))
    print("op == torch.cat (all bits):", bool(torch.equal(out, ref)))
    print("op != oracle count:", int((out != ora).sum()), " torch.cat != oracle count:", int((ref != ora).sum()))
finally:
    ttnn.close_device(dev)
