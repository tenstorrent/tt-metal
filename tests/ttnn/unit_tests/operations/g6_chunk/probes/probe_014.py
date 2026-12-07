import torch, ttnn
import ttnn.operations.g6_chunk.g6_chunk as m

m.MAX_PIECES = 100000
dev = ttnn.open_device(device_id=0)


def run(name, shape, layout, chunks, dim):
    x = ttnn.from_torch(torch.randn(shape).to(torch.bfloat16), layout=layout, device=dev)
    try:
        ref = ttnn.chunk(x, chunks, dim)
        out = m.g6_chunk(x, chunks, dim)
        ok = len(ref) == len(out) and all(torch.equal(ttnn.to_torch(a), ttnn.to_torch(b)) for a, b in zip(ref, out))
        print("CASE", name, len(out), ok)
    except Exception as e:
        print("CASE", name, "ERR", type(e).__name__, str(e)[:250])


run("tile300", (32, 32 * 300), ttnn.TILE_LAYOUT, 300, -1)
run("rm1000", (1000, 64), ttnn.ROW_MAJOR_LAYOUT, 1000, 0)
run("rowsplit1000", (4, 2000), ttnn.ROW_MAJOR_LAYOUT, 1000, -1)
run("shift1000", (32, 16 * 1000), ttnn.TILE_LAYOUT, 1000, -1)
run("rm3000", (3000, 32), ttnn.ROW_MAJOR_LAYOUT, 3000, 0)
run("rm4000", (4000, 32), ttnn.ROW_MAJOR_LAYOUT, 4000, 0)
ttnn.close_device(dev)
