import torch, ttnn

dev = ttnn.open_device(device_id=0)


def progs(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = fn()
    finally:
        g = ttnn.graph.end_graph_capture()
    return out, [
        n["params"].get("name", "?")
        for n in g
        if n.get("node_type") == "function_start" and "program_factory_type" in n.get("params", {})
    ]


cases = [
    ((16, 32, 1536), (16, 1, 1536), ttnn.TILE_LAYOUT),
    ((16, 1, 1536), (16, 32, 1536), ttnn.TILE_LAYOUT),
    ((1, 1, 32, 64), (1, 1, 6, 64), ttnn.TILE_LAYOUT),
    ((1, 128, 1024), (1, 64, 1024), ttnn.TILE_LAYOUT),
    ((2, 128, 1024), (2, 64, 1024), ttnn.TILE_LAYOUT),
    ((1, 128, 1024), (1, 50, 1024), ttnn.ROW_MAJOR_LAYOUT),
    ((96, 32), (90, 16), ttnn.TILE_LAYOUT),
    ((32, 96), (1, 90), ttnn.TILE_LAYOUT),
    ((0,), (0, 1), ttnn.TILE_LAYOUT),
    ((0,), (1, 0), ttnn.ROW_MAJOR_LAYOUT),
    ((5, 0), (0, 5, 0), ttnn.TILE_LAYOUT),
]
for i, o, lay in cases:
    x = ttnn.from_torch(torch.rand(i, dtype=torch.bfloat16), layout=lay, device=dev)
    try:
        y, p = progs(lambda: ttnn.experimental.view(x, list(o)))
        print(
            "R",
            i,
            o,
            lay,
            "->",
            list(y.shape),
            list(y.padded_shape),
            "same_buf",
            y.buffer_address() == x.buffer_address(),
            p,
        )
        if lay == ttnn.TILE_LAYOUT and 0 not in i:
            ref = (
                ttnn.reshape(x, ttnn.Shape(list(o)), ttnn.Shape(list(x.padded_shape)))
                if o[-1] == i[-1] or True
                else None
            )
            a = y.cpu().to_torch_with_padded_shape()
            b = ref.cpu().to_torch_with_padded_shape()
            print(
                "R    vs native 3arg:",
                list(ref.shape),
                list(ref.padded_shape),
                torch.equal(a, b),
                ref.memory_config() == y.memory_config(),
            )
    except Exception as e:
        print("R", i, o, "ERR", str(e).splitlines()[0][:200])
ttnn.close_device(dev)
