"""Perf 1 host-path probe (run through scripts/tt-probe.sh g6_squeeze < this file)."""


def main():
    import time, statistics, torch, ttnn

    dev = ttnn.open_device(device_id=0)

    def T(shape, layout):
        return ttnn.from_torch(
            torch.randn(shape).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=layout,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    view = ttnn._ttnn.tensor.experimental_tensor_view

    def tm(f, n=3000):
        for _ in range(100):
            f()
        r = []
        for _ in range(7):
            t = time.perf_counter()
            for _ in range(n):
                f()
            r.append((time.perf_counter() - t) / n * 1e6)
        return statistics.median(r)

    for name, shape, lay, d in (
        ("c1", (1, 1, 2048, 3072), ttnn.TILE_LAYOUT, 0),
        ("c6", (1, 1, 66, 128, 32), ttnn.ROW_MAJOR_LAYOUT, 0),
        ("c17", (1, 1, 131072), ttnn.ROW_MAJOR_LAYOUT, 1),
    ):
        x = T(shape, lay)
        s = x.shape
        p = x.padded_shape
        n = len(shape)
        print(name, "padded", list(p), "to_rank", list(s.to_rank(n - 1)), list(p.to_rank(n - 1)))
        out = list(shape)
        del out[d]
        rows = {
            "stock": lambda: ttnn.squeeze(x, d),
            "noop": lambda: None,
            "len(x.shape)": lambda: len(x.shape),
            "x.shape.rank": lambda: x.shape.rank,
            "s[d]": lambda: s[d],
            "s.to_rank": lambda: s.to_rank(n - 1),
            "x.padded_shape.to_rank": lambda: x.padded_shape.to_rank(n - 1),
            "list(s)": lambda: list(s),
            "x.layout": lambda: x.layout,
            "x.get_layout()": lambda: x.get_layout(),
            "mc.buffer_type": lambda: x.memory_config().buffer_type,
            "mc==DRAM_MC": lambda: x.memory_config() == ttnn.DRAM_MEMORY_CONFIG,
            "dtype in list": lambda: x.dtype in [ttnn.bfloat16],
            "view(s.to_rank,p.to_rank)": lambda: view(x, s.to_rank(n - 1), p.to_rank(n - 1)),
            "view(S,S) prebuilt": lambda: view(x, s, s),
        }
        for k, f in rows.items():
            print(f"MICRO {name} {k:32s} {tm(f):8.3f} us")
        v = view(x, s.to_rank(n - 1), x.padded_shape.to_rank(n - 1))
        print(
            "view out",
            list(v.shape),
            list(v.padded_shape),
            v.layout,
            v.memory_config().buffer_type,
            torch.equal(ttnn.to_torch(v), ttnn.to_torch(x).reshape(out)),
        )
    ttnn.close_device(dev)


main()
