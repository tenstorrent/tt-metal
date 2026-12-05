"""Perf 1 host-path probe (run through scripts/tt-probe.sh g6_squeeze < this file)."""


def main():
    import time, statistics, torch, ttnn
    from ttnn.operations.g6_squeeze import g6_squeeze, validate

    dev = ttnn.open_device(device_id=0)

    def tm(f, n=3000):
        for _ in range(100):
            f()
        r = []
        for _ in range(9):
            t = time.perf_counter()
            for _ in range(n):
                f()
            r.append((time.perf_counter() - t) / n * 1e6)
        return statistics.median(r)

    cases = (
        ("c1", (1, 1, 2048, 3072), ttnn.TILE_LAYOUT, 0),
        ("c6", (1, 1, 66, 128, 32), ttnn.ROW_MAJOR_LAYOUT, 0),
        ("c17", (1, 1, 131072), ttnn.ROW_MAJOR_LAYOUT, 1),
        ("c19", (1, 32, 2560), ttnn.TILE_LAYOUT, 0),
        ("c22", (1, 1, 8448, 3072), ttnn.TILE_LAYOUT, 0),
    )
    for name, shape, lay, d in cases:
        t = torch.randn(shape).bfloat16()
        x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        o = g6_squeeze(x, d)
        ok = (
            torch.equal(ttnn.to_torch(o), t.squeeze(d))
            and list(o.shape) == list(t.squeeze(d).shape)
            and o.layout == lay
            and o.memory_config() == x.memory_config()
        )
        print(
            f"OPHOST {name} ok={ok} padded={list(o.padded_shape)} op={tm(lambda: g6_squeeze(x,d)):.3f} stock={tm(lambda: ttnn.squeeze(x,d)):.3f} validate={tm(lambda: validate(x,d)):.3f} us"
        )
    ttnn.close_device(dev)


main()
