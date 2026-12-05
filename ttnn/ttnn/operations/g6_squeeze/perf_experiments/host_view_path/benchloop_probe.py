"""Perf 1 host-path probe (run through scripts/tt-probe.sh g6_squeeze < this file)."""


def main():
    import time, statistics, torch, ttnn
    from ttnn.operations.g6_squeeze import g6_squeeze
    from eval.golden_tests.g6_squeeze.axes import observed

    dev = ttnn.open_device(device_id=0)
    x = ttnn.from_torch(
        torch.randn(1, 1, 2048, 3072).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    def bench(f, calls=11):
        for _ in range(3):
            f()
            ttnn.synchronize_device(dev)
        res = []
        t = time.perf_counter()
        for _ in range(calls):
            res.append(f())
        ttnn.synchronize_device(dev)
        return (time.perf_counter() - t) / calls * 1e6

    impls = {
        "op": lambda: g6_squeeze(x, 0),
        "observed(op)": lambda: observed(x, 0),
        "stock": lambda: ttnn.squeeze(x, 0),
    }
    for rep in range(3):
        for k, f in impls.items():
            print(
                f"BLOOP rep{rep} {k:14s} calls11={statistics.median([bench(f) for _ in range(5)]):7.2f} calls1000={bench(f,1000):6.2f} us"
            )
    t = time.perf_counter()
    ttnn.synchronize_device(dev)
    print("BLOOP sync alone", (time.perf_counter() - t) * 1e6)
    ttnn.close_device(dev)


main()
