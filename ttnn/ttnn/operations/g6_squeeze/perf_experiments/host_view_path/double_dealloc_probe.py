"""Perf 1 host-path probe (run through scripts/tt-probe.sh g6_squeeze < this file)."""


def main():
    import torch, ttnn
    from ttnn.operations.g6_squeeze import g6_squeeze

    dev = ttnn.open_device(device_id=0)

    def mk(seed):
        torch.manual_seed(seed)
        t = torch.randn(1, 1, 64, 64).bfloat16()
        return t, ttnn.from_torch(
            t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    t, x = mk(1)
    v = g6_squeeze(x, 0)
    a = x.buffer_address()
    ttnn.deallocate(v)
    print("DD after deallocate(view): x allocated", x.is_allocated())
    try:
        ttnn.deallocate(x)
        print("DD deallocate(x) ok")
    except Exception as e:
        print("DD deallocate(x) raised", type(e).__name__)
    t2, y = mk(2)
    t3, z = mk(3)
    print(
        "DD addrs old",
        a,
        "y",
        y.buffer_address(),
        "z",
        z.buffer_address(),
        "y ok",
        torch.equal(ttnn.to_torch(y), t2),
        "z ok",
        torch.equal(ttnn.to_torch(z), t3),
    )
    # stock comparison: same sequence with ttnn.squeeze
    t, x = mk(1)
    v = ttnn.squeeze(x, 0)
    a = x.buffer_address()
    ttnn.deallocate(v)
    print("DDS stock: after deallocate(view): x allocated", x.is_allocated())
    ttnn.close_device(dev)


main()
