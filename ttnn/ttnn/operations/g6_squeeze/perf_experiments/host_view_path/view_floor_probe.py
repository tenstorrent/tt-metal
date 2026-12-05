"""Perf 1 host-path probe (run through scripts/tt-probe.sh g6_squeeze < this file)."""


def main():
    import time, statistics, torch, ttnn

    dev = ttnn.open_device(device_id=0)
    view = ttnn._ttnn.tensor.experimental_tensor_view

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

    x = ttnn.from_torch(
        torch.randn(1, 1, 2048, 3072).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    S = x.shape.to_rank(3)
    y = view(x, S, S)
    for k, f in {
        "view(x,S,S)": lambda: view(x, S, S),
        "view(y,S,S) same-rank": lambda: view(y, S, S),
        "Tensor.reshape(S) [info]": lambda: x.reshape(S),
        "stock squeeze": lambda: ttnn.squeeze(x, 0),
        "x.storage_type()": lambda: x.storage_type(),
        "x.spec [info]": lambda: x.spec if hasattr(x, "spec") else None,
        "x.memory_config()!=DRAM": lambda: x.memory_config() != ttnn.DRAM_MEMORY_CONFIG,
        "dtype in list": lambda: x.dtype in [ttnn.bfloat16],
        "page": lambda: x.buffer_aligned_page_size(),
    }.items():
        print(f"FLOOR {k:28s} {tm(f):.3f} us")
    ttnn.close_device(dev)


main()
