# Perf 1 coordinator: what is left on the graduated hot path (rm_bf16, ROW_MAJOR bf16 (1,3,2560) DRAM)


def main():
    import torch

    import time, statistics, ttnn, importlib

    M = importlib.import_module("ttnn.operations.g6_zeros_like.g6_zeros_like")
    pd = M._pd
    dev = ttnn.open_device(device_id=0)

    def t(name, fn, n=400, sync=True):
        for _ in range(20):
            fn()
        ttnn.synchronize_device(dev)
        reps = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            if sync:
                ttnn.synchronize_device(dev)
            reps.append((time.perf_counter() - t0) / n * 1e6)
        print(f"RS {name:44s} {statistics.median(reps):7.2f} us/call", flush=True)

    x = ttnn.from_torch(
        torch.ones((1, 3, 2560)),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = M.g6_zeros_like(x)
    ttnn.synchronize_device(dev)
    call = M._recent.call
    d = call.program.descriptor_for(out)
    gfn = ttnn.generic_op.function
    afn = ttnn.allocate_tensor_on_device.function
    t("stock into optional", lambda: ttnn.zeros_like(x, optional_tensor=out))
    t("g6 into optional", lambda: M.g6_zeros_like(x, optional_tensor=out))
    t("stock new", lambda: ttnn.zeros_like(x))
    t("g6 new", lambda: M.g6_zeros_like(x))
    t("generic_op.function held MPD", lambda: gfn([out], d))
    t("ttnn.generic_op held MPD", lambda: ttnn.generic_op([out], d))
    t("alloc fn + drop", lambda: afn(call.spec, dev))
    t("alloc fn + topology", lambda: afn(call.spec, dev).update_tensor_topology(x.tensor_topology()))
    t("_wrappers_bypassable", M._wrappers_bypassable, sync=False)
    t("_check_optional", lambda: M._check_optional(x, out, call), sync=False)
    t("descriptor_for (memo hit)", lambda: call.program.descriptor_for(out), sync=False)
    t(
        "mru check pieces",
        lambda: (
            x.spec == M._recent.spec,
            ttnn.is_tensor_storage_on_device(x),
            x.device() is M._recent.device,
            M._recent.knobs == pd.knobs(),
        ),
        sync=False,
    )
    t("x.device() is x.device()", lambda: x.device() is x.device(), sync=False)
    t("out.buffer_address()", lambda: out.buffer_address(), sync=False)
    ttnn.close_device(dev)


main()
