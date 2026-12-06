# alloc_path round 2: raw empty_like, end-to-end g6 call with patched _output, keep=False form, hs split.


def main():
    import torch

    import time, statistics, gc, ttnn, importlib
    from ttnn.operations.g6_zeros_like import g6_zeros_like as zl

    M = importlib.import_module("ttnn.operations.g6_zeros_like.g6_zeros_like")
    RAW_ALLOC = ttnn._ttnn.operations.core.allocate_tensor_on_device
    RAW_EMPTY_LIKE = ttnn.empty_like.function
    print(
        "TYPE raw empty_like",
        type(RAW_EMPTY_LIKE),
        "same alloc obj:",
        ttnn.allocate_tensor_on_device.function is RAW_ALLOC,
        flush=True,
    )
    dev = ttnn.open_device(device_id=0)

    def t(name, fn, n=400, sync=False):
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
        return statistics.median(reps)

    def attrs(o):
        return (
            tuple(o.shape),
            tuple(o.padded_shape),
            o.dtype,
            o.layout,
            o.memory_config(),
            o.spec,
            o.tensor_topology(),
        )

    def eq(a, b):
        names = ("shape", "padded", "dtype", "layout", "memcfg", "spec", "topology")
        bad = [n for n, x, y in zip(names, attrs(a), attrs(b)) if not (x == y)]
        return "EQUAL" if not bad else "DIFF:" + ",".join(bad)

    ORIG_OUTPUT = M._output

    def output_raw(input_tensor, optional_tensor, spec, keep_input_topology):
        if optional_tensor is not None:
            return optional_tensor
        output_tensor = RAW_ALLOC(spec, input_tensor.device())
        if keep_input_topology:
            output_tensor.update_tensor_topology(input_tensor.tensor_topology())
        return output_tensor

    hs = ttnn.create_sharded_memory_config(
        (1, 1, 256, 64),
        core_grid=ttnn.CoreGrid(y=1, x=8),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=False,
    )
    forms = {
        "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}),
        "L0_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}),
        "L2_bf8b": ((5, 1, 32, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}),
        "u16": ((1, 1, 32, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {"dtype": ttnn.uint16}),
        "hs_l1_fp32": ((1, 1, 256, 64), ttnn.float32, ttnn.TILE_LAYOUT, hs, {}),
        "bf8_override_keepFalse": (
            (1, 1, 64, 64),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            ttnn.DRAM_MEMORY_CONFIG,
            {"dtype": ttnn.bfloat8_b},
        ),
        "rm_l1_interleaved": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG, {}),
    }
    for form, (shape, dt, lay, mc, kw) in forms.items():
        print(f"HB === {form}", flush=True)
        x = ttnn.from_torch(torch.randn(shape), dtype=dt, layout=lay, device=dev, memory_config=mc)
        M._output = ORIG_OUTPUT
        ref = zl(x, **kw)
        ttnn.synchronize_device(dev)
        call = [c for es, c in sum(M._call_cache.values(), []) if es == x.spec][-1]
        spec, keep = call.spec, call.keep_input_topology
        odt, olay, omc = call.form.dtype, call.form.layout, call.form.memory_config
        M._output = output_raw
        cand = zl(x, **kw)
        ttnn.synchronize_device(dev)
        ok_vals = torch.equal(ttnn.to_torch(cand).float(), torch.zeros(ttnn.to_torch(cand).shape))
        print(f"EQ {form:24s} keep={keep} patched-g6 output vs today: {eq(cand, ref)}  all-zero: {ok_vals}", flush=True)
        print(f"EQ {form:24s} raw alloc+topo (direct)       : {eq(output_raw(x, None, spec, keep), ref)}", flush=True)
        print(
            f"EQ {form:24s} raw empty_like(x, overrides)  : {eq(RAW_EMPTY_LIKE(x, dtype=odt, layout=olay, memory_config=omc), ref)}",
            flush=True,
        )
        if form in ("rm_bf16", "L0_fp32", "hs_l1_fp32", "bf8_override_keepFalse"):
            r = {}
            for rnd in range(2):  # alternate order A B / B A
                order = (
                    [("base", ORIG_OUTPUT), ("raw", output_raw)]
                    if rnd == 0
                    else [("raw", output_raw), ("base", ORIG_OUTPUT)]
                )
                for nm, f in order:
                    M._output = f
                    r.setdefault(f"g6 full call [{nm}]", []).append(t(nm, lambda: zl(x, **kw), sync=True))
            M._output = ORIG_OUTPUT
            r["_output base"] = [t("", lambda: ORIG_OUTPUT(x, None, spec, keep))]
            r["_output raw"] = [t("", lambda: output_raw(x, None, spec, keep))]
            r["raw empty_like(x,overrides)"] = [
                t("", lambda: RAW_EMPTY_LIKE(x, dtype=odt, layout=olay, memory_config=omc))
            ]
            r["raw empty_like(x)"] = [t("", lambda: RAW_EMPTY_LIKE(x))]
            r["stock zeros_like"] = [t("", lambda: ttnn.zeros_like(x, **kw), sync=True)]
            for k, v in r.items():
                print(f"HB {form:24s} {k:34s} " + "  ".join(f"{a:7.2f}" for a in v) + " us/call", flush=True)
        if form == "hs_l1_fp32":
            for free in ("drop", "dealloc"):
                a, f = [], []
                for _ in range(5):
                    gc.collect()
                    t0 = time.perf_counter()
                    L = [output_raw(x, None, spec, keep) for _ in range(40)]
                    t1 = time.perf_counter()
                    if free == "dealloc":
                        for o in L:
                            ttnn.deallocate(o)
                    del L
                    t2 = time.perf_counter()
                    a.append((t1 - t0) / 40 * 1e6)
                    f.append((t2 - t1) / 40 * 1e6)
                print(
                    f"HB hs split n=40 raw alloc {statistics.median(a):6.2f}  free({free}) {statistics.median(f):6.2f}",
                    flush=True,
                )
    M._output = ORIG_OUTPUT
    ttnn.close_device(dev)


main()
