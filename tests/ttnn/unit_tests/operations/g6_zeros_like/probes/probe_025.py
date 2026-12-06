# r01 host breakdown of one g6_zeros_like call (meta operator probe; reads only this op's own host code)
import time, statistics, torch, ttnn
from ttnn.operations.g6_zeros_like import g6_zeros_like as zl
from ttnn.operations.g6_zeros_like import g6_zeros_like as M
import importlib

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
    print(f"HB {name:44s} {statistics.median(reps):7.2f} us/call", flush=True)


for form, (shape, dt, lay, kw) in {
    "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, {}),
    "u16": ((1, 1, 32, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, {"dtype": ttnn.uint16}),
    "L0_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, {}),
}.items():
    print(f"HB === {form}", flush=True)
    x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    o = zl(x, **kw)
    ttnn.synchronize_device(dev)
    t("stock ttnn.zeros_like", lambda: ttnn.zeros_like(x, **kw))
    t("g6 full call", lambda: zl(x, **kw))
    key = None
    t("memo key: device().id()", lambda: x.device().id(), sync=False)
    t("memo key: memory_config()", lambda: x.memory_config(), sync=False)
    t("memo key: tensor.spec", lambda: x.spec, sync=False)
    t("memo key: pd.knobs()", lambda: pd.knobs(), sync=False)
    s = x.spec
    s2 = x.spec
    t("spec == spec", lambda: s == s2, sync=False)
    call = [c for es, c in sum(M._call_cache.values(), []) if es == s][0]
    t("allocate_tensor_on_device", lambda: ttnn.allocate_tensor_on_device(call.spec, dev))
    out = ttnn.allocate_tensor_on_device(call.spec, dev)
    t("update_tensor_topology", lambda: out.update_tensor_topology(x.tensor_topology()), sync=False)
    t("x.tensor_topology()", lambda: x.tensor_topology(), sync=False)
    t("program.descriptor_for(out)", lambda: call.program.descriptor_for(out), sync=False)
    d = call.program.descriptor_for(out)
    t("generic_op only (prebuilt descriptor)", lambda: ttnn.generic_op([out], d))
    t("generic_op, no sync (enqueue only)", lambda: ttnn.generic_op([out], d), n=100, sync=False)
    t("_output (alloc+topology)", lambda: M._output(x, None, call.spec, call.keep_input_topology))
    t("stock, into optional (same out)", lambda: ttnn.zeros_like(x, optional_tensor=out, **kw))
    t("g6, into optional (same out)", lambda: zl(x, optional_tensor=out, **kw))
    t("empty python call", lambda: None, sync=False)
ttnn.close_device(dev)
