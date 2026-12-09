# Before the first zeros_like test: deallocate every live L1 ttnn.Tensor (what earlier failed tests left alive), report who held them.
import gc, sys, pytest, ttnn

_DONE = []


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    if "zeros_like" in item.nodeid and not _DONE:
        _DONE.append(1)
        gc.collect()
        live = [o for o in gc.get_objects() if isinstance(o, ttnn.Tensor)]
        l1 = []
        for t in live:
            try:
                if (
                    ttnn.is_tensor_storage_on_device(t)
                    and t.is_allocated()
                    and t.memory_config().buffer_type == ttnn.BufferType.L1
                ):
                    l1.append(t)
            except Exception:
                pass
        holders = set()
        for t in l1[:3]:
            for r in gc.get_referrers(t):
                holders.add(type(r).__name__ + (":" + r.f_code.co_name if hasattr(r, "f_code") else ""))
        open("/tmp/r5/l1free.log", "a").write(
            (f"\nL1FREE: {len(l1)} live L1 tensors; holders: {sorted(holders)}") + "\n"
        )
        if "L1FREE_DO" in __import__("os").environ:
            for t in l1:
                ttnn.deallocate(t)
            v = ttnn.get_memory_view(item.funcargs["device"], ttnn.BufferType.L1)
            open("/tmp/r5/l1free.log", "a").write(
                (f"L1FREE: after free alloc_per_bank={v.total_bytes_allocated_per_bank}") + "\n"
            )
