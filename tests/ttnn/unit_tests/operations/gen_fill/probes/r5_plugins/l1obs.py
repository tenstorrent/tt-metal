import json, os, pytest, ttnn


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    dev = item.funcargs.get("device")
    if dev is not None:
        v = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
        alloc = [b for b in v.block_table if b["allocated"] == "yes"]
        with open(os.environ["L1OBS_OUT"], "a") as fh:
            fh.write(
                json.dumps(
                    {
                        "id": item.nodeid.split("::")[-1],
                        "alloc_per_bank": v.total_bytes_allocated_per_bank,
                        "nblocks": len(alloc),
                        "largest_free": v.largest_contiguous_bytes_free_per_bank,
                    }
                )
                + "\n"
            )
    yield
