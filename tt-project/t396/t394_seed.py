# t394 pytest plugin (-p t394_seed): the Turbo e2e test hard-codes SEED = 0. T394_SEED overrides that
# module global before the test runs, so the test file itself stays unmodified.
import os


def pytest_collection_modifyitems(config, items):
    seed = os.environ.get("T394_SEED")
    if seed is None:
        return
    for item in items:
        item.module.SEED = int(seed)
    print(f"[t394] SEED={int(seed)}", flush=True)
