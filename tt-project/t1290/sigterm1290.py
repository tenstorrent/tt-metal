"""pytest plugin of task #1290's repo-test job (run1290.sh <label> <budget> v1t,repotest <tree>).

The job's clock ends the test with SIGTERM: here it ends as Ctrl-C does, so the fixtures close the device.
The transformer's cached weights load as a cache hit or the test fails: nothing is converted, no leaf is written.
"""
import signal


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def pytest_configure(config):
    signal.signal(signal.SIGTERM, _term)


def pytest_runtest_setup(item):
    cache = getattr(item.module, "cache", None)
    if cache is None or getattr(cache.load_model, "t1290", False):
        return
    load0 = cache.load_model

    def load(tt_model, **kw):
        sub = str(kw.get("subfolder", ""))
        guarded = sub.startswith(("transformer", "comfy_pruned")) and kw.get("get_torch_state_dict") is not None
        if not guarded or tt_model.is_loaded():
            return load0(tt_model, **kw)

        def get():
            raise RuntimeError(f"T1290 the cached weights of {sub} did not load as a cache hit")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        print(f"T1290 transformer weights read from the cache: {sub}", flush=True)
        return load0(tt_model, **kw)

    load.t1290 = True
    cache.load_model = load
