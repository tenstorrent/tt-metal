"""pytest plugin: run a suite against a py_fastpath variant without touching the op files.

  PYTHONPATH=<this dir>:$PYTHONPATH PYFAST_VARIANT=v4_table scripts/run_safe_pytest.sh -p swap_plugin <suite>
Replaces ttnn.operations.g6_zeros_like.g6_zeros_like (the package's public callable) before collection.
"""
import importlib.util
import os


def pytest_configure(config):
    name = os.environ.get("PYFAST_VARIANT", "v4_table")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast.py")
    spec = importlib.util.spec_from_file_location("py_fastpath_fast", path)
    fast = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fast)
    import ttnn.operations.g6_zeros_like as pkg

    pkg.g6_zeros_like = fast.VARIANTS[name]
    config._pyfast = (name, fast)
    print(f"PYFAST swapped g6_zeros_like -> {name}", flush=True)


def pytest_unconfigure(config):
    name, fast = getattr(config, "_pyfast", (None, None))
    if fast is not None:
        fn = fast.VARIANTS[name]
        print(f"PYFAST {name} stats {getattr(fn, 'stats', None)} table_programs {len(fast._TABLE_CACHE)}", flush=True)
