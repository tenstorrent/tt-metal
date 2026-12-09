"""Runs at interpreter start (this directory is on PYTHONPATH only for the 'with changes' runs).
With G6_SHIM=1 it waits for `import ttnn` to finish and then installs the group-6 shim (g6_shim.py, same folder).
Without G6_SHIM=1 it does nothing, so the 'without' runs never load it."""
import importlib.abc
import importlib.machinery
import os
import sys

if os.environ.get("G6_SHIM") == "1":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "ttnn":
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.machinery.PathFinder.find_spec(name, path)
            finally:
                pass
            if spec is None or spec.loader is None:
                return None
            loader = spec.loader
            orig_exec = loader.exec_module

            def exec_module(module, _orig=orig_exec):
                _orig(module)
                try:
                    import g6_shim

                    g6_shim.install()
                except Exception as e:  # never break the import of ttnn
                    print("g6_shim: install failed: %r" % (e,), file=sys.stderr)

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Hook())
