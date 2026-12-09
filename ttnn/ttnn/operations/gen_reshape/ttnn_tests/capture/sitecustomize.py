"""G6_CAPTURE=<jsonl>: after `import ttnn`, wrap ttnn.reshape to record the full call form of every call (input spec,
storage, arguments, keywords) and whether gen_reshape (strict) refuses it, then run native. Dev tool for Refinement 7."""
import importlib.abc, importlib.machinery, os, sys

if os.environ.get("G6_CAPTURE"):

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "ttnn":
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return None
            orig = spec.loader.exec_module

            def exec_module(module, _orig=orig):
                _orig(module)
                try:
                    import gen_capture

                    gen_capture.install()
                except Exception as e:
                    print("gen_capture: install failed: %r" % (e,), file=sys.stderr)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Hook())
