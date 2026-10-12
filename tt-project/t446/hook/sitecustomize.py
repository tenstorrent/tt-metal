# t446: when T446_LOSSLESS=1, switch models.tt_dit.utils.video.X264_OPTIONS to lossless (qp 0) as soon as that
# module is imported, so each exported mp4 decodes to exactly the yuv420p frames libx264 was given. Both export
# paths (float rgb24 and on-device yuv420p) read the dict at call time; the timing table does not include export.
import os
import sys

if os.environ.get("T446_LOSSLESS") == "1":
    import importlib.abc
    import importlib.machinery

    _NAME = "models.tt_dit.utils.video"

    class _Lossless(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _NAME:
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            exec_module = spec.loader.exec_module

            def _exec(module):
                exec_module(module)
                module.X264_OPTIONS.clear()
                module.X264_OPTIONS.update({"preset": "ultrafast", "qp": "0"})
                print(f"[t446] lossless export: {_NAME}.X264_OPTIONS = {module.X264_OPTIONS}", flush=True)

            spec.loader.exec_module = _exec
            return spec

    sys.meta_path.insert(0, _Lossless())
