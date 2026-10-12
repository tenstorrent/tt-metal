# t446 harness hooks; the tree and the test stay unmodified.
# T446_LOSSLESS=1: switch models.tt_dit.utils.video.X264_OPTIONS to lossless (qp 0) as soon as that module is imported,
#   so each exported mp4 decodes to exactly the yuv420p frames libx264 was given. Both export paths (float rgb24 and
#   on-device yuv420p) read the dict at call time; the timing table does not include export.
# T446_YUV_NARROW=1: PR 60209 head's yuv_d2h calls rgb_to_yuv(wide_rows=True), which refuses T > 32 (LTX has T=145,
#   job 945). wide_rows only changes the writer's row buffering (same compute kernel, same pixels), so calls with
#   T > 32 are sent with wide_rows=False, the path t48 ships.
import os
import sys
import importlib.abc
import importlib.machinery


class _After(importlib.abc.MetaPathFinder):
    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def find_spec(self, name, path, target=None):
        if name != self.name:
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def _exec(module):
            exec_module(module)
            self.fn(module)

        spec.loader.exec_module = _exec
        return spec


def _lossless(module):
    module.X264_OPTIONS.clear()
    module.X264_OPTIONS.update({"preset": "ultrafast", "qp": "0"})
    print(f"[t446] lossless export: {module.__name__}.X264_OPTIONS = {module.X264_OPTIONS}", flush=True)


def _narrow(module):
    exp = module.ttnn.experimental
    orig = exp.rgb_to_yuv

    def rgb_to_yuv(x, *args, **kwargs):
        if kwargs.get("wide_rows") and x.shape[-1] > 32:
            kwargs["wide_rows"] = False
            if not getattr(rgb_to_yuv, "_said", False):
                rgb_to_yuv._said = True
                print(f"[t446] rgb_to_yuv: T={x.shape[-1]} > 32, wide_rows=False", flush=True)
        return orig(x, *args, **kwargs)

    exp.rgb_to_yuv = rgb_to_yuv
    print("[t446] yuv narrow shim installed", flush=True)


if os.environ.get("T446_LOSSLESS") == "1":
    sys.meta_path.insert(0, _After("models.tt_dit.utils.video", _lossless))
if os.environ.get("T446_YUV_NARROW") == "1":
    sys.meta_path.insert(0, _After("models.tt_dit.utils.yuv_d2h", _narrow))
