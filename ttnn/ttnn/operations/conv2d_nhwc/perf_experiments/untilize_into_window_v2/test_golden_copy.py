"""The golden suite (eval/golden_tests/conv2d_nhwc/test_golden.py) run against this port (./op): the op
package is swapped in sys.modules before the golden modules import it."""
import importlib
import sys

importlib.import_module("ttnn.operations.conv2d_nhwc")
_port = importlib.import_module("ttnn.operations.conv2d_nhwc.perf_experiments.untilize_into_window_v2.op")
sys.modules["ttnn.operations.conv2d_nhwc"] = _port
for _m in [m for m in sys.modules if m.startswith("eval.golden_tests.conv2d_nhwc.")]:
    del sys.modules[_m]

from eval.golden_tests.conv2d_nhwc.test_golden import *  # noqa: E402,F401,F403
import eval.golden_tests.conv2d_nhwc.helpers as _H  # noqa: E402

assert _H.prepare_conv2d_weights is _port.prepare_conv2d_weights
