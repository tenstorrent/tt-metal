# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import random

import seaborn as sns
from loguru import logger

# Python zones and messages go to Tracy through ttnn's bindings. ttnn was removed from tt-metal, so without an
# installed ttnn they are not recorded: the markers below do nothing (the profiled script still runs, and device and
# C++ host data are still captured).
try:
    import ttnn

    PYTHON_ZONES_AVAILABLE = True
except ImportError:
    ttnn = None
    PYTHON_ZONES_AVAILABLE = False
    logger.warning("ttnn is not available: Python function/line zones and signposts are not sent to Tracy")


def hex_to_int(color):
    return int(color[1:], 16)


plotColors = sns.color_palette("deep").as_hex()
plotColorOne = random.choice(plotColors)
plotColors.remove(plotColorOne)
plotColorTwo = random.choice(plotColors)
plotColors.remove(plotColorTwo)
plotColorThree = random.choice(plotColors)
plotColors.remove(plotColorThree)
plotColorFour = random.choice(plotColors)

plotColorOne = hex_to_int(plotColorOne)
plotColorTwo = hex_to_int(plotColorTwo)
plotColorThree = hex_to_int(plotColorThree)
plotColorFour = hex_to_int(plotColorFour)

callStack = []


def tracy_send_message(message):
    if PYTHON_ZONES_AVAILABLE:
        ttnn.tracy_message(message)


def tracy_marker_line(frame, event, args):
    global callStack
    if not PYTHON_ZONES_AVAILABLE:
        return None
    if event == "call":
        callStack.append("call")
        ttnn.start_tracy_zone(f"{frame.f_code.co_filename}", f"PY_FUNC_{frame.f_code.co_name}", frame.f_lineno)
    elif event == "return":
        while callStack and callStack.pop() == "line":
            ttnn.stop_tracy_zone(color=plotColorThree)
        if (
            "ttnn_profiler_wrapper.py" in f"{frame.f_code.co_filename}"
            and frame.f_locals
            and "local_name" in frame.f_locals.keys()
        ):
            ttnn.stop_tracy_zone(f"PY_TT_LIB_{frame.f_locals['local_name']}", plotColorTwo)
        else:
            ttnn.stop_tracy_zone(color=plotColorOne)
    elif event == "line":
        if "ttnn_profiler_wrapper.py" not in f"{frame.f_code.co_filename}":
            if callStack and callStack[-1] == "line":
                ttnn.stop_tracy_zone(color=plotColorThree)
            else:
                callStack.append("line")
            ttnn.start_tracy_zone(f"{frame.f_code.co_filename}", f"PY_LINE_{frame.f_code.co_name}", frame.f_lineno)

    return tracy_marker_line


def tracy_marker_func(frame, event, args):
    if not PYTHON_ZONES_AVAILABLE:
        return
    if event in ["call", "c_call"]:
        ttnn.start_tracy_zone(f"{frame.f_code.co_filename}", f"PY_FUNC_{frame.f_code.co_name}", frame.f_lineno)
    elif event in ["return", "c_return", "c_exception"]:
        if (
            "ttnn_profiler_wrapper.py" in f"{frame.f_code.co_filename}"
            and frame.f_locals
            and "local_name" in frame.f_locals.keys()
        ):
            ttnn.stop_tracy_zone(f"PY_TT_LIB_{frame.f_locals['local_name']}", plotColorTwo)
        else:
            ttnn.stop_tracy_zone(color=plotColorOne)


def finish_all_zones():
    if not PYTHON_ZONES_AVAILABLE:
        return
    while not ttnn.stop_tracy_zone(color=plotColorFour):
        pass
