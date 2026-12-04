# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: route ttnn.untilize through g6_untilize (G6U_SHIM=g6) or record stock calls (G6U_SHIM=record).

Load with `-p tests.ttnn.unit_tests.operations.g6_untilize.ttnn_calls.untilize_shim_plugin` (or via PYTHONPATH).
Every call is appended as one JSON line to $G6U_SHIM_LOG: input form, kwargs, and the result (output form or the
exception). In g6 mode a raise of g6_untilize where stock does not raise counts as a refusal; the session summary
prints the counts.
"""

import json
import os

import pytest
import ttnn

_MODE = os.environ.get("G6U_SHIM", "record")
_LOG = os.environ.get("G6U_SHIM_LOG", "/tmp/g6u_shim_calls.jsonl")
_STATS = {"calls": 0, "refused": 0, "g6_raised": 0}
_CURRENT = {"nodeid": None}
_STOCK = ttnn.untilize


def _mc_json(mc):
    """Everything needed to rebuild the MemoryConfig (to_json drops the ND shard shape)."""
    d = {"memory_layout": str(mc.memory_layout), "buffer_type": str(mc.buffer_type)}
    if mc.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED or (
        mc.nd_shard_spec is not None and mc.shard_spec is None
    ):
        nd = mc.nd_shard_spec
        d["nd_shard_shape"] = list(nd.shard_shape)
        d["grid"] = _crs_json(nd.grid)
        d["orientation"] = str(nd.orientation)
        d["distribution"] = str(nd.shard_distribution_strategy)
    elif mc.shard_spec is not None:
        ss = mc.shard_spec
        d["shard_shape"] = list(ss.shape)
        d["grid"] = _crs_json(ss.grid)
        d["orientation"] = str(ss.orientation)
    return d


def _crs_json(crs):
    if crs is None:
        return None
    return [[[r.start.x, r.start.y], [r.end.x, r.end.y]] for r in crs.ranges()]


def _tensor_form(t):
    if not isinstance(t, ttnn.Tensor):
        return {"type": type(t).__name__}
    form = {
        "shape": list(t.shape),
        "padded_shape": list(t.padded_shape),
        "dtype": str(t.dtype),
        "layout": str(t.layout),
        "on_device": bool(ttnn.is_tensor_storage_on_device(t)),
    }
    if form["on_device"]:
        form["memory_config"] = _mc_json(t.memory_config())
    try:
        form["tile"] = list(t.tile.tile_shape)
    except Exception:
        pass
    return form


def _call_form(args, kwargs):
    kw = {}
    for k, v in kwargs.items():
        if k == "memory_config":
            kw[k] = None if v is None else _mc_json(v)
        elif k == "sub_core_grids":
            kw[k] = _crs_json(v)
        else:
            kw[k] = v if isinstance(v, (bool, int, float, str, type(None))) else repr(v)
    return {
        "input": _tensor_form(args[0]) if args else _tensor_form(kwargs.get("input_tensor")),
        "n_args": len(args),
        "kwargs": kw,
    }


def _run(fn, args, kwargs):
    try:
        out = fn(*args, **kwargs)
        return out, None
    except Exception as exc:  # noqa: BLE001
        return None, exc


def _shim(*args, **kwargs):
    record = {"nodeid": _CURRENT["nodeid"], "mode": _MODE, **_call_form(args, kwargs)}
    _STATS["calls"] += 1
    if _MODE == "g6":
        from ttnn.operations.g6_untilize import g6_untilize

        out, exc = _run(g6_untilize, args, kwargs)
        if exc is not None:
            _STATS["g6_raised"] += 1
            _, stock_exc = _run(_STOCK, args, kwargs)
            record["g6_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            record["stock_raises"] = stock_exc is not None
            if stock_exc is None:
                _STATS["refused"] += 1
                record["refused"] = True
        else:
            record["output"] = _tensor_form(out)
    else:
        out, exc = _run(_STOCK, args, kwargs)
        if exc is not None:
            record["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        else:
            record["output"] = _tensor_form(out)
    with open(_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")
    if exc is not None:
        raise exc
    return out


def pytest_configure(config):
    if _MODE == "g6":
        from ttnn.operations.g6_untilize import g6_untilize

        _shim.__doc__ = g6_untilize.__doc__  # tests that read the op's docstring read g6_untilize's
    else:
        _shim.__doc__ = _STOCK.__doc__
    ttnn.untilize = _shim


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _CURRENT["nodeid"] = item.nodeid
    yield


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(
        f"G6U_SHIM mode={_MODE} calls={_STATS['calls']} g6_raised={_STATS['g6_raised']} refused={_STATS['refused']} log={_LOG}"
    )
