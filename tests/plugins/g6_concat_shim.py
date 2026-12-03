# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Pytest plugin: answer every ttnn.concat call of a test session with g6_concat.

    pytest -p tests.plugins.g6_concat_shim <ttnn tests that call ttnn.concat>

G6_CONCAT_SHIM_MODE:
  strict    (default) a call g6_concat refuses raises its refusal: the test fails.
  enumerate a refused call is logged and then answered by ttnn's own concat, so the session lists every
            refused call form (used to build the refusal list, never to pass a test).
G6_CONCAT_SHIM_LOG: JSON-lines file of the refused calls (default generated/g6_concat_shim_refusals.jsonl).
At session end the plugin prints "G6_CONCAT_SHIM: calls=<n> refused=<m>".
"""

from __future__ import annotations

import json
import os
import traceback

_MODE = os.environ.get("G6_CONCAT_SHIM_MODE", "strict")
_LOG = os.environ.get("G6_CONCAT_SHIM_LOG", "generated/g6_concat_shim_refusals.jsonl")
_STATS = {"calls": 0, "refused": 0}


def _describe_tensor(t):
    import ttnn

    try:
        mc = t.memory_config()
        shard = None
        if mc.shard_spec is not None:
            shard = {
                "shape": list(mc.shard_spec.shape),
                "grid": str(mc.shard_spec.grid),
                "orient": str(mc.shard_spec.orientation),
            }
        return {
            "shape": list(t.shape),
            "padded": list(t.padded_shape),
            "dtype": str(t.dtype),
            "layout": str(t.layout),
            "mem": str(mc.memory_layout),
            "buf": str(mc.buffer_type),
            "shard": shard,
            "tile": str(t.tile.tile_shape) if t.layout == ttnn.TILE_LAYOUT else None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"repr": repr(exc)}


def _describe_call(args, kwargs):
    tensors = args[0] if args else kwargs.get("tensors", kwargs.get("input_tensors"))
    rest = {k: (str(v) if k != "memory_config" else (str(v) if v is not None else None)) for k, v in kwargs.items()}
    return {
        "tensors": [_describe_tensor(t) for t in (tensors or [])],
        "args": [str(a) for a in args[1:]],
        "kwargs": rest,
    }


class _ConcatShim:
    def __init__(self, native, g6):
        self._native = native
        self._g6 = g6

    @property
    def __doc__(self):  # ttnn's docstring tests read the op's docstring
        return self._native.__doc__

    def __getattr__(self, name):
        return getattr(self._native, name)

    def __call__(self, *args, **kwargs):
        _STATS["calls"] += 1
        try:
            return self._g6(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            native_error = None
            try:
                result = self._native(*args, **kwargs)
            except Exception as nexc:  # noqa: BLE001
                native_error = nexc
            if native_error is not None:
                # ttnn refuses the call too: g6_concat's refusal is ttnn's answer.
                raise exc
            _STATS["refused"] += 1
            record = _describe_call(args, kwargs)
            record["test"] = os.environ.get("PYTEST_CURRENT_TEST", "")
            record["error"] = f"{type(exc).__name__}: {exc}"[:400]
            record["where"] = traceback.format_exc().splitlines()[-3:]
            os.makedirs(os.path.dirname(_LOG) or ".", exist_ok=True)
            with open(_LOG, "a") as f:
                f.write(json.dumps(record) + "\n")
            if _MODE == "enumerate":
                return result
            raise


def pytest_configure(config):
    import ttnn
    import importlib

    module = importlib.import_module("ttnn.operations.g6_concat.g6_concat")

    g6_concat = getattr(module, "_g6_concat_strict", None) or module.g6_concat
    if not isinstance(ttnn.concat, _ConcatShim):
        ttnn.concat = _ConcatShim(ttnn.concat, g6_concat)


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"G6_CONCAT_SHIM: calls={_STATS['calls']} refused={_STATS['refused']}")
