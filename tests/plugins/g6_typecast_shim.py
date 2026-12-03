# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Pytest plugin: switch `ttnn.typecast` to `g6_typecast` for ttnn's own unit tests and count refusals.

    scripts/run_safe_pytest.sh --run-all <ttnn test files> -p tests.plugins.g6_typecast_shim

Every Python call of `ttnn.typecast` goes to `ttnn.operations.g6_typecast.g6_typecast`. A call g6_typecast raises on
is a refusal: it is recorded (reason + call form) and re-raised, so the test fails. With G6_SHIM_RECORD_ONLY=1 a
refused call instead runs the stock op (discovery mode, to list every refused form in one run; the module itself has
no fallback). The tally goes to the terminal summary and, when G6_SHIM_LOG is set, one JSON line per call to that file.
"""

from __future__ import annotations

import collections
import json
import os

import pytest

_STATS = collections.Counter()
_REASONS = collections.Counter()
_FORMS = {}


def _describe(value):
    import ttnn

    if isinstance(value, ttnn.Tensor):
        try:
            on_device = value.storage_type() == ttnn.StorageType.DEVICE
            mem = value.memory_config() if on_device else None
            return {
                "shape": list(value.shape),
                "padded": list(value.padded_shape),
                "dtype": str(value.dtype),
                "layout": str(value.layout),
                "device": on_device,
                "mem": str(mem.memory_layout) + "/" + str(mem.buffer_type) if mem is not None else None,
                "shard": str(mem.shard_spec) if mem is not None and mem.shard_spec is not None else None,
            }
        except Exception as exc:  # noqa: BLE001
            return {"tensor": repr(exc)}
    if isinstance(value, ttnn.MemoryConfig):
        return {"mem": str(value.memory_layout) + "/" + str(value.buffer_type), "shard": str(value.shard_spec)}
    return repr(value)


def pytest_configure(config):
    import ttnn
    import importlib

    g6_module = importlib.import_module("ttnn.operations.g6_typecast.g6_typecast")

    native = ttnn.typecast
    if hasattr(g6_module, "NATIVE_FALLBACK"):  # pre-refinement module: measure the strict entry point
        g6_module.NATIVE_FALLBACK = False
    record_only = os.environ.get("G6_SHIM_RECORD_ONLY", "0") not in ("", "0")
    log_path = os.environ.get("G6_SHIM_LOG")

    def shim(*args, **kwargs):
        form = {
            "args": [_describe(a) for a in args],
            "kwargs": {k: _describe(v) for k, v in kwargs.items()},
        }
        _STATS["calls"] += 1
        try:
            out = g6_module.g6_typecast(*args, **kwargs)
            _STATS["answered"] += 1
            form["result"] = "answered"
            return out
        except Exception as exc:  # noqa: BLE001 — every raise of g6_typecast is a refusal
            reason = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"[:240]
            _STATS["refused"] += 1
            _REASONS[reason] += 1
            _FORMS.setdefault(reason, form)
            form["result"] = reason
            if record_only:
                return native(*args, **kwargs)
            raise
        finally:
            if log_path:
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(form, default=str) + "\n")

    # Keep the registered op's metadata reachable (ttnn.get_golden_function(ttnn.typecast), comparison mode, ...).
    for attr in dir(native):
        if not attr.startswith("__"):
            try:
                setattr(shim, attr, getattr(native, attr))
            except Exception:  # noqa: BLE001
                pass
    shim.__wrapped__ = native
    ttnn.typecast = shim


def pytest_terminal_summary(terminalreporter):
    tr = terminalreporter
    tr.write_sep("=", "g6_typecast shim")
    tr.write_line(f"calls={_STATS['calls']} answered={_STATS['answered']} refused={_STATS['refused']}")
    for reason, n in _REASONS.most_common():
        tr.write_line(f"  {n:5d}x {reason}")
        tr.write_line(f"         form: {json.dumps(_FORMS[reason], default=str)[:400]}")
