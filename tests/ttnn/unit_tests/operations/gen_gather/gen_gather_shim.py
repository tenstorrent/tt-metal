# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: ttnn.gather -> gen_gather for any test session (Refinement 4).

    PYTHONPATH=tests/ttnn/unit_tests/operations/gen_gather scripts/run_safe_pytest.sh --run-all \
        tests/ttnn/unit_tests/operations/data_movement/test_gather.py -p gen_gather_shim

Every ttnn.gather call goes to gen_gather. A call gen_gather raises on is replayed on stock ttnn.gather (the original
operation object, kept here): when stock raises too, the call is invalid for both and gen_gather's error is re-raised
(the test expects an error); when stock succeeds, it is a REFUSAL - counted, logged with its call form, and

  G6_GATHER_SHIM=strict (default): re-raised (the test fails);
  G6_GATHER_SHIM=record:           answered by stock so the session goes on (discovery only);
  G6_GATHER_SHIM=compare:          as strict, and every call gen_gather answers is also run on stock and compared
                                  (shape, padded shape, dtype, layout, memory config, values); a difference is
                                  logged as a MISMATCH and gen_gather's output is returned.

G6_GATHER_SHIM_LOG=<path> appends one JSON line per refusal / mismatch. The session prints the counts at the end.
G6_GATHER_SHIM_FORMS=<path> appends the call form of every call gen_gather answers and of every call both raise on.
"""

from __future__ import annotations

import json
import os
import traceback

_STATE = {"calls": 0, "refusals": 0, "both_raise": 0, "mismatches": 0}


def memory_config_desc(mc):
    """JSON-able form of a MemoryConfig. ND shard specs are spelled out (MemoryConfig.to_json cannot write their
    shard shape); everything else is MemoryConfig.to_json. Inverse: memory_config_from_desc."""
    import ttnn

    if mc.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED and mc.nd_shard_spec is not None:
        spec = mc.nd_shard_spec
        return {
            "buffer_type": str(mc.buffer_type).split(".")[-1],
            "shard_shape": [int(v) for v in spec.shard_shape],
            "grid": spec.grid.to_json(),
            "orientation": str(spec.orientation).split(".")[-1],
            "strategy": str(spec.shard_distribution_strategy).split(".")[-1],
        }
    return mc.to_json()


def memory_config_from_desc(desc):
    import ttnn

    if isinstance(desc, dict):
        spec = ttnn.NdShardSpec(
            ttnn.Shape(desc["shard_shape"]),
            ttnn.CoreRangeSet.from_json(desc["grid"]),
            getattr(ttnn.ShardOrientation, desc["orientation"]),
            getattr(ttnn.ShardDistributionStrategy, desc["strategy"]),
        )
        return ttnn.MemoryConfig(getattr(ttnn.BufferType, desc["buffer_type"]), spec)
    return ttnn.MemoryConfig.from_json(desc)


def _describe(value):
    import ttnn

    if isinstance(value, ttnn.Tensor):
        on_device = ttnn.is_tensor_storage_on_device(value)
        out = {
            "tensor": True,
            "shape": [int(d) for d in value.shape],
            "padded": [int(d) for d in value.padded_shape],
            "dtype": str(value.dtype),
            "layout": str(value.layout),
            "memory_config": memory_config_desc(value.memory_config()) if on_device else None,
        }
        if value.dtype in (ttnn.uint32, ttnn.int32) and len(value.shape) == 1 and int(value.shape[0]) <= 8:
            try:
                out["values"] = [int(v) for v in ttnn.to_torch(value).reshape(-1).tolist()]
            except Exception:  # noqa: BLE001  (a collect pass that dispatches nothing)
                out["values"] = None
        return out
    if isinstance(value, ttnn.MemoryConfig):
        return {"memory_config": memory_config_desc(value)}
    if isinstance(value, ttnn.CoreRangeSet):
        return {"core_range_set": value.to_json()}
    if isinstance(value, (list, tuple)):
        return [_describe(v) for v in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return repr(value)[:300]


def _compare(gen_out, stock_out):
    """'' when the two outputs agree on everything the contract names, else what differs."""
    import torch
    import ttnn

    for what, a, b in (
        ("shape", list(gen_out.shape), list(stock_out.shape)),
        ("padded_shape", list(gen_out.padded_shape), list(stock_out.padded_shape)),
        ("dtype", gen_out.dtype, stock_out.dtype),
        ("layout", gen_out.layout, stock_out.layout),
        ("memory_config", gen_out.memory_config(), stock_out.memory_config()),
    ):
        if a != b:
            return f"{what}: g6 {a} vs stock {b}"
    a, b = ttnn.to_torch(gen_out), ttnn.to_torch(stock_out)
    if a.shape != b.shape:
        return f"host shape: g6 {tuple(a.shape)} vs stock {tuple(b.shape)}"
    if a.numel() and not torch.equal(
        a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8)
    ):
        return "values differ"
    return ""


def _log(log_path, kind, exc_text, where, args, kwargs):
    if not log_path:
        return
    with open(log_path, "a") as f:
        f.write(
            json.dumps(
                {
                    "kind": kind,
                    "test": os.environ.get("PYTEST_CURRENT_TEST", "?"),
                    "error": exc_text[:600],
                    "where": where,
                    "args": _describe(list(args)),
                    "kwargs": {k: _describe(v) for k, v in kwargs.items()},
                }
            )
            + "\n"
        )


def _install():
    import importlib

    import ttnn

    gen_module = importlib.import_module("ttnn.operations.gen_gather.gen_gather")
    stock = ttnn.gather
    if getattr(stock, "_gen_shim", False):
        return
    mode = os.environ.get("G6_GATHER_SHIM", "strict")
    log_path = os.environ.get("G6_GATHER_SHIM_LOG")
    forms_path = os.environ.get("G6_GATHER_SHIM_FORMS")

    def shim(*args, **kwargs):
        _STATE["calls"] += 1
        try:
            out = gen_module.gen_gather(*args, **kwargs)
        except Exception as gen_exc:  # noqa: BLE001
            try:
                native = stock(*args, **kwargs)
            except Exception:  # noqa: BLE001
                _STATE["both_raise"] += 1
                _log(forms_path, "both_raise", f"{type(gen_exc).__name__}: {gen_exc}", "", args, kwargs)
                raise gen_exc
            _STATE["refusals"] += 1
            _log(
                log_path,
                "refusal",
                f"{type(gen_exc).__name__}: {gen_exc}",
                traceback.format_exception(gen_exc)[-2][-400:],
                args,
                kwargs,
            )
            if mode == "record":
                return native
            raise
        if forms_path:
            _log(forms_path, "answered", "", "", args, kwargs)
        if mode == "compare" and "out" not in kwargs:
            try:
                diff = _compare(out, stock(*args, **kwargs))
            except Exception as exc:  # noqa: BLE001
                diff = f"compare failed: {type(exc).__name__}: {exc}"
            if diff:
                _STATE["mismatches"] += 1
                _log(log_path, "mismatch", diff, "", args, kwargs)
        return out

    shim.__doc__ = stock.__doc__
    shim._gen_shim = True
    shim._stock = stock
    ttnn.gather = shim


def pytest_configure(config):
    _install()


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(
        "G6_GATHER_SHIM: calls={calls} refusals={refusals} both_raise={both_raise} mismatches={mismatches}".format(
            **_STATE
        )
    )
