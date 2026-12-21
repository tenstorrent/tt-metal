# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf-bucket router of an op, copied by eval/perf_buckets.py into the op's package as _variant_router.py.

A perf-bucketed eval run tuned the op once per group of its perf cases (a "bucket"), each in its own copy:
variants/<bucket>/. The package keeps no code of its own besides this router; install() wraps the op's entry point so
that every call runs exactly one bucket's copy:

- the caller names it: `op(..., variant="<bucket>")` (OVERRIDE; the rule is not consulted);
- otherwise the routing rule picks it: _variant_routes.RULE, a small decision tree over the call's features
  (features() below). A tree has a bucket at every leaf, so it covers every call: there is no default.

A rule node is {"feature": name, "gt": number, "then": node, "else": node} (numeric: the feature's value above the
threshold takes "then"), {"feature": name, "in": [values], "then": ..., "else": ...} (categorical), or a leaf
{"bucket": name}. A feature name joined by "*" is the product of its numeric parts (`input_tensor.rows*weight.cols`).

This file runs in production: it imports nothing but the standard library and the routing table next to it.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import math
import os
import sys

try:
    from . import _variant_routes as _routes
except ImportError:  # imported where it was written (eval/), not from an op package: no table
    _routes = None

# Record mode: append {"nodeid", "signature"} of every call to this file.
RECORD_ENV = "EVAL_ROUTE_RECORD"
# The keyword a caller picks a bucket with. Not passed on to the variant.
OVERRIDE = "variant"
# Measurement hook: with it set, every call runs this bucket's copy (the harness measures each copy on every perf case
# through the merged op, eval/run_eval.py merge_perf_buckets). Never set in production.
FORCE_ENV = "EVAL_ROUTE_FORCE"

_COMPUTE_ATTRS = (
    "math_fidelity",
    "math_approx_mode",
    "fp32_dest_acc_en",
    "packer_l1_acc",
    "dst_full_sync_en",
    "bfp8_pack_precise",
)


def _memory_config(mc) -> tuple:
    shard = getattr(mc, "shard_spec", None)
    return ("memory_config", str(mc.buffer_type), str(mc.memory_layout), None if shard is None else str(shard))


def canonical(value):
    """A hashable, process-independent stand-in for one argument: tensors by shape, dtype, layout and placement;
    memory and compute configs by their fields; enums by name; plain values as they are; any other object by its type
    (a mesh device, a semaphore)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(canonical(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), canonical(v)) for k, v in value.items()))
    memory_config = getattr(value, "memory_config", None)
    if callable(memory_config) and hasattr(value, "shape") and hasattr(value, "dtype"):
        try:
            placement = _memory_config(memory_config())
        except Exception:  # noqa: BLE001 — a host tensor has no device placement
            placement = None
        shape = tuple(int(d) for d in value.shape)
        return ("tensor", shape, str(value.dtype), str(getattr(value, "layout", None)), placement)
    if hasattr(value, "buffer_type") and hasattr(value, "memory_layout"):
        return _memory_config(value)
    if hasattr(value, "math_fidelity"):
        return ("compute",) + tuple((a, str(getattr(value, a))) for a in _COMPUTE_ATTRS if hasattr(value, a))
    name = getattr(value, "name", None)
    if isinstance(name, str) and hasattr(value, "value"):
        return f"{type(value).__name__}.{name}"
    return type(value).__name__


def _items(fn, args, kwargs) -> tuple:
    """Every parameter of `fn` (defaults filled in) by name, canonicalized."""
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
        bound.apply_defaults()
        items = list(bound.arguments.items())
    except (TypeError, ValueError):
        items = [(f"#{i}", a) for i, a in enumerate(args)] + sorted(kwargs.items())
    return tuple((name, canonical(v)) for name, v in items)


def signature(fn, args, kwargs) -> str:
    """The call's canonical items as text (eval/perf_bucket_rules.py reads features from it)."""
    return repr(_items(fn, args, kwargs))


def features(items) -> dict:
    """The call's features, from its canonical items: for a tensor parameter <p>, <p>.rows (the product of every dim
    but the last), <p>.cols (the last dim), <p>.dtype and <p>.buffer (its buffer type); for a memory config <p>,
    <p>.buffer; for a compute config <p>, <p>.<field> per field; every other parameter by its name. Numbers stay
    numbers, None stays None, everything else is its canonical text."""
    out: dict = {}
    for name, v in items:
        if isinstance(v, tuple) and v and v[0] == "tensor":
            shape = tuple(v[1])
            out[f"{name}.rows"] = max(1, math.prod(shape[:-1])) if shape else 1
            out[f"{name}.cols"] = shape[-1] if shape else 1
            out[f"{name}.dtype"] = v[2]
            out[f"{name}.buffer"] = v[4][1] if v[4] else None
        elif isinstance(v, tuple) and v and v[0] == "memory_config":
            out[f"{name}.buffer"] = v[1]
        elif isinstance(v, tuple) and v and v[0] == "compute":
            for field, value in v[1:]:
                out[f"{name}.{field}"] = value
        elif v is None or isinstance(v, (bool, int, float, str)):
            out[name] = v
        else:
            out[name] = repr(v)
    return out


def value(feats: dict, name: str):
    """A feature's value; a name joined by "*" is the product of its parts (None when a part is missing or not a
    number)."""
    if "*" not in name:
        return feats.get(name)
    out = 1
    for part in name.split("*"):
        v = feats.get(part)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        out *= v
    return out


def bucket_of(rule: dict, feats: dict) -> str:
    """The leaf of the rule a call's features reach."""
    node = rule
    while "bucket" not in node:
        v = value(feats, node["feature"])
        if "gt" in node:
            taken = isinstance(v, (int, float)) and not isinstance(v, bool) and v > node["gt"]
        else:
            taken = v in node["in"]
        node = node["then"] if taken else node["else"]
    return node["bucket"]


def variant_for(fn, args, kwargs) -> str:
    """The bucket the routing rule sends a call to."""
    return bucket_of(_routes.RULE, features(_items(fn, args, kwargs)))


def _record(fn, args, kwargs) -> None:
    path = os.environ.get(RECORD_ENV)
    if not path:
        return
    current = os.environ.get("PYTEST_CURRENT_TEST", "")
    nodeid = current.rsplit(" (", 1)[0] if current else ""
    with open(path, "a") as f:
        f.write(json.dumps({"nodeid": nodeid, "signature": signature(fn, args, kwargs)}) + "\n")


def install(namespace: dict, name: str):
    """Wrap namespace[name] (the op's entry point as one variant defines it, imported by the package __init__) with
    the router and return the wrapper. Submodules of the package that hold the same function get the wrapper too, so
    every import path routes. Idempotent."""
    base = namespace[name]
    if getattr(base, "__perf_router__", False):
        return base
    package = namespace["__name__"]
    takes_override = OVERRIDE in inspect.signature(base).parameters

    @functools.wraps(base)
    def routed(*args, **kwargs):
        chosen = None if takes_override else kwargs.pop(OVERRIDE, None)
        chosen = chosen or os.environ.get(FORCE_ENV) or None
        _record(base, args, kwargs)
        if chosen is not None:
            if chosen not in _routes.BUCKETS:
                raise ValueError(f"{name}: {OVERRIDE}={chosen!r} is not a bucket of this op "
                                 f"(buckets: {', '.join(sorted(_routes.BUCKETS))})")
            bucket = chosen
        else:
            bucket = variant_for(base, args, kwargs)
        module = importlib.import_module(f"{package}.variants.{_routes.BUCKETS[bucket]}")
        return getattr(module, name)(*args, **kwargs)

    routed.__perf_router__ = True
    for mod_name, mod in list(sys.modules.items()):
        inside = mod_name.startswith(package + ".") and not mod_name[len(package) :].startswith(".variants")
        if inside and getattr(mod, name, None) is base:
            setattr(mod, name, routed)
    return routed
