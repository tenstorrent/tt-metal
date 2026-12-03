# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace M1 (relpf/pone/audit_trace.md §10.2): P's sibling models of other chunk sizes share every
checkpoint-derived device weight BY REFERENCE with the main model (no second upload).

The main model's build runs under ``recording(mesh)``: each labelled weight site (``shared(mesh, key, make)``) uploads
as before and is remembered under its key. A sibling's build runs under ``reusing(mesh)``: the same site hands back the
main model's tensor and uploads nothing. Keys are (layer, label, host shape, device dtype): a site whose weight is not
the main model's (another transform, another shape) refuses instead of guessing. Outside both contexts, ``shared`` is
``make()`` (the default path, unchanged). Load-time tables and zero buffers are not weights and never go through here.
"""

from __future__ import annotations

from contextlib import contextmanager

_REC: dict = {}  # id(mesh) -> {key: device tensor}
_MODE: list = [None]  # None | "record" | "reuse"
_STATS: dict = {"recorded": 0, "reused": 0}
_SEEN: dict = (
    {}
)  # (layer, site) -> occurrences in the current context (both builds run the same code in the same order)


def mode():
    return _MODE[0]


@contextmanager
def recording(mesh):
    prev = _MODE[0]
    _MODE[0] = "record"
    _SEEN.clear()
    _REC.setdefault(id(mesh), {})
    try:
        yield
    finally:
        _MODE[0] = prev


@contextmanager
def reusing(mesh):
    if id(mesh) not in _REC:
        raise RuntimeError("weight_share: reusing before the main model recorded its weights on this mesh")
    prev = _MODE[0]
    _MODE[0] = "reuse"
    _SEEN.clear()
    try:
        yield
    finally:
        _MODE[0] = prev


def key(layer, label: str, host_shape=None, dtype=None) -> tuple:
    return (layer, str(label), tuple(int(v) for v in host_shape) if host_shape is not None else None, str(dtype))


def site_key(site: str, host_shape, extra=None) -> tuple:
    """a key for a weight site that has no label of its own: the layer being loaded (common.set_load_layer), the site
    (class.attribute), its occurrence within that layer in this build, the host shape and ``extra`` (dtype / mapper)"""
    from .common import _LOADING

    layer = _LOADING["layer"]
    n = _SEEN.get((layer, site), 0)
    _SEEN[(layer, site)] = n + 1
    return (layer, f"{site}#{n}", tuple(int(v) for v in host_shape), str(extra))


def shared(mesh, k: tuple, make):
    """``make()`` (the upload) under no context; recorded under ``recording``; the recorded tensor under ``reusing``."""
    m = _MODE[0]
    if m is None:
        return make()
    reg = _REC.setdefault(id(mesh), {})
    if m == "reuse":
        t = reg.get(k)
        if t is None:
            near = [x for x in reg if x[:2] == k[:2]]
            raise KeyError(f"weight_share: {k} was not recorded by the main model (same layer / label: {near[:3]})")
        _STATS["reused"] += 1
        return t
    if k in reg:
        raise KeyError(f"weight_share: {k} recorded twice (two sites share a key)")
    t = make()
    reg[k] = t
    _STATS["recorded"] += 1
    return t


def site(mesh, name: str, host_shape, extra, make):
    """``shared`` under ``site_key(name, host_shape, extra)``: the one-line form for the weight sites"""
    return shared(mesh, site_key(name, host_shape, extra), make)


def stats() -> dict:
    return dict(_STATS, sites=sum(len(v) for v in _REC.values()))


def clear(mesh=None) -> None:
    if mesh is None:
        _REC.clear()
    else:
        _REC.pop(id(mesh), None)
