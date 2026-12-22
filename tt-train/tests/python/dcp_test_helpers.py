# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared host-only test helpers for DCP canonical assignment and format loader tests."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace
from typing import Any

import numpy as np

import ttml.distributed_checkpointing as dcp

__all__ = [
    "StubModelHarness",
    "make_fake_dcp_entry",
    "make_fake_tensor_info",
    "per_shard_fused",
    "stub_canonical_model",
]


def make_fake_tensor_info(
    key: str,
    shape: tuple[int, ...],
    *,
    dtype: str = "F32",
    role: str = "param",
    live_keys: tuple[str, ...] | None = None,
) -> dcp.TensorInfo:
    """Build a replicated host-side ``dcp.TensorInfo`` for device-free format tests."""
    label = dcp.Label.normalized([dcp.Placement.replicate()], [1], [(0,)], rank=len(shape))
    prefixed = key if key.startswith("model/") else f"model/{key}"
    return dcp.TensorInfo(
        key=prefixed,
        role=role,
        dtype=dtype,
        layout="TILE",
        label=label,
        local_shape=shape,
        transform=dcp.Identity(),
        live_keys=(prefixed,) if live_keys is None else live_keys,
        tp_split=(1,) * len(shape),
    )


def make_fake_dcp_entry(
    key: str,
    shape: tuple[int, ...],
    *,
    dtype: str = "F32",
    role: str = "param",
    live_keys: tuple[str, ...] | None = None,
    chunks: list[dcp.Chunk] | None = None,
) -> dcp.Entry:
    """Build a replicated ``dcp.Entry`` whose *key* is already full (e.g. ``"model/M/w"`` or ``"optimizer/..."``)."""
    label = dcp.Label.normalized([dcp.Placement.replicate()], [1], [(0,)], rank=len(shape))
    return dcp.Entry(
        key=key,
        role=role,
        dtype=dtype,
        layout="TILE",
        global_shape=shape,
        canonical_shape=shape,
        transform=dcp.Identity(),
        label=label,
        tp_split=(1,) * len(shape),
        chunks=[] if chunks is None else chunks,
        live_keys=(key,) if live_keys is None else live_keys,
    )


def per_shard_fused(canonical: np.ndarray, sizes, shards: int, dim: int) -> np.ndarray:
    """The device-layout array a model with ``shards`` TP shards holds for a weight fused from ``sizes`` segments:
    shard ``j`` holds piece ``j`` of every segment, in segment order, the way ColumnParallelLinear lays it out. Built
    by slicing, independently of ``fused_segments``."""
    starts = np.cumsum((0,) + tuple(sizes[:-1]))
    pieces = []
    for j in range(shards):
        for g, size in enumerate(sizes):
            n = size // shards
            lo = starts[g] + j * n
            pieces.append(np.take(canonical, range(lo, lo + n), axis=dim))
    return np.concatenate(pieces, axis=dim)


@dataclass
class StubModelHarness:
    """In-memory stub model wired into ``ttml.distributed_checkpointing._canonical`` for device-free tests."""

    model: Any
    placed: dict[str, np.ndarray]
    reshard_calls: list[int]
    cached_shards: dict[str, object]
    fsdp_state: Any
    live_tensors: list[Any]


def stub_canonical_model(
    monkeypatch,
    param_shapes: dict[str, tuple[int, ...]] | None = None,
    *,
    dtypes: dict[str, str] | None = None,
    tied_aliases: dict[str, tuple[str, ...]] | None = None,
    tp_splits: dict[str, tuple[int, ...]] | None = None,
    transforms: dict[str, Any] | None = None,
    roles: dict[str, str] | None = None,
    live_tensors: list[Any] | None = None,
    mesh_shape: tuple[int, ...] = (1,),
    coords: list[tuple[int, ...]] | None = None,
    spec_fn=None,
    has_hf_spec: bool = True,
    place_fn=None,
) -> StubModelHarness:
    """Patch ``_canonical``'s model/device hooks once for device-free canonical assign and format tests."""
    from ttml.distributed_checkpointing import _canonical as canonical_mod
    from ttml.distributed_checkpointing._state_dict import LOGICAL_DTYPES, LiveTensor

    if has_hf_spec and spec_fn is None and live_tensors is None:
        raise ValueError("pass spec_fn when has_hf_spec=True")

    placed: dict[str, np.ndarray] = {}
    reshard_calls = [0]
    cached_shards: dict[str, object] = {"dummy": object()}
    fsdp_state = SimpleNamespace(_cached_shards=cached_shards)
    mesh_coords = [tuple(c) for c in product(*(range(d) for d in mesh_shape))]

    if live_tensors is None:
        assert param_shapes is not None, "pass param_shapes or live_tensors"
        built_live = []
        for name, shape in param_shapes.items():
            label = dcp.Label.normalized(
                [dcp.Placement.replicate()] * len(mesh_shape),
                list(mesh_shape),
                mesh_coords,
                rank=len(shape),
            )
            dt = (dtypes or {}).get(name, "F32")
            aliases = (tied_aliases or {}).get(name, ())
            live_keys = tuple(sorted({f"model/{name}", *(f"model/{a}" for a in aliases)}))
            tinfo = dcp.TensorInfo(
                key=f"model/{name}",
                role=(roles or {}).get(name, "param"),
                dtype=dt,
                layout="TILE",
                label=label,
                local_shape=shape,
                transform=(transforms or {}).get(name, dcp.Identity()),
                tp_split=(tp_splits or {}).get(name, (1,) * len(shape)),
                live_keys=live_keys,
            )
            built_live.append(LiveTensor(key=f"model/{name}", tensor=None, info=tinfo, fused_name=False))
        live_tensors = built_live

    def fake_collect_names(_m, include_buffers: bool = False):
        selected = [lt for lt in live_tensors if include_buffers or lt.info.role == "param"]
        primaries = tuple(lt.key[len("model/") :] for lt in live_tensors if lt.info.role == "param")
        entries = [(lt.key, lt.info.live_keys, lt.key[len("model/") :]) for lt in selected]
        return primaries, dcp.alias_map(entries, "model/")

    def fake_reshard(_m):
        reshard_calls[0] += 1
        return [fsdp_state]

    def default_place(lt, shards, _dev, _loc):
        carrier_arr = next(iter(shards.values()))
        logical = LOGICAL_DTYPES[lt.info.dtype]
        placed[lt.key[len("model/") :]] = carrier_arr.view(logical).copy()

    local = coords if coords is not None else mesh_coords
    monkeypatch.setattr(canonical_mod, "collect_model_names", fake_collect_names)
    monkeypatch.setattr(canonical_mod, "reshard_fsdp_modules", fake_reshard)
    monkeypatch.setattr(canonical_mod, "collect_model", lambda _m: live_tensors)
    monkeypatch.setattr(canonical_mod, "mesh_device", lambda: SimpleNamespace(shape=mesh_shape))
    monkeypatch.setattr(canonical_mod, "local_coords", lambda: local)
    monkeypatch.setattr(canonical_mod, "_place", place_fn or default_place)
    monkeypatch.setattr(canonical_mod, "check_label_unchanged", lambda lt, when: None)

    if has_hf_spec and spec_fn is not None:

        class StubModel:
            def __init__(self):
                self.config = SimpleNamespace()

            @classmethod
            def hf_spec(cls, _cfg, names=None):
                return spec_fn(names)

        model: Any = StubModel()
    else:

        class NoSpecModel:
            def __init__(self):
                self.config = SimpleNamespace()

        model = NoSpecModel()

    return StubModelHarness(model, placed, reshard_calls, cached_shards, fsdp_state, live_tensors)
