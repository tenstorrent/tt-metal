# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared host-only test helpers for DCP canonical assignment and format loader tests."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import ml_dtypes
import numpy as np

import ttml.distributed_checkpointing as dcp

__all__ = ["StubModelHarness", "per_shard_fused", "stub_canonical_model"]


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
    from ttml.distributed_checkpointing._state_dict import LiveTensor

    placed: dict[str, np.ndarray] = {}
    reshard_calls = [0]
    cached_shards: dict[str, object] = {"dummy": object()}
    fsdp_state = SimpleNamespace(_cached_shards=cached_shards)

    if live_tensors is None:
        assert param_shapes is not None, "pass param_shapes or live_tensors"
        label = dcp.Label.normalized(
            [dcp.Placement.replicate()] * len(mesh_shape), list(mesh_shape), [tuple(0 for _ in mesh_shape)], rank=4
        )
        built_live = []
        alias_entries = []
        for name, shape in param_shapes.items():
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
            alias_entries.append((f"model/{name}", live_keys, name))
        live_tensors = built_live
        param_names_tuple = tuple(param_shapes)
        name_to_primary = dcp.alias_map(alias_entries, "model/")
        monkeypatch.setattr(
            canonical_mod, "collect_model_names", lambda _m, include_buffers=False: (param_names_tuple, name_to_primary)
        )

    def fake_reshard(_m):
        reshard_calls[0] += 1
        return [fsdp_state]

    def default_place(lt, shards, _dev, _loc):
        carrier_arr = next(iter(shards.values()))
        logical = ml_dtypes.bfloat16 if lt.info.dtype == "BF16" else np.float32
        placed[lt.key[len("model/") :]] = carrier_arr.view(logical).copy()

    local = coords if coords is not None else [tuple(0 for _ in mesh_shape)]
    monkeypatch.setattr(canonical_mod, "reshard_fsdp_modules", fake_reshard)
    monkeypatch.setattr(canonical_mod, "collect_model", lambda _m: live_tensors)
    monkeypatch.setattr(canonical_mod, "mesh_device", lambda: SimpleNamespace(shape=mesh_shape))
    monkeypatch.setattr(canonical_mod, "local_coords", lambda: local)
    monkeypatch.setattr(canonical_mod, "_place", place_fn or default_place)
    monkeypatch.setattr(canonical_mod, "check_label_unchanged", lambda lt, when: None)

    if has_hf_spec:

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
