# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fake tensors and a bare one-row MoE for the no-device MoE tests (test_production_moe_stage_fences,
test_moe_shared_gate_no_device)."""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from unittest import mock

import models.demos.blackhole.qwen38_flash_next.ttnn.moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
    HIDDEN_SIZE,
    ROUTED_EXPERTS,
    TOP_K,
    Qwen38TTNNMoE,
    Qwen38TTNNMoERowContract,
    Qwen38TTNNMoESyncPolicy,
    Qwen38TTNNRouting,
)


class _FakeTensor:
    _ids = itertools.count(1)

    def __init__(self, name: str, shape):
        self.name = name
        self.shape = tuple(shape)
        self.tensor_id = next(self._ids)


def _bare_moe() -> Qwen38TTNNMoE:
    instance = object.__new__(Qwen38TTNNMoE)
    instance.row_contract = Qwen38TTNNMoERowContract(1)
    instance.rows = 1
    instance.synchronization_policy = Qwen38TTNNMoESyncPolicy.CORRECTNESS_FENCED
    instance.mesh_device = object()
    instance.mesh_contract = mock.Mock()
    instance.tt_ccl = SimpleNamespace(get_num_links=lambda axis: 2)
    instance.weights = object()
    instance.compute_config = object()
    instance.routing_l1_memory_config = object()
    instance.expert_mapping = _FakeTensor("expert_mapping", (4, ROUTED_EXPERTS))
    instance.local_combine_output = _FakeTensor("local_combine_output", (TOP_K, 1, HIDDEN_SIZE))
    instance._owned_buffers_released = False
    instance._poisoned_error = None
    instance._poisoned_device_owners = []
    instance.collective_topology = object()
    instance.split_routed = False
    return instance


def _forward_fixture(module: Qwen38TTNNMoE):
    contract = module.row_contract
    tensors = {
        "hidden_sharded": _FakeTensor("hidden_sharded", contract.hidden_sharded),
        "packed_w0_w1": _FakeTensor("packed_w0_w1", (1,)),
        "packed_w2": _FakeTensor("packed_w2", (1,)),
        "full_hidden": _FakeTensor("full_hidden", contract.full_hidden),
        "scores": _FakeTensor("scores", contract.routing),
        "indices": _FakeTensor("indices", contract.routing),
        "shared_partial": _FakeTensor("shared_partial", contract.full_hidden),
        "routed_partial": _FakeTensor("routed_partial", contract.full_hidden),
        "local_sum": _FakeTensor("local_sum", contract.full_hidden),
        "output": _FakeTensor("output", contract.output_sharded),
    }
    return tensors, Qwen38TTNNRouting(tensors["scores"], tensors["indices"])


def _install_forward_mocks(module, tensors, routing, events, monkeypatch) -> None:
    def route(full, *, hidden_tiles=None, phase_observer=None):
        assert hidden_tiles is None  # the one-row form hands the gathered shard itself to the router
        if phase_observer is not None:
            for phase in (
                "before-router-logits",
                "after-router-logits",
                "before-router-topk",
                "after-router-topk",
            ):
                phase_observer(phase)
        events.append(("route", full.name))
        return routing

    def no_reshard(*_args, **_kwargs):
        raise AssertionError("forward must hand the gathered shard to the linears without a reshard")

    def routed(full, route_result, w01, w2, *, phase_observer=None):
        if phase_observer is not None:
            for phase in (
                "before-routed-dispatch",
                "after-routed-dispatch",
                "before-moe-compute-launch",
                "after-moe-compute-launch",
                "before-selective-reduce",
                "after-selective-reduce",
            ):
                phase_observer(phase)
        events.append(("routed", full.name, route_result is routing, w01.name, w2.name))
        return tensors["routed_partial"]

    module._all_gather_hidden = mock.Mock(
        side_effect=lambda hidden, tile_io=False: events.append(("all-gather", hidden.name)) or tensors["full_hidden"]
    )
    module._route = mock.Mock(side_effect=route)
    module._shared_partial = mock.Mock(
        side_effect=lambda hidden, full, tiles=None: events.append(("shared", hidden.name, full.name))
        or tensors["shared_partial"]
    )
    module._routed_partial = mock.Mock(side_effect=routed)
    monkeypatch.setattr(moe_module.ttnn, "to_memory_config", no_reshard)
    module._synchronize_stage = mock.Mock(side_effect=lambda stage: events.append(("fence", stage)))
    module.mesh_contract.mark_local_partial.side_effect = lambda tensor, **_kwargs: events.append(
        ("mark-local", tensor.name)
    )
    module.mesh_contract.mark_collective_shard.side_effect = lambda tensor, **_kwargs: events.append(
        ("mark-collective", tensor.name)
    )
    monkeypatch.setattr(
        moe_module.ttnn,
        "add",
        lambda left, right, **_kwargs: events.append(("add", left.name, right.name)) or tensors["local_sum"],
    )
    monkeypatch.setattr(
        moe_module,
        "tt_all_reduce",
        lambda tensor, *_args, **_kwargs: events.append(("all-reduce", tensor.name)) or tensors["output"],
    )
    monkeypatch.setattr(
        moe_module.ttnn,
        "deallocate",
        lambda tensor: events.append(("deallocate", tensor.name)),
    )
