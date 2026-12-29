# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 test parameters and adapter setup shared with K3.1."""

from types import SimpleNamespace

from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import packed_schedule

KV_RECORD_BYTES = 18 * 1088
STATE_WINDOW = 36_864
INDEXED = False
TABLE_LAYERS = 8


def table_cases(model):
    import pytest

    for num_layers, tail in ((24, "mla-last"), (22, "kda-last")):
        yield pytest.param(model, dict(users=1, num_layers=num_layers), id=f"{model}-{tail}")


def published_table(tmp_path, monkeypatch, model, users, num_layers):
    import ttnn
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config
    from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_kda_migration_stages import published_table_path

    path = published_table_path(model, tmp_path, monkeypatch, users, num_layers)
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)
    assert get_adapter(model).cache_kind(table.num_configs()) == "other"
    return SimpleNamespace(
        table=table,
        num_layers=num_layers,
        token_layers=KimiK3Config.mla_layer_ids(),
        state_layers=KimiK3Config.kda_layer_ids(),
        slabs=(),
    )


def hybrid_cache(mesh_device, adapter, params):
    import ttnn
    from models.demos.common.prefill.runners.migration import setup_kv_chunk_table
    from models.demos.deepseek_v3_d_p.tests.kda.utils import native_state_from_global, write_slab_layer
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    hf_config = adapter.load_hf_config()
    params.cache_num_users = adapter.kv_cache_slots(params)
    caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def write_state(patterns):
        kda = caches.kda_states
        for (slot, layer), (carry, history) in patterns.items():
            state = native_state_from_global(mesh_device, kda.geometry, carry, history, params.tp_axis)
            write_slab_layer(mesh_device, kda, state, slot, layer)
            ttnn.deallocate(state.recurrent)
            ttnn.deallocate(state.convolution)

    def publish(table_path):
        runtime = TtKimiK3Runtime.__new__(TtKimiK3Runtime)
        runtime.config, runtime.hf_config, runtime.mesh_device = params, hf_config, mesh_device
        setup_kv_chunk_table(
            runtime,
            caches,
            mesh_device,
            params.mesh_shape,
            rank=0,
            num_ranks=1,
            first_layer_idx=0,
            num_my_layers=params.num_layers,
        )
        return ttnn.experimental.disaggregation.import_from_protobuf_file(str(table_path))

    return SimpleNamespace(
        caches=caches, layers=range(params.num_layers), token_layers=[3, 7], write_state=write_state, publish=publish
    )


def packed_forward(chunk):
    """F2 alternates independent users, same-slot continuations and an empty tail."""
    lengths = [3 * chunk, chunk + 704, 896, 2 * chunk]
    return packed_schedule(chunk, 2, lengths, ((0, 1), (0,), (3, 3), (2, 0), (1,)))
