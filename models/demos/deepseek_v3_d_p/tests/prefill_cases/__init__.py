# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Test cases are model modules. Importing the registry must not load any model."""

import json
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path

TWO_STAGE_MODELS = ("mistral_large_4", "mistral_5_flash")


def get_case(name):
    return import_module(f"{__name__}.{name}")


@dataclass(frozen=True)
class StageProfile:
    """Independent pins for a two-stage Galaxy. Production parameters come from its runner manifest."""

    name: str
    layers: tuple[int, int]
    slots: dict[int, int]  # User slots by forward width, excluding scratch.
    planes: int
    relay: bool
    verify: bool
    payload: int  # Adapter minimum. The MoE combine row can require a larger packet.
    small_l1: int
    capacity: int
    gate: str

    def device_params(self, **overrides):
        from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_x_device_params

        return torus_x_device_params(
            fabric_payload_size=model_fabric_payload(self.name), l1_small_size=self.small_l1, **overrides
        )

    def device_case(self, *values, id, marks=(), **overrides):
        import pytest

        device = self.device_params(**overrides)
        topology = pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4")
        return pytest.param((4, 4), device, *values, id=f"{self.name}-4x4-{id}", marks=(*marks, topology))

    def manifest(self, width=1):
        if width not in self.slots:
            raise ValueError(f"{self.name} has no F{width} manifest")
        suffix = "_packed" if width > 1 else ""
        return Path(__file__).resolve().parents[2] / "tt/runners/manifests" / f"{self.name}_4x4{suffix}.json"

    def env(self, width=1):
        return json.loads(self.manifest(width).read_text(encoding="utf-8"))["env"]

    def params(self, rank, width=1, **overrides):
        from models.demos.common.prefill.adapter import PrefillRunParams
        from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS

        env = self.env(width)
        return replace(
            PrefillRunParams(
                mesh_shape=(int(env["PREFILL_SP"]), int(env["PREFILL_TP"])),
                first_layer_idx=sum(self.layers[:rank]),
                num_layers=self.layers[rank],
                is_first_rank=rank == 0,
                is_last_rank=rank == 1,
                kv_only_last_layer=rank == 1,
                max_seq_len=int(env["PREFILL_MAX_SEQ_LEN"]),
                chunk_size=int(env["PREFILL_CHUNK_SIZE"]),
                num_users=int(env["PREFILL_NUM_USERS"]),
                capacity_factor=self.capacity,
                num_links=2,
                gate_mode_name=self.gate,
                weight_cache_path=None,
                sp_axis=SP_AXIS,
                tp_axis=TP_AXIS,
                tp_shard_kv=env["PREFILL_TP_SHARD_KV"] == "1",
                use_trace=env["PREFILL_USE_TRACE"] == "1",
                forward_chunks=width,
            ),
            **overrides,
        )


def stage_widths():
    return [(name, width) for name in TWO_STAGE_MODELS for width in get_case(name).STAGE.slots]


def token_slab(mesh, base, width, *, tp_deduped=False, dtype=None, layout=None):
    """Physical metadata for one SP-first KV or index page, including Blackhole DRAM alignment."""
    from types import SimpleNamespace

    import ttnn

    placements = [ttnn.PlacementShard(2), ttnn.PlacementShard(2) if tp_deduped else ttnn.PlacementReplicate()]
    slab = SimpleNamespace(
        shape=(1, 1, 32, width),
        dtype=dtype if dtype is not None else ttnn.bfloat8_b,
        layout=layout if layout is not None else ttnn.TILE_LAYOUT,
        device=lambda: None,
        buffer_address=lambda: base,
        tensor_topology=lambda: SimpleNamespace(distribution_shape=lambda: mesh, placements=lambda: placements),
    )
    if slab.layout == ttnn.ROW_MAJOR_LAYOUT:
        row_bytes = width * {ttnn.fp8_e4m3: 1, ttnn.bfloat16: 2}[slab.dtype]
        slab.buffer_aligned_page_size = lambda: -(-row_bytes // 64) * 64
    return slab


def gathered_stage(mesh, rank, first_layer, count, base_addr):
    """Simulate the stage metadata gathered by the migration driver."""
    import ttnn

    rows, cols = mesh
    return {
        "rank": rank,
        "first_layer": first_layer,
        "count": count,
        "base_addr": base_addr,
        "num_banks": 8,
        "host_tag": 0xABC0000 + rank,
        "fnids": [[ttnn.FabricNodeId(ttnn.MeshId(rank), r * cols + c) for c in range(cols)] for r in range(rows)],
    }
