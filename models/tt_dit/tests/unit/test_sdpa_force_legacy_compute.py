# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""SDPAProgramConfig.force_legacy_compute and carried_stats_fp32: the binding, and what validation accepts and refuses.

The op tests need no chip. With TT_METAL_MOCK_CLUSTER_DESC_PATH set to a galaxy cluster descriptor tt-metal
opens a mock mesh: validation and the program factory run, no kernel does. They skip unless it is set, so
they never take a device.
"""

import os

import pytest
import torch

import ttnn

needs_mock = pytest.mark.skipif(
    not os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"),
    reason="mock-device-only test: set TT_METAL_MOCK_CLUSTER_DESC_PATH to a galaxy cluster descriptor",
)
on_mock_line = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [((1, 4), {"fabric_config": ttnn.FabricConfig.FABRIC_1D})],
    indirect=True,
)

HEADS, N_LOCAL, DIM, CHUNK = 2, 128, 64, 64


# Each option with its default and one value that turns it on (carried_stats_fp32 is a mode, 0 to 3).
OPTIONS = pytest.mark.parametrize(
    ("option", "off", "on"), [("force_legacy_compute", False, True), ("carried_stats_fp32", 0, 2)]
)


@OPTIONS
def test_binding_defaults_off_and_can_be_set(option, off, on):
    sizes = dict(compute_with_storage_grid_size=(8, 8), q_chunk_size=CHUNK, k_chunk_size=CHUNK)
    default = getattr(ttnn.SDPAProgramConfig(**sizes), option)
    assert default == off and type(default) is type(off)
    forced = ttnn.SDPAProgramConfig(**sizes, **{option: on})
    assert getattr(forced, option) == on
    assert f"{option}={on}".lower() in repr(forced).lower()


class _Ring:
    """The dense call of the H3 attention on a 1x4 line: full prefill, a zero-length joint, a separate V."""

    def __init__(self, mesh_device):
        self.mesh = mesh_device
        grid = mesh_device.compute_with_storage_grid_size()
        self.worker_grid = (grid.x - 1, grid.y)  # the last column is the CCL's
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        self.semaphores = [ttnn.create_global_semaphore(mesh_device, cores, 0) for _ in range(2)]
        ring = mesh_device.get_num_devices()
        self.n = N_LOCAL * ring
        self.q, self.k, self.v = (self._tensor(self.n, dims=(None, 2)) for _ in range(3))
        self.gathered = [self._tensor(self.n, dims=(None, None), dram=True) for _ in range(2)]

    def _tensor(self, length, *, dims, dram=False, width=DIM):
        if dims == (None, None):
            mapper = ttnn.ReplicateTensorToMesh(self.mesh)
        else:
            mapper = ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=dims)
        return ttnn.from_torch(
            torch.zeros(1, HEADS, length, width),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if dram else None,
            mesh_mapper=mapper,
        )

    def config(self, **overrides):
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.worker_grid,
            q_chunk_size=CHUNK,
            k_chunk_size=CHUNK,
            exp_approx_mode=False,
            **overrides,
        )

    def call(self, program_config, *, fp32=False, joint_length=0, **kwargs):
        joint = None if joint_length is None else self._tensor(joint_length, dims=(None, None))
        return ttnn.transformer.ring_joint_scaled_dot_product_attention(
            self.q,
            self.k,
            self.v,
            joint,
            joint,
            joint,
            persistent_output_buffer_k=self.gathered[0],
            persistent_output_buffer_v=self.gathered[1],
            joint_strategy="rear",
            logical_n=self.n,
            program_config=program_config,
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                self.mesh.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=fp32,
                packer_l1_acc=False,
            ),
            dim=2,
            multi_device_global_semaphore=self.semaphores,
            num_links=1,
            cluster_axis=1,
            mesh_device=self.mesh,
            topology=ttnn.Topology.Linear,
            subdevice_id=None,  # a mock mesh cannot load a sub-device manager
            ccl_core_grid_offset=(self.worker_grid[0], 0),
            use_column_major_ccl=True,
            **kwargs,
        )


@needs_mock
@on_mock_line
def test_dense_call_accepts_it_as_a_program_of_its_own(mesh_device):
    ring = _Ring(mesh_device)
    entries = []
    for program_config, fp32 in [
        (ring.config(), False),
        (ring.config(), False),
        (ring.config(force_legacy_compute=True), False),
        (ring.config(force_legacy_compute=True), False),
        (ring.config(), True),
    ]:
        ring.call(program_config, fp32=fp32)
        entries.append(mesh_device.num_program_cache_entries())
    first = entries[0]
    assert entries == [first, first, first + 1, first + 1, first + 2], entries


@needs_mock
@on_mock_line
@pytest.mark.parametrize(
    ("config", "call", "refusal"),
    [
        ({}, {"joint_length": 32}, "does not support joint tokens"),
        ({}, {"is_causal": True}, "supports only full non-causal prefill"),
        ({}, {"kv_actual_isl": 3 * N_LOCAL}, "does not support KV-pad rotation"),
        ({}, {"sliding_window_size": 64}, "does not support a sliding window"),
        ({}, {"circular_kv_cache": True}, "does not support a circular KV cache"),
        ({"k_splits": 2}, {}, "does not support split KV"),
        ({"matmul_math_fidelity": ttnn.MathFidelity.HiFi4}, {}, "does not support matmul_math_fidelity"),
    ],
    ids=["joint", "causal", "kv_rotation", "sliding", "circular", "split_kv", "program_fidelity"],
)
def test_ring_refuses_what_the_legacy_path_lacks(mesh_device, config, call, refusal, expect_error):
    ring = _Ring(mesh_device)
    with expect_error(RuntimeError, f"force_legacy_compute {refusal}"):
        ring.call(ring.config(force_legacy_compute=True, **config), **call)


@needs_mock
@on_mock_line
def test_ring_refuses_an_attention_sink(mesh_device, expect_error):
    ring = _Ring(mesh_device)
    sink = ring._tensor(1, dims=(None, None), dram=True, width=1)
    # The sink's own check comes first: it refuses every non-streaming compute, forced or fp32.
    with expect_error(RuntimeError, "attention_sink requires streaming compute"):
        ring.call(ring.config(force_legacy_compute=True), joint_length=None, is_causal=True, attention_sink=sink)


@needs_mock
@on_mock_line
def test_dense_call_accepts_each_carried_stats_fp32_mode_as_a_program_of_its_own(mesh_device):
    ring = _Ring(mesh_device)
    entries = []
    for program_config in [
        ring.config(),
        ring.config(carried_stats_fp32=0),
        ring.config(carried_stats_fp32=1),
        ring.config(carried_stats_fp32=2),
        ring.config(carried_stats_fp32=3),
        # A replay takes the program its mode made.
        ring.config(carried_stats_fp32=1),
        ring.config(),
        # Streaming compute, so unlike force_legacy_compute it takes matmul_math_fidelity.
        ring.config(carried_stats_fp32=2, matmul_math_fidelity=ttnn.MathFidelity.HiFi4),
    ]:
        ring.call(program_config)
        entries.append(mesh_device.num_program_cache_entries())
    first = entries[0]
    assert entries == [first, first, first + 1, first + 2, first + 3, first + 3, first + 3, first + 4], entries


@needs_mock
@on_mock_line
@pytest.mark.parametrize(
    ("config", "call", "refusal"),
    [
        ({}, {"fp32": True}, "requires streaming compute"),
        ({"force_legacy_compute": True}, {}, "requires streaming compute"),
        ({}, {"joint_length": 32}, "does not support joint tokens"),
        ({}, {"is_causal": True}, "supports only full non-causal prefill"),
        ({}, {"kv_actual_isl": 3 * N_LOCAL}, "does not support KV-pad rotation"),
        ({}, {"sliding_window_size": 64}, "does not support a sliding window"),
        ({}, {"circular_kv_cache": True}, "does not support a circular KV cache"),
        ({"k_splits": 2}, {}, "does not support split KV"),
        ({"segmented_accumulation": True}, {}, "does not support segmented_accumulation"),
        ({"carried_stats_fp32": 4}, {}, "must be 0"),
    ],
    ids=["fp32", "forced", "joint", "causal", "kv_rotation", "sliding", "circular", "split_kv", "segmented", "mode"],
)
def test_ring_refuses_what_carried_stats_fp32_lacks(mesh_device, config, call, refusal, expect_error):
    ring = _Ring(mesh_device)
    with expect_error(RuntimeError, f"carried_stats_fp32 {refusal}"):
        ring.call(ring.config(**{"carried_stats_fp32": 1, **config}), **call)


@needs_mock
@on_mock_line
@OPTIONS
def test_other_sdpa_ops_refuse_it(mesh_device, option, off, on, expect_error):
    ring = _Ring(mesh_device)
    forced = ring.config(**{option: on})
    refusal = f"{option} is supported only by ring joint SDPA"
    with expect_error(RuntimeError, refusal):
        ttnn.transformer.scaled_dot_product_attention(
            ring.gathered[0],
            ring.gathered[0],
            ring.gathered[1],
            is_causal=False,
            program_config=forced,
        )
    with expect_error(RuntimeError, refusal):
        ttnn.transformer.exp_ring_joint_scaled_dot_product_attention(
            ring.q,
            ring.k,
            ring.v,
            persistent_output_buffer_k=ring.gathered[0],
            persistent_output_buffer_v=ring.gathered[1],
            joint_strategy="rear",
            logical_n=ring.n,
            program_config=forced,
            dim=2,
            multi_device_global_semaphore=ring.semaphores,
            num_links=1,
            cluster_axis=1,
            mesh_device=mesh_device,
            topology=ttnn.Topology.Linear,
        )
