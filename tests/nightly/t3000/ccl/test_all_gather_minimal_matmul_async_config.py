# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# all_gather_minimal_matmul_async's own tests live with the Wan 2.2 model, which
# no CI job runs; this rejection test reuses their runner from here, where the
# T3000 CCL job runs every file.

import pytest

import ttnn
from models.tt_dit.tests.models.wan2_2.test_all_gather_minimal_matmul_async import (
    _create_cluster_submesh,
    run_test_linear,
)


@pytest.mark.parametrize(
    "mesh_device, device_params, topology, num_links, num_workers_per_link, sp_axis, tp_axis, core_grid_x, core_grid_y, cluster_axis",
    [
        [
            (2, 4),
            {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 90112},
            ttnn.Topology.Linear,
            1,
            4,
            0,
            1,
            4,
            4,
            1,
        ],
    ],
    ids=["t3k_linear"],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("config_transpose_core_grid", [True, False], ids=["transposed", "not_transposed"])
def test_linear_config_transpose_core_grid_refused(
    mesh_device,
    topology,
    num_links,
    num_workers_per_link,
    sp_axis,
    tp_axis,
    core_grid_x,
    core_grid_y,
    cluster_axis,
    config_transpose_core_grid,
    expect_error,
    monkeypatch,
):
    """MinimalMatmulConfig.transpose_core_grid pins minimal_matmul's grid orientation. This op takes its own
    transpose_core_grid argument and does not read the config's, so it refuses a config that sets it rather
    than silently run the other orientation. run_test_linear builds its own config, so the field is
    injected by wrapping ttnn.MinimalMatmulConfig."""
    original_config = ttnn.MinimalMatmulConfig

    def config_with_transpose_core_grid(**kwargs):
        return original_config(**kwargs, transpose_core_grid=config_transpose_core_grid)

    monkeypatch.setattr(ttnn, "MinimalMatmulConfig", config_with_transpose_core_grid)

    submesh = _create_cluster_submesh(mesh_device, cluster_axis)
    with expect_error(RuntimeError, "must not set MinimalMatmulConfig::transpose_core_grid"):
        run_test_linear(
            submesh,
            M=512,
            K=1024,
            N=512,
            M_block_size=2,
            K_block_size=2,
            N_block_size=2,
            subblock_h=1,
            subblock_w=1,
            topology=topology,
            core_grid=ttnn.CoreCoord(core_grid_x, core_grid_y),
            num_workers_per_link=num_workers_per_link,
            num_links=num_links,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            cluster_axis=cluster_axis,
        )
