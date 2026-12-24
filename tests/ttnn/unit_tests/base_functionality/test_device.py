# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import gc

import pytest

import ttnn
import torch


# The tests below cover the deprecated API that opens devices and resolves dispatch without a MetalEnv, in the
# process-default context. Each runs in its own process, so the default context never shares a process with a
# MetalEnv.


def test_open_device(default_context_process):
    """Simple unit test to test device open/close APIs"""
    default_context_process(
        """
        import pytest
        import ttnn
        with pytest.warns(FutureWarning, match="ttnn.open_device is deprecated"):
            device = ttnn.open_device(device_id=0, num_command_queues=1)
        ttnn.close_device(device)
        """
    )


def test_createdevice_matches_open_device_grid_defaults(default_context_process):
    default_context_process(
        """
        import pytest
        import ttnn
        with pytest.warns(FutureWarning, match="ttnn.open_device is deprecated"):
            device = ttnn.open_device(device_id=0)
        open_device_grid = device.compute_with_storage_grid_size()
        ttnn.close_device(device)
        with pytest.warns(FutureWarning, match="ttnn.CreateDevice is deprecated"):
            device = ttnn.CreateDevice(device_id=0)
        create_device_grid = device.compute_with_storage_grid_size()
        ttnn.close_device(device)
        assert open_device_grid == create_device_grid
        """
    )


def test_dispatch_core_config_defaults_follow_cluster_policy(default_context_process):
    default_context_process(
        """
        import pytest
        import ttnn
        with pytest.warns(FutureWarning, match="ttnn.cluster.get_cluster_type is deprecated"):
            cluster_type = ttnn.cluster.get_cluster_type()
        with pytest.warns(FutureWarning, match="ttnn.DispatchCoreConfig is deprecated"):
            config = ttnn.DispatchCoreConfig()
        eth_default_dispatch_clusters = {
            ttnn.cluster.ClusterType.N300,
            ttnn.cluster.ClusterType.T3K,
            ttnn.cluster.ClusterType.N300_2x2,
        }
        expected_type = (
            ttnn.DispatchCoreType.ETH if cluster_type in eth_default_dispatch_clusters else ttnn.DispatchCoreType.WORKER
        )
        assert config.type == expected_type

        is_blackhole = "blackhole" in ttnn._ttnn.device.get_arch_name()
        expected_axis = ttnn.DispatchCoreAxis.COL if is_blackhole else ttnn.DispatchCoreAxis.ROW
        assert config.axis == expected_axis
        """
    )


def test_dispatch_core_config_constructor_rules(default_context_process):
    default_context_process(
        """
        import pytest
        import ttnn

        deprecated = "ttnn.DispatchCoreConfig is deprecated"
        with pytest.warns(FutureWarning, match=deprecated):
            with pytest.raises(Exception, match="COL axis is not supported for ETH dispatch core type"):  # allow-pytest.raises: runs in a subprocess, without fixtures
                ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH, ttnn.DispatchCoreAxis.COL)

        with pytest.warns(FutureWarning, match=deprecated):
            config = ttnn.DispatchCoreConfig(axis=ttnn.DispatchCoreAxis.COL)
        assert config.type == ttnn.DispatchCoreType.WORKER
        assert config.axis == ttnn.DispatchCoreAxis.COL

        if "blackhole" in ttnn._ttnn.device.get_arch_name():
            with pytest.warns(FutureWarning, match=deprecated):
                with pytest.raises(  # allow-pytest.raises: runs in a subprocess, without fixtures
                    Exception, match="ROW dispatch core axis is not supported for blackhole arch unless fabric tensix MUX"
                ):
                    ttnn.DispatchCoreConfig(
                        axis=ttnn.DispatchCoreAxis.ROW, fabric_tensix_config=ttnn.FabricTensixConfig.DISABLED
                    )
            with pytest.warns(FutureWarning, match=deprecated):
                config = ttnn.DispatchCoreConfig(fabric_tensix_config=ttnn.FabricTensixConfig.MUX)
            assert config.axis == ttnn.DispatchCoreAxis.ROW
        """
    )


def test_manage_device(default_context_process):
    """Simple unit test to test device context manager APIs"""
    default_context_process(
        """
        import pytest
        import ttnn
        with pytest.warns(FutureWarning, match="ttnn.manage_device is deprecated"):
            manager = ttnn.manage_device(0)
        with manager as device:
            pass
        """
    )


def test_hardware_queries_accept_a_device(default_context_process):
    # With a device the queries read that device's MetalEnv; without one they read the process-default context.
    # The device here is opened from the default context, so both forms must agree.
    default_context_process(
        """
        import pytest
        import ttnn
        with pytest.warns(FutureWarning, match="ttnn.open_device is deprecated"):
            device = ttnn.open_device(device_id=0)
        assert ttnn.get_l1_alignment(device) == ttnn.get_l1_alignment()
        assert ttnn.get_dram_alignment(device) == ttnn.get_dram_alignment()
        assert ttnn.get_max_worker_l1_unreserved_size(device) == ttnn.get_max_worker_l1_unreserved_size()
        assert ttnn.get_l1_alignment(device=device) > 0
        ttnn.close_device(device)
        """
    )


def test_env_less_queries_are_deprecated(default_context_process):
    default_context_process(
        """
        import pytest
        import ttnn
        for name, query in [
            ("ttnn.get_num_devices", ttnn.get_num_devices),
            ("ttnn.get_num_pcie_devices", ttnn.get_num_pcie_devices),
            ("ttnn.get_device_ids", ttnn.get_device_ids),
            ("ttnn.get_pcie_device_ids", ttnn.get_pcie_device_ids),
            ("ttnn.GetNumAvailableDevices", ttnn.GetNumAvailableDevices),
            ("ttnn.GetNumPCIeDevices", ttnn.GetNumPCIeDevices),
        ]:
            with pytest.warns(FutureWarning, match=f"{name} is deprecated"):
                query()
        with pytest.warns(FutureWarning, match="SystemMeshDescriptor without env is deprecated"):
            ttnn._ttnn.multi_device.SystemMeshDescriptor()
        """
    )


def test_l1_size(device):
    assert ttnn.get_max_worker_l1_unreserved_size(device) > 1024 * 1024


@pytest.mark.parametrize(
    "device_params",
    [{"worker_l1_size": 16385}],
    indirect=True,
)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b])
def test_worker_l1_size(device, layout, dtype):
    torch_tensor = torch.rand((1, 1, 32, 32), dtype=torch.bfloat16)

    core_grid = ttnn.CoreGrid(y=1, x=1)
    memory_config = ttnn.create_sharded_memory_config(torch_tensor.shape, core_grid, ttnn.ShardStrategy.BLOCK)
    ttnn_tensor = ttnn.from_torch(torch_tensor, dtype=dtype, layout=layout)
    ttnn_tensor = ttnn.to_device(ttnn_tensor, device, memory_config=memory_config)
    ttnn_loop_back_tensor = ttnn.from_device(ttnn_tensor)
    torch_loop_back_tensor = ttnn.to_torch(ttnn_loop_back_tensor)


@pytest.mark.parametrize(
    "device_params",
    [{"worker_l1_size": 16385}],
    indirect=True,
)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
def test_worker_l1_fail(device, layout, dtype, expect_error):
    torch_tensor = torch.rand((1, 1, 32, 1024), dtype=torch.bfloat16)

    core_grid = ttnn.CoreGrid(y=1, x=1)
    memory_config = ttnn.create_sharded_memory_config(torch_tensor.shape, core_grid, ttnn.ShardStrategy.BLOCK)
    ttnn_tensor = ttnn.from_torch(torch_tensor, dtype=dtype, layout=layout)
    with expect_error(RuntimeError, ".*Out of Memory:.*"):
        ttnn_tensor = ttnn.to_device(
            ttnn_tensor,
            device,
            memory_config=memory_config,
        )


@pytest.mark.requires_fast_runtime_mode_off
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16])
def test_dispatch_context_init_and_terminate(mesh_device, dtype, layout):
    tensor = torch.rand((1, 1, 32, 1024), dtype=torch.bfloat16)
    core_grid = ttnn.CoreGrid(y=1, x=1)
    memory_config = ttnn.create_sharded_memory_config(tensor.shape, core_grid, ttnn.ShardStrategy.BLOCK)
    ttnn_tensor = ttnn.from_torch(tensor, dtype=dtype, layout=layout)

    with ttnn.device.setup_fast_dispatch(mesh_device):
        ttnn_tensor = ttnn.to_device(ttnn_tensor, mesh_device, memory_config=memory_config).cpu()

    assert ttnn_tensor.shape == tensor.shape


@pytest.mark.requires_fast_runtime_mode_off
def test_async_sd_state_preserved_across_fd(mesh_device):
    ttnn.enable_asynchronous_slow_dispatch(mesh_device)
    assert ttnn.device.is_asynchronous_slow_dispatch_enabled(mesh_device)

    with ttnn.device.setup_fast_dispatch(mesh_device):
        pass

    assert ttnn.device.is_asynchronous_slow_dispatch_enabled(mesh_device)


_BLOCK_TABLE_KEYS = ("blockID", "address", "size", "prevID", "nextID", "allocated")


def _assert_memory_block_table(view, buffer_type):
    """block_table is a list of dicts, one allocator block, matching memory_reporter.hpp."""
    table = view.block_table
    assert isinstance(table, list) and table, f"{buffer_type} block_table should be a non-empty list, got {table!r}"
    allocated_bytes = 0
    spanned_bytes = 0
    for index, block in enumerate(table):
        assert isinstance(block, dict), f"{buffer_type} block {index} should be a dict, got {block!r}"
        assert set(block) == set(
            _BLOCK_TABLE_KEYS
        ), f"{buffer_type} block {index} keys {sorted(block)} != {list(_BLOCK_TABLE_KEYS)}"
        for key in ("blockID", "address", "size", "prevID", "nextID"):
            value = block[key]
            assert (
                isinstance(value, str) and value.isdigit()
            ), f"{buffer_type} block {index} field {key}={value!r} is not an integer string"
        allocated = block["allocated"]
        assert allocated in (
            "yes",
            "no",
        ), f"{buffer_type} block {index} allocated={allocated!r}, expected 'yes' or 'no'"
        size = int(block["size"])
        spanned_bytes += size
        if allocated == "yes":
            allocated_bytes += size
    assert (
        spanned_bytes == view.total_bytes_per_bank
    ), f"{buffer_type} block sizes sum to {spanned_bytes}, total_bytes_per_bank is {view.total_bytes_per_bank}"
    assert allocated_bytes == view.total_bytes_allocated_per_bank, (
        f"{buffer_type} allocated block sizes sum to {allocated_bytes}, "
        f"total_bytes_allocated_per_bank is {view.total_bytes_allocated_per_bank}"
    )


def test_memory_view_block_table(device):
    """Reading MemoryView.block_table must not raise, and must match the allocator totals."""
    for buffer_type in (ttnn.BufferType.DRAM, ttnn.BufferType.L1):
        view = ttnn.get_memory_view(device, buffer_type)
        assert view.num_banks > 0, f"{buffer_type} num_banks is {view.num_banks}"
        assert view.total_bytes_per_bank > 0, f"{buffer_type} total_bytes_per_bank is {view.total_bytes_per_bank}"
        _assert_memory_block_table(view, buffer_type)
    # L1 small can be a single unallocated zero-size block when that region is unused.
    l1_small = ttnn.BufferType.L1_SMALL
    _assert_memory_block_table(ttnn.get_memory_view(device, l1_small), l1_small)

    before = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    tensor = ttnn.from_torch(
        torch.ones((1, 1, 128, 128), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    after = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    _assert_memory_block_table(after, ttnn.BufferType.DRAM)
    assert after.total_bytes_allocated_per_bank > before.total_bytes_allocated_per_bank, (
        f"DRAM allocated bytes did not grow after allocation: "
        f"before={before.total_bytes_allocated_per_bank} after={after.total_bytes_allocated_per_bank}"
    )
    assert any(
        block["allocated"] == "yes" for block in after.block_table
    ), f"DRAM block_table has no allocated block after allocation: {after.block_table!r}"
    ttnn.deallocate(tensor)


def test_pad_to_tile_shape_removed():
    """ttnn.pad_to_tile_shape has been removed; verify it is no longer accessible."""
    assert not hasattr(ttnn, "pad_to_tile_shape"), (
        "ttnn.pad_to_tile_shape should be removed. "
        "Use ttnn.to_layout(tensor, ttnn.TILE_LAYOUT) or "
        "models.common.tensor_utils.align_shape_to_tile instead."
    )


def _device_tensor_owning_only_device_ref(data, env):
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0], env=env)
    return ttnn.Tensor(
        data.flatten().tolist(), list(data.shape), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )


def test_tensor_ctor_with_memory_config_keeps_device_alive(metal_env):
    data = torch.arange(32 * 32, dtype=torch.float32).reshape(1, 1, 32, 32)
    tensor = _device_tensor_owning_only_device_ref(data, metal_env)
    gc.collect()
    assert torch.equal(ttnn.to_torch(tensor), data)
    device = tensor.device()
    del tensor
    ttnn.close_mesh_device(device)


def test_deallocate_buffers_clears_program_cache(device):
    torch_input = torch.rand((1, 1, 32, 32), dtype=torch.bfloat16) + 0.5

    def run(op):
        input_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
        return ttnn.to_torch(op(input_tensor))

    relu_before = run(ttnn.relu)
    assert device.num_program_cache_entries() > 0

    ttnn.device.DeallocateBuffers(device)
    assert device.num_program_cache_entries() == 0

    run(ttnn.sqrt)
    relu_after = run(ttnn.relu)
    assert torch.equal(relu_before, relu_after)
