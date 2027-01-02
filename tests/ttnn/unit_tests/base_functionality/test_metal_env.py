# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import gc
import os
import weakref

import pytest
import torch

import ttnn

# A mock cluster needs no hardware. This is the same descriptor the C++ MetalEnv tests use for one Wormhole chip.
MOCK_WORMHOLE_1_CHIP = "wormhole_N150.yaml"

HAS_PHYSICAL_HARDWARE = os.path.exists("/dev/tenstorrent")


HAS_DEFAULT_MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))


def test_metal_env_mock_queries(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)

    assert env.is_mock_device
    assert env.get_num_available_devices() == 1
    assert env.get_num_pcie_devices() >= 0
    assert env.get_cluster_type() == ttnn.cluster.ClusterType.N150
    desc_path = env.serialize_cluster_descriptor()
    assert isinstance(desc_path, str) and os.path.isfile(desc_path) and os.path.getsize(desc_path) > 0
    assert os.path.commonpath([str(tmp_path), desc_path]) == str(tmp_path)
    assert ".. deprecated:: 0.86" in (ttnn.cluster.serialize_cluster_descriptor.__doc__ or "")

    props = env.get_device_properties()
    assert "wormhole" in props.arch_name.lower()
    assert props.dram_alignment > 0
    assert props.node_local_mem_alignment > 0
    assert props.node_local_mem_size > 0
    assert 0 < props.max_worker_node_local_mem_unreserved_size <= props.node_local_mem_size
    assert props.num_dataflow_buffers > 0


def test_serialize_cluster_descriptor_matches_each_mock_env(tmp_path, monkeypatch):
    """Each MetalEnv serializes its own cluster descriptor rather than a process-global one."""
    import yaml

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    env_wh = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    env_bh = ttnn.MetalEnv(mock_cluster_desc_path="blackhole_P300_both_mmio.yaml")

    wh_path = env_wh.serialize_cluster_descriptor()
    bh_path = env_bh.serialize_cluster_descriptor()
    assert wh_path != bh_path
    assert os.path.commonpath([str(tmp_path), wh_path]) == str(tmp_path)
    assert os.path.commonpath([str(tmp_path), bh_path]) == str(tmp_path)

    with open(wh_path) as f:
        wh_desc = yaml.safe_load(f)
    with open(bh_path) as f:
        bh_desc = yaml.safe_load(f)

    assert wh_desc["arch"] == {0: "wormhole_b0"}
    assert bh_desc["arch"] == {0: "blackhole", 1: "blackhole"}


def test_open_mesh_device_keeps_env_alive():
    """The mesh returned by open_mesh_device(env=...) keeps its MetalEnv alive until the mesh is released."""
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    env_ref = weakref.ref(env)

    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), env=env)
    try:
        del env
        gc.collect()
        # The mesh still holds the env, so it must not have been released.
        assert env_ref() is not None
        assert mesh.get_num_devices() == 1
    finally:
        ttnn.close_mesh_device(mesh)

    del mesh
    gc.collect()
    # With the mesh gone, nothing refers to the env any more.
    assert env_ref() is None


def test_get_device_properties_keeps_env_alive():
    """A properties view returned by get_device_properties() keeps its MetalEnv alive."""
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    env_ref = weakref.ref(env)
    props = env.get_device_properties()

    del env
    gc.collect()
    assert env_ref() is not None
    assert props.dram_alignment > 0

    del props
    gc.collect()
    assert env_ref() is None


@pytest.mark.skipif(
    not (HAS_PHYSICAL_HARDWARE or HAS_DEFAULT_MOCK),
    reason="needs Tenstorrent hardware in /dev/tenstorrent or TT_METAL_MOCK_CLUSTER_DESC_PATH",
)
def test_open_mesh_device_without_env_is_unchanged(default_context_process):
    """env=None keeps opening the mesh in the process-default context, and warns that it is deprecated."""
    default_context_process(
        """
        import pytest
        import ttnn
        with pytest.warns(FutureWarning, match="ttnn.open_mesh_device without env is deprecated"):
            mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1))
        try:
            assert mesh.get_num_devices() == 1
        finally:
            ttnn.close_mesh_device(mesh)
        """
    )


def test_open_mesh_device_rejects_too_many_command_queues(expect_error):
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    with expect_error(ValueError, "num_command_queues must be at most 255"):
        ttnn.open_mesh_device(
            mesh_shape=ttnn.MeshShape(1, 1),
            env=env,
            num_command_queues=256,
        )


needs_physical_hardware = pytest.mark.skipif(
    not HAS_PHYSICAL_HARDWARE, reason="needs Tenstorrent hardware in /dev/tenstorrent"
)


@needs_physical_hardware
def test_second_physical_env_raises_instead_of_blocking(metal_env_provider, expect_error):
    metal_env_provider.release()
    real_env = ttnn.MetalEnv()
    with expect_error(RuntimeError, "already holds the physical devices"):
        ttnn.MetalEnv()
    # The process-default context counts as a physical MetalEnv too.
    with pytest.warns(FutureWarning, match="ttnn.DispatchCoreConfig is deprecated"):
        with expect_error(RuntimeError, "already holds the physical devices"):
            ttnn.DispatchCoreConfig()
    del real_env
    gc.collect()
    # Once the first one is gone, the devices can be claimed again.
    assert not ttnn.MetalEnv().is_mock_device


@needs_physical_hardware
def test_real_and_mock_env_meshes_in_one_process(metal_env):
    """A mesh on the physical cluster and a mesh on a mock cluster can be open in the same process."""
    real_env = metal_env
    mock_env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    assert not real_env.is_mock_device
    assert mock_env.is_mock_device

    real_mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), env=real_env)
    mock_mesh = None
    try:
        mock_mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), env=mock_env)
        assert real_mesh.get_num_devices() == 1
        assert mock_mesh.get_num_devices() == 1
    finally:
        if mock_mesh is not None:
            ttnn.close_mesh_device(mock_mesh)
        ttnn.close_mesh_device(real_mesh)


@pytest.fixture
def mesh_owned_context_env(metal_env_provider):
    """A physical MetalEnv whose first mesh opens before anything reads its system mesh, so the mesh owns the
    MetalContext and destroys it on close. The shared test env always owns its context instead."""
    metal_env_provider.release()
    env = ttnn.MetalEnv()
    yield env
    del env
    gc.collect()


def _run_cached_op(device):
    tensor = ttnn.from_torch(torch.ones(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    assert ttnn.to_torch(ttnn.add(tensor, tensor))[0, 0] == 2


@needs_physical_hardware
def test_closed_mesh_with_cached_programs_can_be_released(mesh_owned_context_env):
    """Closing a mesh that owns its MetalContext frees its devices; its cached programs must not outlive them."""
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[0], env=mesh_owned_context_env)
    _run_cached_op(mesh)
    ttnn.close_mesh_device(mesh)
    del mesh
    gc.collect()


@needs_physical_hardware
def test_closed_mesh_with_uncached_programs_can_be_released(mesh_owned_context_env):
    """With the program cache disabled, the command queues hold the programs they ran until the mesh closes; they must
    not outlive the devices either."""
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[0], env=mesh_owned_context_env)
    mesh.disable_and_clear_program_cache()
    _run_cached_op(mesh)
    assert mesh.num_program_cache_entries() == 0
    ttnn.close_mesh_device(mesh)
    del mesh
    gc.collect()


def _compile_copy(mesh):
    """Compiles (ttnn.experimental.compile_generic_op) a one-core DRAM-to-DRAM copy of a tile on `mesh`."""
    tile_bytes = 2 * 1024
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    tensors = [
        ttnn.from_torch(torch.ones(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh) for _ in range(2)
    ]
    reader_args, writer_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    reader_args[0][0] = [tensors[0].buffer_address(), 1, 0]
    writer_args[0][0] = [tensors[1].buffer_address(), 1, 0]
    kernels = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow"
    descriptor = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=f"{kernels}/reader_unary_interleaved_start_id.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core,
                compile_time_args=ttnn.TensorAccessorArgs(tensors[0]).get_compile_time_args(),
                runtime_args=reader_args,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{kernels}/writer_unary_interleaved_start_id.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core,
                compile_time_args=[0] + ttnn.TensorAccessorArgs(tensors[1]).get_compile_time_args(),
                runtime_args=writer_args,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=[
            ttnn.CBDescriptor(
                total_size=2 * tile_bytes,
                core_ranges=core,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=tile_bytes)
                ],
            )
        ],
    )
    return ttnn.experimental.compile_generic_op(tensors, descriptor)


@needs_physical_hardware
def test_closed_mesh_with_compiled_programs_can_be_released(mesh_owned_context_env):
    """TTNN caches compiled programs per mesh, apart from the program cache; closing the mesh drops them before the
    MetalContext deletes the devices."""
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[0], env=mesh_owned_context_env)
    compiled = _compile_copy(mesh)
    del compiled
    ttnn.close_mesh_device(mesh)
    del mesh
    gc.collect()


@needs_physical_hardware
def test_mesh_with_compiled_programs_closes_with_a_sub_device_manager_loaded(mesh_owned_context_env):
    """Closing a mesh does not require the default sub-device manager, even when it has compiled programs."""
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[0], env=mesh_owned_context_env)
    compiled = _compile_copy(mesh)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))])
    mesh.load_sub_device_manager(mesh.create_sub_device_manager([ttnn.SubDevice([cores])], 3200))
    ttnn.close_mesh_device(mesh)
    del compiled
    del mesh
    gc.collect()


@needs_physical_hardware
def test_compiled_program_outliving_its_closed_mesh_can_be_released(mesh_owned_context_env):
    """A caller may hold a compiled program past the close of a mesh that owned its MetalContext, which deleted the
    devices. Releasing it then must not touch them: the CBs went with the devices, so it frees none."""
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[0], env=mesh_owned_context_env)
    compiled = _compile_copy(mesh)
    ttnn.close_mesh_device(mesh)
    del mesh
    gc.collect()
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        del compiled
        gc.collect()
    finally:
        graph = ttnn.graph.end_graph_capture()
    assert not any(node["node_type"] == "circular_buffer_deallocate_all" for node in graph)


@needs_physical_hardware
def test_submesh_outliving_its_closed_parent_can_be_released(mesh_owned_context_env):
    """A submesh that outlives the close of its parent is closed with it, so releasing it later is safe."""
    if mesh_owned_context_env.get_num_available_devices() < 2:
        pytest.skip("needs 2 devices")
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), physical_device_ids=[0, 1], env=mesh_owned_context_env)
    submesh = mesh.create_submesh(ttnn.MeshShape(1, 1))
    _run_cached_op(submesh)
    ttnn.close_mesh_device(mesh)
    del mesh
    del submesh
    gc.collect()


def _all_gather_matches_input(mesh):
    num_devices = mesh.get_num_devices()
    torch_input = torch.randn(1, 1, 32, 32 * num_devices).bfloat16().float()
    tensor = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3),
    )
    gathered = ttnn.all_gather(tensor, dim=3, cluster_axis=0)
    for device_tensor in ttnn.get_device_tensors(gathered):
        assert torch.equal(ttnn.to_torch(device_tensor), torch_input)


@needs_physical_hardware
@pytest.mark.parametrize("env_owns_context", [False, True], ids=["mesh_owned_context", "env_owned_context"])
def test_fabric_mesh_reopened_in_same_env_runs_ccl(mesh_owned_context_env, env_owns_context):
    """Closing a fabric mesh tears its fabric down. The next mesh opened in the env gets the configured fabric back;
    without it, its CCL ops waited forever."""
    env = mesh_owned_context_env
    num_devices = env.get_num_available_devices()
    if num_devices < 2:
        pytest.skip("needs 2 devices")
    env.configure_fabric(ttnn.FabricConfig.FABRIC_1D)
    if env_owns_context:
        ttnn._ttnn.multi_device.SystemMeshDescriptor(env)
    for _ in range(2):
        mesh = ttnn.open_mesh_device(ttnn.MeshShape(num_devices, 1), env=env)
        try:
            assert ttnn.get_fabric_config(mesh) == ttnn.FabricConfig.FABRIC_1D
            _all_gather_matches_input(mesh)
        finally:
            ttnn.close_mesh_device(mesh)
        del mesh
        gc.collect()


def test_open_mesh_device_overload_with_env_opens_in_given_env():
    """The env overload of the nanobind open_mesh_device opens a mesh in the env it is given."""
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    mesh = ttnn._ttnn.multi_device.open_mesh_device(
        env=env,
        l1_small_size=0,
        trace_region_size=0,
        num_command_queues=1,
        dispatch_core_type=ttnn.DispatchCoreType.WORKER,
        mesh_shape=ttnn.MeshShape(1, 1),
    )
    try:
        assert mesh.get_num_devices() == 1
        # N150 has an 8x9 worker grid; WORKER ROW dispatch reserves one row -> 8x8 compute grid.
        grid = mesh.compute_with_storage_grid_size()
        assert (grid.x, grid.y) == (8, 8)
    finally:
        ttnn.close_mesh_device(mesh)


def test_submesh_keeps_env_alive_after_root_wrapper_is_dropped():
    """A submesh returned by create_submesh / create_submeshes / get_submeshes keeps its MetalEnv alive."""
    for get_child in (
        lambda m: m.create_submesh(ttnn.MeshShape(1, 1)),
        lambda m: m.create_submeshes(ttnn.MeshShape(1, 1))[0],
        lambda m: (m.create_submesh(ttnn.MeshShape(1, 1)), m.get_submeshes()[0])[1],
    ):
        env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
        env_ref = weakref.ref(env)
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), env=env)
        child = get_child(mesh)
        del mesh, env
        gc.collect()
        try:
            assert env_ref() is not None
            assert child.get_num_devices() == 1
        finally:
            ttnn.close_mesh_device(child)
        del child
        gc.collect()
        assert env_ref() is None


MOCK_WORMHOLE_N300 = "wormhole_N300.yaml"
WORKER = ttnn.DispatchCoreType.WORKER
ETH = ttnn.DispatchCoreType.ETH
ROW = ttnn.DispatchCoreAxis.ROW
COL = ttnn.DispatchCoreAxis.COL


def opened_compute_grid(desc, mesh_shape, **dispatch_request):
    """(x, y) compute_with_storage_grid_size of a mesh in a fresh mock env."""
    env = ttnn.MetalEnv(mock_cluster_desc_path=desc)
    mesh = ttnn.open_mesh_device(mesh_shape=mesh_shape, env=env, **dispatch_request)
    try:
        assert mesh.get_num_devices() == mesh_shape.mesh_size()
        grid = mesh.compute_with_storage_grid_size()
        return (grid.x, grid.y)
    finally:
        ttnn.close_mesh_device(mesh)


@pytest.mark.parametrize(
    "desc, mesh_shape, request_, expected_grid",
    [
        # N300 has an 8x8 worker grid: ETH leaves 8x8, WORKER+ROW reserves 1 row (8x7), WORKER+COL reserves 1 col (7x8).
        # N150 has an 8x9 worker grid: WORKER+ROW reserves 1 row (8x8), WORKER+COL reserves 1 col (7x9), ETH caps at 8x8.
        (MOCK_WORMHOLE_1_CHIP, (1, 1), {}, (8, 8)),
        (MOCK_WORMHOLE_N300, (1, 2), {}, (8, 8)),
        (MOCK_WORMHOLE_N300, (1, 2), {"dispatch_core_type": WORKER}, (8, 7)),
        (MOCK_WORMHOLE_N300, (1, 2), {"dispatch_core_type": WORKER, "dispatch_core_axis": COL}, (7, 8)),
        (MOCK_WORMHOLE_1_CHIP, (1, 1), {"dispatch_core_type": ETH}, (8, 8)),
        (MOCK_WORMHOLE_N300, (1, 2), {"dispatch_core_axis": ROW}, (8, 8)),
        (MOCK_WORMHOLE_1_CHIP, (1, 1), {"dispatch_core_type": WORKER, "dispatch_core_axis": COL}, (7, 9)),
    ],
    ids=["n150-default", "n300-default", "n300-worker", "n300-worker-col", "n150-eth", "n300-row", "n150-worker-col"],
)
def test_open_mesh_device_with_env_resolves_dispatch_request(desc, mesh_shape, request_, expected_grid):
    """Requested fields are kept; each unset field is chosen for the board of the env."""
    assert opened_compute_grid(desc, ttnn.MeshShape(*mesh_shape), **request_) == expected_grid


def test_open_mesh_device_with_env_rejects_eth_with_col(expect_error):
    with expect_error(RuntimeError, "COL dispatch core axis is not supported for ETH"):
        opened_compute_grid(MOCK_WORMHOLE_N300, ttnn.MeshShape(1, 2), dispatch_core_type=ETH, dispatch_core_axis=COL)


def test_open_mesh_device_without_env_rejects_dispatch_request(expect_error):
    """The process-default context resolves dispatch with different rules, so the env-only arguments need env."""
    with expect_error(TypeError, "dispatch_core_type and dispatch_core_axis require env"):
        ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), dispatch_core_type=WORKER)
    with expect_error(TypeError, "dispatch_core_type and dispatch_core_axis require env"):
        ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), dispatch_core_axis=ROW)


def test_configure_fabric_applies_to_env_until_a_mesh_opens(expect_error):
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_N300)
    assert env.fabric_config == ttnn.FabricConfig.DISABLED
    env.configure_fabric(ttnn.FabricConfig.FABRIC_1D)
    assert env.fabric_config == ttnn.FabricConfig.FABRIC_1D
    env.configure_fabric(ttnn.FabricConfig.DISABLED)

    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 2), env=env)
    try:
        with expect_error(RuntimeError, "configure_fabric\\(\\) is not allowed after"):
            env.configure_fabric(ttnn.FabricConfig.FABRIC_1D)
    finally:
        ttnn.close_mesh_device(mesh)


def test_open_mesh_device_with_env_rejects_dispatch_core_config(expect_error):
    """ttnn.DispatchCoreConfig resolves against the process-default context, so it cannot describe a mesh in env."""
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    config = ttnn._ttnn.device.DispatchCoreConfig(WORKER, ROW)
    with expect_error(TypeError, "pass dispatch_core_type and dispatch_core_axis instead"):
        ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), dispatch_core_config=config, env=env)


def test_is_mock_device_reports_env_var_mock_mode(monkeypatch):
    """MetalEnv() selected into mock mode via TT_METAL_MOCK_CLUSTER_DESC_PATH reports is_mock_device == True."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    desc_path = os.path.join(
        repo_root,
        "tt_metal",
        "third_party",
        "umd",
        "descriptors",
        "cluster_descriptor_examples",
        MOCK_WORMHOLE_1_CHIP,
    )
    monkeypatch.setenv("TT_METAL_MOCK_CLUSTER_DESC_PATH", desc_path)
    env = ttnn.MetalEnv()
    assert env.is_mock_device


@pytest.mark.parametrize("service_cls", [ttnn.H2DStreamService, ttnn.D2HStreamService])
def test_stream_service_keeps_mesh_and_env_alive(service_cls):
    """Dropping the Python mesh wrapper while a stream service is alive must keep its MetalEnv alive."""
    env = ttnn.MetalEnv(mock_cluster_desc_path="blackhole_P150.yaml")
    env_ref = weakref.ref(env)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), env=env)

    global_spec = ttnn.TensorSpec(
        shape=ttnn.Shape([1, 1, 1, 64]),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )
    service = service_cls(
        mesh_device=mesh,
        global_spec=global_spec,
        fifo_size_bytes=4096,
    )

    del env
    del mesh
    gc.collect()
    assert env_ref() is not None

    del service
    gc.collect()
    assert env_ref() is None


def test_create_submeshes_keeps_env_alive_without_closing():
    """Dropping parent and submeshes returned by create_submeshes() without closing must keep MetalEnv alive through teardown."""
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_N300)
    env_ref = weakref.ref(env)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 2), env=env)
    submeshes = mesh.create_submeshes(ttnn.MeshShape(1, 1))

    del env
    del mesh
    gc.collect()
    assert env_ref() is not None

    del submeshes
    gc.collect()
    assert env_ref() is None


def test_get_submeshes_keeps_env_alive_without_closing():
    """Dropping parent and submeshes returned by get_submeshes() without closing must keep MetalEnv alive through teardown."""
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_N300)
    env_ref = weakref.ref(env)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 2), env=env)
    sub = mesh.create_submesh(ttnn.MeshShape(1, 1), offset=ttnn.MeshCoordinate(0, 0))
    submeshes = mesh.get_submeshes()
    assert len(submeshes) == 1

    del sub
    del env
    del mesh
    gc.collect()
    assert env_ref() is not None

    del submeshes
    gc.collect()
    assert env_ref() is None


def test_d2d_create_pair_keeps_meshes_and_env_alive_without_closing(expect_error):
    """Dropping mesh wrappers while D2DStreamService.create_pair endpoints live must keep MetalEnv alive through teardown."""
    env = ttnn.MetalEnv(mock_cluster_desc_path="blackhole_P300_both_mmio.yaml")
    env_ref = weakref.ref(env)
    env.configure_fabric(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 2), env=env)
    sender_mesh = mesh.create_submesh(ttnn.MeshShape(1, 1), offset=ttnn.MeshCoordinate(0, 0))
    receiver_mesh = mesh.create_submesh(ttnn.MeshShape(1, 1), offset=ttnn.MeshCoordinate(0, 1))

    global_spec = ttnn.TensorSpec(
        shape=ttnn.Shape([1, 1, 32, 512]),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )
    mapper_cfg = ttnn.MeshMapperConfig(placements=[ttnn.PlacementReplicate(), ttnn.PlacementReplicate()])
    worker_cores = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))

    with expect_error(TypeError, "sender_mesh must be a MeshDevice"):
        ttnn.D2DStreamService.create_pair(
            sender_mesh="not_a_mesh",
            receiver_mesh=receiver_mesh,
            global_spec=global_spec,
            mapper=ttnn.create_mesh_mapper(sender_mesh, mapper_cfg),
            fifo_size_bytes=4096,
            sender_worker_cores=worker_cores,
            receiver_worker_cores=worker_cores,
        )

    sender, receiver = ttnn.D2DStreamService.create_pair(
        sender_mesh=sender_mesh,
        receiver_mesh=receiver_mesh,
        global_spec=global_spec,
        mapper=ttnn.create_mesh_mapper(sender_mesh, mapper_cfg),
        fifo_size_bytes=4096,
        sender_worker_cores=worker_cores,
        receiver_worker_cores=worker_cores,
    )

    del env
    del mesh
    del sender_mesh
    del receiver_mesh
    gc.collect()
    assert env_ref() is not None

    del sender
    gc.collect()
    assert env_ref() is not None

    del receiver
    gc.collect()
    assert env_ref() is None


def test_system_mesh_descriptor_after_open_mesh_device():
    """SystemMeshDescriptor(env) and create_system_mesh_table(env) work even when a mesh was opened first."""
    from ttnn.distributed.distributed import create_system_mesh_table

    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), env=env)
    try:
        desc = ttnn._ttnn.multi_device.SystemMeshDescriptor(env)
        assert tuple(desc.shape()) == (1, 1)
        assert create_system_mesh_table(env) is not None
    finally:
        ttnn.close_mesh_device(mesh)


def test_create_system_mesh_table_deprecation_warning(monkeypatch):
    """create_system_mesh_table() without env recommends its actual import path."""
    from ttnn.distributed import distributed as dist_mod

    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    monkeypatch.setattr(
        dist_mod, "_system_mesh_descriptor", lambda _env: ttnn._ttnn.multi_device.SystemMeshDescriptor(env)
    )
    with pytest.warns(FutureWarning, match=r"ttnn\.distributed\.distributed\.create_system_mesh_table\(env\)"):
        dist_mod.create_system_mesh_table()

    assert ".. deprecated:: 0.86" in (ttnn.open_device.__doc__ or "")
    assert ".. deprecated:: 0.86" in (ttnn.create_mesh_device.__doc__ or "")


def test_mixed_ttnn_and_non_ttnn_suite_rejected_even_with_k_filter(tmp_path):
    """Mixing tests/ttnn/ and outside files must fail before -k/-m deselection strips the outside tests."""
    import subprocess
    import sys

    outside_test = tmp_path / "test_outside.py"
    outside_test.write_text("def test_outside():\n    assert True\n")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--no-header",
            "-k",
            "test_metal_env_mock_queries",
            __file__,
            str(outside_test),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == int(pytest.ExitCode.USAGE_ERROR), result.stdout + result.stderr
    assert "Cannot mix collected test files from tests/ttnn/" in (result.stdout + result.stderr)


def test_pow_int_collect_only_with_llk_asserts_does_not_create_metal_env():
    """Collecting test_pow_int.py with TT_METAL_LLK_ASSERTS=1 must not construct a MetalEnv."""
    import subprocess
    import sys

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    pow_int_test = os.path.join(repo_root, "tests", "ttnn", "unit_tests", "operations", "eltwise", "test_pow_int.py")
    env = dict(os.environ, TT_METAL_LLK_ASSERTS="1")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, pytest; "
                "from tt_py_test_utils_common.metal_env_provider import shared_provider; "
                "rc = pytest.main(['--collect-only', '-q', sys.argv[1]]); "
                "assert rc == 0, rc; "
                "assert shared_provider().active_env is None"
            ),
            pow_int_test,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
