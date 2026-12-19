# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import gc
import os
import weakref

import pytest

import ttnn

# A mock cluster needs no hardware. This is the same descriptor the C++ MetalEnv tests use for one Wormhole chip.
MOCK_WORMHOLE_1_CHIP = "wormhole_N150.yaml"

HAS_PHYSICAL_HARDWARE = os.path.exists("/dev/tenstorrent")
HAS_DEFAULT_MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))


def test_metal_env_mock_queries():
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)

    assert env.is_mock_device
    assert env.get_num_available_devices() == 1
    assert env.get_num_pcie_devices() >= 0

    props = env.get_device_properties()
    assert "wormhole" in props.arch_name.lower()
    assert props.dram_alignment > 0
    assert props.node_local_mem_alignment > 0
    assert props.node_local_mem_size > 0
    assert 0 < props.max_worker_node_local_mem_unreserved_size <= props.node_local_mem_size
    assert props.num_dataflow_buffers > 0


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
def test_open_mesh_device_without_env_is_unchanged():
    """env=None keeps opening the mesh in the process-default context."""
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1))
    try:
        assert mesh.get_num_devices() == 1
    finally:
        ttnn.close_mesh_device(mesh)


def test_open_mesh_device_rejects_too_many_command_queues(expect_error):
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    with expect_error(ValueError, "num_command_queues must be at most 255"):
        ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), env=env, num_command_queues=256)


# Opt-in: this test needs a physical MetalEnv. A physical default context (for example from
# test_open_mesh_device_without_env_is_unchanged on hardware) in the same process would hold the chips, so run this
# test alone:  TTNN_TEST_PHYSICAL_METAL_ENV=1 pytest <this file>::test_real_and_mock_env_meshes_in_one_process
PHYSICAL_METAL_ENV_OPT_IN = os.environ.get("TTNN_TEST_PHYSICAL_METAL_ENV") == "1"


@pytest.mark.skipif(not HAS_PHYSICAL_HARDWARE, reason="needs Tenstorrent hardware in /dev/tenstorrent")
@pytest.mark.skipif(
    not PHYSICAL_METAL_ENV_OPT_IN,
    reason="needs a physical MetalEnv; set TTNN_TEST_PHYSICAL_METAL_ENV=1 and run this test alone",
)
def test_real_and_mock_env_meshes_in_one_process():
    """A mesh on the physical cluster and a mesh on a mock cluster can be open in the same process."""
    real_env = ttnn.MetalEnv()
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


def test_open_mesh_device_overload_with_env_opens_in_given_env():
    """The env overload of the nanobind open_mesh_device opens a mesh in the env it is given."""
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    mesh = ttnn._ttnn.multi_device.open_mesh_device(
        env=env,
        l1_small_size=0,
        trace_region_size=0,
        num_command_queues=1,
        dispatch_core_config=ttnn._ttnn.device.DispatchCoreConfig(),
        mesh_shape=ttnn.MeshShape(1, 1),
    )
    try:
        assert mesh.get_num_devices() == 1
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


def test_dispatch_core_config_resolves_in_supplied_env():
    """DispatchCoreConfig(env=...) resolves against the supplied env without touching the default context."""
    env = ttnn.MetalEnv(mock_cluster_desc_path=MOCK_WORMHOLE_1_CHIP)
    default_cfg = ttnn.DispatchCoreConfig(env=env)
    assert default_cfg.type == ttnn.DispatchCoreType.WORKER
    assert default_cfg.axis == ttnn.DispatchCoreAxis.ROW

    explicit_cfg = ttnn.DispatchCoreConfig(type=ttnn.DispatchCoreType.WORKER, axis=ttnn.DispatchCoreAxis.ROW, env=env)
    assert explicit_cfg.type == ttnn.DispatchCoreType.WORKER
    assert explicit_cfg.axis == ttnn.DispatchCoreAxis.ROW

    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), dispatch_core_config=explicit_cfg, env=env)
    try:
        assert mesh.get_num_devices() == 1
    finally:
        ttnn.close_mesh_device(mesh)
