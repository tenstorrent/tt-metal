# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import argparse
import contextlib
import json
import os
import random
import subprocess
from datetime import datetime
from functools import partial
from operator import contains, eq, getitem
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

from models.common.ci_failure import DeterministicFailure, record_deterministic_failure
from models.demos.utils.trace_region_sizes import TRACE_MODEL_KEY_PARAM, resolve_trace_region_size
from models.ttt_compat.demo.trace_region_config import get_logical_sku, get_supported_trace_region_size
from tests.scripts.common import run_process_and_get_result
from tt_py_test_utils_common.device_params import get_updated_device_params
from tt_py_test_utils_common.metal_env_provider import fabric_request

# Constants for device configurations
SIX_U_NUM_PCIE_DEVICES = 32

# Mirrors FabricEriscDatamoverBuilder::max_packet_payload_size_bytes_{wormhole,blackhole}
# in tt_metal/fabric/erisc_datamover_builder.hpp (7 and 14 Bfp8_b tiles of 1088 B).
# Not bound to Python; update here if the C++ constants change.
MAX_FABRIC_PACKET_PAYLOAD_SIZE_BYTES = {"wormhole_b0": 7 * 1088, "blackhole": 14 * 1088}


@pytest.fixture(scope="function")
def reset_seeds():
    torch.manual_seed(213919)
    np.random.seed(213919)
    random.seed(213919)

    yield


@pytest.fixture(scope="function")
def function_level_defaults(reset_seeds):
    yield


@pytest.fixture(scope="function")
def is_ci_env():
    if os.getenv("CI") == "true":
        return True
    return False


@pytest.fixture(scope="session")
def metal_env_provider():
    """The MetalEnvProvider that device fixtures open devices from, or None.

    None opens devices in the process-default context, which is deprecated. A test tree that has moved to MetalEnv
    overrides this fixture in its conftest.py to return a MetalEnvProvider.
    """
    return None


@pytest.fixture(scope="function")
def metal_env(metal_env_provider):
    """The MetalEnv, with fabric disabled, for a test that opens its own devices; None in the process-default context."""
    return None if metal_env_provider is None else metal_env_provider.env()


def _requested_fabric(request):
    if "device_params" not in request.fixturenames:
        return None
    device_params = request.getfixturevalue("device_params")
    if not isinstance(device_params, dict):
        return None
    return _fabric_request_from_device_params(device_params)


def _env_for_queries(request):
    """The MetalEnv of the current test for queries that do not depend on fabric, or None (process-default context)."""
    provider = request.getfixturevalue("metal_env_provider")
    if provider is None:
        return None
    if provider.active_env is not None:
        return provider.active_env
    return provider.current(_requested_fabric(request))


def get_num_devices(env=None):
    import ttnn

    return ttnn.get_num_devices() if env is None else env.get_num_available_devices()


def get_num_pcie_devices(env=None):
    import ttnn

    return ttnn.get_num_pcie_devices() if env is None else env.get_num_pcie_devices()


def get_system_mesh_shape(env=None):
    import ttnn

    descriptor = (
        ttnn._ttnn.multi_device.SystemMeshDescriptor()
        if env is None
        else ttnn._ttnn.multi_device.SystemMeshDescriptor(env)
    )
    return descriptor.shape()


def get_cluster_type(env=None):
    import ttnn

    return ttnn.cluster.get_cluster_type() if env is None else env.cluster_type


@pytest.fixture(scope="function")
def is_single_card_n300(request, device):
    import ttnn

    env = _env_for_queries(request)
    return get_num_pcie_devices(env) == 1 and get_cluster_type(env) == ttnn.cluster.ClusterType.N300


@pytest.fixture(scope="function")
def galaxy_type(request):
    env = _env_for_queries(request)
    if is_6u(env):
        return "6U"
    elif is_tg_cluster(env):
        return "4U"
    else:
        return None


def is_galaxy(env=None):
    import ttnn

    return get_cluster_type(env) in [
        ttnn.cluster.ClusterType.GALAXY,
        ttnn.cluster.ClusterType.TG,
        ttnn.cluster.ClusterType.BLACKHOLE_GALAXY,
    ]


# TODO: Remove this when TG clusters are deprecated.
def is_6u(env=None):
    import ttnn

    return get_cluster_type(env) == ttnn.cluster.ClusterType.GALAXY


# TODO: Remove this when TG clusters are deprecated.
def is_tg_cluster(env=None):
    import ttnn

    return get_cluster_type(env) == ttnn.cluster.ClusterType.TG


def first_available_tg_device(env=None):
    assert is_tg_cluster(env)
    # The id of the first user exposed device for a TG cluster is 4
    return 4


@pytest.fixture(scope="session")
def is_ci_v2_env():
    yield "TT_GH_CI_INFRA" in os.environ


# We don't want other people using this stuff... wonder if we should just stuff it in the fixture that's calling it instead
class CIv2ModelDownloadUtils_:
    @staticmethod
    def download_from_ci_v2_cache(
        model_path,
        timeout_in_s,
        download_dir_suffix="",
        endpoint_prefix="http://large-file-cache.large-file-cache.svc.cluster.local//mldata/model_checkpoints/pytorch/huggingface",
    ):
        assert model_path, f"model_path cannot be empty when downloading - what is wrong with you?: {model_path}"

        assert isinstance(
            timeout_in_s, int
        ), f"{timeout_in_s} is not an integer, which it should be because it's a timeout duration"

        # RK: Will this be portable? LOL
        download_dir = Path("/tmp/ttnn_model_cache/") / download_dir_suffix

        download_dir.mkdir(parents=True, exist_ok=True)

        download_dir_str = str(download_dir)

        # Add trailing slash to model_path if it doesn't have one, as wget
        # seems to not download recursively via subprocess if it doesn't have
        # it
        if model_path and not model_path.endswith("/"):
            model_path = model_path + "/"

        endpoint = f"{endpoint_prefix}/{model_path}"

        try:
            # TODO: How do we add a timeout here without relying on native timeout command?
            subprocess.run(
                [
                    "wget",
                    # LFC is an internal cluster service and must be reached directly. The CIv2
                    # no_proxy entry for it is scheme-prefixed ("http://...") so it never matches
                    # the target hostname; without --no-proxy, wget sends the request through the
                    # restricted egress proxy, which returns 503 for internal hosts.
                    "--no-proxy",
                    # LFC occasionally refuses direct connections; wget does not retry connection
                    # refusals by default, so opt in and back off a few times before giving up.
                    "--tries=5",
                    "--retry-connrefused",
                    "--waitretry=10",
                    "-r",
                    "-nH",
                    "-x",
                    "--cut-dirs=5",
                    "-np",
                    "--progress=dot:giga",
                    "-R",
                    "index.html*",
                    "-P",
                    download_dir_str,
                    endpoint,
                ],
                check=True,
                text=True,
                timeout=timeout_in_s,
            )
        except subprocess.TimeoutExpired as err:
            logger.error(f"Timeout of {timeout_in_s} seconds occurred while downloading from {endpoint}.")
            raise err
        except Exception as err:
            logger.error(
                f"Unknown error occurred while trying to download from {endpoint}. Check above logs from wget call."
            )
            logger.error(err)
            raise err

        return download_dir / Path(model_path)


@pytest.fixture(scope="session")
def model_location_generator(is_ci_v2_env):
    """
    Returns a function that will determine the appropriate file path for a
    model based on available locations.

    This function locates model files by checking several possible locations in the following order:
    1. CIv2 cache if running in CI environment and the user requests CIv2
       resources via setting download_if_ci_v2 to True.
       If we're in a CIv2 environment and download_if_ci_v2 is True, that means
       the model is requesting files from CIv2. However, we will error out if
       the files are not available because that means the responsible developer
       did not properly uploaded the requested files.
    2. Cloud MLPerf path if available, which is virtually all cases for CIv1
    3. Default to the model_version string, which means downloading to the
       local Huggingface cache directory (HF_HOME, or ~/.cache/huggingface by
       default)

    For CIv2 specifically
    ---------------------

    The expected directory structure in the single source of truth datastore
    should be:

    lfc://mldata/model_checkpoints/pytorch/huggingface/pytorch
    ├── huggingface
    └── hf_repo_owner/hf_repo
        ├── weight1.bin
        ├── weight2.bin
        ├── ...
        └── T3K
            ├── T3K_ttnn_tensor1.bin
            ├── T3K_ttnn_tensor2.bin
            └── ...
        └── N300
            ├── N300_ttnn_tensor1.bin
            ├── N300_ttnn_tensor2.bin
            └── ...

    Why couple the TT-NN tensor binaries into the Huggingface model's folder?
    This is because tensors are generated on a per-model basis, so in terms
    of folder organization there isn't too much benefit from having a separate
    place for HF weights and a separate place for the bins.

    What's nice about this is this makes it clear which HF model corresponds
    to which set of tensor binaries, which is useful for engineers to quickly
    see which model is generating which binaries.

    Note that the logic for all of this is in CIv2ModelDownloadUtils_.

    :param model_version: The version identifier of the model to locate
    :type model_version: str
    :param model_subdir: Subdirectory within the model folder structure.
                         Default is empty string.
                         Note: Nested subdirectories (model_subdir) are not
                         supported in CIv2 cache.
    :type model_subdir: str
    :param download_if_ci_v2: Whether to download from CI v2 cache if in a CI v2 environment
    :type download_if_ci_v2: bool
    :param ci_v2_timeout_in_s: Timeout for download from CI v2 cache in seconds
    :type ci_v2_timeout_in_s: int

    :return: The path to the model files (internal MLPerf path, CI v2 cache
             path, or just model_version which uses HF_HOME)
    :rtype: os.PathLike (str, pathlib.Path etc.)

    :raises AssertionError: If trying to run in CIv2 environment with MLPerf
    files which is impossible, or if model_subdir contains unsupported
    directory structure
    """

    def model_location_generator_(
        model_version,
        model_subdir="",
        download_if_ci_v2=False,
        ci_v2_timeout_in_s=300,
        endpoint_prefix="http://large-file-cache.large-file-cache.svc.cluster.local//mldata/model_checkpoints/pytorch/huggingface",
        download_dir_suffix="model_weights",
    ):
        model_folder = Path("tt_dnn-models") / model_subdir
        internal_weka_path = Path("/mnt/MLPerf") / model_folder / model_version
        has_internal_weka = internal_weka_path.exists()

        download_from_ci_v2 = download_if_ci_v2 and is_ci_v2_env

        if download_from_ci_v2:
            assert (
                not has_internal_weka
            ), "For some reason, we see a file existing at the expected MLPerf location: {internal_weka_path} on CIv2. Please use the opportunity to clean up your model and get rid of MLPerf if you're moving to CIv2"
            assert (
                not model_subdir
            ), f"model_subdir is set to {model_subdir}, but we don't support further levels of directories in the large file cache in CIv2"
            civ2_download_path = CIv2ModelDownloadUtils_.download_from_ci_v2_cache(
                model_version,
                download_dir_suffix=download_dir_suffix,
                timeout_in_s=ci_v2_timeout_in_s,
                endpoint_prefix=endpoint_prefix,
            )
            logger.info(f"For model location, using CIv2 large file cache: {civ2_download_path}")
            return civ2_download_path
        elif has_internal_weka:
            logger.info(f"For model location, using internal MLPerf path: {internal_weka_path}")
            return internal_weka_path
        else:
            logger.info(
                f"For model location, local copy not found, so likely downloading straight from HF: {model_version}"
            )
            return model_version

    return model_location_generator_


@pytest.fixture(scope="session")
def get_tt_cache_path():
    def get_tt_cache_path_(model_version, model_subdir="", default_dir=""):
        model_folder = Path("tt_dnn-models/tt") / model_subdir
        internal_weka_path = Path("/mnt/MLPerf") / model_folder / model_version
        has_internal_weka = internal_weka_path.exists()
        if has_internal_weka:
            logger.debug(f"Using internal MLPerf path: {internal_weka_path}")
            return internal_weka_path
        else:
            default_path = Path(default_dir) / model_folder / model_version
            default_path.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Using default cache path: {default_path}")
            return default_path

    return get_tt_cache_path_


@pytest.fixture(scope="function")
def device_params(request):
    # Return a copy so the mesh_device fixture can resolve/pop TRACE_MODEL_KEY_PARAM
    # (using the logical submesh SKU) without mutating the shared parametrize dict.
    return dict(getattr(request, "param", {}))


def open_single_device(metal_env_provider, device_id, device_params):
    """Opens the device of the device fixtures. Returns it with the PCIe device ids to reset if the test fails."""
    import ttnn

    env = None if metal_env_provider is None else metal_env_provider.env()
    # On a TG system, target the first user exposed device, not device 0 (one of the 4 gateway devices).
    if is_tg_cluster(env) and not device_id:
        device_id = first_available_tg_device(env)

    updated_device_params = get_updated_device_params(device_params, env)
    if env is None:
        pci_ids = [ttnn.GetPCIeDeviceID(device_id)]
        return ttnn.CreateDevice(device_id=device_id, **updated_device_params), pci_ids

    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[device_id], env=env, **updated_device_params
    )
    # MetalEnv has no query for the PCIe device behind a remote chip, so a remote chip resets every PCIe device.
    # Assumes UMD numbers PCIe-attached chips 0..num_pcie - 1.
    num_pcie = env.get_num_pcie_devices()
    pci_ids = [device_id] if device_id < num_pcie else list(range(num_pcie))
    return device, pci_ids


@pytest.fixture(scope="module")
def _device_module_impl(request):
    """
    Internal module-scoped device fixture.

    Do not request this fixture directly in test function signatures. Instead, use the
    `device` fixture with @pytest.mark.use_module_device marker. When the marker is
    present, the `device` fixture automatically delegates to this fixture via
    request.getfixturevalue(), providing a module-scoped device while keeping test
    signatures unchanged.

    This optimization is intended for test modules where all tests share the same
    device configuration. The device is created once per module and reused across
    all tests, reducing setup/teardown overhead.

    Usage in test files:
        # Module scope, no special params:
        pytestmark = pytest.mark.use_module_device

        # Module scope WITH a single device configuration:
        pytestmark = pytest.mark.use_module_device({"l1_small_size": 16384})

        def test_something(device):  # Just use 'device' as normal
            ...

    IMPORTANT: Do NOT use this marker in test files that use parametrized device_params:
        @pytest.mark.parametrize("device_params", [...], indirect=True)

    Tests with multiple device configurations via parametrized device_params require
    a fresh device for each parameter set and should continue using the default
    function-scoped `device` fixture.

    STATE SHARING CONSIDERATIONS:

    Since the device is shared across all tests in a module, tests can affect each
    other through accumulated device state:

    - Program cache: Cached programs from earlier tests may be reused by later tests.
      If tests require different program configurations (e.g., broadcast vs non-broadcast),
      this can cause incorrect results. Call device.disable_and_clear_program_cache()
      at the start of tests that are sensitive to cache state.

    - Memory allocations: Tensors allocated on device persist until explicitly
      deallocated or garbage collected. For highly parameterized tests, this can
      exhaust device resources (TLBs, L1 memory). Tests should avoid holding
      references to device tensors beyond what's needed.

    - Device configuration: Any device configuration changes persist across tests.

    WHEN TO USE MODULE SCOPE:

    Module-scoped devices work best for:
    - Tests that are stateless or don't depend on program cache state
    - Tests that properly clean up device state when needed
    - Test modules with many parameterized test cases (biggest time savings)

    Avoid module scope for:
    - Tests that assert on program cache entry counts
    - Tests that require specific device initialization state
    - Tests that use mesh_device or other multi-device fixtures

    FAILURE HANDLING:

    If a test fails or crashes, subsequent tests in the module will still run with
    the same device. The device generally remains usable, but may have stale state.
    For test isolation after failures, prefer function-scoped devices.
    """
    import ttnn

    device_id = request.config.getoption("device_id")

    # Get device_params from marker - supports both patterns:
    #   @pytest.mark.use_module_device({"param": value})  # positional
    #   @pytest.mark.use_module_device(device_params={"param": value})  # keyword
    marker = request.node.get_closest_marker("use_module_device")
    if marker and marker.args:
        device_params = marker.args[0]
    elif marker and marker.kwargs:
        # Validate kwargs - only 'device_params' is allowed
        unexpected_kwargs = set(marker.kwargs.keys()) - {"device_params"}
        if unexpected_kwargs:
            raise ValueError(
                f"@pytest.mark.use_module_device received unexpected keyword argument(s): "
                f"{unexpected_kwargs}. Only 'device_params' is supported. "
                f"Usage: @pytest.mark.use_module_device({{'l1_small_size': 16384}}) or "
                f"@pytest.mark.use_module_device(device_params={{'l1_small_size': 16384}})"
            )
        device_params = marker.kwargs.get("device_params", {})
    else:
        device_params = {}

    # Preserve original default device to restore on teardown
    original_default_device = ttnn.GetDefaultDevice()

    device, request.node.pci_ids = open_single_device(
        request.getfixturevalue("metal_env_provider"), device_id, device_params
    )
    ttnn.SetDefaultDevice(device)

    yield device

    # Restore the original default device BEFORE closing the test-specific one
    ttnn.SetDefaultDevice(original_default_device)
    ttnn.close_device(device)


@pytest.fixture(scope="function")
def device(request, device_params):
    """
    Primary device fixture - delegates to module-scoped or function-scoped implementation.

    The device_params parameter is required even for the module-scoped path to detect
    conflicting usage with @pytest.mark.parametrize("device_params", ...).
    """
    import ttnn

    # Check if file/test wants module-scoped device
    if request.node.get_closest_marker("use_module_device"):
        # device_params will be non-empty if test uses parametrized device_params,
        # which conflicts with module-scoped device (can't vary device config per test)
        if device_params:
            raise ValueError(
                "Cannot use @pytest.mark.use_module_device with "
                "@pytest.mark.parametrize('device_params', ...). "
                "Module-scoped devices are created once per module and cannot "
                "vary per test. Either remove the marker to use function-scoped "
                "device, or split tests with different device_params into separate files."
            )
        yield request.getfixturevalue("_device_module_impl")
        return

    device_id = request.config.getoption("device_id")
    original_default_device = ttnn.GetDefaultDevice()

    device, request.node.pci_ids = open_single_device(
        request.getfixturevalue("metal_env_provider"), device_id, device_params
    )
    ttnn.SetDefaultDevice(device)

    from tests.tests_common.cache_entries_counter import CacheEntriesCounter

    device.cache_entries_counter = CacheEntriesCounter(device)

    yield device

    # Restore the original default device BEFORE closing the test-specific one
    ttnn.SetDefaultDevice(original_default_device)
    ttnn.close_device(device)


# Reset fabric config to DISABLED if not None, and do nothing otherwise
# Temporarily require previous state to be passed in as even setting it to DISABLED might be unstable
# This is to ensure that we don't propagate the instability to the rest of CI
def reset_fabric(fabric_config):
    import ttnn

    if fabric_config:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


# Set fabric config to passed in value
# Do nothing if not set
# Must be called before creating the mesh device
def set_fabric(
    fabric_config, reliability_mode=None, fabric_tensix_config=None, fabric_manager=None, fabric_router_config=None
):
    import ttnn

    # If fabric_config is not None, set it to fabric_config
    if fabric_config:
        if reliability_mode is None:
            reliability_mode = ttnn.FabricReliabilityMode.STRICT_INIT

        # Apply default logic for fabric_tensix_config,
        # fabric_tensix_config is used for enabling tensix extensions for the fabric router,
        # some sender channels in the fabric router are moved to the fabric tensix extension
        # (currently the extension is mux kernel, can have other kernels in future as well).
        if fabric_tensix_config is None:
            fabric_tensix_config = get_default_fabric_tensix_config()

        if fabric_manager is None:
            fabric_manager = ttnn.FabricManagerMode.DEFAULT

        skip_fabric_over_max_payload(fabric_config, fabric_router_config)

        # Build kwargs for set_fabric_config, only include fabric_router_config if provided
        if fabric_router_config is not None:
            ttnn.set_fabric_config(
                fabric_config,
                reliability_mode,
                None,
                fabric_tensix_config,
                ttnn.FabricUDMMode.DISABLED,
                fabric_manager,
                fabric_router_config,
            )
        else:
            ttnn.set_fabric_config(
                fabric_config,
                reliability_mode,
                None,
                fabric_tensix_config,
                ttnn.FabricUDMMode.DISABLED,
                fabric_manager,
            )


def skip_fabric_over_max_payload(fabric_config, fabric_router_config):
    import ttnn

    if not fabric_config or fabric_router_config is None:
        return
    requested_payload = fabric_router_config.max_packet_payload_size_bytes
    arch_max_payload = MAX_FABRIC_PACKET_PAYLOAD_SIZE_BYTES.get(ttnn.get_arch_name())
    if requested_payload is not None and arch_max_payload is not None and requested_payload > arch_max_payload:
        pytest.skip(
            f"Test requests a fabric packet payload of {requested_payload} B, more than the "
            f"{arch_max_payload} B maximum on {ttnn.get_arch_name()}. Test not applicable for machine"
        )


# Fabric on a single-host machine with one chip is a TT_FATAL. This counts the machine's chips rather than the mesh's,
# since fast dispatch can open the whole cluster (e.g. a Galaxy) for a one-chip mesh.
def skip_fabric_on_one_chip(fabric_config, env=None):
    import ttnn

    count = get_num_devices(env)
    if fabric_config not in (None, ttnn.FabricConfig.DISABLED) and count < 2 and not ttnn.using_distributed_env():
        pytest.skip(f"{fabric_config} needs at least 2 chips, but this machine has {count}")


FABRIC_DEVICE_PARAMS = (
    "fabric_config",
    "fabric_tensix_config",
    "reliability_mode",
    "fabric_manager",
    "fabric_router_config",
)


def _fabric_request_from_device_params(device_params):
    fabric = {key: device_params.get(key) for key in FABRIC_DEVICE_PARAMS}
    skip_fabric_over_max_payload(fabric["fabric_config"], fabric["fabric_router_config"])
    return fabric_request(
        fabric["fabric_config"],
        reliability_mode=fabric["reliability_mode"],
        fabric_tensix_config=fabric["fabric_tensix_config"] or get_default_fabric_tensix_config(),
        fabric_manager_mode=fabric["fabric_manager"],
        router_config=fabric["fabric_router_config"],
    )


def fixture_metal_env(request, device_params):
    """The MetalEnv with the fabric of device_params for a mesh fixture, or None for the process-default context.

    A MetalEnv keeps its fabric config; the provider replaces it when a later test asks for a different one.
    """
    provider = request.getfixturevalue("metal_env_provider")
    if provider is None:
        return None
    return provider.env(_fabric_request_from_device_params(device_params))


def fixture_open_params(device_params, env, skip_one_chip=True):
    """The open_mesh_device arguments of device_params for a mesh fixture, without the fabric keys.

    In the process-default context (env=None) it also sets the fabric config, which the fixture resets on teardown with
    reset_fabric.
    """
    fabric = {key: device_params.get(key) for key in FABRIC_DEVICE_PARAMS}
    updated_device_params = get_updated_device_params(device_params, env)
    for key in FABRIC_DEVICE_PARAMS:
        updated_device_params.pop(key, None)
    if skip_one_chip:
        skip_fabric_on_one_chip(fabric["fabric_config"], env)
    if env is None:
        set_fabric(**fabric)
    return updated_device_params


def get_default_fabric_tensix_config():
    import ttnn

    # Default to DISABLED for all architectures
    return ttnn.FabricTensixConfig.DISABLED


@pytest.fixture(scope="function")
def mesh_device(request, silicon_arch_name, device_params):
    """
    Pytest fixture to set up a device mesh for tests.

    If `request.param` is an integer, it specifies the number of devices to use (up to available devices).
    If `request.param` is a tuple, it defines the 2D grid dimensions (rows, columns) for TG, e.g., (8, 4) creates
    a devish mesh grid of 8 rows and 4 columns, totaling 32 devices. The total number of devices should not exceed available devices.

    Args:
        request: Pytest request object.
        silicon_arch_name: Name of the silicon architecture.
        device_params: Additional device configuration parameters.

    Yields:
        mesh_device: Initialized device mesh object.
    """
    import ttnn

    # The system mesh below is built from the fabric config, so a MetalEnv gets it first.
    env = fixture_metal_env(request, device_params)
    request.node.pci_ids = list(range(get_num_pcie_devices(env)))

    try:
        param = request.param
    except (ValueError, AttributeError):
        # No explicit parametrization; fall back to the system mesh size resolved below.
        param = None

    if callable(param):
        param = param(env)

    # The mesh that open_mesh_device can actually allocate is bounded by the system mesh exposed
    # by the control plane, which may be smaller than the number of physical chips. For example,
    # fabric auto-discovery can downgrade the mesh (e.g. to 2x2) when ethernet/fabric links are
    # missing or fail to train, even though get_num_devices() still reports all physical chips.
    # Comparing only against get_num_devices() would let the test proceed and then crash inside
    # open_mesh_device with a TT_FATAL; also accounting for the system mesh size lets us skip
    # gracefully on such machines instead.
    #
    # Query the system mesh once. A failure here means control-plane / mesh-graph discovery itself
    # errored (missing descriptor, untrained eth links, control-plane regression, ...). That is an
    # infrastructure/software fault, not a capacity mismatch, so we must FAIL fixture setup instead
    # of skipping: turning discovery errors into skips would let a broken machine report false-green
    # CI with no device path exercised. The confirmed capacity-mismatch case is handled below via
    # pytest.skip, once the system mesh size is known.
    try:
        system_mesh_shape = get_system_mesh_shape(env)
        system_mesh_size = system_mesh_shape.mesh_size()
    except Exception as e:
        raise RuntimeError(
            f"Could not query the system mesh descriptor (control-plane/mesh discovery failed): {e}"
        ) from e

    if param is None:
        param = system_mesh_size

    if isinstance(param, tuple):
        grid_dims = param
        assert len(grid_dims) == 2, "Device mesh grid shape should have exactly two elements."
        num_devices_requested = grid_dims[0] * grid_dims[1]
        available_num_devices = (
            system_mesh_size if ttnn.using_distributed_env() else min(get_num_devices(env), system_mesh_size)
        )
        if (
            device_params.get("require_exact_physical_num_devices", False)
            and num_devices_requested != available_num_devices
        ):
            pytest.skip(
                f"Test requires exact match of requested num devices ({num_devices_requested}) to available physical num devices ({available_num_devices})."
            )

        if num_devices_requested > available_num_devices:
            pytest.skip(
                f"Requested more devices ({num_devices_requested}) than available ({available_num_devices}). Test not applicable for machine"
            )
        mesh_shape = ttnn.MeshShape(*grid_dims)
    else:
        if not ttnn.using_distributed_env():
            available_num_devices = min(get_num_devices(env), system_mesh_size)
            if param > available_num_devices:
                pytest.skip(
                    f"Requested more devices ({param}) than available ({available_num_devices}). Test not applicable for machine"
                )
        mesh_shape = ttnn.MeshShape(1, param)

    # Resolve trace_region_size against the SKU of the submesh actually opened.
    # TRACE_MODEL_KEY_PARAM is resolved here (not at device_params/collection time) so the
    # logical SKU reflects request.param/data_parallel/MESH_DEVICE, not the physical cluster.
    trace_model_key = device_params.pop(TRACE_MODEL_KEY_PARAM, None)
    if "trace_region_size" in device_params:
        logger.info(
            f"Keeping trace_region_size={device_params['trace_region_size']!r} from device_params (already set)"
        )
    elif trace_model_key is not None:
        sku = get_logical_sku(request, param)
        if sku is None:
            logger.info(f"No SKU for {param!r}; not setting trace_region_size for model {trace_model_key!r}")
        else:
            device_params["trace_region_size"] = resolve_trace_region_size(trace_model_key, sku)
    else:
        override_trace_region_size = get_supported_trace_region_size(request, param)
        if override_trace_region_size is None:
            logger.info(f"No trace region size for {param!r}")
        else:
            device_params["trace_region_size"] = override_trace_region_size

    fabric_config = device_params.get("fabric_config")
    updated_device_params = fixture_open_params(device_params, env)
    updated_device_params.pop("require_exact_physical_num_devices", False)
    # Fabric requires every device in the system to be active, so on all-PCIe systems a smaller fabric mesh is opened
    # as a submesh of the full system mesh. On clusters with remote chips, fast dispatch already opens every chip once a
    # remote chip is requested.
    open_as_submesh = (
        fabric_config
        and not ttnn.using_distributed_env()
        and get_num_pcie_devices(env) == get_num_devices(env)
        and "offset" not in updated_device_params
        and "physical_device_ids" not in updated_device_params
        and mesh_shape.mesh_size() < system_mesh_shape.mesh_size()
        and mesh_shape.dims() == system_mesh_shape.dims()
        and all(mesh_shape[i] <= system_mesh_shape[i] for i in range(mesh_shape.dims()))
    )
    if open_as_submesh:
        parent_mesh_device = ttnn.open_mesh_device(mesh_shape=system_mesh_shape, env=env, **updated_device_params)
        mesh_device = parent_mesh_device.create_submesh(mesh_shape)
    else:
        parent_mesh_device = mesh_device = ttnn.open_mesh_device(
            mesh_shape=mesh_shape, env=env, **updated_device_params
        )

    from tests.tests_common.cache_entries_counter import CacheEntriesCounter

    mesh_device.cache_entries_counter = CacheEntriesCounter(mesh_device)

    logger.debug(f"multidevice with {mesh_device.get_num_devices()} devices is created")
    yield mesh_device

    for submesh in mesh_device.get_submeshes():
        ttnn.close_mesh_device(submesh)

    if parent_mesh_device is not mesh_device:
        ttnn.close_mesh_device(mesh_device)
    ttnn.close_mesh_device(parent_mesh_device)
    if env is None:
        reset_fabric(fabric_config)
    del mesh_device, parent_mesh_device


@pytest.fixture(scope="function")
def t3k_single_board_mesh_device(request, silicon_arch_name, silicon_arch_wormhole_b0, device_params):
    import ttnn

    env = fixture_metal_env(request, device_params)
    device_ids = list(range(get_num_devices(env)))

    assert len(device_ids) == 8, "This fixture is only applicable for T3K systems"

    try:
        pcie_id = request.param
    except (ValueError, AttributeError):
        pcie_id = 0  # Default to using first board

    assert pcie_id < 4, "Requested board id is out of range"

    mesh_device_ids = [device_ids[pcie_id], device_ids[pcie_id + 4]]
    updated_device_params = fixture_open_params(
        {"dispatch_core_type": ttnn.device.DispatchCoreType.WORKER, **device_params}, env
    )
    mesh_device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 2), physical_device_ids=mesh_device_ids, env=env, **updated_device_params
    )

    logger.debug(f"multidevice with {mesh_device.get_num_devices()} devices is created")
    yield mesh_device

    ttnn.close_mesh_device(mesh_device)
    if env is None:
        reset_fabric(device_params.get("fabric_config"))
    del mesh_device


@pytest.fixture(scope="function")
def pcie_mesh_device(request, silicon_arch_name, silicon_arch_wormhole_b0, device_params):
    import ttnn

    env = fixture_metal_env(request, device_params)
    device_ids = list(range(get_num_pcie_devices(env)))
    try:
        num_pcie_devices_requested = min(request.param, len(device_ids))
    except (ValueError, AttributeError):
        num_pcie_devices_requested = len(device_ids)

    if num_pcie_devices_requested != 4:
        pytest.skip("Only 4 PCIe devices are supported for testing")

    request.node.pci_ids = device_ids[:num_pcie_devices_requested]

    fabric_config = device_params.get("fabric_config")
    updated_device_params = fixture_open_params(device_params, env, skip_one_chip=False)
    mesh_device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(2, 2),
        **updated_device_params,
        offset=ttnn.MeshCoordinate(0, 1),
        env=env,
    )
    mesh_device.reshape(ttnn.MeshShape(1, 4))

    logger.debug(f"multidevice with {mesh_device.get_num_devices()} devices is created")
    yield mesh_device

    for submesh in mesh_device.get_submeshes():
        ttnn.close_mesh_device(submesh)

    ttnn.close_mesh_device(mesh_device)
    if env is None:
        reset_fabric(fabric_config)
    del mesh_device


@pytest.fixture(scope="function")
def bh_1d_mesh_device(request, silicon_arch_name, silicon_arch_blackhole, device_params):
    # Generic blackhole configuration
    # This configures an [m,n] blackhole mesh device to appear as a [1,m*n] line or ring
    # Implements wraparound in rackboxes
    import ttnn

    env = fixture_metal_env(request, device_params)
    num_devices = get_num_devices(env)
    if num_devices not in [1, 2, 4, 8, 32]:
        pytest.skip()

    request.node.pci_ids = list(range(get_num_pcie_devices(env)))
    fabric_config = device_params.get("fabric_config")
    updated_device_params = fixture_open_params(device_params, env)

    mesh_device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(num_devices, 1), env=env, **updated_device_params)
    logger.debug(f"multidevice with {mesh_device.get_num_devices()} devices is created")
    yield mesh_device

    for submesh in mesh_device.get_submeshes():
        ttnn.close_mesh_device(submesh)

    ttnn.close_mesh_device(mesh_device)
    if env is None:
        reset_fabric(fabric_config)
    del mesh_device


@contextlib.contextmanager
def bh_2d_mesh_device_context(device_params, env=None):
    """Opens the bh_2d_mesh_device mesh in env, whose fabric config must match device_params.

    env=None opens it in the process-default context, which is deprecated.
    """
    import ttnn

    num_devices = get_num_devices(env)
    if num_devices not in [1, 2, 4, 8, 32]:
        raise RuntimeError("bh_2d_mesh_device requires 1, 2, 4, 8, or 32 devices (got %s)" % num_devices)
    fabric_config = device_params.get("fabric_config")
    updated_device_params = fixture_open_params(device_params, env, skip_one_chip=False)

    # TODO #50463: Revisit MGD path handling
    if os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mesh_shape = get_system_mesh_shape(env)
    elif num_devices == 8:
        mesh_shape = ttnn.MeshShape(4, 2)
    elif num_devices == 32:
        mesh_shape = ttnn.MeshShape(4, 8)
    else:
        mesh_shape = ttnn.MeshShape(num_devices, 1)
    mesh_device = ttnn.open_mesh_device(mesh_shape=mesh_shape, env=env, **updated_device_params)
    logger.debug(f"multidevice with {mesh_device.get_num_devices()} devices is created")
    try:
        yield mesh_device
    finally:
        for submesh in mesh_device.get_submeshes():
            ttnn.close_mesh_device(submesh)
        ttnn.close_mesh_device(mesh_device)
        if env is None:
            reset_fabric(fabric_config)
        del mesh_device


@pytest.fixture(scope="function")
def bh_2d_mesh_device(request, silicon_arch_name, silicon_arch_blackhole, device_params):
    env = fixture_metal_env(request, device_params)
    if get_num_devices(env) not in [1, 2, 4, 8, 32]:
        pytest.skip()

    request.node.pci_ids = list(range(get_num_pcie_devices(env)))
    skip_fabric_on_one_chip(device_params.get("fabric_config"), env)
    with bh_2d_mesh_device_context(device_params, env) as mesh_device:
        yield mesh_device


def _check_requires_grid_size(device_or_mesh, marker):
    """Skip the test if device worker grid (compute_with_storage_grid_size) is smaller than required by the mark."""
    if marker is None or len(marker.args) == 0:
        return
    required = marker.args[0]
    grid = device_or_mesh.compute_with_storage_grid_size()
    if isinstance(required, tuple):
        min_x, min_y = required
        if grid.x < min_x or grid.y < min_y:
            pytest.skip(
                f"Test requires device worker grid at least {min_x}x{min_y} but "
                f"got {grid.x}x{grid.y} ({grid.x * grid.y} cores)"
            )
    else:
        min_cores = int(required)
        total = grid.x * grid.y
        if total < min_cores:
            pytest.skip(f"Test requires at least {min_cores} worker cores but got {total} ({grid.x}x{grid.y})")


@pytest.fixture(autouse=True)
def check_requires_grid_size(request):
    """Autouse fixture: skips the test when it has requires_grid_size mark and device worker grid is too small. Supports device, bh_2d_mesh_device, and mesh_device. Tests only need @pytest.mark.requires_grid_size((x,y)) or @pytest.mark.requires_grid_size(n_cores).

    Enforces *every* requires_grid_size marker on the item, not just the closest
    one. A parametrized case commonly carries both a function-level default
    requirement and a stricter per-param requirement (via pytest.param(marks=...));
    get_closest_marker() would return only one of them and silently drop the other,
    letting an under-provisioned grid (e.g. a harvested board) run a case that needs
    more cores. Applying all markers makes the strictest requirement win.
    """
    markers = list(request.node.iter_markers("requires_grid_size"))
    if not markers:
        return
    for name in ("bh_2d_mesh_device", "mesh_device", "device"):
        if name in request.fixturenames:
            device_or_mesh = request.getfixturevalue(name)
            for marker in markers:
                _check_requires_grid_size(device_or_mesh, marker)
            return
    pytest.skip(
        "requires_grid_size mark requires one of: device, bh_2d_mesh_device, mesh_device (none requested by test)"
    )


@pytest.fixture(autouse=True)
def check_skip_by_num_devices(request):
    """Applies the skip_by_num_devices marks (tt_py_test_utils_common.utility_functions.skip_by_num_devices)."""
    markers = list(request.node.iter_markers("skip_by_num_devices"))
    if not markers:
        return
    count = get_num_devices(_env_for_queries(request))
    for marker in markers:
        condition = marker.args[0]
        if condition(count):
            pytest.skip(marker.kwargs["reason"])


@pytest.fixture(autouse=True)
def check_skip_by_cluster_type(request):
    """Applies the skip_by_cluster_type marks (tt_py_test_utils_common.utility_functions.skip_by_cluster_type)."""
    markers = list(request.node.iter_markers("skip_by_cluster_type"))
    if not markers:
        return
    cluster_type = get_cluster_type(_env_for_queries(request))
    for marker in markers:
        condition = marker.args[0]
        if condition(cluster_type):
            pytest.skip(marker.kwargs["reason"])


requires_hybrid_allocator = pytest.mark.skipif(
    os.environ.get("TT_METAL_ALLOCATOR_MODE_HYBRID") != "1",
    reason="Test requires TT_METAL_ALLOCATOR_MODE_HYBRID=1 for per-core L1 allocation; "
    "the env var must be exported before pytest starts so ttnn.open_device() sees it.",
)


@pytest.fixture()
def ensure_devices_tg(request):
    count = get_num_devices(_env_for_queries(request))
    assert count == 32, f"Expected 32 devices, got {count}"


@pytest.fixture(autouse=True)
def reset_default_device(request):
    import ttnn

    # Skip applying the fixture logic for this test
    if "no_reset_default_device" in request.keywords:
        yield
        return

    try:
        device = ttnn.GetDefaultDevice()
    except Exception:
        logger.warning("Device handle is stale/crashed - setting saved device to None")
        device = None

    yield

    if device is not None:
        ttnn.SetDefaultDevice(device)
    elif "device" in request.fixturenames:
        # if the test used a device, but there was no default device, we need to clear the default device
        ttnn.SetDefaultDevice(None)


def get_devices(request):
    if "device" in request.fixturenames:
        devices = [request.getfixturevalue("device")]
    elif "mesh_device" in request.fixturenames:
        devices = [request.getfixturevalue("mesh_device")]
    elif "pcie_mesh_device" in request.fixturenames:
        devices = [request.getfixturevalue("pcie_mesh_device")]
    elif "t3k_single_board_mesh_device" in request.fixturenames:
        devices = request.getfixturevalue("t3k_single_board_mesh_device").get_devices()
    else:
        devices = []
    return devices


@pytest.fixture(scope="function")
def tracy_profile():
    from tracy import Profiler

    profiler = Profiler()

    profiler.enable()
    yield
    profiler.disable()


@pytest.fixture
def expect_error():
    """Use instead of pytest.raises. Adds info to the logs that these errors are expected,
    which helps automated CI log triaging. message must appear in the real device error
    text (the TT_FATAL line), since that's what the triager matches.

        with expect_error(RuntimeError, "Out of Memory"):
            ...
    """

    @contextlib.contextmanager
    def expect_error_(error, message):
        names = ", ".join(e.__name__ for e in (error if isinstance(error, tuple) else (error,)))
        logger.info(f'[EXPECTED_ERROR BEGIN] {names} message="{message}"')
        try:
            with pytest.raises(error, match=message) as exc_info:
                yield exc_info
        finally:
            logger.info(f'[EXPECTED_ERROR END] {names} message="{message}"')

    return expect_error_


###############################
# Modifying pytest hooks
###############################
ALL_ARCHS = set(
    [
        "grayskull",
        "wormhole_b0",
        "blackhole",
        "quasar",
    ]
)


def _didt_vf_sweep_freqs(value):
    """--didt-vf-sweep value: comma-separated AICLK MHz. Rejecting anything else at parse time keeps a test path written
    right after the bare flag (nargs="?") from being taken as the frequency list."""
    freqs = value.replace(" ", "").split(",")
    if not all(f.isdigit() and int(f) > 0 for f in freqs):
        raise argparse.ArgumentTypeError(
            f"expected comma-separated AICLK MHz such as 800,1000,1350, got {value!r} "
            "(put the test path before --didt-vf-sweep, or give the flag a value)"
        )
    return value


def _vf_sweep_device_ids(value):
    """--vf-sweep-devices value: comma-separated device ids."""
    ids = value.replace(" ", "").split(",")
    if not ids or not all(d.isdigit() for d in ids):
        raise argparse.ArgumentTypeError(f"expected comma-separated device ids such as 5,17, got {value!r}")
    return value


def pytest_addoption(parser):
    import ttnn

    parser.addoption(
        "--tt-arch",
        choices=[*ALL_ARCHS],
        default=ttnn.get_arch_name(),
        help="Target arch, ex. grayskull, wormhole_b0, blackhole",
    )
    parser.addoption(
        "--pipeline-type",
        default="",
        help="Only `models_device_performance_bare_metal` should run `pytest_runtest_teardown`",
    )
    parser.addoption(
        "--device-id",
        type=int,
        default=0,
        help="Target device id",
    )
    parser.addoption(
        "--input-method",
        action="store",
        choices=["json", "cli"],
        default=None,
        help="Choose input method: 1) json or 2) cli",
    )
    parser.addoption(
        "--input-path",
        action="store",
        default="",
        help="Path to json file with inputs",
    )
    parser.addoption("--cli-input", action="store", default=None, help="Enter prompt if --input-method=cli")
    parser.addoption(
        "--didt-workload-iterations",
        action="store",
        default=None,
        help="Number of workload iterations to run for didt tests",
    )
    parser.addoption(
        "--determinism-check-interval",
        action="store",
        default=None,
        help="Check determinism every nth iteration",
    )
    parser.addoption(
        "--didt-vf-sweep",
        action="store",
        nargs="?",
        const="800,1000,1200,1350",
        default=None,
        type=_didt_vf_sweep_freqs,
        help="Run didt tests as a VF sweep: force AICLK (MHz, comma separated, run in this order; "
        "no value = 800,1000,1200,1350) for --sweep-iterations iterations each, through ARC messages",
    )
    parser.addoption(
        "--sweep-iterations",
        action="store",
        type=int,
        default=None,
        help="Iterations to run at each --didt-vf-sweep clock and VDD offset (default 1000)",
    )
    parser.addoption(
        "--enable-vdd-offsets",
        action="store_true",
        default=False,
        help="With --didt-vf-sweep: at every clock run the firmware's VCORE, then VDD forced to that VCORE +25 mV "
        "and +50 mV through ARC (without it, only the firmware's VCORE)",
    )
    parser.addoption(
        "--vf-sweep-devices",
        action="store",
        default=None,
        type=_vf_sweep_device_ids,
        help="With --didt-vf-sweep: force AICLK and VDD only on these devices (comma-separated device ids). The "
        "workload still runs on every device, the others at the firmware's clock and voltage. Default: every device",
    )
    parser.addoption(
        "--grid-size",
        action="store",
        default=None,
        help="Size of chip grid for the test to run on. Grid size is defined by number of cores in row x number of cores in column, e.g., 8x8",
    )
    parser.addoption(
        "--grid-origin",
        action="store",
        default=None,
        help="Logical core (x by y, e.g. 6x0) the --grid-size grid starts at; default 0x0. Supported by tests/didt "
        "test_deepseek_v3_128k_matmul (core-exclusion windows).",
    )


@pytest.fixture
def grid_size(request):
    """
    Fixture to set the chip grid size for the test to run on.
    If --grid-size is provided, it returns a tuple of integers (rows, columns).
    If not provided, it defaults to None.
    """
    grid_size_str = request.config.getoption("--grid-size")
    if grid_size_str:
        try:
            rows, cols = map(int, grid_size_str.split("x"))
            return (rows, cols)
        except ValueError:
            raise ValueError(f"Invalid grid size format: {grid_size_str}. Use format 'rows x cols'.")
    return None


@pytest.fixture
def grid_origin(request):
    """Logical (x, y) the --grid-size grid starts at, from --grid-origin XxY; None if not provided."""
    origin_str = request.config.getoption("--grid-origin")
    if origin_str:
        try:
            x, y = map(int, origin_str.split("x"))
            return (x, y)
        except ValueError:
            raise ValueError(f"Invalid grid origin format: {origin_str}. Use format 'XxY', e.g. 6x0.")
    return None


# Indicates the iteration interval at which determinism is verified for the op output
@pytest.fixture
def determinism_check_interval(request):
    iterations = request.config.getoption("--determinism-check-interval")
    if iterations is not None:
        # this will throw an error if bad value is passed
        return int(iterations)
    return -1


# Indicated the number of workload iterations to run within didt tests
@pytest.fixture
def didt_workload_iterations(request):
    iterations = request.config.getoption("--didt-workload-iterations")
    if iterations is not None:
        # this will throw an error if bad value is passed
        return int(iterations)
    # default is 100000
    return 100000


@pytest.fixture
def input_path(request):
    return request.config.getoption("--input-path")


def pytest_generate_tests(metafunc):
    """
    This is not a standard docstring.

    We will explain the non-standard fixtures that pytest_generate_tests is
    creating here.

    silicon_arch_name and silicon_arch_<ARCH_NAME>
    ----------------------------------------------

    This is how tests should be requesting accelerator architecture names.
    Tests which aim to run on silicon should request a silicon_arch_name
    fixture. Just that single fixture will parametrize the test to run on the
    provided architecture name from the command line through the --tt-arch
    option. The value of the fixture will be the string value of the
    architecture name. For example,

    @pytest.mark.post_commit
    def test_model_silicon(silicon_arch_name):
        # silicon_arch_name will be one of grayskull, wormhole_b0 etc.
        run_model_on_silicon(silicon_arch_name)
        ...

    If you want to restrict a test to only a specific architecture, you can
    provide an additional fixture in the form of silicon_arch_<ARCH_NAME>. This
    will limit the range of possible values for silicon_arch_name to only be
    ARCH_NAME.

    @pytest.mark.post_commit
    def test_model_silicon_grayskull_only(
        silicon_arch_name,
        silicon_arch_grayskull,
    ):
        # silicon_arch_name can only be grayskull or empty
        run_model_on_silicon(silicon_arch_name)
        ...

    If --tt-arch specifies an architecture that's not ARCH_NAME, the test will
    be skipped. We ensure skipping by providing an empty list parametrization
    for silicon_arch_name, and with the empty_parameter_set_mark config option
    for pytest, will skip any tests with an empty list parametrization.

    Note that you must provide silicon_arch_name as a fixture if you want to
    use the silicon_arch_<ARCH_NAME> fixture.

    Note that if tests want to use the ARCH value from the API, tests should
    create their own separate fixture which will convert the string value
    provided from silicon_arch_name into ARCH. We keep it as strings here
    because these fixtures will be used in tests which do not have access to
    any Python APIs.
    """

    tt_arch = metafunc.config.getoption("--tt-arch")

    silicon_arch_specific_fixture_name_to_avail_archs = {
        "silicon_arch_grayskull": set(
            [
                "grayskull",
            ]
        ),
        "silicon_arch_wormhole_b0": set(
            [
                "wormhole_b0",
            ]
        ),
        "silicon_arch_blackhole": set(
            [
                "blackhole",
            ]
        ),
    }

    check_uses_silicon_arch_specific_fixture = partial(contains, silicon_arch_specific_fixture_name_to_avail_archs)
    test_requested_silicon_arch_fixtures = tuple(
        filter(check_uses_silicon_arch_specific_fixture, metafunc.fixturenames)
    )
    is_test_requesting_specific_silicon_archs = len(test_requested_silicon_arch_fixtures) > 0
    get_archs_for_silicon_arch_specific_fixture = partial(getitem, silicon_arch_specific_fixture_name_to_avail_archs)
    test_requested_silicon_archs = ALL_ARCHS.intersection(
        *map(
            get_archs_for_silicon_arch_specific_fixture,
            test_requested_silicon_arch_fixtures,
        )
    )

    available_archs = test_requested_silicon_archs if is_test_requesting_specific_silicon_archs else ALL_ARCHS
    matches_user_requested_silicon_arch = partial(eq, tt_arch)
    available_archs = tuple(filter(matches_user_requested_silicon_arch, available_archs))

    uses_silicon_arch = "silicon_arch_name" in metafunc.fixturenames

    # sanity
    if is_test_requesting_specific_silicon_archs and not uses_silicon_arch:
        raise Exception(
            f"{metafunc.function} requesting a specific silicon target, but doesn't use silicon_arch_name fixture"
        )

    if uses_silicon_arch:
        metafunc.parametrize("silicon_arch_name", available_archs, scope="session")
        for test_requested_silicon_arch_fixture in test_requested_silicon_arch_fixtures:
            # The values of these arch-specific fixtures should not be used in
            # the test function, so use any parameters, like [True]
            metafunc.parametrize(test_requested_silicon_arch_fixture, [True], scope="session")

    input_method = metafunc.config.getoption("--input-method")
    if input_method == "json":
        json_path = metafunc.config.getoption("--input-path")
        if not json_path:
            raise ValueError("Please provide a valid JSON path using --input-path option.")
        with open(json_path, "r") as f:
            data = json.load(f)
        metafunc.parametrize("user_input", [data])
    elif input_method == "cli":
        cli_input = metafunc.config.getoption("--cli-input")
        if not cli_input:
            raise ValueError("Please provide input using --cli-input option.")
        metafunc.parametrize("user_input", [[cli_input]])


# Report stashing to get outcomes etc
phase_report_key = pytest.StashKey()


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(item, call):
    # execute all other hooks to obtain the report object
    outcome = yield
    rep = outcome.get_result()

    # store test results for each phase of a call, which can
    # be "setup", "call", "teardown"
    item.stash.setdefault(phase_report_key, {})[rep.when] = rep

    # Tell CI auto-retry that a re-run cannot fix this job (no-op unless CI_FAILURE_RECORDS is set)
    if rep.failed and call.excinfo is not None and call.excinfo.errisinstance(DeterministicFailure):
        record_deterministic_failure(f"{item.nodeid}: {call.excinfo.value}")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    yield
    # Reset devices on test failure
    report = item.stash[phase_report_key]
    test_failed = report.get("call", None) and report["call"].failed
    if test_failed:
        # pci_ids may be on the test item (function-scoped device) or on the
        # parent module node (module-scoped device via use_module_device marker)
        pci_ids = getattr(item, "pci_ids", None)
        if pci_ids is None and item.parent is not None:
            pci_ids = getattr(item.parent, "pci_ids", None)
        if pci_ids is not None:
            logger.info(f"In custom teardown, open device ids: {set(pci_ids)}")
            # reset_tensix(set(pci_ids))


def reset_tensix(tt_open_devices=None):
    if is_galaxy():
        logger.info("Skipping reset for Galaxy systems, need a new reset.json scheme")
        return

    try:
        import tt_umd
    except ImportError:
        logger.error("tt_umd not found. Cannot reset devices. Please install tt-umd.")
        return

    if tt_open_devices is None:
        logger.info("Running reset for all pci devices")
        success = tt_umd.WarmReset.warm_reset()
    else:
        device_ids = list(tt_open_devices)
        logger.info(f"Running reset for pci devices: {device_ids}")
        success = tt_umd.WarmReset.warm_reset(pci_device_ids=device_ids)

    if not success:
        logger.warning(
            "UMD warm reset failed. "
            "The device may be in an inconsistent state. This can happen if device handles "
            "are still open (e.g., UMD connection held by the process). Subsequent tests may fail."
        )
    else:
        logger.info("UMD warm reset completed successfully")


@pytest.fixture(autouse=True)
def ttnn_graph_report(request):
    """
    Automatically generate graph reports when config enables it.

    Gates on enable_logging and either enable_graph_report or enable_comparison_mode,
    then delegates to ``ttnn.graph_report.run_pytest_graph_report_fixture`` for
    report_path validation, capture lifecycle, and import.
    """
    import ttnn

    if not getattr(ttnn.CONFIG, "enable_logging", False):
        yield
        return

    enable_graph_report = getattr(ttnn.CONFIG, "enable_graph_report", False)
    enable_comparison_mode = getattr(ttnn.CONFIG, "enable_comparison_mode", False)
    if not enable_graph_report and not enable_comparison_mode:
        yield
        return

    yield from ttnn.graph_report.run_pytest_graph_report_fixture(request)


@pytest.fixture(scope="function", autouse=True)
def record_test_timestamp(record_property):
    start_timestamp = datetime.strftime(datetime.now(), "%Y-%m-%dT%H:%M:%S%z")
    record_property("start_timestamp", start_timestamp)
    yield
    end_timestamp = datetime.strftime(datetime.now(), "%Y-%m-%dT%H:%M:%S%z")
    record_property("end_timestamp", end_timestamp)


def pytest_configure(config):
    xmlpath = config.option.xmlpath
    # https://github.com/tenstorrent/tt-metal/pull/18372
    # Only override the xmlpath if it's set, and we're in a CI env (GHA)
    # Problem: t3k unit tests run pytest multiple times overwriting the junit xml file each time, so the generated xml artifact only contains test case info from the last running testsuite.
    # Fix: when running in CI env, override config.option.xmlpath to rename the xml filepath to include timestamp, so that serial pytest invocations running in scripts do not clobber the junit xml test report
    if xmlpath and os.getenv("CI") == "true":
        # Get the dir and filename for the generated xml
        directory, filename = os.path.split(xmlpath)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Append timestamp to the end of the xml filename
        # This avoids clobbering the xml file when pytest is invoked multiple times during a test script
        new_filename = f"{os.path.splitext(filename)[0]}_{timestamp}{os.path.splitext(filename)[1]}"
        new_xmlpath = os.path.join(directory, new_filename)
        config.option.xmlpath = new_xmlpath
