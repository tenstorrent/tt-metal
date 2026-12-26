# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _no_device_tile_state(request, monkeypatch):
    """No-device tests model the tile-order GDN state (their torch fakes and walks pin it): the slice-order default
    (ttnn/gdn.py slice_state_enabled) is a device form, so they run with QWEN38_GDN_SLICE_STATE=0 unless it is set."""

    if request.node.path.name.endswith("_no_device.py") and "QWEN38_GDN_SLICE_STATE" not in os.environ:
        monkeypatch.setenv("QWEN38_GDN_SLICE_STATE", "0")


@contextmanager
def _expect_error(expected_exception, match=None):
    try:
        yield
    except expected_exception as exception:
        if match is not None and re.search(match, str(exception)) is None:
            raise AssertionError(f"Exception message did not match {match!r}: {exception}") from exception
    else:
        raise AssertionError(f"Expected {expected_exception} to be raised")


@pytest.fixture
def expect_error():
    return _expect_error


def _link_into_hub_blobs(snapshot: Path) -> None:
    """Lay ``snapshot`` (``<repo>/snapshots/<revision>``) out as the hub cache does: every file moves to
    ``<repo>/blobs/<sha256>`` and leaves a relative link in its place."""

    blobs = snapshot.parent.parent / "blobs"
    blobs.mkdir(exist_ok=True)
    for path in sorted(snapshot.iterdir()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        os.replace(path, blobs / digest)
        path.symlink_to(Path("../../blobs") / digest)


@pytest.fixture
def link_into_hub_blobs():
    return _link_into_hub_blobs


@pytest.fixture
def pcc_thresholds():
    """The PCC floors of the tiered unit tests, keyed by test function name (pcc_thresholds.json)."""

    return json.loads(Path(__file__).with_name("pcc_thresholds.json").read_text())


def _checkpoint_root(unset) -> Path:
    """The checkpoint directory ``MODEL_WEIGHTS_DIR`` or ``QWEN38_CHECKPOINT`` names, or ``HF_MODEL`` (a directory, or a repo id's pinned
    snapshot in the offline Hugging Face cache).  A named path that is not a directory fails the test;
    with no variable set, ``unset`` (``pytest.skip`` or ``pytest.fail``) gets the message."""

    for name in ("MODEL_WEIGHTS_DIR", "QWEN38_CHECKPOINT"):
        if os.environ.get(name):
            root = Path(os.environ[name])
            if not root.is_dir():
                pytest.fail(f"{name}={os.environ[name]} is not a checkpoint directory")
            return root
    if os.environ.get("HF_MODEL"):
        from models.demos.blackhole.qwen38_flash_next.checkpoint import checkpoint_directory

        try:
            return checkpoint_directory()  # HF_MODEL: a local directory, or a repo id in the offline hub cache
        except FileNotFoundError as error:
            pytest.fail(str(error))
    unset("set QWEN38_CHECKPOINT (or MODEL_WEIGHTS_DIR) to the checkpoint directory, or HF_MODEL to its id")


@pytest.fixture(scope="session")
def checkpoint_dir() -> Path:
    """The checkpoint of the no-device tests that read one: skipped when no variable names it."""

    return _checkpoint_root(pytest.skip)


@pytest.fixture(scope="session")
def device_checkpoint_dir() -> Path:
    """The checkpoint of the device tests: failed when no variable names it."""

    return _checkpoint_root(pytest.fail)


@pytest.fixture(scope="module")
def release_checkpoint(checkpoint_dir):
    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint

    return Qwen38Checkpoint(checkpoint_dir)


@pytest.fixture(scope="module")
def release_placement(release_checkpoint):
    from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement

    return Qwen38Placement(release_checkpoint.config, mesh_shape=(1, 4), physical_ids=(0, 1, 2, 3))


@pytest.fixture(scope="module")
def chat_template(checkpoint_dir):
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate

    return Qwen38OfficialChatTemplate(checkpoint_dir)


@pytest.fixture
def rows_fake(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import install_rows_fake

    return install_rows_fake(monkeypatch)


@pytest.fixture
def verify_fake(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import install_verify_fake

    return install_verify_fake(monkeypatch)


@pytest.fixture(scope="module")
def gdn_weights():
    """The oracle GDN weights and their device form (helpers/torch_ttnn.py)."""

    from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import device_gdn_weights, gdn_oracle_weights

    oracle = gdn_oracle_weights()
    return oracle, device_gdn_weights(oracle)


@pytest.fixture
def prefill_fakes(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.tests.helpers.prefill import install_prefill_fakes

    return install_prefill_fakes(monkeypatch)


@pytest.fixture
def tp_harness(mesh_device, tmp_path, device_checkpoint_dir):
    """The device-side harness on the root ``mesh_device`` fixture; imported here so no-device tests load without ttnn."""

    from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import Qwen38TPHarness

    return Qwen38TPHarness(mesh_device, tmp_path, device_checkpoint_dir)


@pytest.fixture
def device_params(request):
    """The shared fixture's mesh parameters plus the physical line order the fused line kernels need (the demo's
    ``device_params``: the hardware profile's mesh graph descriptor, the ring fabric when enabled, the physical route).
    Queried when a test opens its mesh, not at import: the cluster type is read from the live cluster."""

    from loguru import logger

    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import resolve_route
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, fabric_config, fabric_router_config

    params = dict(getattr(request, "param", {}))
    if "device" in request.fixturenames:  # one chip: no mesh descriptor, fabric or route
        return params
    profile = hardware_profiles.resolve_hardware_profile(hardware_profiles.mesh_device_profile_name("p150-x8"))
    hardware_profiles.export_mesh_graph_descriptor(profile)
    params["fabric_config"] = fabric_config()["config"]
    params.setdefault("fabric_router_config", fabric_router_config())
    if tuple(profile.system_mesh_local_shape) != tuple(MESH_SHAPE):
        pytest.fail(
            f"hardware profile {profile.lane} has the physical mesh shape {tuple(profile.system_mesh_local_shape)}, "
            f"not {tuple(MESH_SHAPE)}; it needs the server's reshape path, which the tests do not support yet"
        )
    if not profile.derive_route:
        logger.info(f"hardware profile {profile.lane} opens the default system mesh without physical device ids")
        return params
    resolved, _derivation = resolve_route(profile)
    params["physical_device_ids"] = list(resolved.route)
    logger.info(f"hardware profile {profile.lane} route {resolved.route}")
    return params
