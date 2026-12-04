# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Pytest configuration for TTML Python tests."""

import contextlib
import gc
import math
import os
import pathlib
import sys
from typing import Iterator, Optional, Sequence

import pytest

import ttnn
import ttml

# pytest.ini selects --import-mode=importlib, which leaves this directory off sys.path;
# helper modules next to the tests (bf16_ulp) need it there.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "requires_device: mark test as requiring a Tenstorrent device to run",
    )
    config.addinivalue_line(
        "markers",
        "galaxy: mark test as run by the galaxy CI job (-m galaxy): it needs more devices than a QuietBox has",
    )
    config.addinivalue_line(
        "markers",
        "multi_device: mark test as requiring more than one device; the distributed CI job selects these with "
        "-m multi_device. Applied automatically to tests that use a fixture in _MULTI_DEVICE_FIXTURES",
    )


# Tests that use any of these fixtures are marked multi_device. `fresh_device_mesh` and `fresh_metal_env` open
# whatever shape they are given, and nearly every test that uses them opens more than one. The other fixtures have a
# fixed shape.
_MULTI_DEVICE_FIXTURES = frozenset({"tp_mesh", "fsdp_mesh", "dp_tp_mesh", "fresh_device_mesh", "fresh_metal_env"})


def pytest_collection_modifyitems(config, items):
    """Mark tests that use a multi-device fixture, and skip device-requiring tests if no device is available."""
    for item in items:
        if _MULTI_DEVICE_FIXTURES.intersection(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.multi_device)

    device_available = (
        any(pathlib.Path("/dev/tenstorrent/").iterdir()) if pathlib.Path("/dev/tenstorrent/").exists() else False
    )

    if not device_available:
        skip_device = pytest.mark.skip(reason="Tenstorrent device not available")
        for item in items:
            if "requires_device" in item.keywords:
                item.add_marker(skip_device)


# ---------------------------------------------------------------------------
# Host capability checks
# ---------------------------------------------------------------------------
#
# A system that is too small for the mesh a test wants should skip it. A system
# that has the devices but still fails to open the mesh must fail. A test that
# opens its own mesh calls the ``skip_if_host_too_small`` fixture, which also
# checks the test's ``multi_device`` marker.


def _num_available_devices() -> Optional[int]:
    """Chips in the global system mesh (all hosts), or ``None`` if it can't be queried."""
    try:
        return math.prod(ttnn._ttnn.multi_device.SystemMeshDescriptor().shape())
    except Exception:  # noqa: BLE001
        return None


def _host_supports_mesh(shape: Sequence[int]) -> bool:
    """Checks whether the system has enough chips for ``shape``."""
    available = _num_available_devices()
    return available is None or available >= math.prod(shape)


def _skip_if_host_too_small(shape: Sequence[int], what: str) -> None:
    """Skip when the system is too small for ``shape``, otherwise return normally."""

    if _host_supports_mesh(shape):
        return
    pytest.skip(
        f"{what} needs a {tuple(shape)} mesh with ({math.prod(shape)} devices); the system has {_num_available_devices()}"
    )


# ---------------------------------------------------------------------------
# Mesh graph descriptors
# ---------------------------------------------------------------------------
#
# A bundled descriptor is only filled in when TT_MESH_GRAPH_DESC_PATH is unset, so a
# user-provided value always wins.

_MGD_ENV = "TT_MESH_GRAPH_DESC_PATH"
_TTML_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_MGD_DIR = os.path.join(_TTML_ROOT, "configs", "mgd")
_BUNDLED_MGD = {
    ("blackhole", (1, 2)): "bh_1_2_line_line.textproto",
    ("blackhole", (2, 2)): "bh_2_2_line_line.textproto",
    # A ring in X: the (1, 4) fabric the 4-chip QuietBox runs a reduce-scatter on.
    ("blackhole", (1, 4)): "bh_1_4_line_ring.textproto",
    # The galaxy fabric is a torus in X; a LINE/LINE descriptor faults with SIGBUS.
    ("blackhole", (8, 4)): "bh_galaxy_8_4_torus_x.textproto",
}


def _detect_arch() -> Optional[str]:
    try:
        name = ttnn.get_arch_name().lower()
    except Exception:  # noqa: BLE001
        return None
    if "blackhole" in name:
        return "blackhole"
    return None


def _bundled_mgd(arch: Optional[str], shape: Sequence[int]) -> Optional[str]:
    """The bundled descriptor for ``arch`` and ``shape``, or ``None`` if there isn't one."""
    name = _BUNDLED_MGD.get((arch, tuple(shape)))
    path = name and os.path.join(_MGD_DIR, name)
    return path if path and os.path.isfile(path) else None


def _restore_mgd_path(previous: Optional[str]) -> None:
    if previous is None:
        os.environ.pop(_MGD_ENV, None)
    else:
        os.environ[_MGD_ENV] = previous


# ---------------------------------------------------------------------------
# Fresh device mesh
# ---------------------------------------------------------------------------


def _release_metal_env() -> None:
    """Close the device mesh and release ownership of the process-global ``MetalEnv``."""
    # Clear any host autograd graph nodes and collect reference cycles (e.g. a test frame held by a caught
    # exception's traceback) while the MetalEnv is alive. This avoids releasing device tensors after
    # ReleaseOwnership() (https://github.com/tenstorrent/tt-metal/issues/57798).
    ttml.autograd.AutoContext.get_instance().reset_graph()
    gc.collect()
    ttml.close_device_mesh()
    ttml.core.distributed.release_metal_env()


def _release_metal_env_quietly() -> None:
    try:
        _release_metal_env()
    except Exception:  # noqa: BLE001
        pass


@contextlib.contextmanager
def _fresh_device_mesh(
    shape: Sequence[int],
    axis_names: Optional[Sequence[str]] = None,
    *,
    what: str,
    require_mgd: bool = False,
) -> Iterator["ttml.Mesh"]:
    """Open a ``shape`` mesh on a new ``MetalEnv``, which is released on exit along with the MGD path.

    Skips when the host has too few devices for ``shape``, or, with ``require_mgd``, when
    the host arch is known but there is neither a bundled descriptor for it nor a
    user-provided one. Any other failure to open the mesh will raise an exception.

    A failure inside the ``with`` body (or while opening) releases the ``MetalEnv`` quietly
    and re-raises, so a cleanup error can't replace the original failure as the reported
    error. On a normal exit, a failure to release is raised rather than ignored, because the
    failure usually means live device references blocked ``ReleaseOwnership``, and the
    stale ``MetalEnv`` left behind would break later modules.
    """
    _skip_if_host_too_small(shape, what)
    previous_mgd = os.environ.get(_MGD_ENV)
    arch = _detect_arch()
    mgd = _bundled_mgd(arch, shape)
    if require_mgd and not previous_mgd and mgd is None and arch is not None:
        pytest.skip(
            f"{what} needs a mesh graph descriptor for arch={arch!r} shape={tuple(shape)}; "
            f"add one under tt-train/configs/mgd/ or export {_MGD_ENV}"
        )
    if mgd and not previous_mgd:
        os.environ[_MGD_ENV] = mgd
    try:
        try:
            # A MetalEnv reads TT_MESH_GRAPH_DESC_PATH only when it is created, and the
            # host-size check above has already created one.
            _release_metal_env()
            ttml.open_device_mesh(ttml.Mesh(tuple(shape), tuple(axis_names)) if axis_names else tuple(shape))
            yield ttml.mesh()
        except BaseException:
            _release_metal_env_quietly()
            raise
        _release_metal_env()
    finally:
        _restore_mgd_path(previous_mgd)


@contextlib.contextmanager
def _fresh_metal_env(shape: Sequence[int], *, what: str) -> Iterator[None]:
    """A new ``MetalEnv`` for code that opens a ``shape`` mesh itself (a training job, say), set up as
    ``_fresh_device_mesh`` sets it up (skipped on too small a host, pointed at the bundled mesh graph descriptor for
    ``shape``) but with no mesh opened; released on exit, after the code under test closed its mesh."""
    _skip_if_host_too_small(shape, what)
    previous_mgd = os.environ.get(_MGD_ENV)
    mgd = _bundled_mgd(_detect_arch(), shape)
    if mgd and not previous_mgd:
        os.environ[_MGD_ENV] = mgd
    try:
        # A MetalEnv reads TT_MESH_GRAPH_DESC_PATH only when it is created.
        _release_metal_env()
        try:
            yield
        except BaseException:
            _release_metal_env_quietly()
            raise
        _release_metal_env()
    finally:
        _restore_mgd_path(previous_mgd)


@pytest.fixture
def skip_if_host_too_small(request):
    """``skip_if_host_too_small(shape, what)`` -- see ``_skip_if_host_too_small``. A test that opens its mesh itself,
    rather than through a fixture in ``_MULTI_DEVICE_FIXTURES``, calls this before opening it.

    It also fails a test that needs more than one device but is not marked ``multi_device``: the single-device job
    would skip it and the distributed job, which selects with ``-m multi_device``, would not collect it, so it would run
    nowhere. The check comes before the skip, so the test fails on every runner, the single-device ones included.
    Function-scoped because the check reads the requesting test's markers.
    """

    def check(shape: Sequence[int], what: str) -> None:
        if math.prod(shape) > 1 and request.node.get_closest_marker("multi_device") is None:
            pytest.fail(
                f"{request.node.nodeid} needs a {tuple(shape)} mesh ({what}), so it must be marked "
                "@pytest.mark.multi_device for the distributed CI job to run it",
                pytrace=False,
            )
        _skip_if_host_too_small(shape, what)

    return check


@pytest.fixture(scope="session")
def mgd_path():
    """``mgd_path(name)``: the bundled mesh graph descriptor ``name`` under ``tt-train/configs/mgd``."""
    return lambda name: os.path.join(_MGD_DIR, name)


@pytest.fixture(scope="session")
def release_metal_env():
    """``release_metal_env()`` closes this process's device mesh and releases its ``MetalEnv`` if it holds them (see
    ``_release_metal_env``), for a test whose child processes open the chips.

    Session-scoped so fixtures of any scope can request it.
    """
    return _release_metal_env_quietly


@pytest.fixture(scope="session")
def fresh_device_mesh():
    """``with fresh_device_mesh(shape, axis_names, what=...) as mesh:`` -- see ``_fresh_device_mesh``.

    Session-scoped so fixtures of any scope can request it.
    """
    return _fresh_device_mesh


@pytest.fixture(scope="session")
def fresh_metal_env():
    """``with fresh_metal_env(shape, what=...):`` -- see ``_fresh_metal_env``.

    Session-scoped so fixtures of any scope can request it.
    """
    return _fresh_metal_env


# ---------------------------------------------------------------------------
# Shared [1, 2] tensor-parallel mesh
# ---------------------------------------------------------------------------
#
# One definition for every module that wants this shape, instead of the copy that used
# to sit in each of them.
#
# Deliberately module-scoped, not session-scoped. Holding the mesh open for the whole
# session is much faster -- closing it invalidates the JIT cache, so a reopen costs a
# full recompile (measured at 23 minutes for two modules that take ~20 seconds warm) --
# but it also means the mesh outlives the module that asked for it, and sibling modules
# that open a plain single device via ``AutoContext.open_device`` then fail with
# "open_device was called after the device was created". Correctness first: release the
# mesh at module teardown and pay the reopen.
#
# Making this session-scoped requires first teaching the single-device fixtures to
# cooperate with an already-open mesh.

TP_MESH_SHAPE = (1, 2)


@pytest.fixture(scope="module")
def tp_mesh():
    """A ``[1, 2]`` mesh with axes ``("dp", "tp")``, per requesting module.

    Skips the requesting tests on a host with too few devices for the shape. A host
    that has the devices but fails to open the mesh is a real failure and therefore,
    not skipped. The parallelism context is initialised here too, since the qwen3
    model paths resolve their TP size through it.
    """
    with _fresh_device_mesh(TP_MESH_SHAPE, ("dp", "tp"), what="tp") as mesh:
        ttml.autograd.AutoContext.get_instance().initialize_parallelism_context(
            ttml.autograd.DistributedConfig(enable_ddp=False, enable_tp=True)
        )
        yield mesh


# ---------------------------------------------------------------------------
# Shared [1, 2] FSDP mesh
# ---------------------------------------------------------------------------

FSDP_MESH_SHAPE = (1, 2)  # same shape as TP_MESH_SHAPE, so _MGD_FOR_ARCH_AND_SHAPE serves both


@pytest.fixture(scope="module")
def fsdp_mesh(fresh_device_mesh):
    """Open a ``[1, 2]`` mesh with axes ``("dp", "fsdp")``, per requesting module.

    ``"fsdp"`` is the axis ``ttml.fsdp.fully_shard`` shards across by default. FSDP does not consult the
    ParallelismContext, so none is installed here and this fixture is usable in a session before or after
    ``tp_mesh`` modules. Module-scoped for the same reason as ``tp_mesh``; skips if the mesh cannot be opened.

    The mesh is closed at teardown so later test modules can lazily reopen
    a fresh single-device handle if they need to.
    """
    with fresh_device_mesh((FSDP_MESH_SHAPE), ("dp", "fsdp"), what="fsdp") as mesh:
        yield mesh


@pytest.fixture(scope="module")
def dp_tp_mesh(fresh_device_mesh):
    """A ``[2, 2]`` mesh with axes ``("dp", "tp")``, per requesting module; it needs the bundled 2x2 descriptor."""
    with fresh_device_mesh((2, 2), ("dp", "tp"), what="dp x tp", require_mgd=True) as mesh:
        yield mesh


@pytest.fixture(scope="module")
def hsdp_mesh(fresh_device_mesh):
    """A ``[2, 2]`` mesh with axes ``("dp", "fsdp")``, the HSDP mesh ``train.py`` builds, per requesting module; it needs
    the bundled 2x2 descriptor."""
    with fresh_device_mesh((2, 2), ("dp", "fsdp"), what="dp x fsdp (HSDP)", require_mgd=True) as mesh:
        yield mesh


# ---------------------------------------------------------------------------
# Strict CCL topology
# ---------------------------------------------------------------------------


@pytest.fixture
def strict_ccl_topology():
    """Promote the CCL topology helper's refusals from warnings to errors (what CI runs), so a refusal surfaces as the
    helper's reason rather than as a label mismatch. Modules apply it to every test through
    ``pytestmark = [..., pytest.mark.usefixtures("strict_ccl_topology")]``."""
    previous = ttnn.CONFIG.strict_ccl_topology
    ttnn.CONFIG.strict_ccl_topology = True
    try:
        yield
    finally:
        ttnn.CONFIG.strict_ccl_topology = previous


# ---------------------------------------------------------------------------
# Gradient sync default
# ---------------------------------------------------------------------------


@pytest.fixture
def gradient_reduce_default():
    """Sets the context's gradient sync default (what ``create_optimizer`` stores from ``precision.reduce_dtype``) for
    one test, and clears it afterwards."""
    context = ttml.autograd.AutoContext.get_instance()
    yield context.set_gradient_reduce_dtype
    context.set_gradient_reduce_dtype(None)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    """Clear host autograd graph state right after every ``requires_device`` test, before module teardown fixtures."""
    try:
        yield
    finally:
        if item.get_closest_marker("requires_device") is not None:
            ttml.autograd.AutoContext.get_instance().reset_graph()
