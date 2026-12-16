# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill test fixtures: the weights seam, thresholds and markers.

Markers (registered here):
  m4_silicon  needs Blackhole silicon (every test that takes `mesh_device` / `device` gets it automatically).
              Host-only tests have no marker and run on any CPU CI runner: `pytest -m "not m4_silicon"`.
  m4_probe    bring-up probes / perf tooling, not part of CI.

Weights seam (reference/weights_source.py): M4_WEIGHTS=synthetic|real or HF_MODEL. Real mode with a missing
checkpoint SKIPS every test that takes `m4_weights_mode` / `m4_cfg`; synthetic is the default (seed M4_SEED=51).
Goldens come only from reference/golden.py (the reference seam); thresholds from reference/thresholds.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from models.demos.minimax_m4.reference import golden, thresholds, weights_source

_DEVICE_FIXTURES = {"mesh_device", "device"}
_MOCK_DESC = (
    Path(__file__).resolve().parents[4]
    / "tests/tt_metal/tt_fabric/inter_domain/cluster_descriptors/bh_galaxy_half_a_cluster_desc.yaml"
)


def pytest_addoption(parser):
    """--blaze-device cpu (t4 2026-12-16, every CPU test run): deselect every test that needs a mesh device
    (m4_silicon) and force host-only mode (M4_HOST_ONLY=1 + the mock cluster), so nothing opens the real UMD.
    Any test needing a mesh device is a device test and needs a device slot."""
    try:
        parser.addoption(
            "--blaze-device",
            action="store",
            default=None,
            choices=("cpu", "device"),
            help="cpu: deselect mesh-device (m4_silicon) tests and force host-only mode",
        )
    except ValueError:  # already registered by another conftest
        pass


def _cpu_only(config) -> bool:
    return config.getoption("--blaze-device", default=None) == "cpu"


def pytest_configure(config):
    if _cpu_only(config):
        os.environ["M4_HOST_ONLY"] = "1"
        os.environ.setdefault("TT_METAL_MOCK_CLUSTER_DESC_PATH", str(_MOCK_DESC))
    config.addinivalue_line("markers", "m4_silicon: MiniMax-M4 test that needs Blackhole silicon")
    config.addinivalue_line("markers", "m4_probe: MiniMax-M4 bring-up probe / perf tool, not run in CI")
    config.addinivalue_line(
        "markers",
        "requires_mesh_topology(mesh_shape, topology): skip unless this host sees at least mesh_shape's chip count "
        "(the DSA conftest's full check applies only under deepseek_v3_d_p/tests)",
    )


def _visible_chips() -> int:
    """Chips this process can open; 0 on a CPU-only runner (checked without touching the driver). M4_HOST_ONLY=1:
    0 without asking the driver (ttnn.get_num_devices opens UMD; host runs on held nodes must not, t4 2026-12-16)."""
    if os.environ.get("M4_HOST_ONLY") == "1" or not os.path.exists("/dev/tenstorrent"):
        return 0
    try:
        import ttnn

        return ttnn.get_num_devices()
    except Exception:
        return 0


def pytest_collection_modifyitems(config, items):
    chips = None
    for item in items:
        if "minimax_m4" not in str(item.path):
            continue
        if not _DEVICE_FIXTURES & set(getattr(item, "fixturenames", ())):
            continue
        item.add_marker(pytest.mark.m4_silicon)
        if chips is None:
            chips = _visible_chips()
        marker = item.get_closest_marker("requires_mesh_topology")
        shape = (marker.kwargs.get("mesh_shape") or (marker.args[0] if marker.args else None)) if marker else None
        need = shape[0] * shape[1] if shape else 1
        if chips < need:
            item.add_marker(pytest.mark.skip(reason=f"needs Blackhole silicon: {need} chip(s), this host sees {chips}"))
    if _cpu_only(config):
        keep = [i for i in items if not i.get_closest_marker("m4_silicon")]
        dropped = [i for i in items if i.get_closest_marker("m4_silicon")]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = keep


@pytest.fixture(scope="session")
def m4_weights_mode() -> str:
    """'synthetic' or 'real'; skips when real weights were asked for but are missing."""
    return weights_source.require_weights()


@pytest.fixture(scope="session")
def m4_cfg(m4_weights_mode):
    """The full model config of the active weights mode."""
    return weights_source.load_config()


@pytest.fixture(scope="session")
def m4_threshold(m4_weights_mode):
    """threshold(check) -> the gate for the active weights mode."""
    return lambda check: thresholds.threshold(check, m4_weights_mode)


@pytest.fixture(scope="session")
def m4_golden():
    """The reference seam module (logs which reference produced the goldens)."""
    from loguru import logger

    logger.info(f"M4 goldens: {golden.REFERENCE_NAME}; weights mode {weights_source.weights_mode()}")
    return golden


@pytest.fixture(scope="session")
def m4_small_cfg():
    """A shrunk config for host-only tests: the real structure (68 layers, sparse block 16, top-128 blocks, 384
    experts / top-4, lookahead 2, pool 4) at hidden 256 and small FFN widths, so the reference runs on a CPU in
    seconds. Synthetic weights only (host tests check math and plumbing, not checkpoint numerics)."""
    return golden.load_config(hidden=256, dense_inter=512, moe_inter=128)
