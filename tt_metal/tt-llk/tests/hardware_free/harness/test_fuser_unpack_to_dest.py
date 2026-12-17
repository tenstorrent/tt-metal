# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Hardware-free check that a fuser case which unpacks to DEST tells its pack thread (-DLLK_UNPACK_TO_DEST_ANY=1).

``FuserConfig`` sets ``unpack_to_dest`` from its FPU nodes on every architecture; ``TestConfig.build_elfs`` hands it to the pack thread as the
JIT's descriptors do. Without it the pack thread compiled with 0 for such a case. No compiler runs: the kernel part compile is replaced.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fuser.fpu_node import FpuNode
from fuser.fuser_config import FuserConfig, GlobalConfig
from helpers.llk_params import UnpackToDest
from helpers.test_config import TestConfig

DRIVER = "sources/eltwise_unary_datacopy_test.cpp"
FLAG = "-DLLK_UNPACK_TO_DEST_ANY="


def _fpu_node(unpack_to_dest: UnpackToDest) -> FpuNode:
    node = FpuNode.__new__(FpuNode)
    node.unpack_to_dest = unpack_to_dest
    return node


def _operation(*nodes) -> SimpleNamespace:
    return SimpleNamespace(math_nodes=list(nodes))


@pytest.mark.parametrize(
    "modes, expected",
    [
        pytest.param([UnpackToDest.No], False, id="no-unpack-to-dest"),
        pytest.param([UnpackToDest.Yes], True, id="unpack-to-dest"),
        pytest.param([UnpackToDest.No, UnpackToDest.Yes], True, id="one-node-of-two"),
    ],
)
def test_fuser_config_takes_unpack_to_dest_from_its_fpu_nodes(modes, expected):
    pipeline = [_operation(*(_fpu_node(mode) for mode in modes))]
    assert FuserConfig._pipeline_unpack_to_dest(pipeline) is expected


def test_a_non_fpu_node_does_not_set_unpack_to_dest():
    pipeline = [_operation(SimpleNamespace(unpack_to_dest=UnpackToDest.Yes))]
    assert FuserConfig._pipeline_unpack_to_dest(pipeline) is False


def test_a_built_fuser_config_carries_unpack_to_dest():
    """The constructor sets ``unpack_to_dest`` from the pipeline; the other fields it only stores."""
    pipeline = [_operation(_fpu_node(UnpackToDest.Yes))]
    configuration = FuserConfig(pipeline, GlobalConfig(), None, [])
    assert configuration.unpack_to_dest is True


@pytest.mark.parametrize("unpack_to_dest", [False, True])
def test_the_pack_thread_gets_the_unpack_to_dest_flag(
    monkeypatch, tmp_path, unpack_to_dest
):
    """Only the pack thread's compile line carries the flag, and it carries the configuration's value."""
    commands = {}
    monkeypatch.setattr(TestConfig, "build_shared_artefacts", lambda self: None)
    monkeypatch.setattr(TestConfig, "ARTEFACTS_DIR", tmp_path / "artefacts")
    monkeypatch.setattr(TestConfig, "SYNC_DIR", tmp_path / "sync")
    monkeypatch.setattr(
        TestConfig,
        "_compile_kernel_part",
        lambda self, name, command, source: commands.__setitem__(name, command),
    )
    (tmp_path / "sync").mkdir()

    configuration = TestConfig(
        DRIVER, skip_build_header=True, unpack_to_dest=unpack_to_dest
    )
    configuration.generate_variant_hash()
    configuration.build_elfs()

    flags = {
        name: [token for token in command if token.startswith(FLAG)]
        for name, command in commands.items()
    }
    assert flags["pack"] == [f"{FLAG}{int(unpack_to_dest)}"]
    assert all(not found for name, found in flags.items() if name != "pack")
