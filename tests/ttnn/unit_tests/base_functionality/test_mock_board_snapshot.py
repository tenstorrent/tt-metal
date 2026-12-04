# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Board facts for a mock from <descriptor>.snapshot.yaml (tt_metal/llrt/mock_board_snapshot.hpp), on a mock QuietBox 2
(two P300 boards, four Blackhole chips). The host's motherboard name gives the mock the board's tray ids and so the
board's chip order in the mesh; without a snapshot, or without that key, a mock keeps main's behaviour. Each case
opens the mock in a process of its own: Metal reads the snapshot once per process. No board's capture is kept here:
snapshots are made on the board host by tests/plugins/capture_board_snapshot.py."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]

# Each case runs Metal in a process of its own: the mock cache warm gains no kernel from it.
pytestmark = pytest.mark.mock_warm(skip=True)

# Main's QuietBox 2 descriptor. It has no bus ids, and the motherboard rule picks a chip's tray by its bus id, so
# the test gives the chips made-up bus ids, one per slot.
QB2_DESCRIPTOR = (
    REPO / "tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_qb2_p300_cluster_desc/bh_qb2_p300_cluster_desc.yaml"
)
NO_BUS_IDS = "chip_to_bus_id:\n  {}\n"
BUS_IDS = "chip_to_bus_id:\n  0: \"0x01\"\n  1: \"0x02\"\n  2: \"0x03\"\n  3: \"0x04\"\n"

OPEN_1X4 = """
import os
import ttnn

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
print("DEVICE_ORDER", mesh.get_device_ids())
ttnn.close_mesh_device(mesh)
print("BUILD_KEYS", sorted(os.listdir(os.environ["TT_METAL_CACHE"])))
"""


def _open_qb2_mock(tmp_path, snapshot):
    descriptor = tmp_path / "qb2.yaml"
    text = QB2_DESCRIPTOR.read_text()
    assert NO_BUS_IDS in text, f"{QB2_DESCRIPTOR} changed: the test expects it without bus ids"
    descriptor.write_text(text.replace(NO_BUS_IDS, BUS_IDS))
    if snapshot is not None:
        Path(str(descriptor) + ".snapshot.yaml").write_text(snapshot)
    cache = tmp_path / "cache"
    cache.mkdir()
    env = dict(os.environ, TT_METAL_MOCK_CLUSTER_DESC_PATH=str(descriptor), TT_METAL_CACHE=str(cache))
    # The board run's device filter would hide chips of the 4-chip mock.
    env.pop("TT_VISIBLE_DEVICES", None)
    result = subprocess.run(
        [sys.executable, "-c", OPEN_1X4], cwd=REPO, env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    lines = dict(
        line.split(" ", 1) for line in result.stdout.splitlines() if line.startswith(("DEVICE_ORDER", "BUILD_KEYS"))
    )
    return lines["DEVICE_ORDER"], lines["BUILD_KEYS"]


@pytest.fixture(scope="module")
def without_snapshot(tmp_path_factory):
    return _open_qb2_mock(tmp_path_factory.mktemp("no_snapshot"), snapshot=None)


def test_without_a_snapshot_a_mock_keeps_mains_chip_order(without_snapshot):
    # Main's mock rule: no motherboard name, so the bus ids give the trays, and the chips of the mesh are reordered.
    assert without_snapshot[0] == "[1, 0, 3, 2]"


def test_a_snapshot_without_the_board_name_changes_nothing(tmp_path, without_snapshot):
    assert _open_qb2_mock(tmp_path, "format: tt-metal-mock-board-snapshot\nversion: 1\n") == without_snapshot


def test_the_board_name_gives_the_mock_the_boards_chip_order(tmp_path):
    snapshot = "format: tt-metal-mock-board-snapshot\nversion: 1\nhost: {board_name: B850M-C}\n"
    assert _open_qb2_mock(tmp_path, snapshot)[0] == "[0, 1, 2, 3]"
