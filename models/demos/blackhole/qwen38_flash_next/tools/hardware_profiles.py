# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Hardware profiles: which four Blackhole chips make the model's 1x4 mesh, and how the host wires them.

A profile pins the KMD device nodes, the route derivation (``physical_route``), the derived route to expect and the
system mesh shape ttnn discovers.  The public table holds the QuietBox, the 4x p150 line and the QuietBox 2
profiles; a private table (a module named by ``QWEN38_HARDWARE_PROFILE_TABLE`` exposing ``HARDWARE_PROFILES``)
extends it for other hosts.
"""
from __future__ import annotations

import importlib
import os
import re
import socket
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import ttnn
from models.demos.blackhole.qwen38_flash_next.tp import TP_SIZE, mesh_device_shape

PROFILE_TABLE_VARIABLE = "QWEN38_HARDWARE_PROFILE_TABLE"
SYMMETRIC_ALLOCATOR_SOURCE = "ttnn_mesh_allocator_symmetric_per_device"


class HardwareProfileError(RuntimeError):
    pass


@dataclass(frozen=True)
class ResidentHardwareProfile:
    """One four-chip mesh.

    ``partition`` names the lane on the host (``"qb"``: the whole box; ``"a"``/``"b"`` or ``"0"``/``"1"``: four
    chips of a larger host).  ``ethernet_graph`` selects the route derivation (``"line"`` or ``"ring"``).  ``route`` /
    ``route_nodes`` pin the derived order; ``None`` derives it at start and records it.  ``boards``, ``bdfs`` and
    ``numa_node`` are optional identity checks; ``required_locks`` are exclusive flocks the launcher must hold (fd ->
    path).  ``lan_serving`` allows a non-loopback bind without ``--allow-lan``.  ``mesh_graph_descriptor`` names the
    descriptor next to this module the launcher exports as ``TT_MESH_GRAPH_DESC_PATH`` (``None``: auto-discovery).
    """

    host: str
    partition: str
    visible_devices: str
    device_nodes: tuple[int, ...]
    numa_node: int | None
    ethernet_graph: str
    route: tuple[int, ...] | None
    route_nodes: tuple[int, ...] | None
    system_mesh_local_shape: tuple[int, int]
    boards: Mapping[int, str] = field(default_factory=dict)
    bdfs: Mapping[int, str] = field(default_factory=dict)
    required_locks: Mapping[int, str] = field(default_factory=dict)
    lan_serving: bool = False
    mesh_graph_descriptor: str | None = None
    tested: bool = True
    derive_route: bool = True

    @property
    def lane(self) -> str:
        return f"{self.host} partition-{self.partition.upper()}"

    def with_device_nodes(
        self, nodes: tuple[int, ...], *, present: Sequence[int] | None = None
    ) -> "ResidentHardwareProfile":
        """The same profile on other KMD nodes (the same number of chips, of a larger host)."""

        count = len(self.device_nodes)
        if len(nodes) != count or len(set(nodes)) != count or any(type(node) is not int or node < 0 for node in nodes):
            raise HardwareProfileError(
                f"device nodes must be {_COUNT_WORDS.get(count, count)} distinct non-negative ints, got {nodes!r}"
            )
        # ``TT_VISIBLE_DEVICES`` takes UMD's indices 0..N-1 over the nodes present under /dev/tenstorrent.  When the
        # host presents exactly as many nodes as the profile names (a container) they are 0..N-1 whatever their names;
        # otherwise the node numbers, which these hosts number without gaps.
        present_nodes = tuple(sorted(present)) if present is not None else present_device_nodes()
        visible = tuple(range(len(nodes))) if present_nodes == tuple(sorted(nodes)) else nodes
        return replace(self, device_nodes=nodes, visible_devices=",".join(str(value) for value in visible))

    @property
    def default_lane(self) -> bool:
        """The lane a host runs when ``TT_VISIBLE_DEVICES`` names none: the whole box, partition B, instance 0."""

        return self.partition in ("qb", "b", "0")


_COUNT_WORDS = {4: "four", 8: "eight"}
DEVICE_ROOT = Path("/dev/tenstorrent")
SYSFS_ROOT = Path("/sys/class/tenstorrent")
# The one mesh of the ring profiles' 1x4 LINE mesh graph descriptors (``top_level_instance ... mesh_id: 0``).
RING_FABRIC_MESH_ID = 0


def present_device_nodes(device_root: Path = DEVICE_ROOT) -> tuple[int, ...]:
    """The ``/dev/tenstorrent/<N>`` nodes this process can see, sorted; empty when the directory is absent."""

    try:
        return tuple(sorted(int(entry.name) for entry in device_root.iterdir() if entry.name.isdigit()))
    except OSError:
        return ()


# QuietBox: four p150b devices in an ethernet ring. The current fabric solver's
# validated line order is derived and recorded at startup; logical and KMD IDs
# vary between boxes and runtime versions. Never pin a public SKU to one host's IDs.
QUIETBOX = ResidentHardwareProfile(
    host="tt-quietbox",
    partition="qb",
    visible_devices="0,1,2,3",
    device_nodes=(0, 1, 2, 3),
    numa_node=None,
    ethernet_graph="ring",
    route=None,
    route_nodes=None,
    system_mesh_local_shape=(1, 4),
    lan_serving=True,
    mesh_graph_descriptor="qb_p150_x4_1x4_line_mesh_graph_descriptor.textproto",
)


# p150 line: 4x p150 in one host, KMD nodes 0-3, the chips in an ethernet line opened as the 1x4 with
# ttnn's default mesh descriptor (the same 1x4 mesh); the route is
# derived at start and recorded.  ``--device-nodes`` moves it to another four nodes.
P150_LINE = ResidentHardwareProfile(
    host="p150-line",
    partition="line",
    visible_devices="0,1,2,3",
    device_nodes=(0, 1, 2, 3),
    numa_node=None,
    ethernet_graph="line",
    route=None,
    route_nodes=None,
    system_mesh_local_shape=(4, 1),
    lan_serving=True,
)


# p150 x8: 8x p150b in one host (a 2x4 ethernet grid), the first TP_SIZE KMD nodes, opened as MeshShape(1, TP_SIZE); at TP=8 through
# a 1x8 LINE mesh graph descriptor (ttnn's default system mesh descriptor is not a straight line), at TP=4 on the default one;
# the route is not derived and no physical device ids are passed.
P150_X8 = ResidentHardwareProfile(
    host="p150-x8",
    partition="x8",
    visible_devices=",".join(str(node) for node in range(TP_SIZE)),
    device_nodes=tuple(range(TP_SIZE)),
    numa_node=None,
    ethernet_graph="line",
    route=None,
    route_nodes=None,
    system_mesh_local_shape=(1, TP_SIZE),
    lan_serving=True,
    mesh_graph_descriptor="p150_x8_1x8_line_mesh_graph_descriptor.textproto" if TP_SIZE == 8 else None,
    derive_route=False,
)


def _quietbox_2_instance(instance: int) -> ResidentHardwareProfile:
    """A p300-based box (instance 0 is verified on a QuietBox 2).  Each p300 card is two Blackhole chips (two KMD nodes); the QuietBox 2 (2x p300c,
    nodes 0-3) is one ring and one instance, a four-card host two instances of four consecutive nodes.  ttnn refuses
    a p300 cluster that is not exactly 2 or 4 chips without a mesh graph descriptor, so the launcher always exports
    one.  The route is derived at start from the fabric's embedding of the LINE descriptor and recorded."""

    first = 4 * instance
    nodes = (first, first + 1, first + 2, first + 3)
    return ResidentHardwareProfile(
        host="tt-quietbox-2",
        partition=str(instance),
        visible_devices=",".join(str(node) for node in nodes),
        device_nodes=nodes,
        numa_node=None,
        ethernet_graph="ring",
        route=None,
        route_nodes=None,
        system_mesh_local_shape=(1, 4),
        lan_serving=True,
        mesh_graph_descriptor="qb2_p300_1x4_line_mesh_graph_descriptor.textproto",
        tested=instance == 0,
    )


HARDWARE_PROFILES: dict[str, ResidentHardwareProfile] = {
    "tt-quietbox": QUIETBOX,
    "p150-line": P150_LINE,
    "p150-x8": P150_X8,
    "tt-quietbox-2": _quietbox_2_instance(0),
    "tt-quietbox-2-instance-1": _quietbox_2_instance(1),
}


def hardware_profile_table() -> dict[str, ResidentHardwareProfile]:
    """The public profiles plus the table of the module named by ``QWEN38_HARDWARE_PROFILE_TABLE`` (if set)."""

    table = dict(HARDWARE_PROFILES)
    module_name = os.environ.get(PROFILE_TABLE_VARIABLE)
    if module_name:
        table.update(importlib.import_module(module_name).HARDWARE_PROFILES)
    return table


def resolve_hardware_profile(
    name: str | None, *, table: Mapping[str, ResidentHardwareProfile] | None = None
) -> ResidentHardwareProfile:
    """By name, or (``None``) the profile of this host whose visible devices are ``TT_VISIBLE_DEVICES``.

    A host with several profiles takes the one ``TT_VISIBLE_DEVICES`` names, its default lane when unset.  A named
    public profile is a box type and resolves anywhere.  A private table's entry is one host's lane: on a host the
    table knows, a name from another host refuses; a host the table does not know takes any named profile.
    """

    profiles = hardware_profile_table() if table is None else table
    host = socket.gethostname().split(".", 1)[0]
    if name is not None:
        if name not in profiles:
            raise HardwareProfileError(f"unknown hardware profile {name!r}, expected one of {sorted(profiles)}")
        profile = profiles[name]
        if (
            HARDWARE_PROFILES.get(name) != profile
            and profile.host != host
            and any(other.host == host for other in profiles.values())
        ):
            raise HardwareProfileError(f"hardware profile {name!r} belongs to {profile.host}, not {host}")
        return profile
    candidates = {key: profile for key, profile in profiles.items() if profile.host == host}
    if not candidates:
        hosts = sorted({profile.host for profile in profiles.values()})
        raise HardwareProfileError(f"no hardware profile for host {host!r} (profiles exist for {hosts}); name one")
    visible = os.environ.get("TT_VISIBLE_DEVICES")
    if visible is None:
        matching = [profile for profile in candidates.values() if profile.default_lane]
    else:
        matching = [profile for profile in candidates.values() if profile.visible_devices == visible]
    if len(matching) != 1:
        raise HardwareProfileError(
            f"TT_VISIBLE_DEVICES {visible!r} selects {len(matching)} of {host}'s profiles "
            f"{sorted((key, profile.visible_devices) for key, profile in candidates.items())}, expected one"
        )
    return matching[0]


def mesh_device_profile_name(fallback: str, environ: Mapping[str, str] = os.environ) -> str:
    """The profile ``MESH_DEVICE`` selects: ``P300x2`` is the QuietBox 2 instance whose visible devices are
    ``TT_VISIBLE_DEVICES`` (instance 0 otherwise); a 1x8 mesh is ``p150-x8``; a 1x4 mesh is this host's profile when
    the table knows the host (``resolve_hardware_profile(None)``), else ``fallback``."""

    table = hardware_profile_table()
    value = environ.get("MESH_DEVICE")
    if value == "P300x2":
        instance = "tt-quietbox-2-instance-1"
        return instance if environ.get("TT_VISIBLE_DEVICES") == table[instance].visible_devices else "tt-quietbox-2"
    if mesh_device_shape(value) == (1, 8):
        return "p150-x8"
    host = socket.gethostname().split(".", 1)[0]
    if any(profile.host == host for profile in table.values()):
        profile = resolve_hardware_profile(None, table=table)
        return next(name for name, entry in table.items() if entry is profile)
    if fallback not in table:
        raise HardwareProfileError(f"unknown hardware profile {fallback!r}, expected one of {sorted(table)}")
    return fallback


def mesh_graph_descriptor_path(profile: ResidentHardwareProfile) -> Path | None:
    if profile.mesh_graph_descriptor is None:
        return None
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import ring_enabled

    name = (
        profile.mesh_graph_descriptor.replace("_line_", "_ring_")
        if ring_enabled() and profile.mesh_graph_descriptor.startswith("p150_x8_")
        else profile.mesh_graph_descriptor
    )
    return Path(__file__).with_name(name)


def export_mesh_graph_descriptor(profile: ResidentHardwareProfile) -> None:
    """Set ``TT_MESH_GRAPH_DESC_PATH`` to the profile's descriptor unless the caller already set it (call before ttnn opens the cluster)."""

    descriptor = mesh_graph_descriptor_path(profile)
    if descriptor is not None and "TT_MESH_GRAPH_DESC_PATH" not in os.environ:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = str(descriptor.resolve())


def system_mesh_chip_id(fabric_chip_id: int) -> int:
    """The local chip ID of fabric chip ``fabric_chip_id`` of a ring profile's 1x4 mesh, read with no mesh open.

    The system mesh gives its coordinate (0, k) fabric chip k and the chip the control plane maps that node to; the
    control plane is built from the descriptor ``TT_MESH_GRAPH_DESC_PATH`` names.  ``set_fabric_config`` rebuilds it
    without comparing the two mappings, so ``live_mapping`` checks the open mesh again.
    """

    system_mesh = ttnn._ttnn.multi_device.SystemMeshDescriptor()
    shape = tuple(int(value) for value in system_mesh.shape())
    if shape != (1, 4):
        raise HardwareProfileError(
            f"the system mesh is {shape}, not the 1x4 line of a ring profile's mesh graph descriptor "
            f"(TT_MESH_GRAPH_DESC_PATH={os.environ.get('TT_MESH_GRAPH_DESC_PATH')!r})"
        )
    return int(system_mesh.get_device_id(ttnn.MeshCoordinate(0, fabric_chip_id)))


def verify_inherited_locks(profile: ResidentHardwareProfile) -> list[dict[str, Any]]:
    """Every lock the profile requires is held exclusively on the expected inherited fd."""

    proof = []
    for descriptor, expected in profile.required_locks.items():
        try:
            actual = os.readlink(f"/proc/self/fd/{descriptor}")
            fdinfo = Path(f"/proc/self/fdinfo/{descriptor}").read_text(encoding="ascii")
        except OSError as error:
            raise HardwareProfileError(f"cannot inspect required lock fd {descriptor}: {error}") from error
        if actual != expected or re.search(r"^lock:.*FLOCK.*WRITE(?:\s|$)", fdinfo, re.MULTILINE) is None:
            raise HardwareProfileError(
                f"fd {descriptor} is not the required exclusive lock: {actual!r} != {expected!r}"
            )
        proof.append({"fd": descriptor, "path": actual, "runner_pid": os.getpid()})
    return proof


def live_mapping(
    mesh: Any, chips_with_mmio: Mapping[int, int], profile: ResidentHardwareProfile
) -> list[dict[str, Any]]:
    """The open mesh's coordinates against the profile: physical id, KMD node, and the optional board / BDF / NUMA
    identities; the node order must be the pinned route.  On a ring profile coordinate (0, k) must also hold fabric
    chip k: the route was read from the system mesh before ``set_fabric_config`` rebuilt the control plane.  A line's
    fabric orientation is the topology mapper's choice and either way a line, so it is not checked."""

    if profile.route is None or profile.route_nodes is None:
        raise HardwareProfileError(f"profile {profile.lane} has no route yet (resolve it before the mesh opens)")
    mapping = []
    for column, physical_id in enumerate(profile.route):
        coordinate = ttnn.MeshCoordinate(0, column)
        actual_id = int(mesh.get_device_id(coordinate))
        node = chips_with_mmio.get(actual_id)
        if actual_id != physical_id or node is None:
            raise HardwareProfileError(f"mesh coordinate {(0, column)} maps to logical={actual_id} node={node}")
        sysfs = (SYSFS_ROOT / f"tenstorrent!{node}" / "device").resolve(strict=True)
        board = profile.boards.get(node)
        if board is not None:
            board_link = Path(f"/dev/tenstorrent/by-id/blackhole-{board}")
            if not board_link.is_symlink() or int(board_link.resolve(strict=True).name) != node:
                raise HardwareProfileError(f"board identity differs for node {node}: {board_link}")
        fabric = mesh.get_fabric_node_id(coordinate)
        record = {
            "mesh_coordinate": [0, column],
            "ttnn_physical_id": actual_id,
            "device_node": node,
            "bdf": sysfs.name.lower(),
            "numa_node": int((sysfs / "numa_node").read_text(encoding="ascii").strip()),
            "board_id": board,
            "fabric_mesh_id": int(fabric.mesh_id),
            "fabric_chip_id": int(fabric.chip_id),
        }
        expected_bdf = profile.bdfs.get(node)
        if (expected_bdf is not None and record["bdf"] != expected_bdf) or (
            profile.numa_node is not None and record["numa_node"] != profile.numa_node
        ):
            raise HardwareProfileError(
                f"{profile.lane} platform identity differs: {record} vs bdf={expected_bdf} numa_node={profile.numa_node}"
            )
        mapping.append(record)
    if tuple(item["device_node"] for item in mapping) != profile.route_nodes:
        raise HardwareProfileError(f"canonical route changed: {mapping} vs nodes {profile.route_nodes}")
    if profile.ethernet_graph == "ring":
        fabric = [(item["fabric_mesh_id"], item["fabric_chip_id"]) for item in mapping]
        expected = [(RING_FABRIC_MESH_ID, chip_id) for chip_id in range(4)]
        if fabric != expected:
            raise HardwareProfileError(
                f"{profile.lane} mesh is not in the fabric's line order: fabric (mesh, chip) by coordinate "
                f"(0, 0..3) actual={fabric} expected={expected} for route {profile.route}"
            )
    return mapping


def symmetric_mesh_dram_memory(mesh: Any, route: tuple[int, ...]) -> dict[str, Any]:
    """One MeshDevice allocator observation that applies to every card.

    MeshDevice owns one virtual allocator cloned from the reference physical device; mesh buffers reserve the same
    address range on every local device, so this view is the per-device allocation state.  Tensor shards report the
    MeshDevice as their owner and cannot serve as an allocator probe.
    """

    device_ids = tuple(int(value) for value in mesh.get_device_ids())
    if len(device_ids) != TP_SIZE or set(device_ids) != set(route):
        raise HardwareProfileError(f"mesh allocator does not cover the canonical physical IDs: {device_ids}")
    for column, physical_id in enumerate(route):
        if int(mesh.get_device_id(ttnn.MeshCoordinate(0, column))) != physical_id:
            raise HardwareProfileError("mesh allocator physical order differs from the canonical route")
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    banks = int(view.num_banks)
    total = int(view.total_bytes_per_bank)
    allocated = int(view.total_bytes_allocated_per_bank)
    free = int(view.total_bytes_free_per_bank)
    largest = int(view.largest_contiguous_bytes_free_per_bank)
    if banks <= 0 or total <= 0 or min(allocated, free, largest) < 0 or allocated + free != total or largest > free:
        raise HardwareProfileError("symmetric mesh allocator DRAM view is inconsistent")
    return {
        "source": SYMMETRIC_ALLOCATOR_SOURCE,
        "applies_to_physical_ids": list(route),
        "num_banks": banks,
        "total_bytes_per_bank": total,
        "allocated_bytes_per_bank": allocated,
        "free_bytes_per_bank": free,
        "largest_contiguous_bytes_free_per_bank": largest,
        "aggregate_total_bytes": banks * total,
        "aggregate_allocated_bytes": banks * allocated,
        "aggregate_free_bytes": banks * free,
    }
