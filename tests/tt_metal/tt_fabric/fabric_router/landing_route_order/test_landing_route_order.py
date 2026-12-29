#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A route rewritten by an intermesh landing is in L1 before the router can issue the packet's forward.

fabric_router::Routing2D<VC, true>::read() rewrites the route in the packet's header, and the caller then issues a NoC
write whose source is that header. When read() returns, every store to the header must be guaranteed processed by L1,
and read() must return the action it has just written. The rules are tt-isa-documentation's
TensixTile/BabyRISCV/MemoryOrdering.md, § "Instructing the NoC" above all; baby_riscv.py models them.

The router's own header is compiled with the router's flags and run on that model. Nothing here looks at which
instructions the router uses, only at the header bytes a NoC read could return and at the returned route word.

Needs python3 and the sfpi toolchain, no device. LANDING_TEST_SOURCE_ROOT names the tree to test (default: this one),
and LANDING_TEST_SFPI the toolchain (default: the tree's runtime/sfpi, then /opt/tenstorrent/sfpi).
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # pytest's importlib mode does not

from baby_riscv import LOCAL_MEMORY, STORE_QUEUE_ENTRIES, BabyRiscv, Elf  # noqa: E402

SOURCE_ROOT = Path(os.environ.get("LANDING_TEST_SOURCE_ROOT", HERE.parents[4])).resolve()

CODE = 0x10000
HEADER = 0x30000
CONTROL_WORDS = 0x30000
STACK_TOP = LOCAL_MEMORY + 0x1000
ARCHES = ("wormhole", "blackhole")
LAGS = range(STORE_QUEUE_ENTRIES + 1)

EAST, WEST, NORTH, SOUTH, Z, DELIVER = (1 << bit for bit in range(6))  # Routing2DCodec::ActionBit
MY_MESH = 1
ROUTE_BUFFER_BYTES = 20
LAYOUT_FIELDS = (
    "table my_mesh_id action_vectors mcast_trees exit_node_table my_coord header_size exit route dst mcast_params"
).split()


def sfpi_bin():
    named = os.environ.get("LANDING_TEST_SFPI")
    roots = [Path(named)] if named else [SOURCE_ROOT / "runtime/sfpi", Path("/opt/tenstorrent/sfpi")]
    for root in roots:
        if (root / "compiler/bin/riscv-tt-elf-g++").exists():
            return root / "compiler/bin"
    raise RuntimeError(f"no sfpi toolchain at {' or '.join(map(str, roots))}: set LANDING_TEST_SFPI")


def run_tool(command):
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, command))}\nexited with {result.returncode}:\n{result.stderr[-6000:]}")


# ----------------------------------------------------------------------------------------------------------------------
# Building the router's header as the host builds the router (jit_build/build.cpp, llrt/hal/tt-1xx/*/*_hal.cpp,
# fabric/compute_mesh_router_builder.cpp)
# ----------------------------------------------------------------------------------------------------------------------

COMMON_FLAGS = """-std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -ftt-no-dyninit -flto=1 -flto-partition=one
    -ffast-math -fno-finite-math-only -fsigned-zeros -fno-associative-math -fno-exceptions -fno-rtti
    -fno-use-cxa-atexit --param=min-pagesize=0 -Wno-invalid-offsetof -DTENSIX_FIRMWARE -DLOCAL_MEM_EN=0 -DKERNEL_BUILD
    -DCOMPILE_FOR_ERISC -DERISC -DRISC_B0_HW -DCOMPILE_FOR_AERISC=0 -DPROGRAMMABLE_CORE_TYPE=1 -DPROCESSOR_INDEX=0
    -DDISPATCH_MESSAGE_ADDR=0 -DNOC_INDEX=0 -DNOC_MODE=0 -DPCIE_NOC_X=0 -DPCIE_NOC_Y=0
    -DNUM_DRAM_BANKS=8 -DLOG_BASE_2_OF_NUM_DRAM_BANKS=3 -DNUM_L1_BANKS=64 -DLOG_BASE_2_OF_NUM_L1_BANKS=6
    -DFABRIC_2D= -DFABRIC_2D_VC1_SERVICED= -DROUTING_MODE=(ROUTING_MODE_2D|ROUTING_MODE_MESH|ROUTING_MODE_LOW_LATENCY)
    -nostartfiles -Wl,-z,max-page-size=16 -Wl,-z,common-page-size=16""".split()
ARCH_FLAGS = {
    "wormhole": "-mcpu=tt-wh -fno-delete-null-pointer-checks -DARCH_WORMHOLE -DCOOPERATIVE_ERISC".split(),
    "blackhole": """-mcpu=tt-bh -fno-tree-loop-distribute-patterns -DARCH_BLACKHOLE -DENABLE_2_ERISC_MODE
        -DPHYSICAL_AERISC_ID=0""".split(),
}


def include_flags(arch):
    chip = {"wormhole": "wormhole_b0", "blackhole": "blackhole"}[arch]
    tt_1xx = "tt_metal/hw/inc/internal/tt-1xx"
    directories = f""". ttnn ttnn/cpp tt_metal/hw/inc tt_metal/tt-llk/common tt_metal/tt-llk/tools/include
        tt_metal/hostdevcommon/api tt_metal/api tt_metal/hw/ckernels/{chip}/metal/common
        tt_metal/hw/ckernels/{chip}/metal/llk_io {tt_1xx} {tt_1xx}/{arch} {tt_1xx}/{arch}/{chip}_defines
        {tt_1xx}/{arch}/noc tt_metal/tt-llk/tt_llk_{chip}/common/inc tt_metal/tt-llk/tt_llk_{chip}/llk_lib
        tt_metal/hw/inc/ethernet tt_metal/hw/firmware/src/tt-1xx""".split()
    return [f"-I{SOURCE_ROOT / directory}" for directory in directories]


def router_arg_names():
    """The names of the compile-time args the router requires. Those it only reads when present are left out."""
    fabric = SOURCE_ROOT / "tt_metal/fabric/hw/inc/edm_fabric"
    paths = [
        fabric / "fabric_erisc_router_ct_args.hpp",
        *sorted((fabric / "router").glob("*.hpp")),
        SOURCE_ROOT / "tt_metal/hostdevcommon/api/hostdevcommon/fabric_router_shape.h",
    ]
    text = "\n".join(path.read_text() for path in paths)
    getters = r"(?:NAMED_CT_ARG|get_named_compile_time_arg_val|get_named_ct_arg|read)"
    names = set(re.findall(getters + r'\(\s*"(\w+)"', text))
    families = re.findall(r'named_ct_arg_array(?:_if)?<[^;(]*>\(\s*"(\w*)",\s*"(\w*)"', text)
    families += [(f"{side}_ALLOC_ENTRY_", suffix) for side in ("LOCAL", "REMOTE") for suffix in ("_BASE", "_SLOTS")]
    families += [(f"{channel}_CH_", "_ALLOC_ENTRY") for channel in ("SENDER", "RECEIVER", "REMOTE_RECEIVER")]
    names |= {f"{prefix}{index}{suffix}" for prefix, suffix in families for index in range(12)}
    return names - set(re.findall(r'(?:NAMED_CT_ARG_OR|has_named_ct_arg|has)\(\s*"(\w+)"', text))


@dataclass(frozen=True)
class Build:
    """A router configuration with an intermesh ingress channel that forwards on `vc`."""

    arch: str
    vc: int = 1
    mesh: tuple = (8, 4)  # (Y, X)
    optimize: str = "-O3"
    # VC2 over the domain's mesh: None, or whether a landing translates the workload's chip ids to the domain's.
    domain_translates: object = None
    domain: tuple = (4, 4)

    def args(self):
        two_eriscs = self.arch == "blackhole"
        has_domain = self.domain_translates is not None
        values = dict(
            MAX_NUM_SENDER_CHANNELS=9,
            MAX_NUM_RECEIVER_CHANNELS=3,
            MAX_NUM_VCS=3,
            ACTUAL_VC0_SENDER_CHANNELS=4,
            ACTUAL_VC1_SENDER_CHANNELS=4,
            ACTUAL_VC2_SENDER_CHANNELS=int(has_domain),
            NUM_SENDER_CHANNELS=8 + has_domain,
            NUM_RECEIVER_CHANNELS=2 + has_domain,
            VC1_FABRIC_POSITION_START=4,
            VC2_FABRIC_POSITION_START=8,
            VC0_DOWNSTREAM_EDM_SIZE=4,
            VC1_DOWNSTREAM_EDM_SIZE=4,
            FUSE_RECEIVER_FLUSH_AND_COMPLETION_PTR=1,
            IS_2D_FABRIC=1,
            IS_INTERMESH_ROUTER=1,
            MESH_Y_SIZE=self.mesh[0],
            MESH_X_SIZE=self.mesh[1],
            MY_DIRECTION=4,
            NUM_ACTIVE_ERISCS=1 + two_eriscs,
            RECEIVER_TXQ_ID=int(two_eriscs),
            LOCAL_ALLOC_NUM_ENTRIES=1,
            REMOTE_ALLOC_NUM_ENTRIES=1,
            LOCAL_ALLOC_ENTRY_0_SLOTS=4,
            REMOTE_ALLOC_ENTRY_0_SLOTS=4,
            CHANNEL_BUFFER_SIZE=4096,
            EDM_NOC_VC_FORWARD=2,
            EDM_NOC_VC_LOCAL_WRITE=3,
        )
        for channel in range(3):
            values[f"RX_CH_{channel}_LOCAL_WRITE_NOC_ID"] = 1
            values[f"RX_CH_{channel}_FWD_DATA_CMD_BUF_ID"] = 1
            values[f"RX_CH_{channel}_FWD_SYNC_CMD_BUF_ID"] = 2
            values[f"RX_CH_{channel}_COMPLETION_GROUP_SIZE"] = 1
            values[f"RX_CH_{channel}_NUM_TRIDS"] = 4
            values[f"RX_CH_{channel}_TRID_START"] = 4 * channel
            values[f"IS_RECEIVER_CHANNEL_{channel}_SERVICED"] = 1
            values[f"IS_RECEIVER_CHANNEL_{channel}_INTERMESH_INGRESS"] = 1
        if has_domain:
            values.update(
                VC2_DOWNSTREAM_EDM_SIZE=4,
                VC2_DOMAIN_Y=DOMAIN_CHIP[0],
                VC2_DOMAIN_X=DOMAIN_CHIP[1],
                VC2_DOMAIN_Y_SIZE=self.domain[0],
                VC2_DOMAIN_X_SIZE=self.domain[1],
                VC2_DOMAIN_FACING=5,
                VC2_DOMAIN_ROUTERS=sum(router << 4 * way for way, router in enumerate(DOMAIN_ROUTERS)),
                VC2_DOMAIN_TRANSLATES=int(self.domain_translates),
            )
            for index in range(1, 5):
                values[f"VC2_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_{index}_STREAM_ID"] = 0
            values["NUM_DOWNSTREAM_SENDERS_VC2"] = 4
        return {**dict.fromkeys(router_arg_names(), 0), **values}

    def compile(self, directory):
        directory.mkdir()
        arg_map = ",".join(f'{{"{name}",{value}}}' for name, value in sorted(self.args().items()))
        (directory / "args.h").write_text(f"#define KERNEL_COMPILE_TIME_ARG_MAP {arg_map}\n")
        run_tool(
            [
                sfpi_bin() / "riscv-tt-elf-g++",
                *COMMON_FLAGS,
                *ARCH_FLAGS[self.arch],
                *include_flags(self.arch),
                self.optimize,
                f"-DFABRIC_2D_PKT_HDR_ROUTE_BUFFER_SIZE={ROUTE_BUFFER_BYTES}",
                f"-DPROBE_VC={self.vc}",
                *(["-DFABRIC_2D_VC2_SERVICED="] if self.domain_translates is not None else []),
                *("-include", SOURCE_ROOT / "tt_metal/fabric/hw/inc/fabric_routing_mode.h"),
                *("-include", directory / "args.h"),
                HERE / "landing_probe.cpp",
                *(f"-Wl,-Ttext={CODE:#x}", "-Wl,-e,landing_probe"),
                *("-o", directory / "probe.elf"),
            ]
        )
        return Elf(directory / "probe.elf")


# This chip in the domain, and the router here facing each domain direction (E, W, N, S).
DOMAIN_CHIP = (1, 1)
DOMAIN_ROUTERS = (0, 1, 3, 2)

# ----------------------------------------------------------------------------------------------------------------------
# Packets and the headers their landings must leave
# ----------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Landing:
    """A packet landing at chip `me` of mesh MY_MESH, and what the landing must do to it."""

    name: str
    build: Build
    me: tuple
    dst: tuple  # the header's (mesh, chip)
    route_to: tuple  # (y, x) the rebuilt map leads to, in this mesh or (VC2) this domain; None: a multicast tree
    end_action: int = DELIVER  # the action at route_to
    exit_nodes: dict = field(default_factory=dict, hash=False)
    domain_exit: tuple = (0, 0, 0)  # the header's (mesh, chip, action)
    mcast: tuple = (0, 0, 0, 0)

    @property
    def shape(self):
        return self.build.domain if self.build.vc == 2 else self.build.mesh


def axis_actions(size, destination, decreasing, increasing):
    """The action at each coordinate of an axis (a line) toward `destination`."""
    return [0 if at == destination else increasing if at < destination else decreasing for at in range(size)]


def expected_map(landing):
    """fabric_2d_route_interface.h, widen_2d_route_to_chip: the Y actions, then the X actions."""
    (rows, columns), (y, x) = landing.shape, landing.route_to
    actions = axis_actions(rows, y, NORTH, SOUTH) + axis_actions(columns, x, WEST, EAST)
    actions[rows + x] = landing.end_action
    return bytes(actions)


def expected_word(landing):
    """Y first after a landing; over the domain's mesh, as this chip's routers."""
    actions, (rows, _), (y, x) = expected_map(landing), landing.shape, landing.me
    action = actions[y] or actions[rows + x]
    if landing.build.vc != 2:
        return action
    return action & DELIVER | sum(1 << router for way, router in enumerate(DOMAIN_ROUTERS) if action >> way & 1)


def routing_table(landing, layout):
    """The host's routing table (fabric_common.h, routing_l1_info_t) for a mesh with no wraps, as [(address, bytes)]."""
    vectors = b""
    for size in landing.shape:
        for destination in range(size):
            row = bytearray((size + 3) // 4)
            for at, code in enumerate(axis_actions(size, destination, 1, 2)):
                row[at // 4] |= code << 2 * (at % 4)
            vectors += row
    trees = b""
    for size, root in zip(landing.shape, landing.me):
        edges = [(at, at + 1, 1) for at in range(root)] + [(at, at - 1, 2) for at in range(size - 1, root, -1)]
        trees += b"".join((child | parent << 6 | code << 12).to_bytes(2, "little") for child, parent, code in edges)
    exits = bytearray(b"\xff" * 256)
    for index, chip in landing.exit_nodes.items():
        exits[index] = chip
    device = landing.me[0] * landing.shape[1] + landing.me[1]
    return [
        (layout["table"] + offset, bytes(data))
        for offset, data in (
            (layout["my_mesh_id"], MY_MESH.to_bytes(2, "little") + device.to_bytes(2, "little")),
            (layout["action_vectors"], vectors),
            (layout["mcast_trees"], trees),
            (layout["exit_node_table"], exits),
            (layout["my_coord"], bytes([*landing.me, *landing.build.mesh])),
        )
    ]


def arriving_header(landing, layout):
    """The packet as it arrives. Its old route has the actions' reserved bits set, so no byte of it is a new action."""
    header = bytearray(range(1, layout["header_size"] + 1))
    mesh, chip, action = landing.domain_exit
    fields = {
        "exit": mesh.to_bytes(2, "little") + bytes([chip, action]),
        "route": bytes(0xC0 + i for i in range(ROUTE_BUFFER_BYTES)),
        "dst": landing.dst[1].to_bytes(2, "little") + landing.dst[0].to_bytes(2, "little"),
        "mcast_params": b"".join(hops.to_bytes(2, "little") for hops in landing.mcast),
    }
    for name, data in fields.items():
        header[layout[name] : layout[name] + len(data)] = data
    return bytes(header)


def landings():
    """Every landing variant the router can be built for. VC2 domains exist on Blackhole only
    (fabric_builder_context.cpp: "inter-domain fabric needs VC2: Blackhole")."""
    for arch in ARCHES:
        plain = Build(arch)
        yield Landing(f"{arch}: intermesh, chip in another row", plain, (2, 1), (MY_MESH, 23), (5, 3))
        yield Landing(f"{arch}: intermesh, chip in this row", plain, (6, 1), (MY_MESH, 27), (6, 3))
        wide = Build(arch, mesh=(4, 8))
        yield Landing(f"{arch}: intermesh, chip in this row of a 4x8 mesh", wide, (2, 1), (MY_MESH, 19), (2, 3))
        # Maps ending in 1, 2 and 3 bytes past the last whole word.
        for rows, columns in ((1, 8), (2, 4), (3, 4)):
            build, last = Build(arch, mesh=(rows, columns)), rows * columns - 1
            name = f"{arch}: intermesh, {rows}x{columns} mesh"
            yield Landing(name, build, (0, 0), (MY_MESH, last), (rows - 1, columns - 1))
            yield Landing(f"{name}, multicast", build, (0, 0), (MY_MESH, 1), None, mcast=(1, 0, 0, 0))
        yield Landing(f"{arch}: intermesh, on to another mesh", plain, (2, 1), (7, 9), (4, 2), exit_nodes={7: 18})
        yield Landing(f"{arch}: intermesh, multicast", plain, (2, 1), (MY_MESH, 9), None, mcast=(2, 0, 0, 1))
    exits = Build("blackhole", optimize="-Os", domain_translates=False)
    for name, exit_mesh, end in (("on this mesh", MY_MESH, NORTH), ("on another mesh", 3, DELIVER)):
        yield Landing(
            f"blackhole: bound for another domain, exit {name}",
            exits,
            (2, 1),
            (9, 30),
            (5, 2),
            end_action=end,
            exit_nodes={3: 22, 9: 0},
            domain_exit=(exit_mesh, 22 if exit_mesh == MY_MESH else 1, NORTH),
        )
    same_ids = Build("blackhole", vc=2, optimize="-Os", domain_translates=False, domain=(4, 8))
    yield Landing("blackhole: VC2, domain's own chip ids", same_ids, DOMAIN_CHIP, (MY_MESH, 26), (3, 2))
    # The host's chip map (fabric_init.cpp): each mesh's offset, then each mesh's chips' domain ids.
    translating = Build("blackhole", vc=2, optimize="-Os", domain_translates=True, domain=(3, 6))
    yield Landing(
        "blackhole: VC2, translated chip ids",
        translating,
        DOMAIN_CHIP,
        (2, 5),
        (2, 4),
        exit_nodes={0: 3, 1: 3, 2: 9, 9 + 5: 16},
    )


class LandingRouteOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.landings = list(landings())
        builds = list(dict.fromkeys(landing.build for landing in cls.landings))
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(8) as pool:
            elves = pool.map(lambda item: item[1].compile(Path(directory) / str(item[0])), enumerate(builds))
            cls.elves = dict(zip(builds, elves))

    def run_landing(self, landing, lag):
        """Lands the packet; returns the machine and the L1 layout."""
        build = landing.build
        elf = self.elves[build]
        machine = BabyRiscv(build.arch, elf.segments, lag)
        words = machine.peek(elf.symbols["probe_layout"], 4 * len(LAYOUT_FIELDS))
        layout = {name: int.from_bytes(words[4 * i : 4 * i + 4], "little") for i, name in enumerate(LAYOUT_FIELDS)}
        for address, data in routing_table(landing, layout):
            machine.poke(address, data)
        machine.poke(HEADER, arriving_header(landing, layout))
        machine.registers[2] = STACK_TOP
        machine.registers[3] = elf.symbols.get("__global_pointer$", 0)
        machine.registers[10:14] = [HEADER, *landing.me, MY_MESH]
        return machine.run(elf.symbols["landing_probe"]), layout

    def for_each_landing(self, check):
        for landing in self.landings:
            with self.subTest(landing.name):
                check(landing)

    def test_in_program_order_the_landing_writes_the_new_route_only(self):
        def check(landing):
            machine, layout = self.run_landing(landing, lag=0)
            header = machine.peek(HEADER, layout["header_size"])
            expected = bytearray(arriving_header(landing, layout))
            start, map_bytes = layout["route"], sum(landing.shape)
            if landing.route_to is None:
                # The tree's encoding is not restated here: every action is replaced and nothing else is.
                actions = header[start : start + map_bytes]
                self.assertTrue(all(action < 1 << 6 for action in actions) and any(actions), actions.hex(" "))
                expected[start : start + map_bytes] = actions
            else:
                expected[start : start + map_bytes] = expected_map(landing)
                self.assertEqual(machine.registers[10], expected_word(landing), "route word")
            self.assertEqual(header.hex(" "), expected.hex(" "))

        self.for_each_landing(check)

    def check_header_is_in_l1(self, landing):
        ordered, layout = self.run_landing(landing, lag=0)
        size = layout["header_size"]
        stale = set()
        for lag in LAGS:
            machine, _ = self.run_landing(landing, lag)
            self.assertEqual(machine.peek(HEADER, size).hex(), ordered.peek(HEADER, size).hex(), f"stored, lag {lag}")
            stale |= set(machine.possibly_stale(HEADER, size))
        fields = {
            name: [i - layout[name] for i in sorted(stale) if layout[name] <= i < layout[name] + length]
            for name, length in (("route", ROUTE_BUFFER_BYTES), ("dst", 4))
        }
        self.assertFalse(stale, f"a NoC write issued after read() can send old header bytes {sorted(stale)}: {fields}")

    def test_the_new_route_is_in_l1_when_read_returns(self):
        self.for_each_landing(self.check_header_is_in_l1)

    def test_read_returns_the_action_it_wrote(self):
        def check(landing):
            ordered, _ = self.run_landing(landing, lag=0)
            for lag in LAGS[1:]:
                machine, _ = self.run_landing(landing, lag)
                self.assertEqual(
                    f"{machine.registers[10]:#x}", f"{ordered.registers[10]:#x}", f"with {lag} stores still queued"
                )

        self.for_each_landing(check)


# ----------------------------------------------------------------------------------------------------------------------
# The model against sequences the documentation settles. a0 holds an L1 address, t0 a new value, s1 a local memory one.
# ----------------------------------------------------------------------------------------------------------------------

BOTH, NEITHER, WORMHOLE, BLACKHOLE = {*ARCHES}, set(), {"wormhole"}, {"blackhole"}
FILL_QUEUE = "sw x0,0(s1); sw x0,4(s1); sw x0,8(s1); "

# name, code, the architectures it is correct on (the words stored are guaranteed in L1 at the end)
ORDER_CONTROLS = [
    ("nothing stored", "nop", BOTH),
    ("no read-back", "sw t0,0(a0)", NEITHER),
    ("read-back consumed", "sw t0,0(a0); lw t1,0(a0); addi x0,t1,0", BOTH),
    ("read-back consumed by a branch", "sw t0,0(a0); lw t1,0(a0); beqz t1,1f; 1: nop", BOTH),
    ("the last store's read-back covers the earlier ones", "sw t0,0(a0); sw t0,4(a0); lw t1,4(a0); mv t2,t1", BOTH),
    ("read-back of an earlier store only", "sw t0,0(a0); sw t0,4(a0); lw t1,0(a0); mv t2,t1", NEITHER),
    ("store after the read-back", "sw t0,0(a0); lw t1,0(a0); mv t2,t1; sw t0,4(a0)", NEITHER),
    ("read-back not consumed", "sw t0,0(a0); lw t1,0(a0)", NEITHER),
    (
        "read-back not consumed, then a load of the same region that is",
        "sw t0,0(a0); lw t1,0(a0); lw t2,4(a0); mv t3,t2",
        BOTH,
    ),
    ("read-back into x0", "sw t0,0(a0); lw x0,0(a0); mv t2,x0", NEITHER),
    ("read-back overwritten, then used", "sw t0,0(a0); lw t1,0(a0); li t1,0; mv t2,t1", NEITHER),
    ("seven instructions after the read-back", "sw t0,0(a0); lw t1,0(a0); .rept 7; nop; .endr", BOTH),
    ("six instructions after the read-back", "sw t0,0(a0); lw t1,0(a0); .rept 6; nop; .endr", NEITHER),
    ("fence alone", "sw t0,0(a0); fence", NEITHER),
    ("read-back, then fence", "sw t0,0(a0); lw t1,0(a0); fence", BLACKHOLE),
    ("fence, then a load elsewhere in L1", "sw t0,0(a0); fence; lw t1,64(a0); mv t2,t1", BLACKHOLE),
    ("load elsewhere in L1", "sw t0,0(a0); lw t1,64(a0); mv t2,t1", NEITHER),
    ("load from another region", "sw t0,0(a0); fence; lw t1,0(s1); mv t2,t1", NEITHER),
    ("byte inside the stored word", "sw t0,0(a0); lbu t1,2(a0); mv t2,t1", BLACKHOLE),
    ("first byte of the stored word", "sw t0,0(a0); lbu t1,0(a0); mv t2,t1", BOTH),
    ("word around the stored byte", "sb t0,1(a0); lw t1,0(a0); mv t2,t1", BLACKHOLE),
    ("three stores, then a load elsewhere", f"sw t0,0(a0); {FILL_QUEUE} lw t1,64(a0); mv t2,t1", WORMHOLE),
    (
        "four stores, then an uncached load elsewhere",
        f"fence; sw t0,0(a0); {FILL_QUEUE} sw x0,12(s1); lw t1,64(a0); mv t2,t1",
        BOTH,
    ),
    (
        "four stores, then a load the L0 cache can answer",
        f"lw t1,64(a0); sw t0,0(a0); {FILL_QUEUE} sw x0,12(s1); lw t1,64(a0); mv t2,t1",
        WORMHOLE,
    ),
    ("a field changed and restored", "lw t1,0(a0); sw t0,0(a0); sw t1,0(a0)", NEITHER),
]
BLACKHOLE_ORDER_CONTROLS = [
    ("atomic on the stored word", "sw t0,0(a0); amoor.w t1,x0,(a0); mv t2,t1", BLACKHOLE),
    ("atomic not consumed", "sw t0,0(a0); amoor.w t1,x0,(a0)", NEITHER),
]
# name, code leaving in a0 what it loaded, the architectures where that is always the byte or word stored
DECODE_CONTROLS = [
    ("same address", "sw t0,0(a0); lbu a0,0(a0)", BOTH),
    ("byte inside the stored word", "sw t0,0(a0); lbu a0,2(a0)", BLACKHOLE),
    ("byte inside the stored word, after a fence", "sw t0,0(a0); fence; lbu a0,2(a0)", BLACKHOLE),
    ("byte of a word read back whole", "sw t0,0(a0); lw t1,0(a0); lbu a0,2(a0)", BOTH),
    ("byte inside the stored word, after three stores", f"sw t0,0(a0); {FILL_QUEUE} lbu a0,2(a0)", BOTH),
]


class ModelControls(unittest.TestCase):
    def check(self, controls, arches, verdict):
        for arch in arches:
            with tempfile.TemporaryDirectory() as directory:
                source, output = Path(directory) / "controls.S", Path(directory) / "controls.elf"
                bodies = [code.replace("; ", "\n") for _, code, _ in controls]
                source.write_text("".join(f"control_{i}:\n{body}\nebreak\n" for i, body in enumerate(bodies)))
                cpu = {"wormhole": "tt-wh", "blackhole": "tt-bh"}[arch]
                flags = [f"-mcpu={cpu}", "-nostdlib", f"-Wl,-Ttext={CODE:#x}", "-Wl,-e,control_0"]
                run_tool([sfpi_bin() / "riscv-tt-elf-gcc", *flags, source, "-o", output])
                elf = Elf(output)
            for i, (name, _, correct_on) in enumerate(controls):
                with self.subTest(f"{arch}: {name}"):
                    machines = [self.run_control(arch, elf, f"control_{i}", lag) for lag in LAGS]
                    self.assertEqual(verdict(machines), arch in correct_on)

    def run_control(self, arch, elf, entry, lag):
        machine = BabyRiscv(arch, elf.segments, lag)
        machine.poke(CONTROL_WORDS, bytes(range(1, 9)))
        machine.registers[5], machine.registers[9], machine.registers[10] = 0xA4A3A2A1, LOCAL_MEMORY, CONTROL_WORDS
        return machine.run(elf.symbols[entry])

    def test_order(self):
        def in_l1(machines):
            return not any(machine.possibly_stale(CONTROL_WORDS, 8) for machine in machines)

        self.check(ORDER_CONTROLS, ARCHES, in_l1)
        self.check(BLACKHOLE_ORDER_CONTROLS, BLACKHOLE, in_l1)

    def test_decode(self):
        self.check(DECODE_CONTROLS, ARCHES, lambda machines: len({machine.registers[10] for machine in machines}) == 1)


if __name__ == "__main__":
    print(f"Testing {SOURCE_ROOT}", flush=True)
    unittest.main()
