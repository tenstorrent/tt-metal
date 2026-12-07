# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""test_fx_bench's link microbench on the QuietBox (4 x p300c as a 1 x 4 ring, FABRIC_2D_TORUS_X;
TT_MESH_GRAPH_DESC_PATH a 1 x 4 RING descriptor, 2 links a pair; TT_METAL_SLOW_DISPATCH_MODE=1 for the 12 x 10 grid):
one worker core a flow with its own fabric connection, full-slot packets (packet = the router's max payload), the
stateful send path from the NCRISC, measured at the receiver (first -> last arrival). Swept over the router payload
from the fabric default (4 bfp8 tiles, 4352 B) to Blackhole's max (14 tiles, 15232 B).

The ring's edges: (0,0)-(0,1) and (0,2)-(0,3) join the two chips of a p300c board, (0,1)-(0,2) and (0,3)-(0,0) the
two boards (cables)."""

import pytest
from loguru import logger

import ttnn
from models.demos.ws_expert.tests.test_fx_bench import SCEN, run
from models.demos.ws_expert.tests.test_ws_fab_bench import router_cfg

TILE = 1088
PAYLOADS = [TILE * n for n in range(4, 15)]  # 4352 .. 15232
EDGES = [((0, c), (0, (c + 1) % 4)) for c in range(4)]
GRID = [(x, y) for y in range(10) for x in range(12)]


def qb_params(payload):
    return {"fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_X, "fabric_router_config": router_cfg(payload)}


def edge_flows(a, b, links=(0,), both=False):
    """Flows on one ring edge: a -> b on each link (and b -> a with both), a core of its own each."""
    flows = []
    for l in links:
        for s, d in ((a, b), (b, a)) if both else ((a, b),):
            flows.append((s, d, l, GRID[1 + len(flows)]))
    return flows


def ring_flows():
    """Every ring edge, both links, both directions at once: each chip 4 flows out, 4 in; cores spread over the grid,
    none used twice on a chip."""
    flows = []
    for a, b in EDGES:
        for l in (0, 1):
            for s, d in ((a, b), (b, a)):
                flows.append((s, d, l, GRID[(len(flows) * 7) % len(GRID)]))
    return flows


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [qb_params(p) for p in PAYLOADS], ids=[f"pay{p}" for p in PAYLOADS], indirect=True
)
def test_fx_qb_payload(mesh_device):
    """Full-slot packets at this router payload: each edge alone (one link, one direction, then both links both
    directions), then every link of the ring at once."""
    pay = ttnn.get_tt_fabric_max_payload_size_bytes()
    for a, b in EDGES:
        SCEN[f"e{a[1]}{b[1]}_1"] = edge_flows(a, b)
        run(mesh_device, f"e{a[1]}{b[1]}_1", pay, tag=f"QB router {pay} edge {a[1]}-{b[1]} one flow")
    for a, b in EDGES:
        SCEN[f"e{a[1]}{b[1]}_4"] = edge_flows(a, b, links=(0, 1), both=True)
        run(mesh_device, f"e{a[1]}{b[1]}_4", pay, tag=f"QB router {pay} edge {a[1]}-{b[1]} 2 links x 2 dirs")
    flows = ring_flows()
    SCEN["ring_all"] = flows
    per = run(mesh_device, "ring_all", pay, tag=f"QB router {pay} every link")
    out, inn = {}, {}
    for (s, d, _, _), v in zip(flows, per):
        out[s] = out.get(s, 0) + v
        inn[d] = inn.get(d, 0) + v
    logger.info(
        f"FX QB router {pay} every link: min flow {min(per):.1f} GB/s, median {sorted(per)[len(per) // 2]:.1f}; "
        f"out / in a chip GB/s {[(round(out[c], 1), round(inn[c], 1)) for c in sorted(out)]}"
    )


# ---------------------------------------------------------------- physical placement (FABRIC_FINDINGS.md section 2)
# QB_LAYOUT: JSON from qb_layout.py (per PCI device: the enabled Tensix physical columns, the ethernet cores' NOC0
# coordinates by channel id), dumped with the devices idle - each p300c chip has its own two Tensix columns harvested.


def eth_chan(mesh, src, dst, link):
    """The fabric's ethernet channel id from chip src towards dst on link (the mux kernel's runtime args, as
    ws_lane5.eth_x)."""
    from models.demos.ws_expert.ws_fab import node

    fm = ttnn.experimental.fabric_mux
    mcfg = fm.Config(
        mesh_device=mesh,
        num_full_size_channels=1,
        num_header_only_channels=0,
        num_buffers_per_full_size_channel=2,
        num_buffers_per_header_only_channel=0,
        full_size_channel_buffer_size_bytes=fm.channel_buffer_size_bytes(mesh),
        base_l1_address=ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1),
    )
    a = list(
        mcfg.kernel_runtime_args(
            mesh_device=mesh,
            source_node_id=node(mesh, src),
            destination_node_id=node(mesh, dst),
            link_index=link,
            program_descriptor=ttnn.ProgramDescriptor(),
            mux_logical_core=ttnn.CoreCoord(0, 0),
        )
    )
    return a[1 + 2 * a[0]]


def placed(mesh, flows, layout):
    """flows re-placed: the sender right under its ethernet core (physical row 2, NCRISC on NOC1: one hop north), the
    receiver at the bottom row (11) of the destination ethernet core's column (the routers' NOC1 landing writes go
    down the column, no row travel). Returns (flows, [(src chip, eth x, dst chip, eth x)])."""
    ids = list(mesh.get_device_ids())
    lay = lambda ch: layout[str(ids[ch[1]])]
    out, where = [], []
    for s, d, l, _ in flows:
        ex_s = lay(s)["eth"][eth_chan(mesh, s, d, l)][0]
        ex_d = lay(d)["eth"][eth_chan(mesh, d, s, l)][0]
        snd = (lay(s)["tx"].index(ex_s), 0)
        rcv = (lay(d)["tx"].index(ex_d), 9)
        out.append((s, d, l, (snd, rcv), 1))
        where.append((s[1], ex_s, d[1], ex_d))
    return out, where


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [qb_params(p) for p in PAYLOADS], ids=[f"pay{p}" for p in PAYLOADS], indirect=True
)
def test_fx_qb_placed(mesh_device):
    """Every link of the ring busy at once (4 flows out, 4 in a chip), placed by physical NoC path."""
    import json
    import os

    pay = ttnn.get_tt_fabric_max_payload_size_bytes()
    layout = json.load(open(os.environ["QB_LAYOUT"]))
    flows, where = placed(mesh_device, ring_flows(), layout)
    SCEN["ring_placed"] = flows
    per = run(mesh_device, "ring_placed", pay, tag=f"QB router {pay} every link placed")
    out, inn = {}, {}
    for (s, d, _, _, _), v in zip(flows, per):
        out[s] = out.get(s, 0) + v
        inn[d] = inn.get(d, 0) + v
    logger.info(
        f"FX QB router {pay} every link placed: min flow {min(per):.1f} GB/s, median {sorted(per)[len(per) // 2]:.1f}; "
        f"out / in a chip GB/s {[(round(out[c], 1), round(inn[c], 1)) for c in sorted(out)]}; flows (src, eth x, dst, "
        f"eth x) {where}"
    )


# ---------------------------------------------------------------- high_bw_all_gather's sender pattern, L1 vs DRAM landing
MODES = {1: "stateful, L1", 0: "plain, L1", 8: "header ring (all-gather's sender), L1", 24: "header ring, DRAM pages"}


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [qb_params(p) for p in (4352, 8704, 15232)], ids=["pay4352", "pay8704", "pay15232"], indirect=True
)
def test_fx_qb_dram(mesh_device):
    """One flow (edge 0-1) and every link at once (physically placed), full-slot packets, in each send mode: the
    stateful path into L1, the plain path, high_bw_all_gather's header ring into L1, and the header ring into DRAM
    pages round-robin over the banks (what the all-gather's routers land)."""
    import json
    import os

    pay = ttnn.get_tt_fabric_max_payload_size_bytes()
    layout = json.load(open(os.environ["QB_LAYOUT"]))
    SCEN["ring_placed"] = placed(mesh_device, ring_flows(), layout)[0]
    SCEN["e01_placed"] = SCEN["ring_placed"][:1]
    for mode, what in MODES.items():
        for scen in ("e01_placed", "ring_placed"):
            per = run(mesh_device, scen, pay, mode=mode, tag=f"QB router {pay} {what}")
            logger.info(
                f"FXD router {pay} {scen} mode {mode} ({what}): min {min(per):.1f} median "
                f"{sorted(per)[len(per) // 2]:.1f} GB/s"
            )


# ---------------------------------------------------------------- multicast (drop-off at the next two chips)


def mcast_flows(mesh, layout, dirs=("E", "W"), hops=2):
    """Every chip, both links, each direction in dirs: one multicast flow dropping its packets off at the next `hops`
    chips (E: increasing column). Sender under its ethernet core (placed toward the first hop); receiver cores unique
    over all flows (the same logical core on every chip a flow lands on)."""
    flows, k = [], 0
    rx = [(x, y) for y in (9, 8, 7) for x in range(12)]
    for c in range(4):
        for l in (0, 1):
            for d in dirs:
                step = 1 if d == "E" else -1
                src = (0, c)
                dst = [(0, (c + step * h) % 4) for h in range(1, hops + 1)]
                snd = placed(mesh, [(src, dst[0], l, None)], layout)[0][0][3][0]
                flows.append((src, dst, l, (snd, rx[k]), 1, (hops, 0) if d == "E" else (0, hops)))
                k += 1
    return flows


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [qb_params(p) for p in (4352, 8704, 15232)], ids=["pay4352", "pay8704", "pay15232"], indirect=True
)
def test_fx_qb_mcast(mesh_device):
    """Multicast at full-slot packets: each direction alone, then every chip E and W on both links (every link
    direction carries 2 flows: its own and the one passing through). Per flow GB/s at each destination; a link
    direction's load = the flows crossing it."""
    import json
    import os

    pay = ttnn.get_tt_fabric_max_payload_size_bytes()
    layout = json.load(open(os.environ["QB_LAYOUT"]))
    cases = [(d, 1 | 32, "L1") for d in (("E",), ("W",), ("E", "W"))] + [(("E", "W"), 8 | 16 | 32, "DRAM")]
    for dirs, mode, land in cases:
        name = "mcast_" + "".join(dirs)
        SCEN[name] = mcast_flows(mesh_device, layout, dirs)
        per = run(mesh_device, name, pay, mode=mode, tag=f"QB router {pay} multicast {dirs} into {land}")
        near, far = per[0::2], per[1::2]  # (each flow: its first, then its second destination)
        logger.info(
            f"FXM router {pay} {''.join(dirs)} into {land}: flows {len(near)}, GB/s at the 1st hop min {min(near):.1f} median "
            f"{sorted(near)[len(near) // 2]:.1f}, at the 2nd hop min {min(far):.1f} median {sorted(far)[len(far) // 2]:.1f}; "
            f"link-direction load (2 flows a link direction when both directions run) ~{2 * min(near + far):.1f} GB/s"
        )
