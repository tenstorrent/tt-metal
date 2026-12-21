# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — port placement from the probed Ethernet cores (Perf 1, port_placement).

Each port's sender (BRISC, NoC1) writes every packet into its link's router, an Ethernet core in the Ethernet row.
NoC1 routes -Y first, then -X, both wrapping around the torus, so a sender left of its Ethernet column crosses the
whole Ethernet row, and senders in one column share that column's uplink into the Ethernet row (with all four ports
in one column that uplink carried 5.9 MB per call). The placement:

  * matmul: `cols` contiguous logical columns at offset x0 (contiguous: the A row multicast spans the rectangle);
  * ports: one core per (direction, link) in the free columns, chosen per chip to minimize the busiest NoC1 link
    (then the sum of squared link loads, then the hop count) over the 2 x num_links sender paths;
  * x0: the offset whose worst chip has the least busy NoC1 link.

Ethernet cores come from a probe (build each port's connection in a one-off program and read the router's NoC
coordinates), mapped to physical coordinates; workers are mapped back to physical columns through the Tensix
harvesting (translated columns are compacted around harvested ones). Nothing is hard-coded. The probe runs once per
mesh and plan (first call, like the op's global semaphores and recv buffers), never inside a cached call.
The probe helpers are copied from ttnn/ttnn/operations/examples/fabric_all_gather (probe_ethernet_cores,
eth_noc_coord, _noc_grid, _chip_maps).
"""

from __future__ import annotations

import itertools
from collections import Counter

import ttnn

_PROBE_SOURCE = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"

// Report where this connection's router (Ethernet core) sits: build the connection (without opening it) and write
// the router's NoC coordinates into my L1 slot.
void kernel_main() {
    size_t a = 0;
    const uint32_t slot = get_arg_val<uint32_t>(a++);
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
    p[0] = conn.edm_noc_x;
    p[1] = conn.edm_noc_y;
}
"""


_PROBE_CACHE = {}


def probe_ethernet_cores(mesh_device, connections, allowed):
    """connections: {coord: [(peer_coord, link_index), ...]} -> {(coord, peer_coord, link_index): (noc_x, noc_y)}.

    One probe program per chip; each connection gets its own probe core: the first cores, left to right, of the
    lowest row of `allowed` (logical (x, y) set) that has enough of them."""
    key = (
        id(mesh_device),
        ttnn.get_fabric_config(mesh_device),
        tuple(sorted((k, tuple(v)) for k, v in connections.items())),
    )
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key][1]
    rows, cols = tuple(mesh_device.shape)
    k_max = max(len(v) for v in connections.values())
    row = next(
        (y for y in sorted({y for _, y in allowed}, reverse=True) if sum(1 for _, yy in allowed if yy == y) >= k_max),
        None,
    )
    if row is None:
        raise ValueError(f"matmul_reduce_scatter: no row of the core grid has {k_max} cores for the placement probe")
    cores = [ttnn.CoreCoord(x, row) for x in sorted(x for x, y in allowed if y == row)[:k_max]]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_set, (1, 8), ttnn.ShardOrientation.ROW_MAJOR),
    )
    import torch

    slots = ttnn.from_torch(
        torch.zeros((k_max, 8), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    slot_addr = int(slots.buffer_address())
    mesh_desc = ttnn.MeshProgramDescriptor()
    for (r, c), conns in connections.items():
        me = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
        program = ttnn.ProgramDescriptor()
        rt = ttnn.RuntimeArgs()
        used = []
        for i, (peer, link) in enumerate(conns):
            peer_node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*peer))
            rt[cores[i].x][cores[i].y] = [slot_addr] + list(
                ttnn.setup_fabric_connection(mesh_device, me, peer_node, link, program, cores[i])
            )
            used.append(cores[i])
        if used:
            program.kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=_PROBE_SOURCE,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(u, u) for u in used]),
                    compile_time_args=[],
                    runtime_args=rt,
                    config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0),
                )
            ]
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    ttnn.generic_op([slots, slots], mesh_desc)  # (input, output): this tree's generic_op wants both
    ttnn.synchronize_device(mesh_device)
    per_dev = [ttnn.to_torch(t).reshape(k_max, 8) for t in ttnn.get_device_tensors(slots)]
    result = {}
    for (r, c), conns in connections.items():
        got = per_dev[r * cols + c]
        for i, (peer, link) in enumerate(conns):
            result[((r, c), peer, link)] = (int(got[i, 0]), int(got[i, 1]))
    _PROBE_CACHE[key] = (mesh_device, result)
    return result


_ETH_MAP_CACHE = {}
# Blackhole, with NoC translation on:
#   Ethernet: core i (i-th entry of the chip's non-harvested Ethernet list) has translated coordinate (20 + i, 25).
#   Tensix:   columns are compacted - the k-th live column gets the k-th column's x; harvested columns move to the end.
#             So a live column right of a harvested one has translated x != physical x.
_BH_ETH_TRANSLATED_X0 = 20


def _eth_physical_lists(mesh_device):
    """{asic unique id: [physical (x, y) of Ethernet core i]} from the cluster descriptor + the arch SoC descriptor."""
    if id(mesh_device) in _ETH_MAP_CACHE:
        return _ETH_MAP_CACHE[id(mesh_device)][1]
    import os
    import yaml

    desc = yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
    root = os.environ.get("TT_METAL_HOME", os.getcwd())
    arch_yaml = {"BLACKHOLE": "blackhole_140_arch.yaml", "WORMHOLE_B0": "wormhole_b0_80_arch.yaml"}[
        str(mesh_device.arch()).split(".")[-1]
    ]
    arch_eth = yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", arch_yaml)))["eth"]
    arch_eth = [tuple(int(v) for v in e.split("-")) for e in arch_eth]
    soc = yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", arch_yaml)))
    tensix_cols = sorted({int(w.split("-")[0]) for w in soc["functional_workers"]})
    lists = {}
    for chip, uid in desc.get("chip_unique_ids", {}).items():
        h = desc.get("harvesting", {}).get(chip, {})
        mask = int(h.get("eth_harvesting_mask", 0))
        translated = bool(h.get("noc_translation", False))
        tmask = int(h.get("harvest_mask", 0))
        live = [x for i, x in enumerate(tensix_cols) if not (tmask >> i) & 1]
        t2p = {tensix_cols[k]: px for k, px in enumerate(live)} if translated else {}
        lists[int(uid)] = ([e for i, e in enumerate(arch_eth) if not (mask >> i) & 1], translated, t2p)
    _ETH_MAP_CACHE[id(mesh_device)] = (mesh_device, lists)
    return lists


def eth_noc_coord(mesh_device, coord, xy):
    """Physical NoC (x, y) of the Ethernet core the probe reported (translated or physical coordinates)."""
    x, y = xy
    eth_list, translated, _ = _chip_maps(mesh_device, coord)
    if translated and eth_list is not None and x >= _BH_ETH_TRANSLATED_X0:
        return eth_list[x - _BH_ETH_TRANSLATED_X0]
    return x, y


def eth_noc_column(mesh_device, coord, xy):
    """Physical NoC column of the Ethernet core the probe reported (translated or physical coordinates)."""
    return eth_noc_coord(mesh_device, coord, xy)[0]


_NOC_GRID_CACHE = {}


def _noc_grid(mesh_device):
    """(x_size, y_size) of the chip's NoC grid, from the arch SoC descriptor."""
    if id(mesh_device) not in _NOC_GRID_CACHE:
        import os
        import yaml

        root = os.environ.get("TT_METAL_HOME", os.getcwd())
        arch_yaml = {"BLACKHOLE": "blackhole_140_arch.yaml", "WORMHOLE_B0": "wormhole_b0_80_arch.yaml"}[
            str(mesh_device.arch()).split(".")[-1]
        ]
        grid = yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", arch_yaml)))["grid"]
        _NOC_GRID_CACHE[id(mesh_device)] = (mesh_device, (int(grid["x_size"]), int(grid["y_size"])))
    return _NOC_GRID_CACHE[id(mesh_device)][1]


def _chip_maps(mesh_device, coord):
    node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    uid = int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh_device, int(node.mesh_id), int(node.chip_id)))
    return _eth_physical_lists(mesh_device).get(uid, (None, False, {}))


def noc1_path(src, dst, gx, gy):
    """Directed NoC1 links from physical src to physical dst: -Y first, then -X, wrapping."""
    (x, y), (ex, ey) = src, dst
    out = []
    while y != ey:
        ny = (y - 1) % gy
        out.append(((x, y), (x, ny)))
        y = ny
    while x != ex:
        nx = (x - 1) % gx
        out.append(((x, y), (nx, y)))
        x = nx
    return out


def noc0_path(src, dst, gx, gy):
    """Directed NoC0 links from physical src to physical dst: +X first, then +Y, wrapping."""
    (x, y), (ex, ey) = src, dst
    out = []
    while x != ex:
        nx = (x + 1) % gx
        out.append(((x, y), (nx, y)))
        x = nx
    while y != ey:
        ny = (y + 1) % gy
        out.append(((x, y), (x, ny)))
        y = ny
    return out


def physical_worker(mesh_device, coord, logical):
    """Physical NoC (x, y) of a logical worker core on chip `coord`."""
    v = mesh_device.worker_core_from_logical_core(logical)
    t2p = _chip_maps(mesh_device, coord)[2]
    return t2p.get(v.x, v.x), v.y


def _neighbours(mesh_shape, coord, cluster_axis):
    G = mesh_shape[cluster_axis]
    p = coord[cluster_axis]
    nxt, prv = list(coord), list(coord)
    nxt[cluster_axis] = (p + 1) % G
    prv[cluster_axis] = (p - 1) % G
    return tuple(nxt), tuple(prv)


def probe(mesh_device, *, cluster_axis, num_links, grid):
    """{coord: {(dir, link): physical eth (x, y)}} for every chip's port connections."""
    R, C = tuple(mesh_device.shape)
    node = lambda c: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*c))
    connections, keys = {}, {}
    for r in range(R):
        for c in range(C):
            coord = (r, c)
            nxt, prv = _neighbours((R, C), coord, cluster_axis)
            conns, ks = [], []
            for dr, peer in (("f", nxt), ("b", prv)):
                links = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(peer)))
                for l in range(num_links):
                    conns.append((peer, links[l]))
                    ks.append((dr, l))
            connections[coord] = conns
            keys[coord] = ks
    allowed = {(x, y) for x in range(grid.x) for y in range(grid.y)}
    raw = probe_ethernet_cores(mesh_device, connections, allowed)
    out = {}
    for coord, conns in connections.items():
        out[coord] = {
            k: tuple(eth_noc_coord(mesh_device, coord, raw[(coord, peer, link)]))
            for k, (peer, link) in zip(keys[coord], conns)
        }
    return out


def score_assignment(paths):
    load = Counter()
    hops = 0
    for path in paths:
        hops += len(path)
        for ln in path:
            load[ln] += 1
    return (max(load.values()) if load else 0, sum(v * v for v in load.values()), hops)


def best_ports(mesh_device, coord, eth, cands, gx, gy):
    """Assignment {(dir, link): logical core} over `cands` minimizing score_assignment of the NoC1 sender paths."""
    keys = sorted(eth)
    phys = {(c.x, c.y): physical_worker(mesh_device, coord, c) for c in cands}
    best = None
    for perm in itertools.permutations(sorted(phys), len(keys)):
        paths = [noc1_path(phys[xy], eth[k], gx, gy) for k, xy in zip(keys, perm)]
        sc = score_assignment(paths) + (sum(xy[1] for xy in perm),)
        if best is None or sc < best[0]:
            best = (sc, perm)
    sc, perm = best
    return sc, {k: ttnn.CoreCoord(*xy) for k, xy in zip(keys, perm)}


def place(mesh_device, *, cluster_axis, num_links, grid, rows, cols):
    """(x0, ports_by_chip, report)."""
    gx, gy = _noc_grid(mesh_device)
    eth = probe(mesh_device, cluster_axis=cluster_axis, num_links=num_links, grid=grid)
    n_ports = 2 * num_links
    best = None
    for x0 in range(0, grid.x - cols + 1):
        free_x = [x for x in range(grid.x) if not x0 <= x < x0 + cols]
        if not free_x:
            continue
        per_chip, total = {}, (0, 0, 0)
        worst = 0
        for coord, e in eth.items():
            ey = min(y for _, y in e.values())
            # rows nearest the Ethernet row by NoC1 (-Y) hops; enough of them for every port in one column
            row_hops = sorted(range(rows), key=lambda r: ((physical_worker(mesh_device, coord, ttnn.CoreCoord(free_x[0], r))[1] - ey) % gy, r))
            cand_rows = row_hops[:n_ports]
            cands = [ttnn.CoreCoord(x, r) for x in free_x for r in cand_rows]
            if len(cands) < n_ports:
                break
            sc, ports = best_ports(mesh_device, coord, e, cands, gx, gy)
            per_chip[coord] = (sc, ports)
            worst = max(worst, sc[0])
            total = (total[0] + sc[1], total[1] + sc[2], total[2] + sc[3])
        else:
            key = (worst,) + total
            if best is None or key < best[0]:
                best = (key, x0, per_chip)
    if best is None:
        raise ValueError("matmul_reduce_scatter: no port placement fits the free columns")
    key, x0, per_chip = best
    ports_by_chip = {coord: ports for coord, (sc, ports) in per_chip.items()}
    report = dict(
        x0=x0,
        score=key,
        eth=eth,
        ports={coord: {k: (c.x, c.y) for k, c in ports.items()} for coord, ports in ports_by_chip.items()},
        chip_scores={coord: sc for coord, (sc, _) in per_chip.items()},
    )
    return x0, ports_by_chip, report


def link_loads(mesh_device, plan, eth):
    """Analytic NoC link loads in bytes per call for a plan: the senders' NoC1 paths (port -> its Ethernet core) and the
    pullers' NoC0 read-response paths (matmul core -> port). Returns {coord: dict(send_max, send_top, pull_max,
    pull_top)} with the busiest links."""
    gx, gy = _noc_grid(mesh_device)
    out = {}
    for coord, ports in plan.ports_by_chip.items():
        port_phys = {k: physical_worker(mesh_device, coord, c) for k, c in ports.items()}
        per_port_bytes = Counter()
        pull = Counter()
        for c, r, s in plan.flag_index:
            e = plan.sched[plan.half_of[c]][s]
            key = (e["dir"], plan.link_of_row[r])
            nbytes = plan.block_m * plan.widths[c] * 2048
            per_port_bytes[key] += nbytes
            src = physical_worker(mesh_device, coord, ttnn.CoreCoord(plan.x0 + c, r))
            for ln in noc0_path(src, port_phys[key], gx, gy):
                pull[ln] += nbytes
        send = Counter()
        for key, pp in port_phys.items():
            for ln in noc1_path(pp, eth[coord][key], gx, gy):
                send[ln] += per_port_bytes[key]
        out[coord] = dict(
            port_phys=port_phys,
            send_max=max(send.values()),
            send_top=send.most_common(3),
            pull_max=max(pull.values()),
            pull_top=pull.most_common(3),
        )
    return out
