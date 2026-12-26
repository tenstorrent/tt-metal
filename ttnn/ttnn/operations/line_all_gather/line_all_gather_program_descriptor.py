# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""line_all_gather — plan and program descriptors (one ttnn.generic_op over the mesh, Fabric transport).

Scheme (TRANSPORT, store-and-forward relay; adapted from ttnn/ttnn/operations/examples/fabric_all_gather):
  Per chip, per direction of the line (toward position p+1 = "fwd", toward p-1 = "bwd") and per link there is one
  *port* core:
    reader (RISCV_1, NoC0): reads its chip's own shard from the input, then the shards it relays from its own output,
                            each chunk once the arrival counter says it has landed.
    sender (RISCV_0, NoC1): ready fence with its peer, then sends every chunk as one fabric packet into the same pages
                            of the neighbour's output (every 8th packet + each entry's last: fused write + increment of
                            the neighbour port's arrival counter); then drains and re-arms its own counter.
  Line schedule: toward p+1 a chip sends shards p, p-1, ..., 0; toward p-1 it sends p, p+1, ..., G-1, so both
  directions run concurrently and the end hops carry G-1 shards (the line bound).
  One copy core per link writes the chip's own shard into its own output slot.

Chunks: runs of up to max_payload // page pages consecutive in one DRAM bank, within one shard row (see
kernels/line_all_gather_walk.hpp); link l owns input banks l, l+L, ...

Host cost: plan() runs once per (mesh, fabric config, cluster_axis, topology, num_links): groups, links, the
Ethernet-core placement probe, the global semaphores. build_mesh_descriptor() runs once per (plan, shape, dtype,
dim, input address, output address); the op caches its result, so a repeated call only allocates the output and
dispatches.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
CB_CHUNKS = 0
NOC0 = ttnn.NOC.RISCV_0_default
NOC1 = ttnn.NOC.RISCV_1_default

# Block knobs (single source of truth).
INC_EVERY = 16  # arrival increment on every INC_EVERY-th packet (and each entry's last)
CB_BYTES = 112 * 1024  # per port / copy core: 2 batches of `group` chunks
MAX_GROUP = 8  # chunks per batch at most


# ---------------------------------------------------------------------------------------------------------------------
# Ethernet-core placement (copied from the fabric_all_gather example): each port core goes next to its link's
# Ethernet core, found once per mesh by a probe program that builds each connection on device.
# ---------------------------------------------------------------------------------------------------------------------

_PROBE_SOURCE = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
void kernel_main() {
    size_t a = 0;
    const uint32_t slot = get_arg_val<uint32_t>(a++);
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
    p[0] = conn.edm_noc_x;
    p[1] = conn.edm_noc_y;
}
"""

_BH_ETH_TRANSLATED_X0 = 20
_ARCH_YAML = {"BLACKHOLE": "blackhole_140_arch.yaml", "WORMHOLE_B0": "wormhole_b0_80_arch.yaml"}


def _arch_soc(mesh_device):
    import yaml

    root = os.environ.get("TT_METAL_HOME", os.getcwd())
    name = _ARCH_YAML[str(mesh_device.arch()).split(".")[-1]]
    return yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", name)))


def _eth_physical_lists(mesh_device, soc):
    """{asic unique id: (physical eth cores, noc translated, translated->physical tensix x)}."""
    import yaml

    desc = yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
    arch_eth = [tuple(int(v) for v in e.split("-")) for e in soc["eth"]]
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
    return lists


def _probe_ethernet_cores(mesh_device, connections, allowed):
    """connections: {coord: [(peer, link)]} -> {(coord, peer, link): (noc_x, noc_y)} as the connection reports."""
    import torch

    rows, cols = tuple(mesh_device.shape)
    k_max = max(len(v) for v in connections.values())
    row = next(
        y for y in sorted({y for _, y in allowed}, reverse=True) if sum(1 for _, yy in allowed if yy == y) >= k_max
    )
    cores = [ttnn.CoreCoord(x, row) for x in sorted(x for x, y in allowed if y == row)[:k_max]]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_set, (1, 8), ttnn.ShardOrientation.ROW_MAJOR),
    )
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
    ttnn.generic_op([slots, slots], mesh_desc)
    ttnn.synchronize_device(mesh_device)
    per_dev = [ttnn.to_torch(t).reshape(k_max, 8) for t in ttnn.get_device_tensors(slots)]
    result = {}
    for (r, c), conns in connections.items():
        got = per_dev[r * cols + c]
        for i, (peer, link) in enumerate(conns):
            result[((r, c), peer, link)] = (int(got[i, 0]), int(got[i, 1]))
    return result


class _ChipMaps:
    def __init__(self, mesh_device):
        self.mesh_device = mesh_device
        soc = _arch_soc(mesh_device)
        self.grid = (int(soc["grid"]["x_size"]), int(soc["grid"]["y_size"]))
        self.lists = _eth_physical_lists(mesh_device, soc)

    def chip(self, coord):
        node = self.mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
        uid = int(
            ttnn.cluster.get_chip_unique_id_from_fabric_node_id(self.mesh_device, int(node.mesh_id), int(node.chip_id))
        )
        return self.lists.get(uid, (None, False, {}))

    def eth_coord(self, coord, xy):
        x, y = xy
        eth_list, translated, _ = self.chip(coord)
        if translated and eth_list is not None and x >= _BH_ETH_TRANSLATED_X0:
            return eth_list[x - _BH_ETH_TRANSLATED_X0]
        return x, y

    def worker_nearest_noc1(self, coord, eth_xy, taken, allowed):
        """Free worker with the fewest NoC1 hops (-Y then -X, wrapping) to the Ethernet core."""
        t2p = self.chip(coord)[2]
        gx, gy = self.grid
        ex, ey = eth_xy
        best = None
        for x, y in sorted(allowed):
            if (x, y) in taken:
                continue
            v = self.mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            px = t2p.get(v.x, v.x)
            score = ((v.y - ey) % gy + (px - ex) % gx, v.y, px)
            if best is None or score < best[0]:
                best = (score, ttnn.CoreCoord(x, y))
        return best[1] if best else None


def _any_free(taken, allowed, prefer_low_row=True):
    for x, y in sorted(allowed, key=lambda c: (-c[1] if prefer_low_row else c[1], c[0])):
        if (x, y) not in taken:
            return ttnn.CoreCoord(x, y)
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Plan: once per (mesh, fabric config, cluster_axis, topology, num_links)
# ---------------------------------------------------------------------------------------------------------------------


def build_groups(mesh_shape, cluster_axis):
    rows, cols = mesh_shape
    if cluster_axis == 0:
        return [[(r, c) for r in range(rows)] for c in range(cols)]
    return [[(r, c) for c in range(cols)] for r in range(rows)]


def usable_links(mesh_device, cluster_axis):
    """Fewest usable links over every hop (both directions) of every group along cluster_axis."""
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    best = None
    for grp in build_groups(tuple(mesh_device.shape), cluster_axis):
        for a, b in zip(grp, grp[1:]):
            for s, d in ((a, b), (b, a)):
                n = len(ttnn.get_forwarding_link_indices(mesh_device, node(s), node(d)))
                best = n if best is None else min(best, n)
    return best or 0


def _schedule(p, G, ring):
    """(shards sent toward p+1, shards sent toward p-1), own shard first, each (position, part).

    Linear: toward p+1 shards p, p-1, ..., 0; toward p-1 shards p, p+1, ..., G-1 (end hops carry G-1 shards).
    Ring: toward p+1 G/2 shards (p, p-1, ...), toward p-1 the rest. On an even ring the shard opposite each receiver
    goes half each way (part 1 = first half of the port's bank set forward, part 2 = second half backward), so both
    directions carry G/2 - 1/2 shards."""
    if ring and G % 2 == 0:
        h = G // 2
        fwd = [((p - i) % G, 1 if i == h - 1 else 0) for i in range(h)]
        bwd = [((p + i) % G, 2 if i == h - 1 else 0) for i in range(h)]
        return fwd, bwd
    if ring:
        kf = G // 2
        return [((p - i) % G, 0) for i in range(kf)], [((p + i) % G, 0) for i in range(G - kf)]
    fwd = [(p - i, 0) for i in range(p + 1)] if p < G - 1 else []
    bwd = [(p + i, 0) for i in range(G - p)] if p > 0 else []
    return fwd, bwd


# Fabric configs that close a ring along each mesh axis (torus_flag_for_axis: TORUS_Y wraps axis 0, TORUS_X axis 1).
_WRAPS = {
    "FABRIC_1D_RING": (0, 1),
    "FABRIC_2D_TORUS_X": (1,),
    "FABRIC_2D_TORUS_Y": (0,),
    "FABRIC_2D_TORUS_XY": (0, 1),
}


def config_wraps(fabric_config, cluster_axis):
    return cluster_axis in _WRAPS.get(str(fabric_config).split(".")[-1], ())


_OPP = {"fwd": "bwd", "bwd": "fwd"}


class Plan:
    """Groups, per-port schedules, links, core placement and global semaphores for every chip."""

    def __init__(self, mesh_device, cluster_axis, num_links, ring=False, routed_wrap=False):
        """ring: close the group over its wrap hop (a 2-chip ring is a line). routed_wrap (tests only): the wrap hop
        has no physical link and the fabric routes it through the chips in between, on link planes num_links ..
        2 * num_links - 1, so no router channel gets two producers."""
        mesh_shape = tuple(mesh_device.shape)
        self.mesh_device = mesh_device
        self.cluster_axis = cluster_axis
        self.num_links = num_links
        groups = build_groups(mesh_shape, cluster_axis)
        self.G = G = len(groups[0])
        self.ring = ring = ring and G > 2
        node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
        chips = {}
        for grp in groups:
            for p, coord in enumerate(grp):
                fwd, bwd = _schedule(p, G, ring)
                chips[coord] = dict(
                    p=p,
                    next=grp[(p + 1) % G] if (ring or p < G - 1) else None,
                    prev=grp[(p - 1) % G] if (ring or p > 0) else None,
                    wrap_fwd=ring and p == G - 1,
                    wrap_bwd=ring and p == 0,
                    fwd=fwd,
                    bwd=bwd,
                )
        connections = {}
        for coord, ch in chips.items():
            conns = []
            for d, peer in (("fwd", ch["next"]), ("bwd", ch["prev"])):
                if peer is None:
                    continue
                links = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(peer)))
                if routed_wrap and ch[f"wrap_{d}"]:
                    links = links[num_links:]  # the other link planes: keep one producer per router channel
                if len(links) < num_links:
                    raise ValueError(
                        f"line_all_gather: {coord} -> {peer} has {len(links)} usable link(s), {num_links} requested"
                    )
                ch[f"{d}_links"] = links[:num_links]
                conns += [(peer, links[l]) for l in range(num_links)]
            connections[coord] = conns
        grid = mesh_device.compute_with_storage_grid_size()
        allowed = {(x, y) for x in range(grid.x) for y in range(grid.y)}
        eth = maps = None
        if not os.environ.get("TT_METAL_EMULE_MODE") and not os.environ.get("TT_METAL_SIMULATOR"):
            try:
                maps = _ChipMaps(mesh_device)
                eth = _probe_ethernet_cores(mesh_device, connections, allowed)
            except Exception:  # noqa: BLE001 — placement is a perf choice; fall back to simple placement
                eth = maps = None
        for coord, ch in chips.items():
            taken, ports = set(), {}
            for d, peer in (("fwd", ch["next"]), ("bwd", ch["prev"])):
                for l in range(num_links):
                    core = None
                    if eth is not None and peer is not None:
                        exy = maps.eth_coord(coord, eth[(coord, peer, ch[f"{d}_links"][l])])
                        core = maps.worker_nearest_noc1(coord, exy, taken, allowed)
                    ports[(d, l)] = core
                    if core is not None:
                        taken.add((core.x, core.y))
            for key, core in ports.items():  # receive-only ports (line ends) or no probe: any free core
                if core is None:
                    ports[key] = _any_free(taken, allowed)
                    taken.add((ports[key].x, ports[key].y))
            copy = []
            ys = sorted({y for _, y in allowed})
            mid = ys[len(ys) // 2]
            for l in range(num_links):
                for y in [y for y in ys if y >= mid] + [y for y in ys if y < mid]:
                    free = sorted(x for x, yy in allowed if yy == y and (x, y) not in taken)
                    if free:
                        copy.append(ttnn.CoreCoord(free[0], y))
                        taken.add((free[0], y))
                        break
            ch["ports"], ch["copy"] = ports, copy
        self.chips = chips
        # Cross-chip counters: global semaphores over every port core of every chip (same address everywhere).
        port_cores = sorted({(c.x, c.y) for ch in chips.values() for c in ch["ports"].values()})
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in port_cores])
        self.semaphores = tuple(ttnn.create_global_semaphore(mesh_device, cores, 0) for _ in range(2))
        ttnn.synchronize_device(mesh_device)  # every chip's counters are 0 before any chip's first increment
        self.arrival_addr, self.ready_addr = (int(ttnn.get_global_semaphore_address(s)) for s in self.semaphores)
        self.num_banks = mesh_device.dram_grid_size().x * mesh_device.dram_grid_size().y
        self.max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        self.fabric_config = ttnn.get_fabric_config(mesh_device) if hasattr(ttnn, "get_fabric_config") else None


# ---------------------------------------------------------------------------------------------------------------------
# Descriptor
# ---------------------------------------------------------------------------------------------------------------------


MAX_RUNS = 4  # kMaxRuns in kernels/line_all_gather_walk.hpp (NOC_SCATTER_WRITE_MAX_CHUNKS)


def rows_per_chunk(rows, row_pages, num_banks, run_pages):
    """Replica of rows_per_chunk() in the walk: rows packed per chunk (scatter packets) when a row's run fits twice."""
    max_per_bank = -(-row_pages // num_banks)
    k = min(MAX_RUNS, run_pages // max_per_bank, rows)
    return k if k >= 2 else 1


def chunks_per_shard(rows, row_pages, first_bank, stride, num_banks, run_pages, part=0):
    """Chunks the kernel walk visits for one shard (replica of for_each_chunk)."""
    banks = list(range(first_bank, num_banks, stride))
    nb = len(banks)
    in_part = lambda slot: not (part == 1 and slot >= nb // 2 or part == 2 and slot < nb // 2)
    per_bank = lambda b, r: (
        (row_pages - (b - r * row_pages) % num_banks + num_banks - 1) // num_banks
        if (b - r * row_pages) % num_banks < row_pages
        else 0
    )
    k = rows_per_chunk(rows, row_pages, num_banks, run_pages)
    total = 0
    if k > 1:
        for r0 in range(0, rows, k):
            for slot, b in enumerate(banks):
                if in_part(slot) and any(per_bank(b, r) > 0 for r in range(r0, min(rows, r0 + k))):
                    total += 1
        return total
    per_rowbank = {}
    for r in range(rows):
        rb = (r * row_pages) % num_banks
        if rb not in per_rowbank:
            per_rowbank[rb] = sum(-(-per_bank(b, r) // run_pages) for slot, b in enumerate(banks) if in_part(slot))
        total += per_rowbank[rb]
    return total


def _incs(entry_chunks, inc_every):
    """Increments a sender issues for entries of these chunk counts: every inc_every-th chunk and each entry's last."""
    sent, n = 0, 0
    for c in entry_chunks:
        for i in range(1, c + 1):
            sent += 1
            n += sent % inc_every == 0 or i == c
    return n


def shard_geometry(shape, dim, G):
    """(rows, row_pages, out_row_stride, slot_stride): the walk's row decomposition of one shard and the output page
    offset between consecutive group positions."""
    Ht, Wt = shape[-2] // 32, shape[-1] // 32
    if dim == 2:
        return 1, Ht * Wt, 0, Ht * Wt
    return Ht, Wt, G * Wt, Wt


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def build_mesh_descriptor(plan, input_tensor, output_tensor, dim, sig_key):
    mesh_device = plan.mesh_device
    num_links, G, num_banks = plan.num_links, plan.G, plan.num_banks
    page_bytes = int(input_tensor.buffer_aligned_page_size())
    shape = list(input_tensor.padded_shape)
    rows, row_pages, out_row_stride, slot_stride = shard_geometry(shape, dim, G)
    run_pages = max(1, plan.max_payload // page_bytes)
    chunk_bytes = run_pages * page_bytes
    group = max(1, min(MAX_GROUP, CB_BYTES // (2 * chunk_bytes)))
    in_ct = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    out_ct = list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    in_addr, out_addr = int(input_tensor.buffer_address()), int(output_tensor.buffer_address())
    ct = [CB_CHUNKS, page_bytes, run_pages, num_banks, group, INC_EVERY]
    # Several shard rows per chunk (scatter packets) only where a row's bank run fits a packet twice (narrow dim-3
    # shards); the one-row kernels compile without that code.
    defines = [("LAG_MULTI_ROW", "1")] if rows_per_chunk(rows, row_pages, num_banks, run_pages) > 1 else []
    virt = lambda c: mesh_device.worker_core_from_logical_core(c)
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    dm = lambda risc, noc: ttnn.DataMovementConfigDescriptor(
        processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc
    )
    chips = plan.chips
    cps = lambda first, part=0: chunks_per_shard(rows, row_pages, first, num_links, num_banks, run_pages, part)
    geo = [rows, row_pages, out_row_stride]

    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, ch in chips.items():
        program = ttnn.ProgramDescriptor()
        port_cores = list(ch["ports"].values())
        program.cbs = [
            ttnn.CBDescriptor(
                total_size=2 * group * chunk_bytes,
                core_ranges=_crs(port_cores + ch["copy"]),
                format_descriptors=[ttnn.CBFormatDescriptor(CB_CHUNKS, input_tensor.dtype, page_bytes)],
            )
        ]
        reader_rt, sender_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (d, l), core in ch["ports"].items():
            peer = ch["next"] if d == "fwd" else ch["prev"]
            sends = ch[d] if peer is not None else []
            up = ch["prev"] if d == "fwd" else ch["next"]  # the chip whose same-direction port sends to me
            up_sends = chips[up][d] if up is not None else []
            first = l
            full = cps(first)
            mine = sum(cps(first, part) for _, part in sends)
            per_part = [cps(first, part) for part in (0, 1, 2)]
            up_parts = [cps(first, part) for _, part in up_sends]
            entries = []
            for q, part in sends:
                entries += [q * slot_stride, part]
            reader_rt[core.x][core.y] = [
                in_addr,
                out_addr,
                *geo,
                first,
                num_links,
                plan.arrival_addr,
                full,
                mine,
                len(sends),
                *entries,
            ]
            args = [out_addr, *geo, first, num_links, plan.arrival_addr, _incs(up_parts, INC_EVERY), mine]
            args += per_part + [plan.ready_addr]
            # the peer's opposite port sends to me (it writes into my output): it waits for my ready
            send_ready = peer is not None and bool(chips[peer][_OPP[d]])
            rc = virt(chips[peer]["ports"][(_OPP[d], l)]) if send_ready else None
            args += [1, rc.x, rc.y] if send_ready else [0, 0, 0]
            if peer is not None:
                pc = virt(chips[peer]["ports"][(d, l)])
                pn = node(peer)
                args += [pc.x, pc.y, int(pn.mesh_id), int(pn.chip_id), len(sends), *entries, 1]
                args += list(
                    ttnn.setup_fabric_connection(mesh_device, node(coord), pn, ch[f"{d}_links"][l], program, core)
                )
            else:
                args += [0, 0, 0, 0, 0, 0]
            sender_rt[core.x][core.y] = args
        copy_reader_rt, copy_writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        J = len(ch["copy"])
        own = ch["p"] * slot_stride
        for jj, core in enumerate(ch["copy"]):
            n_copy = chunks_per_shard(rows, row_pages, jj, J, num_banks, run_pages)
            copy_reader_rt[core.x][core.y] = [
                in_addr,
                out_addr,
                *geo,
                jj,
                J,
                plan.arrival_addr,
                n_copy,
                n_copy,
                1,
                own,
                0,
            ]
            copy_writer_rt[core.x][core.y] = [out_addr, *geo, jj, J, own, n_copy]
        port_set, copy_set = _crs(port_cores), _crs(ch["copy"])
        program.kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "line_all_gather_reader.cpp"),
                core_ranges=port_set,
                compile_time_args=ct + in_ct + out_ct,
                runtime_args=reader_rt,
                defines=defines,
                config=dm("RISCV_1", NOC0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "line_all_gather_writer.cpp"),
                core_ranges=port_set,
                compile_time_args=ct + out_ct,
                runtime_args=sender_rt,
                defines=defines,
                config=dm("RISCV_0", NOC1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "line_all_gather_reader.cpp"),
                core_ranges=copy_set,
                compile_time_args=ct + in_ct + out_ct,
                runtime_args=copy_reader_rt,
                defines=defines,
                config=dm("RISCV_1", NOC0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "line_all_gather_copy_writer.cpp"),
                core_ranges=copy_set,
                compile_time_args=ct + out_ct,
                runtime_args=copy_writer_rt,
                defines=defines,
                config=dm("RISCV_0", NOC1),
            ),
        ]
        # One cached program per (signature, chip, addresses): equal hashes mean identical descriptors.
        key = f"line_all_gather|{sig_key}|{coord}|{in_addr}|{out_addr}"
        program.custom_program_hash = int.from_bytes(hashlib.sha1(key.encode()).digest()[:8], "little") >> 1
        r, c = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
