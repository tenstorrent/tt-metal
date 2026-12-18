# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Reverse sparse dispatch on the 8x4 torus. Routing metadata is constructed on device."""
import numpy as np
import torch

import ttnn

from . import common, ep, kernel_args, stream
from .common import FABRIC_DEFINES as FAB_DEFS
from .common import dm, kernel, noc, node, sharded_l1

N, H, E, K, M = 32, 3840, 20, 12, 3072
DIR = ("X+", "X-", "Y+", "Y-")
BANKS, CHANNELS, L1_CORES = 3, 8, 88
LIMITS = (128, 134, 134, 296, 50, 50)
BLOCK = 128


def xy(mesh, c):
    x, y = noc(mesh, *c)
    return x | y << 8


def addr(ts):
    return [t.buffer_address() for t in ts]


def ta(ts):
    return [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def local(mesh, cores, size):
    with common.self_zeroing():
        return sharded_l1(mesh, cores, [(size + 63) // 64, 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)


def entry(mpd, r, c, prog):
    mc = ttnn.MeshCoordinate(r, c)
    mpd[ttnn.MeshCoordinateRange(mc, mc)] = prog


def ring(n):
    # The origin is bit zero after rotation. Cover all destinations with the fewest edges,
    # then minimize the longest branch. The port kernel breaks exact ties with bit 30.
    table = np.zeros((n, 1 << n, 2, 2, n), dtype=np.int32)
    for mask in range(1 << n):
        points = [j for j in range(n) if mask >> j & 1]
        candidates = [
            (a + b, max(a, b), a, b)
            for a in range(n)
            for b in range(n - a)
            if all(j <= a or n - j <= b for j in points)
        ]
        best = min(candidates)[:2]
        choices = sorted((a, b) for total, radius, a, b in candidates if (total, radius) == best)
        for origin in range(n):
            raw = ((mask << origin) | (mask >> (n - origin))) & ((1 << n) - 1)
            for tie in range(2):
                a, b = choices[tie % len(choices)]
                for dist in range(a):
                    table[origin, raw, tie, 0, (origin + dist) % n] = 1
                for dist in range(b):
                    table[origin, raw, tie, 1, (origin - dist) % n] = 1
    return table


def shard(mesh, x):
    return ttnn.from_torch(
        torch.from_numpy(x),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def span_tables(ring):
    """For each possible chip/source pair, index the two 1-D routing spans by mask and tie."""
    tables = np.zeros((N, N, 1024), np.int32)
    for axis, size, start in ((0, 4, 512), (1, 8, 0)):
        paths = ring(size)
        for chip in range(N):
            v = chip // 4 if axis else chip % 4
            for h in range(N):
                origin = h // 4 if axis else h % 4
                for tie in range(2):
                    pos = start + tie * (1 << size)
                    row = tables[chip, h, pos : pos + (1 << size)]
                    for sign in range(2):
                        step = 1 - 2 * sign
                        d = 2 * axis + (sign ^ 1)
                        entry = paths[origin, :, tie, sign]
                        row |= entry[:, v] << (8 + d)
                        row |= entry[:, (v - step) % size] * (((v - origin) * step) % size | (d << 4))
    return tables.reshape(-1, 1024)


def ports(mesh, res):
    """Prefer workers just below the outgoing Ethernet endpoints, assigning Y first."""
    plan = ep.mb.mesh_plan_uniform(8, 4, True, True, 2)
    mux = stream.fabric_mux.Config(
        mesh_device=mesh,
        num_full_size_channels=25,
        num_header_only_channels=0,
        num_buffers_per_full_size_channel=3,
        num_buffers_per_header_only_channel=0,
        full_size_channel_buffer_size_bytes=stream.fabric_mux.channel_buffer_size_bytes(mesh),
        base_l1_address=ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1),
    )
    coords = {core: noc(mesh, *core) for core in common.end_cores(mesh)}
    chosen, used = {}, {}
    for key, (_, _, link) in sorted(res.port_cores().items(), key=lambda item: item[0][2][0] != "Y"):
        r, c, d, _ = key
        here = (r, c)
        peer = tuple(plan[here][d]["peer"])
        ex = stream.eth_x(mesh, mux, here, peer, link)
        occupied = used.setdefault(here, set())
        core = min((p for p in coords if p not in occupied), key=lambda p: (coords[p][0] - ex) % stream.NOC_W + p[1])
        occupied.add(core)
        chosen[key] = (*core, link)
    return chosen


def lists(mesh, lc, tensors, meta, lookup, pages, status):
    extra = [meta, lookup, status]
    defs = [
        ("TREE_BLOCK", str(BLOCK)),
        ("TREE_PAGES", str(pages)),
        ("TREE_X", str(LIMITS[0])),
        ("TREE_XTURN", str(LIMITS[1])),
        ("TREE_Y", str(LIMITS[3])),
        ("TREE_YTURN", str(LIMITS[4])),
    ]
    width = mesh.compute_with_storage_grid_size().x
    # (N source parsers, E expert list builders, then N + 8 helpers: lists.cpp's PAR + N cores)
    core = [(i % width, i // width) for i in range(N + E + N + 8)]
    cs = common.crs(core)
    tx = lc.TX
    stride = (tx // 4 + 16) * 8 + 64
    size = max(N * stride + M * 8 + 128, tx * 128 + E * stride + tx * 8 + 2 * H)
    size = max(size, (24 if tx > 2432 else N) * (64 + tx // 2 * 24) + pages * 4096)
    scratch = local(mesh, core, size)
    assert len(tensors) == 8
    tensor_addrs = dict(zip(("GRP", "X", "XB", "IDS", "DST", "CNT", "BACK", "GATES"), addr(tensors)))
    extra_addrs = dict(zip(("META", "LOOKUP", "STATUS"), addr(extra)))
    dest = [xy(mesh, c) for c in core]
    ct = kernel_args.LISTS_CT.pack(
        T=lc.T, TX=tx, SP=lc.SP, M=M, SCRATCH=scratch.buffer_address(), ACCESSORS=ta(tensors + extra)
    )
    mpd = ttnn.MeshProgramDescriptor()
    for ch in range(mesh.get_num_devices()):
        rt = ttnn.RuntimeArgs()
        for i, (x, y) in enumerate(core):
            rt[x][y] = kernel_args.LISTS_RT.pack(**tensor_addrs, ME=i, CHIP=ch, CORES=dest, **extra_addrs)
        kd = ttnn.KernelDescriptor(
            kernel_source=kernel("lists.cpp"),
            core_ranges=cs,
            compile_time_args=ct,
            defines=defs + kernel_args.defines(kernel_args.LISTS_CT, kernel_args.LISTS_RT),
            runtime_args=rt,
            config=dm(0),
        )
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cs, initial_value=0) for i in range(2)]
        entry(mpd, ch // 4, ch % 4, ttnn.ProgramDescriptor(kernels=[kd], semaphores=sem, cbs=[]))
    return mpd, tensors + extra + [scratch]


def _tree_scratch(mesh, lc, ports, gate, home, pages):
    """The tree's L1 scratch, one buffer on the port, gate and home cores and on L1_CORES other cores (the staging
    banks of the three-bank ring). Returns (ring defines, the buffer, the staging cores' NoC x | y << 8)."""
    pcs = {tuple(v[:2]) for v in ports.values()}
    capacity = sum(LIMITS[:3])
    scratch = pcs | {gate, home}
    size = max(224 * 1024, (pages + 1) * 4096)
    ring_defs = [
        ("TREE_CAP", str(capacity)),
        ("TREE_HOME", str(lc.T * K + 16)),
        ("TREE_BANKS", str(BANKS)),
        ("TREE_CHANNELS", str(CHANNELS)),
    ]
    grid = mesh.compute_with_storage_grid_size()
    banks = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in scratch][:L1_CORES]
    if len(banks) != L1_CORES:
        raise ValueError(f"tree needs {L1_CORES} free cores for L1 staging")
    scratch.update(banks)
    # (each staging core holds its share of every channel's rows, once per bank)
    rows = BANKS * (capacity * CHANNELS // L1_CORES)
    size = max(size, rows * H * 2)
    coords = [xy(mesh, core) for core in banks]
    buf = local(mesh, sorted(scratch), size)
    ring_defs.extend([("TREE_L1", str(buf.buffer_address())), ("TREE_CORES", str(len(coords)))])
    return ring_defs, buf, coords


def _tree_chip_program(
    mesh, lc, ch, plan, ports, gate, home, o, back, out, meta, counter, buf, coords, ct, reduce_ct, ring_defs
):
    """Chip ch's program: per channel (direction, link) a writer (fabric sender) and a reader on its port core, the
    gate, the home copy and the reduction compute on the port cores."""
    r, c = divmod(ch, 4)
    tensors = [o, out, meta]
    o_addr, out_addr, meta_addr = addr(tensors)
    writer, reader, coord, cp = [ttnn.RuntimeArgs() for _ in range(4)]
    cores, links = [], []
    for channel in range(8):
        d = DIR[channel // 2]
        u, v, link = ports[r, c, d, channel % 2]
        peer = tuple(plan[r, c][d]["peer"])
        args = dict(
            O_ADDR=o_addr,
            OUT_ADDR=out_addr,
            META_ADDR=meta_addr,
            CHANNEL=channel,
            PEER_CHIP=int(node(mesh, peer).chip_id),
            MESH_ID=int(node(mesh, (r, c)).mesh_id),
            GATE_XY=xy(mesh, gate),
        )
        reader[u][v] = kernel_args.REVERSE_TREE_RT.pack(**args, BANKS=coords)
        # (the writer also needs the peer's port core for the reverse direction, same link)
        reverse = DIR[(channel // 2) ^ 1]
        peer_args = [xy(mesh, ports[(*peer, reverse, channel % 2)][:2])]
        writer[u][v] = kernel_args.REVERSE_TREE_RT.pack(**args, BANKS=coords + peer_args)
        cores.append((u, v))
        links.append((u, v, link, peer))
    coord[gate[0]][gate[1]] = kernel_args.REVERSE_TREE_GATE_RT.pack(PORTS=[xy(mesh, p) for p in cores])
    cp[home[0]][home[1]] = kernel_args.HOME_COPY_RT.pack(
        SRC=o_addr, INFO=back.buffer_address(), OUT=out_addr, GATE_XY=0, MESH_ID=0, LINK=0, MASK=1 << ch, PEERS=0
    )
    cs = common.crs(cores)
    tree_arg_defs = kernel_args.defines(
        kernel_args.REVERSE_TREE_CT, kernel_args.REVERSE_TREE_RT, kernel_args.REVERSE_TREE_GATE_RT
    )

    def kd(cs, rt, label, proc, args=ct, file="reverse_tree.cpp", arg_defs=tree_arg_defs):
        return ttnn.KernelDescriptor(
            kernel_source=kernel(file),
            core_ranges=cs,
            compile_time_args=args,
            runtime_args=rt,
            defines=FAB_DEFS + ring_defs + [(label, "1")] + [("TREE_MATH", "1")] + arg_defs,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0 if proc == 0 else ttnn.DataMovementProcessor.RISCV_1,
                noc=ttnn.NOC.NOC_1 if proc == 0 else ttnn.NOC.NOC_0,
            ),
        )

    kernels = [
        kd(cs, writer, "TREE_WRITE", 0),
        kd(cs, reader, "TREE_READ", 1),
        kd(common.crs([gate]), coord, "TREE_GATE", 1),
        kd(
            common.crs([home]),
            cp,
            "HOME_COPY",
            1,
            kernel_args.HOME_COPY_CT.pack(
                TX=lc.TX,
                BUF=buf.buffer_address(),
                COUNTER=counter.buffer_address(),
                ACCESSORS=ta([o, back, out]),
            ),
            "home_copy.cpp",
            kernel_args.defines(kernel_args.HOME_COPY_CT, kernel_args.HOME_COPY_RT),
        ),
    ]
    cbs = [common.cb(0, ttnn.bfloat16, 96, cs)]
    cbs.extend([common.cb(1, ttnn.bfloat16, 24, cs), common.cb(16, ttnn.bfloat16, 96, cs)])
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=kernel("reduce_y_compute.cpp"),
            core_ranges=cs,
            compile_time_args=reduce_ct,
            runtime_args=ttnn.RuntimeArgs(),
            defines=[("AD_TILE", "1"), ("AD_UNITY", "1"), ("TREE_MATH", "1")]
            + kernel_args.defines(kernel_args.REDUCE_Y_CT),
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        )
    )
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    # (the fabric connection args go last on the writers: they need the program descriptor)
    for u, v, link, peer in links:
        prog.kernels[0].runtime_args[u][v].extend(
            ttnn.setup_fabric_connection(
                mesh_device=mesh,
                src_fabric_node_id=node(mesh, (r, c)),
                dst_fabric_node_id=node(mesh, peer),
                link_idx=link,
                program_descriptor=prog,
                worker_core=ttnn.CoreCoord(u, v),
            )
        )
    return prog


def tree_program(mesh, lc, res, o, back, out, meta, gate, home, counter, ports, pages):
    waves = (lc.T - 1) // BLOCK + 8
    ring_defs, buf, coords = _tree_scratch(mesh, lc, ports, gate, home, pages)
    tensors = [o, out, meta]
    ct = kernel_args.REVERSE_TREE_CT.pack(
        COUNTER=counter.buffer_address(), BUF=buf.buffer_address(), PAGES=pages, WAVES=waves, ACCESSORS=ta(tensors)
    )
    # (reduce_y_compute.cpp reads the same first four)
    reduce_ct = kernel_args.REDUCE_Y_CT.pack(
        COUNTER=counter.buffer_address(), BUF=buf.buffer_address(), PAGES=pages, WAVES=waves
    )
    plan = ep.mb.mesh_plan_uniform(8, 4, res.topology["wrap_x"], res.topology["wrap_y"], 2)
    mpd = ttnn.MeshProgramDescriptor()
    for ch in range(N):
        r, c = divmod(ch, 4)
        prog = _tree_chip_program(
            mesh, lc, ch, plan, ports, gate, home, o, back, out, meta, counter, buf, coords, ct, reduce_ct, ring_defs
        )
        entry(mpd, r, c, prog)
    return mpd, tensors + [back, buf, counter]
