# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The layer program's two cross-chip steps with no compute between them (fused/layer_common/transport.py): the
broadcast X1' of [8, 6144] BF16 from the root chip into every chip's hub buffer, and the reduce X6 of every chip's
partial output to the root, landing as F on the cores of the root's iHC site.

Rungs, smallest first (fused/README.md; each alone and with -x on its first run):

    TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_galaxy.yaml> pytest <this file> -k "galaxy and exact"       (the mock runs whole-mesh programs only)
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k "solo and exact"
    ... -k "pair_row and exact", "pair_col and exact", "row and exact", "col and exact", "galaxy and exact"
    pytest <this file> -x -k latency

HY4_XFER_PLANES=2: the reduce over the fabric's two links (Transport.set_plane2: a second sender core, SENDER2, with
the collective's sender on link 1; half of the parts each). First on the board: pair_row, then row, col, galaxy.

exact: three rounds on fresh data; x bit-equal on every chip, F the exact sum (the partials are small integers, so
every Float32 add and both roundings to BFloat16 are exact), every word at rest afterwards.
latency: the program as a trace, 20 replays and one synchronize, 1 and 8 calls per trace; stage times from the
cores' stamps (kernels built with timing). Log lines start with HY4_MK8."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
TRACE_REGION = 32 << 20
PAYLOAD = 98304  # [8, 6144] BF16
# the cores of the MLP layer program (layer_mlp/PLAN.md section 2)
HUB, SENDER = (5, 9), (6, 9)
REDUCE = [(5, 6), (5, 7), (5, 8), (6, 8)]
ROOT_REDUCE = [(4, 6), (4, 7), (4, 8), (4, 9)]
SITE_ORIGIN, SITE_COLS, SITE_ROWS = (5, 0), 2, 8  # the root's iHC site cores: F lands there
CYCLE_NS = 1e3 / 1350  # the cores' wall clock counts AICLK cycles (1350 MHz), as fused/moe/tests/test_rate.py
PLANES = int(os.environ.get("HY4_XFER_PLANES", "1"))
SENDER2 = (6, 7)  # (free in this program on every chip but the root, where it is a site core: the root has no second sender)
# HY4_XFER_XPLANES=2: the BROADCAST over the two links (Transport.set_x_plane2): the root's second sender core
# X_SENDER2 with the second half of x on link 1; every hub waits for two counts
X_PLANES = int(os.environ.get("HY4_XFER_XPLANES", "1"))
X_SENDER2 = (0, 5)
# HY4_XFER_HEADS2=1 (with HY4_XFER_PLANES=2): two heads a mesh row (Transport.set_heads2): the second half of the
# parts is reduced at the row's chip beside the root's column and reaches the root by a ROW link. First on the
# board: square (the unicast with a turn), then band, strip, galaxy.
HEADS2 = os.environ.get("HY4_XFER_HEADS2", "0") == "1" and PLANES == 2
PLANE_TAG = (
    (" [reduce on two planes]" if PLANES == 2 else "")
    + (" [two heads a row]" if HEADS2 else "")
    + (" [broadcast on two planes]" if X_PLANES == 2 else "")
)

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), MESH)],
    indirect=True,
    ids=["8x4"],
)

RUNGS = {
    "solo": [(0, 0)],
    "pair_row": [(0, 0), (0, 1)],
    "pair_col": [(0, 0), (1, 0)],
    "row": [(0, c) for c in range(4)],
    "col": [(r, 0) for r in range(8)],
    # (for HY4_XFER_HEADS2: a second head needs its row's chip beside the root's column)
    "square": [(0, 0), (0, 1), (1, 0), (1, 1)],  # mesh row 1 with its second head (1, 1): a unicast with a turn
    "band": [(r, c) for r in range(2) for c in range(4)],  # two whole mesh rows
    # two mesh columns over 6 rows (a part of the mesh broadcasts by unicasts, 12 at most): rows 1, 3, 5 have a second
    # head, rows 2 and 4 none (theirs would be in column 3): both forms in one program, 1 to 3 hops along a column
    "strip": [(r, c) for r in range(6) for c in range(2)],
    "galaxy_small": None,  # one packet per multicast branch: 4096 B on 2 reduce cores
    "galaxy": None,
}
SMALL = {"galaxy_small": (4096, 2)}  # rung -> (payload bytes, reduce cores)


def site_cores():
    return [(SITE_ORIGIN[0] + x, SITE_ORIGIN[1] + y) for y in range(SITE_ROWS) for x in range(SITE_COLS)]


def site_set():
    x, y = SITE_ORIGIN
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x + SITE_COLS - 1, y + SITE_ROWS - 1))]
    )


def bf16_host(data):
    return ttnn.from_torch(data, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)


def write_per_chip(mesh_device, tensor, data):
    """data [chips, rows, 256] -> the hub buffer ``tensor`` of every chip."""
    shards = [bf16_host(data[i]) for i in range(data.shape[0])]
    ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, mesh_device.shape), tensor)


def read_chip(tensor, chip):
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[chip]).float()


class Setup:
    def __init__(
        self, mesh_device, rung, timing=False, wait_limit=30_000_000, payload=None, pair_sum=False, split=False
    ):
        """payload: bytes of x and of a partial (default PAYLOAD: 8 rows; 16 rows: twice that). pair_sum:
        Transport(pair_sum=True)."""
        self.mesh = mesh_device
        self.topo = tp.Topology(tuple(mesh_device.shape), (0, 0), RUNGS[rung])
        self.payload, parts = SMALL.get(rung, (PAYLOAD if payload is None else payload, len(REDUCE)))
        self.t = tp.Transport(
            mesh_device,
            self.topo,
            HUB,
            SENDER,
            REDUCE[:parts],
            self.payload,
            root_reduce_cores=ROOT_REDUCE[:parts],
            timing=timing,
            wait_limit=wait_limit,
            pair_sum=pair_sum,
            sender2_core=SENDER2 if PLANES == 2 else None,
            x_sender2_core=X_SENDER2 if X_PLANES == 2 else None,
        )
        if HEADS2 and parts % 4 == 0:  # (galaxy_small has 2 parts: it stays in the two-plane form)
            self.t.set_heads2()
        self.source = tp.core_buffer(mesh_device, [HUB], self.payload)
        self.partial = tp.core_buffer(mesh_device, [HUB], self.payload)
        sites = site_cores()
        per = len(sites) // parts
        self.f = tp.core_buffer(
            mesh_device, site_set(), self.payload // len(sites), width=self.payload // len(sites) // 2
        )
        self.targets = [sites[k * per : (k + 1) * per] for k in range(parts)]
        # split (a 16-row payload): F as two 8-row payloads, rows 0..7 on the first site's cores (self.f, half the
        # bytes a core) and rows 8..15 on the second site's (0..3, 4..7) (Transport.add_reduce(f_split=))
        self.split, self.f2 = split, None
        if split:
            sites2 = [(x, y) for y in range(4, 8) for x in range(4)]
            shard = self.payload // 2 // len(sites)
            ttnn.deallocate(self.f)
            self.f = tp.core_buffer(mesh_device, site_set(), shard, width=shard // 2)
            self.f2 = tp.core_buffer(mesh_device, sites2, shard, width=shard // 2)
            self.io, self.desc = self.t.xfer_program(
                self.source,
                self.partial,
                f_split=((sites, tp.address(self.f)), (sites2, tp.address(self.f2))),
                planes=PLANES,
                x_planes=X_PLANES,
            )
            self.io = self.io + [self.f, self.f2]
            self.chips = mesh_device.get_num_devices()
            return
        self.io, self.desc = self.t.xfer_program(
            self.source, self.partial, self.targets, tp.address(self.f), planes=PLANES, x_planes=X_PLANES
        )
        self.chips = mesh_device.get_num_devices()

    def set(self, seed):
        g = torch.Generator().manual_seed(seed)
        x = (torch.randn(self.payload // 512, 256, generator=g) * 3).to(torch.bfloat16).float()
        partial = torch.randint(-3, 4, (self.chips, self.payload // 512, 256), generator=g).float()
        write_per_chip(self.mesh, self.source, x[None].repeat(self.chips, 1, 1))
        write_per_chip(self.mesh, self.partial, partial)
        ttnn.synchronize_device(self.mesh)
        return x, partial

    def run(self):
        if tp.is_mock():
            ttnn.experimental.prepare_generic_op(self.io, self.desc)
        else:
            ttnn.generic_op(self.io, self.desc)

    def read_f(self):
        return read_chip(self.f, self.topo.chip(self.topo.root)).reshape(-1, 256)

    def check(self, x, partial, label):
        status = self.t.status()
        assert not status, f"{label}: words not at rest: {status}"
        wrong_x = [
            c for c in self.topo.chips if not torch.equal(read_chip(self.t.x, self.topo.chip(c)).reshape(-1, 256), x)
        ]
        want = sum(partial[self.topo.chip(c)] for c in self.topo.chips)
        got = self.read_f()
        if self.split:
            # the sum as [16, 32] tiles (two 256-value rows a tile here: face 0, face 1; a face's first half is rows
            # 0..7) -> the two blocks' [8, 32] tiles, block 0's then block 1's
            p = want.reshape(-1, 2, 2, 128)  # [tile, face, block, 128 values]
            want = torch.cat((p[:, :, 0].reshape(-1, 256), p[:, :, 1].reshape(-1, 256)))
            got = torch.cat((got, read_chip(self.f2, self.topo.chip(self.topo.root)).reshape(-1, 256)))
        diff = int((got != want).sum())
        logger.info(
            f"HY4_MK8 xfer {label}{PLANE_TAG}: {len(self.topo.chips)} chips, x bit-equal on {len(self.topo.chips) - len(wrong_x)} of "
            f"them, F elements wrong {diff} of {want.numel()} (max abs err {float((got - want).abs().max()):.3g})"
        )
        assert not wrong_x, f"{label}: x differs on {wrong_x}"
        assert diff == 0, f"{label}: F is not the sum of the partials"


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS), ids=list(RUNGS))
def test_exact(mesh_device, rung):
    if tp.is_mock() and RUNGS[rung] is not None and not os.environ.get("HY4_XFER_MOCK_ALL"):
        pytest.skip("the mock runs whole-mesh programs only")
    s = Setup(mesh_device, rung)
    logger.info(
        f"HY4_MK8 xfer {rung}: L1 per core for words, staging and landings {s.t.l1_bytes()} B, chunk {s.t.chunk}, "
        f"routes of the broadcast {len(s.topo.x_routes())}, allocated per core "
        f"{ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).total_bytes_allocated_per_bank}"
    )
    if tp.is_mock():
        s.run()
        return
    for round_ in range(3):
        x, partial = s.set(100 * round_ + len(rung))
        s.run()
        ttnn.synchronize_device(mesh_device)
        try:
            s.check(x, partial, f"{rung} round {round_}")
        except AssertionError:
            logger.info(f"HY4_MK8 xfer {rung} round {round_} FAILED: {s.t.status()}")
            raise


def us(ticks):
    return (ticks & 0xFFFFFFFF) * CYCLE_NS / 1e3


@galaxy
@pytest.mark.parametrize("rung", ["pair_row", "row", "col", "galaxy"])
def test_latency(mesh_device, rung):
    if tp.is_mock():  # the build with stamps compiles; nothing is timed
        Setup(mesh_device, rung, timing=True).run()
        return
    out = {}
    for timing in (False, True):
        s = Setup(mesh_device, rung, timing=timing)
        x, partial = s.set(7)
        s.run()
        ttnn.synchronize_device(mesh_device)
        s.check(x, partial, f"{rung} before the trace")
        for calls in (1, 8):
            r = tracing.traced_ms(mesh_device, s.run, calls=calls)
            out[(timing, calls)] = r["replay_ms"] * 1e3
            logger.info(
                f"HY4_MK8 xfer latency {rung}{PLANE_TAG} timing={timing} {calls} call(s) per trace: {r['replay_ms'] * 1e3:.1f} us per "
                f"call (rounds {[round(v * 1e3, 1) for v in r['rounds_ms']]})"
            )
        s.check(x, partial, f"{rung} after the traces")
        if timing:
            # stamps of the last replay; the root's are on one clock (its hub and its first reduce core start within
            # the same launch). A chip that is not the root starts its next replay before the root does, so its own
            # "x arrived" includes waiting for the root: not shown.
            hub = s.t.stamps(lambda c: HUB)[s.topo.root]
            red = s.t.stamps(lambda c: s.t.reduce_cores(c)[0] if s.topo.is_head(c) else None)[s.topo.root]
            x_sent, s1, s2, f = us(hub[1] - hub[0]), us(red[1] - red[0]), us(red[2] - red[0]), us(red[3] - red[0])
            logger.info(
                f"HY4_MK8 xfer stages {rung}{PLANE_TAG} (us from the root's kernel start, {CYCLE_NS:.3f} ns a tick): X1' sent and "
                f"the root's own copy counted {x_sent:.1f}; X6 stage 1 landed on the root {s1:.1f}, stage 2 landed "
                f"{s2:.1f}, F written {f:.1f}  =>  X1' {x_sent:.1f} us (send side), X6 {f - x_sent:.1f} us (from the "
                f"root's x to F, the other chips' x arrival included), both {f:.1f} us; traced "
                f"{out[(False, 8)]:.1f} us per call without stamps"
            )
        for t in (s.source, s.partial, s.f, s.t.x):
            ttnn.deallocate(t)
        s.t.release()


@galaxy
def test_planes_layout(mesh_device):
    """HY4_XFER_PLANES=2, host only (the descriptors; nothing runs): every chip but the root has the collective's
    sender on SENDER and on SENDER2, the root on SENDER only; a chip's hub hands over in mode 2 and a head's reduce
    cores of the second half name the second sender."""
    if PLANES != 2:
        pytest.skip("HY4_XFER_PLANES=2")
    s = Setup(mesh_device, "galaxy")
    t, cols = s.t, MESH[1]
    for coord in s.topo.chips:
        desc = s.desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))]
        senders = sorted(
            (c.x, c.y)
            for k in desc.kernels
            if str(k.kernel_source).endswith("collective_sender.cpp")
            for c in ttnn.corerange_to_cores(k.core_ranges)
        )
        root = coord == s.topo.root
        on_root = sorted([SENDER] + ([X_SENDER2] if X_PLANES == 2 else []))
        assert senders == (on_root if root else sorted([SENDER, SENDER2])), (coord, senders)
        mode = t.feed_args(coord, 2)[0]
        want = 3 if t.head2(coord) is not None else (1 if s.topo.is_head(coord) else 2)
        assert mode == want, (coord, mode)
    assert t.split == len(REDUCE) // 2 and t.staging2_address == t.staging_address
    logger.info(f"HY4_MK8 xfer two planes: {len(s.topo.chips)} programs, the second sender on {SENDER2} of {len(s.topo.chips) - 1} chips, split {t.split} of {t.parts} parts")


def link_loads(mesh_device, sends):
    """{(stage, plane, chip the link leaves, chip it enters): bytes} of a list of Transport.reduce_sends, each send
    walked hop by hop along the control plane's forwarding directions (the route a unicast takes)."""
    rows, cols = tuple(mesh_device.shape)
    node = lambda c: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*c))
    step = {}
    for r in range(rows):
        for c in range(cols):
            for to in (((r + 1) % rows, c), ((r - 1) % rows, c), (r, (c + 1) % cols), (r, (c - 1) % cols)):
                step.setdefault(((r, c), ttnn.get_eth_forwarding_direction(node((r, c)), node(to))), to)
    loads = {}
    for stage, src, dst, plane, nbytes in sends:
        at = src
        for _ in range(rows + cols):
            if at == dst:
                break
            nxt = step[(at, ttnn.get_eth_forwarding_direction(node(at), node(dst)))]
            loads[(stage, plane, at, nxt)] = loads.get((stage, plane, at, nxt), 0) + nbytes
            at = nxt
        assert at == dst, (src, dst)
    return loads


@galaxy
def test_heads2_layout(mesh_device):
    """HY4_XFER_PLANES=2 HY4_XFER_HEADS2=1, host only (the descriptors and the control plane's routes; nothing
    runs): which chips have reduce cores and for which parts, each sender's ops, and the bytes every fabric link
    carries on each plane in the two stages, against the two-plane form."""
    if not HEADS2:
        pytest.skip("HY4_XFER_PLANES=2 HY4_XFER_HEADS2=1")
    s = Setup(mesh_device, "galaxy")
    t, topo = s.t, s.topo
    half = t.parts // 2
    for coord in topo.chips:
        desc = s.desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))]
        cores = lambda name: sorted(
            (c.x, c.y)
            for k in desc.kernels
            if str(k.kernel_source).endswith(name)
            for c in ttnn.corerange_to_cores(k.core_ranges)
        )
        b = t.head2(coord)
        if coord == topo.root or coord[0] == topo.root[0]:
            assert b is None
            want = t.reduce_cores(coord) if topo.is_head(coord) else []
        elif topo.is_head(coord):
            want = t.reduce_cores(coord)[:half]
        elif b == coord:
            want = t.reduce_cores(coord)[half:]
        else:
            want = []
        assert cores("reduce_dm.cpp") == sorted(want) == cores("reduce_sum.cpp"), (coord, cores("reduce_dm.cpp"))
        senders = cores("collective_sender.cpp")
        root = coord == topo.root
        on_root = sorted([SENDER] + ([X_SENDER2] if X_PLANES == 2 else []))
        assert senders == (on_root if root else sorted([SENDER, SENDER2])), (coord, senders)
    # the counts every reduce core waits for, from the arguments the kernels get: per (chip, core, counter word) the
    # arrivals the senders' op tables and the hubs' hand-over tables add up to
    node = lambda c: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*c))
    chip_of = {int(node(c).chip_id): c for c in topo.chips}
    arrivals = {}
    for coord in topo.chips:
        desc = s.desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))]
        for k in desc.kernels:
            if not str(k.kernel_source).endswith("collective_sender.cpp"):
                continue
            (core,) = [(c.x, c.y) for c in ttnn.corerange_to_cores(k.core_ranges)]
            a = [int(v) for v in k.runtime_args[core[0]][core[1]]]
            n_ops, n_routes = a[1], a[3]
            at = 4 + int(bool(a[0] & (1 << 30))) + int(bool(a[0] & (1 << 29)))
            routes = [a[at + 4 * i : at + 4 * i + 4] for i in range(n_routes)]
            at += 4 * n_routes
            for _ in range(n_ops):
                landing, slot, counter, word = a[at + 3], a[at + 4], a[at + 6], a[at + 7]
                ids = a[at + 8 : at + 8 + (word & 0xFF)]
                at += 8 + (word & 0xFF)
                if counter == t.word_address(tp.W_X):
                    continue
                for i in ids:
                    assert routes[i][1] == 0, "a reduce op is a unicast"
                    key = (chip_of[routes[i][2]], landing, counter)
                    arrivals.setdefault(key, []).append(slot)
        feed = t.feed_args(coord, 2)
        if feed[0] == 3:
            for k in range(feed[1]):
                core, address, counter, add = feed[3 + 4 * k : 7 + 4 * k]
                if counter == t.word_address(tp.W_S1):
                    assert add == 1
                    arrivals.setdefault((coord, core, counter), []).append(address)
        elif feed[0] == 1:
            for core in feed[5:]:
                arrivals.setdefault((coord, core, feed[4]), []).append(feed[3])
    for coord in topo.chips:
        for k, core in enumerate(t.reduce_cores(coord)):
            head = topo.head(coord) if (t.head2(coord) is None or k < half) else t.head2(coord)
            got1 = arrivals.pop((coord, t.noc_word(core), t.word_address(tp.W_S1)), [])
            got2 = arrivals.pop((coord, t.noc_word(core), t.word_address(tp.W_S2)), [])
            want1 = topo.n1(coord) if head == coord else 0
            want2 = topo.n2 - 1 if coord == topo.root else 0
            assert (len(got1), len(got2)) == (want1, want2), (coord, k, len(got1), len(got2), want1, want2)
            # (every arrival of a core in a slot of its own: a chip's index in its row, a row's index among the rows)
            assert len(set(got1)) == len(got1) and len(set(got2)) == len(got2), (coord, k, got1, got2)
    assert not arrivals, f"arrivals nobody waits for: {list(arrivals)[:4]}"
    t2 = dict(t.heads2)
    after = link_loads(mesh_device, t.reduce_sends(2))
    t.heads2 = None
    before = link_loads(mesh_device, t.reduce_sends(2))
    t.heads2 = t2
    root = topo.root
    for name, loads in (("two planes", before), ("two heads a row", after)):
        into_root = {
            (plane, a): n for (stage, plane, a, b_), n in loads.items() if stage == 2 and b_ == root
        }
        worst = {st: max(n for (stage, _, _, _), n in loads.items() if stage == st) for st in (1, 2)}
        logger.info(
            f"HY4_MK8 xfer heads2 layout [{name}]: stage 2 into the root by (plane, from chip): "
            f"{dict(sorted(into_root.items()))}; the busiest plane-link: stage 1 {worst[1]} B, stage 2 {worst[2]} B"
        )
    assert max(n for (stage, _, _, _), n in after.items() if stage == 2) * 2 <= max(
        n for (stage, _, _, _), n in before.items() if stage == 2
    ), "heads2 does not halve the busiest stage-2 plane-link"
