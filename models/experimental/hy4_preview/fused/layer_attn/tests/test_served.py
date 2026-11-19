# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The "served" word of the collective's sender (fused/collective/kernels/collective_sender.cpp, the form
fused/layer_common/sender.py Sender(served=...) asks for), proven on the transport's own program
(Transport.xfer_program: the broadcast X1' and the reduce X6 with no compute between them) with the staging and the
landings as ranges of one arena tensor (Transport(arena=...)), the two things program P2 of the attention half
builds on.

    HY4_MOCK=1 run_in_ktree.sh mk8a_served_mock <this file> -k galaxy
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 run_in_ktree.sh mk8a_served_solo <this file> -x -k solo
    ... -k pair_row, -k pair_col, -k galaxy   (each multi-chip rung after a note to the lead)

Three rounds on fresh data per rung: x bit-equal on every chip, F the exact sum, every counter at rest, and the served
word of every chip's sender core holds exactly the bits of its ops (root: 1 op; a chip that is not a head: one per
reduce core; a head: one per reduce core); the host then zeroes the words. Log lines start with HY4_MK8A."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
PAYLOAD = 98304
HUB, SENDER = (5, 9), (6, 9)
REDUCE = [(5, 6), (5, 7), (5, 8), (6, 8)]
SITE_ORIGIN, SITE_COLS, SITE_ROWS = (5, 0), 2, 8
SERVED_WORD = 15
ARENA = 393_216  # staging 98,304 | x and the test's source and partial on the hub; the landings on the reduce cores

galaxy = pytest.mark.parametrize("device_params, mesh_device", [(pb.device_params(), MESH)], indirect=True, ids=["8x4"])
RUNGS = {
    "solo": [(0, 0)],
    "pair_row": [(0, 0), (0, 1)],
    "pair_col": [(0, 0), (1, 0)],
    "galaxy": None,
}


def site_cores():
    return [(SITE_ORIGIN[0] + x, SITE_ORIGIN[1] + y) for y in range(SITE_ROWS) for x in range(SITE_COLS)]


def site_set():
    x, y = SITE_ORIGIN
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x + SITE_COLS - 1, y + SITE_ROWS - 1))])


def write_per_chip(mesh_device, tensor, data):
    shards = [ttnn.from_torch(data[i], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT) for i in range(data.shape[0])]
    ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, mesh_device.shape), tensor)


def read_chip(tensor, chip):
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[chip]).float()


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS), ids=list(RUNGS))
def test_served(mesh_device, rung):
    if tp.is_mock() and RUNGS[rung] is not None and not os.environ.get("HY4_XFER_MOCK_ALL"):
        pytest.skip("the mock runs whole-mesh programs only")
    topo = tp.Topology(tuple(mesh_device.shape), (0, 0), RUNGS[rung])
    arena = tp.core_buffer(mesh_device, tp.grid_set(mesh_device), ARENA)
    base = tp.address(arena)
    # on the sender core: staging at 0; on the reduce cores: the landings at 0 and 98,304; on the hub: x at 0
    t = tp.Transport(
        mesh_device, topo, HUB, SENDER, REDUCE, PAYLOAD,
        arena=(arena, {"staging": 0, "landing1": 0, "landing2": 98304}), x_address=base, served_word=SERVED_WORD,
    )
    source = tp.core_buffer(mesh_device, [HUB], PAYLOAD)
    partial = tp.core_buffer(mesh_device, [HUB], PAYLOAD)
    sites = site_cores()
    per = len(sites) // len(REDUCE)
    f = tp.core_buffer(mesh_device, site_set(), PAYLOAD // len(sites), width=PAYLOAD // len(sites) // 2)
    targets = [sites[k * per : (k + 1) * per] for k in range(len(REDUCE))]
    io, desc = t.xfer_program(source, partial, targets, tp.address(f))
    io = [tensor for tensor in io if tensor is not None]
    chips = mesh_device.get_num_devices()
    logger.info(
        f"HY4_MK8A served {rung}: arena {ARENA} B at {base:#x}, L1 allocated per core "
        f"{ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).total_bytes_allocated_per_bank}"
    )
    if tp.is_mock():
        ttnn.experimental.prepare_generic_op(io, desc)
        return
    hub_index = HUB[1] * t.grid[0] + HUB[0]
    for round_ in range(3):
        g = torch.Generator().manual_seed(100 * round_ + len(rung))
        x = (torch.randn(PAYLOAD // 512, 256, generator=g) * 3).to(torch.bfloat16).float()
        part = torch.randint(-3, 4, (chips, PAYLOAD // 512, 256), generator=g).float()
        write_per_chip(mesh_device, source, x[None].repeat(chips, 1, 1))
        write_per_chip(mesh_device, partial, part)
        ttnn.synchronize_device(mesh_device)
        ttnn.generic_op(io, desc)
        ttnn.synchronize_device(mesh_device)
        words = t.read_words()
        served = {c: int(t.core_words(words[c], SENDER)[SERVED_WORD]) for c in topo.chips}
        want = {c: 1 if c == topo.root else (1 << len(REDUCE)) - 1 for c in topo.chips}
        rest = {
            (c, i): {w: hex(int(words[c][i][w])) for w in (0, 1, 2, 3, 4, 5, 12, 13, 14) if int(words[c][i][w])}
            for c in topo.chips
            for i in range(words[c].shape[0])
        }
        rest = {k: v for k, v in rest.items() if v}
        wrong_x = []
        for c in topo.chips:
            got = read_chip(arena, topo.chip(c)).reshape(t.grid[0] * t.grid[1], -1, 256)[hub_index][: PAYLOAD // 512]
            if not torch.equal(got, x):
                wrong_x.append(c)
        total = sum(part[topo.chip(c)] for c in topo.chips)
        got_f = read_chip(f, topo.chip(topo.root)).reshape(-1, 256)
        diff = int((got_f != total).sum())
        logger.info(
            f"HY4_MK8A served {rung} round {round_}: {len(topo.chips)} chips, x bit-equal on "
            f"{len(topo.chips) - len(wrong_x)}, F elements wrong {diff} of {total.numel()}, served words "
            f"{sorted(set(served.values()))} (wanted {sorted(set(want.values()))}), words not at rest: {rest or 'none'}"
        )
        assert not rest, f"{rung}: words not at rest: {rest}"
        assert not wrong_x, f"{rung}: x differs on {wrong_x}"
        assert diff == 0, f"{rung}: F is not the sum of the partials"
        assert served == want, f"{rung}: served words {served}"
        t.reset()
