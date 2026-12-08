# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""routed_experts_combine_per_core (the per-core experts running with the combine) at MAGI-2's layer shape on an 8x4
Galaxy, on inputs built on the host: the MoE head and the dispatch cannot run this shape (N x S = 32 x 21792 slots,
past their 16-bit fields and the dispatch's L1 manifest), so the routing, the combine plan the head's routing planner
would write (counts, regions, token index, table, plan: routing_planner.hpp's formats) and the dispatched xbuf come
from the host.

MAGI-2's layer: 3 heads of 256 experts a device (32 a chip of a column), each row of a device one virtual token a
head (7264 rows -> 21792 tokens a chip), top-6 of its head's experts in its own column (8 chips), D = 256, I = 1280,
swiglu_oai, bf16 weights, HiFi2, fp32 accumulation. The routing is uniform (random top-6, random gate weights).

* test_experts_combine_magi2_accuracy: the op's y_own against the standalone per_core_routed_expert_moe on the same
  rows + a torch combine (every token), and against torch on SAMPLE tokens a chip.
* test_experts_combine_magi2_perf: device times (slowest chip, median of PERF_RUNS traced replays) of the op, of the
  standalone per-core experts on the whole grid, and of the op with I = 64 experts (the combine's own cost: the same
  rows and traffic, ~1/20 of the expert work); the expert-core count; the combine's rows a us.
"""

import pytest
import torch
from loguru import logger
from tt_py_test_utils_common.utility_functions import comp_pcc

import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import (
    MESHES,
    BlockModel,
    MiniMaxM3BlockConfig,
)
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_dims, moe_block_words_slab
from tests.ttnn.integration_tests.deepseek_moe.block_stages import SNAP, skip_unless_galaxy
from tt_py_test_utils_common.moe_block_op_checks import (
    PERF_RUNS,
    MeshBarrier,
    median_us,
    traced_op_device_times,
)

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

R, C = 8, 4  # SP rows (a head's ring of 8) x the 4 head groups
N = R * C
HEADS, EXPERTS, TOP_K, D, HIDDEN = 3, 256, 6, 256, 1280
ROWS = 7264  # rows a device (one CFG sequence)
S = HEADS * ROWS  # virtual tokens a chip
EPC = HEADS * EXPERTS // R  # local experts a chip (32 a head)
A = 24  # accumulators
LINKS = 2
SAMPLE = 64
PCC = 0.999

PLAN_WORDS, PLAN_NINJ, PLAN_NRET, PLAN_NLOC, PLAN_WANT = 2048, 0, 8, 16, 64  # combine_plan_words.hpp
PLAN_ROWS = PLAN_WANT + 32 * 32 + 8


class Magi2LayerConfig(MiniMaxM3BlockConfig):
    """MAGI-2's MoE layer as the block sees it: 12 heads x 256 experts over the 32 chips (96 a chip), top-6, D 256,
    I 1280, swiglu_oai; the head's fields (router, shared expert) are unused here."""

    NUM_ROUTED_EXPERTS = EPC * N
    NUM_EXPERTS_PER_TOKEN = TOP_K
    EMB_SIZE = D
    FABRIC_PAYLOAD_SIZE = D
    MOE_INTERMEDIATE_SIZE = HIDDEN
    SHARED_INTERMEDIATE_SIZE = D
    SHARED_EXPERT_INTERMEDIATE_SIZE = D
    ROUTE_SCALE = 4.9


MODEL = BlockModel("magi2_layer", Magi2LayerConfig, None, None, pcc=PCC)
_shape, _make_params, _topology = MESHES["8x4"]
MESH_PARAMS = pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            _shape,
            {**_make_params(**MODEL.mesh_params()), "require_exact_physical_num_devices": True},
            marks=pytest.mark.requires_mesh_topology(mesh_shape=_shape, topology=_topology),
            id="magi2-8x4-rows7264",
        )
    ],
    indirect=True,
)


# ---------------------------------------------------------------------------------------------------- host inputs
def magi2_routing(seed=11):
    """(ids [N, S, K] global expert ids, gate weights [N, S, K] bf16). Chip r C + c's token t is head t // ROWS of
    column c; it picks TOP_K of its head's 256 experts, expert e on chip (e // 32, c) as local expert head 32 + e % 32.
    """
    g = torch.Generator().manual_seed(seed)
    ids = torch.empty(N, S, TOP_K, dtype=torch.int64)
    head = (torch.arange(S) // ROWS).unsqueeze(1)
    per_chip = EXPERTS // R
    for chip in range(N):
        e = torch.rand(S, EXPERTS, generator=g).topk(TOP_K, dim=1).indices
        ids[chip] = ((e // per_chip) * C + chip % C) * EPC + head * per_chip + e % per_chip
    w = torch.rand(N, S, TOP_K, generator=g) + 0.5
    return ids, (w / w.sum(-1, keepdim=True)).bfloat16()


def combine_plan(ids, ws, first_hops, port_luts, accumulators=A, links=LINKS):
    """The MoE head's routing planner's outputs for a routing (routing_planner.hpp steps 4, 6 and 7): per chip counts
    [E], regions [E], token_index [rows_cap], table [rows_cap / 32, 64] and plan [PLAN_WORDS] (int64 holding uint32)
    and its rows (row, xbuf slot, weight bits),
    plus rows_cap and the most rows an expert. An expert's rows sit in its region (padded to 32 rows) in (token, home, k)
    order; a row goes to the port toward its home (the fabric's first hop, link (accumulator + chip + home) % links),
    or to chip_ports + accumulator on its home chip."""
    K = ids.shape[-1]
    home = torch.arange(N).view(N, 1, 1).expand_as(ids).flatten()
    token = torch.arange(S).view(1, S, 1).expand_as(ids).flatten()
    k = torch.arange(K).view(1, 1, K).expand_as(ids).flatten()
    chip, expert = ids.flatten() // EPC, ids.flatten() % EPC
    weight = ws.flatten().view(torch.int16).to(torch.int64) & 0x7FFF
    acc = token % accumulators
    hops = torch.tensor(list(first_hops), dtype=torch.int64).view(N, N)
    lut = torch.tensor([list(lt) for lt, _ in port_luts], dtype=torch.int64)  # [N, 8]: direction x 2 + link
    chip_ports = torch.tensor([n for _, n in port_luts], dtype=torch.int64)
    remote = chip != home

    def port(me, other):  # me's port toward other, on the entry's accumulator's link
        p = lut[me, hops[me, other] * 2 + (acc + me + other) % links]
        assert bool((p[remote] != 255).all()), "a row's way between its chips has no port"
        return p

    dest = torch.where(remote, port(chip, home), chip_ports[chip] + acc)
    ret_port = port(home, chip)

    group = chip * EPC + expert
    counts = torch.bincount(group, minlength=N * EPC)
    padded = (counts + 31) // 32 * 32
    regions = torch.cumsum(padded.view(N, EPC), 1) - padded.view(N, EPC)
    region_end = padded.view(N, EPC).sum(1)
    rows_cap = int(region_end.max())
    order = torch.argsort((((group * S + token) * N + home) * K + k))
    starts = torch.cumsum(counts, 0) - counts
    row = torch.empty_like(order)
    row[order] = regions.flatten()[group[order]] + torch.arange(len(order)) - starts[group[order]]

    out = []
    for x in range(N):
        sel, mine = chip == x, home == x
        r = row[sel]
        token_index = torch.zeros(rows_cap, dtype=torch.int64)
        token_index[r] = home[sel] * S + token[sel]
        table = torch.zeros(rows_cap, 2, dtype=torch.int64)
        table[r, 0] = dest[sel] | (weight[sel] << 16)
        table[r, 1] = home[sel] | (token[sel] << 8) | (expert[sel] << 24)
        cnt, reg = torch.zeros(N * EPC, dtype=torch.int64), torch.zeros(N * EPC, dtype=torch.int64)
        cnt[x * EPC : (x + 1) * EPC] = counts.view(N, EPC)[x]
        reg[x * EPC : (x + 1) * EPC] = regions[x]
        plan = torch.zeros(PLAN_WORDS, dtype=torch.int64)
        plan[PLAN_NINJ : PLAN_NINJ + 8] = torch.bincount(dest[sel & remote], minlength=8)
        plan[PLAN_NRET : PLAN_NRET + 8] = torch.bincount(ret_port[mine & remote], minlength=8)
        plan[PLAN_NLOC : PLAN_NLOC + accumulators] = torch.bincount(acc[mine & ~remote], minlength=accumulators)
        want = mine & remote
        plan[PLAN_WANT : PLAN_WANT + 32 * 32] = torch.bincount(acc[want] * 32 + chip[want], minlength=32 * 32)
        plan[PLAN_ROWS] = region_end[x]
        out.append(
            dict(
                counts=cnt, regions=reg, token_index=token_index, table=table.view(-1, 64), plan=plan,
                rows=(r, token_index[r], weight[sel]),
            )
        )  # fmt: skip
    return out, rows_cap, int(counts.max())


def swiglu_oai(gate, up):
    gate, up = gate.clamp(max=7.0), up.clamp(min=-7.0, max=7.0)
    return (up + 1.0) * gate * torch.sigmoid(1.702 * gate)


def bf16_bits_to_float(bits):
    return (bits.to(torch.int32) << 16).view(torch.float32)


# ---------------------------------------------------------------------------------------------------- device inputs
class Magi2Inputs:
    """The op's inputs on the mesh for a routing (one chip's experts repeated on every chip, as block_stages does):
    the resources (chunk N x S, no MoEBlock: the combine plans alone, A accumulators), the plan tensors, the xbuf
    (every chip's own rows, all-gathered over the mesh: slot home S + t), the global ids and the bf16 weights."""

    def __init__(self, mesh, routing, x, weights, hidden=HIDDEN):
        cfg = type("Magi2Layer", (Magi2LayerConfig,), {"MOE_INTERMEDIATE_SIZE": hidden})
        dims, _ = moe_block_dims(cfg)
        config = moe_block_utils.MoEBlockConfig(chunk_tokens=N * S, num_links=LINKS, combine_snap=SNAP)
        config.persist_l1_small = True
        config.words_slab_bytes = moe_block_words_slab(cfg)
        self.mesh = mesh
        self.res = moe_block_utils.MoEBlockResources(mesh, dims, config, moe_block_utils.MoEDtypes())
        topo = self.res.topology
        assert (topo["R"], topo["C"]) == (R, C), topo
        self.combine = moe_block_utils.CombineConfig()
        self.combine.accumulator_count = A
        ids, ws = routing
        self.plans, rows_cap, most = combine_plan(ids, ws, self.res.first_hops, self.res.port_luts)
        self.m = (most + 31) // 32 * 32
        logger.info(f"MAGI-2 plan: rows a chip max {rows_cap}, rows an expert max {most}")
        per_chip = lambda name: torch.stack([p[name].to(torch.int32) for p in self.plans])  # noqa: E731
        self.counts, self.regions, self.token_index, self.plan = (
            self._u32(per_chip(n).view(N, 1, 1, -1)) for n in ("counts", "regions", "token_index", "plan")
        )
        self.table = self._u32(per_chip("table").view(N, 1, -1, 64))
        self.gidx = self._u32((torch.arange(N).view(N, 1) * EPC + torch.arange(EPC)).to(torch.int32).view(N, 1, 1, EPC))
        self.xbuf = ttnn.reshape(self._gathered(x.view(R, C, S, D), ttnn.ROW_MAJOR_LAYOUT), [1, 1, N * S, D])
        self.w = [
            ttnn.reshape(self._gathered(w.view(R, EPC // R, *w.shape[1:]), ttnn.TILE_LAYOUT), list(w.shape))
            for w in weights
        ]

    def _u32(self, t):
        return ttnn.from_torch(
            t,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )

    def _gathered(self, t, layout):
        """t [R, C k, ...] on every chip: chip (r, c) uploads its piece [1, k, ...], then all-gathers over the mesh."""
        piece = ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=layout,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(R, C), dims=(0, 1)),
        )
        row = ttnn.all_gather(piece, dim=1, cluster_axis=1)
        out = ttnn.all_gather(row, dim=0, cluster_axis=0)
        ttnn.deallocate(piece)
        ttnn.deallocate(row)
        return out

    def __call__(self):
        """routed_experts_combine_per_core: y_own [1, 1, S, D] a chip."""
        return ttnn.experimental.moe_block.routed_experts_combine_per_core(
            self.xbuf, self.counts, self.regions, self.token_index, self.table, self.plan, self.gidx, *self.w,
            self.res, max_tokens_per_expert=self.m, options=moe_block_utils.PerCoreBackendOptions(),
            combine=self.combine,
        )  # fmt: skip

    def standalone(self):
        """per_core_routed_expert_moe on the same rows (the whole grid): the expert rows [rows_cap, D] a chip."""
        return ttnn.experimental.moe_block.per_core_routed_expert_moe(
            self.xbuf, self.regions, self.counts, self.gidx, *self.w, self.m,
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                self.mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                fp32_dest_acc_en=True, packer_l1_acc=True,
            ),
            activation=ttnn.RoutedExpertActivation.SwiGluOai, x_row_index=self.token_index,
        )  # fmt: skip

    def expert_cores(self):
        grid = self.mesh.compute_with_storage_grid_size()
        return grid.x * grid.y - len(self.res.port_cores()) - A

    def close(self):
        self.res.release()


def per_chip(t, rows):
    return [ttnn.to_torch(d).reshape(-1, D)[:rows].float() for d in ttnn.get_device_tensors(t)]


def host_inputs(hidden=HIDDEN, seed=13):
    """(x [N, S, D] bf16, (gate [EPC, D, I], up, down [EPC, I, D]) bf16)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, S, D, generator=g).bfloat16()
    gate = (torch.randn(EPC, D, hidden, generator=g) * D**-0.5).bfloat16()
    up = (torch.randn(EPC, D, hidden, generator=g) * D**-0.5).bfloat16()
    down = (torch.randn(EPC, hidden, D, generator=g) * hidden**-0.5).bfloat16()
    return x, (gate, up, down)


# ---------------------------------------------------------------------------------------------------- the tests
@MESH_PARAMS
@pytest.mark.timeout(900)
def test_experts_combine_magi2_accuracy(mesh_device, device_params):
    skip_unless_galaxy()
    routing = magi2_routing()
    x, weights = host_inputs()
    ins = Magi2Inputs(mesh_device, routing, x, weights)
    try:
        got = per_chip(ins(), S)
        rows = per_chip(ins.standalone(), ins.plans[0]["token_index"].numel())
    finally:
        ins.close()
    assert all(torch.isfinite(g).all() for g in got), "non-finite outputs"
    # the standalone experts' rows combined in torch (fp32), every token
    want = torch.zeros(N * S, D)
    for xc, p in enumerate(ins.plans):
        r, slot, bits = p["rows"]
        want.index_add_(0, slot, rows[xc][r] * bf16_bits_to_float(bits).unsqueeze(1))
    worst = (1.0, -1)
    for h in range(N):
        _, pcc = comp_pcc(want[h * S : (h + 1) * S], got[h], PCC)
        worst = min(worst, (float(pcc), h))
    full = torch.cat(got)
    _, pcc = comp_pcc(want, full, PCC)
    err = ((full - want).abs().max() / want.abs().max()).item()
    logger.info(f"ACCURACY per_core vs standalone + torch: pcc {pcc}, worst chip {worst[1]} pcc {worst[0]:.6f}, "
                f"max |diff| / max |y| {err:.2e}")  # fmt: skip
    assert worst[0] >= PCC, f"chip {worst[1]}: pcc {worst[0]} < {PCC}"
    # torch on SAMPLE tokens a chip
    ids, ws = routing
    g = torch.Generator().manual_seed(77)
    pick = torch.cat([h * S + torch.randperm(S, generator=g)[:SAMPLE] for h in range(N)])
    xs, ids_s, ws_s = x.view(-1, D)[pick].float(), ids.view(-1, TOP_K)[pick], ws.view(-1, TOP_K)[pick].float()
    ref = torch.zeros(len(pick), D)
    gate, up, down = (w.float() for w in weights)
    for e in range(EPC):
        t, k = (ids_s % EPC == e).nonzero(as_tuple=True)
        y = swiglu_oai(xs[t] @ gate[e], xs[t] @ up[e]) @ down[e]
        ref.index_add_(0, t, y * ws_s[t, k].unsqueeze(1))
    ok, pcc = comp_pcc(ref, full[pick], PCC)
    logger.info(f"ACCURACY per_core vs torch: pcc {pcc} over {len(pick)} tokens")
    assert ok, f"per_core vs torch: pcc {pcc} < {PCC}"


@MESH_PARAMS
@pytest.mark.timeout(900)
def test_experts_combine_magi2_perf(mesh_device, device_params):
    skip_unless_galaxy()
    routing = magi2_routing()
    ops = {
        "routed_experts_combine": "moe_block/routed_experts_combine/device/kernels",
        "per_core_routed_expert": "moe_block/per_core_routed_expert/device/kernels",
    }
    barrier = MeshBarrier(mesh_device)

    def device_us(fn, op):
        fn()
        barrier()
        ttnn.synchronize_device(mesh_device)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        barrier()
        fn()
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        t = traced_op_device_times(mesh_device, tid, PERF_RUNS, ops)[op]
        ttnn.release_trace(mesh_device, tid)
        return median_us(t), t

    try:
        results = {}
        for hidden in (HIDDEN, 64):
            x, weights = host_inputs(hidden)
            ins = Magi2Inputs(mesh_device, routing, x, weights, hidden)
            try:
                results[hidden] = device_us(ins, "routed_experts_combine")
                if hidden == HIDDEN:
                    cores = ins.expert_cores()
                    alone = device_us(ins.standalone, "per_core_routed_expert")
            finally:
                ins.close()
    finally:
        barrier.close()
    rows = S * TOP_K  # (the rows every chip's accumulators sum)
    full, proxy = results[HIDDEN][0], results[64][0]
    grid = mesh_device.compute_with_storage_grid_size()
    logger.info(f"PERF magi2 experts || combine (per-core backend): {full:.1f} us, {cores} expert cores "
                f"(runs {results[HIDDEN][1]})")  # fmt: skip
    logger.info(f"PERF magi2 standalone per-core experts ({grid.x * grid.y} cores, no combine): {alone[0]:.1f} us "
                f"(runs {alone[1]}); scaled to {cores} cores {alone[0] * grid.x * grid.y / cores:.1f} us")  # fmt: skip
    logger.info(f"PERF magi2 combine alone (I = 64 experts): {proxy:.1f} us: {rows / proxy:.0f} rows a us a chip, "
                f"{rows / proxy / A:.1f} an accumulator (runs {results[64][1]})")  # fmt: skip
