# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``lm_sample``: the decode LM head and the sampling chain's TAIL epilogue as ONE program (lm_head + lm_tail).

lm_head's program (in-kernel hidden all-gather, bank-blocked BF8 matmul on 8 x WORKERS_PER_BANK workers, logits
written in place) where each worker also scans its own output tiles into a top-32 list (no logits re-read) and sends
it to the exchange core, which merges the lists, all-gathers the 320-byte chunk in a second in-kernel round and runs
lm_tail's resolve and sampler (``kernels/xchg.cpp``; the history bit array stays on core (0, 0), read over the NoC).
The logits are still written (the guard's host fallback reads them). Outputs as lm_tail's (candidates, gathered row +
readback row, greedy row, token row + token_row_io, guard). One row (the plain decode step).

On by default; the LM head runs it when a sampling chain is bound (``Qwen38TTNNLMHead.bind_sampling``, plain decode
without MTP) and keeps the result for that chain's TAIL capture epilogue; the eager warm passes keep lm_tail.
"""

from __future__ import annotations

import ttnn

from .. import halfprog
from .. import lm_head as lh
from .. import lm_tail as lt
from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "lm_sample"
CANDIDATES = 32
CHUNK2 = 64 + 8 * CANDIDATES  # 320
SEM_LISTS, SEM_PACKED2 = 3, 4
CB_LIST, CB_TAIL = 10, 11
HISTORY_CORE = (0, 0)
W_WRITER = fp.kernel_source(NAME, "w_writer.cpp")
XCHG = fp.kernel_source(NAME, "xchg.cpp")


class Resources:
    """lm_head's resources (placement, groups, round 1, stage, ready) plus round 2, the list outbox and stamps."""

    def __init__(self, mesh, weight) -> None:
        self.head = lh.resources(mesh, weight)
        workers = self.head.placement.worker_cores
        self.index = {}  # worker -> list slot in increasing vocabulary order (bank-major, contiguous runs)
        order = sorted(workers, key=lambda c: (self.head.worker_groups[c][0], self.head.worker_groups[c][1]))
        for i, core in enumerate(order):
            self.index[core] = i
        self.round2 = halfprog.RoundBuffers(mesh, self.head.xchg, lh.TP_SIZE * CHUNK2)
        self.outbox = halfprog.CoreBuffer(mesh, self.head.xchg, len(workers) * 8 * CANDIDATES)
        import torch

        self.stamps = ttnn.from_torch(
            torch.zeros(1, 1, 1, 16, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.mesh = mesh

    def read_stamps(self, aiclk_mhz: float = 1350.0):
        out = []
        for device in ttnn.get_device_tensors(self.stamps):
            row = (ttnn.to_torch(device).reshape(-1).to(__import__("torch").int64) & 0xFFFFFFFF).tolist()
            out.append([round((row[i] - row[0]) / aiclk_mhz, 2) for i in range(min(row[15], 15))])
        return out


ORDER = (
    "shard_start",
    "tie",
    "starts",
    "policy",
    "uniforms",
    "table",
    "values",
    "indices",
    "packed",
    "row",
    "readback",
    "greedy",
    "token",
    "token_io",
    "guard",
    "stamps",
)


def program(hidden, weight, logits, tensors: dict, history, res: Resources, position_addr: int = 0):
    head = res.head
    pl = head.placement
    xn = pl.noc(head.xchg)
    workers = pl.worker_cores
    w_set, x_set = halfprog.core_set(workers), halfprog.core_set([head.xchg])
    tile_bytes = fp.TILE_BYTES[ttnn.bfloat8_b]
    cbs = [
        fp.cb_descriptor(lh.CB_IN0, ttnn.bfloat16, 2048, lh.K_TILES, w_set),
        fp.cb_descriptor(lh.CB_W, ttnn.bfloat8_b, tile_bytes, lh.W_DEPTH_BLOCKS * lh.KB * lh.NC, w_set),
        fp.cb_descriptor(lh.CB_OUT, ttnn.bfloat16, 2048, 2 * lh.NC, w_set),
        fp.cb_descriptor(lh.CB_STAGING, ttnn.bfloat16, 2048, lh.NC, w_set),
        fp.cb_descriptor(CB_LIST, ttnn.bfloat16, 8 * CANDIDATES, 1, w_set),
        fp.cb_descriptor(lh.CB_XSCRATCH, ttnn.bfloat16, lh.TILES * 576, 1, x_set),
        fp.cb_descriptor(CB_TAIL, ttnn.float32, lt.STAGE_PAGE, 4, x_set),
    ]
    semaphores = [
        fp.semaphore_descriptor(i, pl.full) for i in (lh.SEM_PACKED, lh.SEM_READY, lh.SEM_ROW, SEM_LISTS, SEM_PACKED2)
    ]
    group = head.group
    reader_ct = [lh.CB_W, lh.K_TILES, lh.KB, lh.NC, tile_bytes, lh.SEM_READY]
    stage = head.stage.address()
    reader_rt, compute_rt, writer_rt = [], [], []
    for core, _, _ in pl.workers:
        bank, g0, groups = head.worker_groups[core]
        c = ttnn.CoreCoord(*core)
        reader_rt.append((c, [bank, g0, groups, weight.buffer_address(), xn.x, xn.y]))
        compute_rt.append((c, [groups]))
        first = (bank * lh.GROUPS_PER_BANK + g0) * lh.NC
        writer_rt.append(
            (c, [stage, logits.buffer_address(), groups, first, res.index[core], xn.x, xn.y, res.outbox.address()])
        )
    compute_ct = [lh.CB_IN0, lh.CB_W, lh.CB_OUT, lh.K_TILES, lh.KB, lh.NC]
    writer_ct = [
        lh.CB_IN0,
        lh.CB_OUT,
        lh.K_TILES,
        lh.KB,
        lh.SEM_ROW,
        lh.NC,
        lh.CB_STAGING,
        CANDIDATES,
        SEM_LISTS,
        CB_LIST,
    ] + fp.accessor_args(logits)
    fixed = [
        fp.reader_kernel(lh.MM_READER, w_set, reader_ct, reader_rt),
        fp.compute_kernel(
            lh.MM_COMPUTE, w_set, compute_ct, compute_rt, fidelity=ttnn.MathFidelity.HiFi2, fp32_dest=True
        ),
        fp.writer_kernel(W_WRITER, w_set, writer_ct, writer_rt),
    ] + pl.filler_kernel(lh.SEM_READY, head.xchg)
    xchg_ct = [
        group.devices,
        group.code,
        lh.TILES,
        lh.CHUNK,
        len(workers),
        CANDIDATES,
        lh.SEM_PACKED,
        lh.SEM_READY,
        lh.SEM_ROW,
        SEM_LISTS,
        SEM_PACKED2,
        pl.ncores - 1,
        CB_TAIL,
        lh.CB_XSCRATCH,
        lt.TABLE_SIZE,
        CHUNK2,
    ]
    xchg_ct += fp.accessor_args(hidden) + [a for name in ORDER for a in fp.accessor_args(tensors[name])]
    hist = pl.noc(HISTORY_CORE)
    core = ttnn.CoreCoord(*head.xchg)

    def exchange(rank, backward, forward):
        base = [
            rank,
            *head.round.args(),
            *res.round2.args(),
            hidden.buffer_address(),
            stage,
            *pl.full_rect_args(),
            res.outbox.address(),
            history.buffer_address(),
            hist.x,
            hist.y,
        ]
        base += [tensors[name].buffer_address() for name in ORDER] + [position_addr]
        return [
            fp.reader_kernel(XCHG, x_set, xchg_ct, [(core, base + list(backward))], defines=group.defines()),
            fp.writer_kernel(XCHG, x_set, xchg_ct, [(core, base + list(forward))], defines=group.defines()),
        ]

    return halfprog.mesh_program(
        group, fixed, cbs, semaphores, exchange_core=head.xchg, exchange_kernels=exchange, ready=head.ready
    )


def lm_sample(head, hidden_shard, extension, token_row_io, position=None):
    """``(logits, (candidates, row, greedy_row, token_row))``: the LM head's local logits and the epilogue's outputs.
    ``position`` (a device position's uint32 scalar): advanced by one in the same program."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import embedding

    mesh = hidden_shard.device()
    res = head.fused_lm_sample_resources
    dram = ttnn.DRAM_MEMORY_CONFIG
    logits = fp.allocate((1, 1, 1, lh.LOCAL_VOCAB), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram)
    sampler = extension.sampler
    cand = extension.constants
    token_constants = head.weights.token_row
    out = {
        "values": fp.allocate((1, 1, 1, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram),
        "indices": fp.allocate((1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram),
        "packed": fp.allocate((1, 1, 1, 16), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram),
        "row": fp.allocate(embedding.SAMPLING_CANDIDATE_ROW_SHAPE, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram),
        "greedy": fp.allocate(embedding.TOKEN_ROW_SHAPE, ttnn.float32, ttnn.TILE_LAYOUT, mesh, dram),
        "token": fp.allocate(embedding.TOKEN_ROW_SHAPE, ttnn.float32, ttnn.TILE_LAYOUT, mesh, dram),
    }
    tensors = {
        "shard_start": cand.shard_vocab_start,
        "tie": token_constants.owner_tie_break,
        "starts": token_constants.lm_head_vocab_starts,
        "policy": sampler.policy_row,
        "uniforms": sampler.uniforms,
        "table": sampler.weight_table,
        "readback": cand.readback_row,
        "token_io": token_row_io,
        "guard": sampler.guard,
        "stamps": res.stamps,
        **out,
    }
    head_res = res.head
    # generic_op returns the last io tensor with the program's default topology: the logits stay last (restamped
    # below); the replicated position goes before them
    io = (
        [
            hidden_shard,
            head_res.round.land,
            head_res.stage.tensor,
            head.weights.lm_head_blocked,
            res.round2.land,
            res.outbox.tensor,
            sampler.history,
            *tensors.values(),
        ]
        + ([position] if position is not None else [])
        + [logits]
    )
    position_addr = position.buffer_address() if position is not None else 0
    ttnn.generic_op(
        io, program(hidden_shard, head.weights.lm_head_blocked, logits, tensors, sampler.history, res, position_addr)
    )
    fp.stamp_topology(logits, hidden_shard, 3)
    for name, shape in (("indices", (1, 1, 1)), ("values", (1, 1, 1, 1)), ("packed", (1, 1, 1, 16))):
        head.mesh_contract.mark_local_partial(
            out[name], replicated_reference=head.weights.replicated_anchor, expected_shape=shape
        )
    for name in ("row", "greedy", "token"):
        fp.stamp_topology(out[name], token_constants.owner_tie_break)
    candidates = embedding.Qwen38GreedyCandidates(
        local_indices=out["indices"],
        local_values=out["values"],
        rows=1,
        vocab_ranges=head.weights.vocab_ranges,
        packed=out["packed"],
    )
    return logits, (candidates, out["row"], out["greedy"], out["token"])


def _routed_by_lm_head(*_args, **_kwargs):
    raise RuntimeError("lm_sample runs through Qwen38TTNNLMHead.bind_sampling")


register(
    FusedKernel(
        name=NAME,
        replaces="the decode LM head (lm_head) and the sampling chain's TAIL epilogue (lm_tail) as one program: the "
        "workers scan their own logits tiles, the exchange core merges, gathers and samples (BITWISE: lm_head's and "
        "lm_tail's arithmetic)",
        tolerance=BITWISE,
        fused=_routed_by_lm_head,
        composed=_routed_by_lm_head,
    )
)
