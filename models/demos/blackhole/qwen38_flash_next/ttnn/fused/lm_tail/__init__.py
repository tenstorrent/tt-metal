# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``lm_tail``: the sampling chain's TAIL epilogue (greedy_tail scan + merge with the candidate row, the resolve's
all_gather + resolve, the candidate row's all_gather + readback copy, sampler_tail and the token-row copy) as ONE program.

Scan cores (one rectangle of whole columns, common runtime args, core index from the logical position) each take an even
range of the local logits tiles and send their top-32 list to the tail core (``kernels/scan.cpp``). The tail core (0, 0),
which holds the sampler's history shard, merges the lists, all-gathers its 320-byte chunk (packed greedy pair + the
shard's candidate row) over the TP line from inside the program (halfprog Round), and writes the greedy token, the
gathered candidate row and the sampled token as the chain does (``kernels/tail.cpp``; the arithmetic of greedy_tail's
merge and resolve and of sampler_tail's sample, bit for bit). One row (the decode step) only. Opt-in:
``QWEN38_FUSED=lm_tail``; the persistent buffers are created with the sampling chain, before any capture.
"""

from __future__ import annotations

import os

import ttnn

from .. import halfprog
from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "lm_tail"
TP_SIZE = 4
CANDIDATES = 32
PAIR_BYTES = 64
CHUNK = PAIR_BYTES + 8 * CANDIDATES  # 320
SLOT = TP_SIZE * CHUNK
LIST_BYTES = 8 * CANDIDATES
TABLE_SIZE = 65536
TAIL = (0, 0)  # sampler_tail's history shard core
SCAN_X0 = 1
SCAN_COLUMNS_ENV = "QWEN38_LM_TAIL_SCAN_COLUMNS"
DEFAULT_SCAN_COLUMNS = 8
SEM_GO, SEM_LISTS, SEM_PACKED = 0, 1, 2
CB_STAGE = 0
STAGE_PAGE = 4096
SCAN = fp.kernel_source(NAME, "scan.cpp")
TAIL_KERNEL = fp.kernel_source(NAME, "tail.cpp")


def _kernel(source, cores, compile_time_args, runtime_args, common, config, defines=()) -> ttnn.KernelDescriptor:
    return ttnn.KernelDescriptor(
        kernel_source=source,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[int(a) for a in compile_time_args],
        defines=list(defines),
        runtime_args=[(core, [int(a) for a in args]) for core, args in runtime_args],
        common_runtime_args=[int(a) for a in common],
        config=config,
    )


class Resources:
    """Per mesh: the group, the scan rectangle, the tail's round buffers and list outbox (fixed for the mesh's life)."""

    def __init__(self, mesh, history) -> None:
        shard = history.memory_config().shard_spec
        first = shard.grid.ranges()[0].start if shard is not None else None
        if first is None or (int(first.x), int(first.y)) != TAIL or shard.grid.num_cores() != 1:
            raise ValueError(f"lm_tail runs the sampler on core {TAIL}, where its history shard must live: {shard}")
        self.group = halfprog.Group(mesh)
        grid = mesh.compute_with_storage_grid_size()
        self.gx, self.gy = int(grid.x), int(grid.y)
        self.columns = int(os.environ.get(SCAN_COLUMNS_ENV, "") or DEFAULT_SCAN_COLUMNS)
        if not 1 <= self.columns <= min(12, self.gx - SCAN_X0) or self.gy > 10:
            raise ValueError(f"{SCAN_COLUMNS_ENV}={self.columns} does not fit the {self.gx}-column grid")
        self.scan = [(x, y) for y in range(self.gy) for x in range(SCAN_X0, SCAN_X0 + self.columns)]
        self.round = halfprog.RoundBuffers(mesh, TAIL, SLOT)
        self.outbox = halfprog.CoreBuffer(mesh, TAIL, len(self.scan) * LIST_BYTES)
        from .. import started

        # scan cores wait for the tail's raise before writing into its outbox (kernels/started.h)
        self.started = started.started_globals(mesh, (NAME, tuple(self.scan)), halfprog.core_set(self.scan))
        import torch

        # the tail core's stage stamps (AICLK ticks): start, lists in, merged, gathered, resolved, sampled, written
        self.stamps = ttnn.from_torch(
            torch.zeros(1, 1, 1, 16, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.mesh = mesh

    def read_stamps(self, aiclk_mhz: float = 1350.0) -> list[list[float]]:
        """Per device the tail core's marks in µs after its first mark."""

        import torch

        out = []
        for device in ttnn.get_device_tensors(self.stamps):
            row = (ttnn.to_torch(device).reshape(-1).to(torch.int64) & 0xFFFFFFFF).tolist()
            count = row[15]
            out.append([round((row[i] - row[0]) / aiclk_mhz, 2) for i in range(min(count, 15))])
        return out

    def noc(self, core):
        return self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(*core))

    def scan_rect_args(self) -> list[int]:
        start = self.noc((SCAN_X0, 0))
        end = self.noc((SCAN_X0 + self.columns - 1, self.gy - 1))
        return [start.x, start.y, end.x, end.y, len(self.scan)]


def program(logits, tensors: dict, history, res: Resources):
    """``tensors``: shard_start, tie, starts, policy, uniforms, table (inputs), values, indices, packed, row, readback,
    greedy, token, token_io, guard (written)."""

    tiles = int(logits.shape[3]) // fp.TILE
    n = len(res.scan)
    scan_set = halfprog.core_set(res.scan)
    tail_set = halfprog.core_set([TAIL])
    all_set = halfprog.core_set(res.scan + [TAIL])
    tail_noc = res.noc(TAIL)
    scan_stage = -(-(128 * (-(-tiles // n)) + 64 + LIST_BYTES) // 2048)
    cbs = [
        fp.cb_descriptor(CB_STAGE, ttnn.bfloat16, 2048, scan_stage, scan_set),
        fp.cb_descriptor(CB_STAGE, ttnn.float32, STAGE_PAGE, 4, tail_set),
    ]
    semaphores = [fp.semaphore_descriptor(i, all_set) for i in (SEM_GO, SEM_LISTS, SEM_PACKED)]
    scan_ct = [CB_STAGE, CANDIDATES, SEM_GO, SEM_LISTS] + fp.accessor_args(logits)
    scan_common = [logits.buffer_address(), tiles, n, SCAN_X0, 0, res.columns, tail_noc.x, tail_noc.y]
    scan_common += [res.outbox.address(), *res.started]
    fixed = [_kernel(SCAN, scan_set, scan_ct, [], scan_common, ttnn.ReaderConfigDescriptor())]
    order = (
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
    group = res.group
    tail_ct = [group.devices, group.code, n, CANDIDATES, SEM_GO, SEM_LISTS, SEM_PACKED, CB_STAGE, TABLE_SIZE, CHUNK]
    tail_ct += [a for name in order for a in fp.accessor_args(tensors[name])]
    core = ttnn.CoreCoord(*TAIL)

    def exchange(rank, backward, forward):
        base = [rank, *res.round.args(), res.outbox.address(), *res.scan_rect_args(), history.buffer_address()]
        base += [tensors[name].buffer_address() for name in order]
        base += [res.started[0]]
        xs = [res.noc((SCAN_X0 + i, 0)).x for i in range(res.columns)]
        ys = [res.noc((SCAN_X0, j)).y for j in range(res.gy)]
        base += [len(xs), *xs, *[0] * (12 - len(xs)), len(ys), *ys, *[0] * (10 - len(ys))]
        return [
            _kernel(
                TAIL_KERNEL,
                tail_set,
                tail_ct,
                [(core, base + list(backward))],
                [],
                ttnn.ReaderConfigDescriptor(),
                group.defines(),
            ),
            _kernel(
                TAIL_KERNEL,
                tail_set,
                tail_ct,
                [(core, base + list(forward))],
                [],
                ttnn.WriterConfigDescriptor(),
                group.defines(),
            ),
        ]

    return halfprog.mesh_program(group, fixed, cbs, semaphores, exchange_core=TAIL, exchange_kernels=exchange)


class Tail:
    """The fused TAIL epilogue of one sampling chain: ``(candidates, row, greedy_row, token_row)`` as the chain's
    ``_epilogue`` returns them, with the token also written into ``token_row_io``."""

    def __init__(self, lm_head, mesh, candidate_constants, sampler) -> None:
        self.lm_head = lm_head
        self.mesh = mesh
        self.candidate_constants = candidate_constants
        self.sampler = sampler
        self.res = Resources(mesh, sampler.history)

    def admits(self, logits) -> bool:
        return (
            int(logits.global_shape[2]) == 1
            and self.sampler.rows == 1
            and tuple(int(v) for v in self.mesh.shape) == (1, TP_SIZE)
        )

    def __call__(self, logits, token_row_io):
        from models.demos.blackhole.qwen38_flash_next.ttnn import embedding

        head = self.lm_head
        rows = head._validate_logits(logits)
        if rows != 1:
            raise ValueError(f"lm_tail serves the one-row decode step, got {rows} rows")
        mesh = self.mesh
        dram = ttnn.DRAM_MEMORY_CONFIG
        token_constants = head.weights.token_row
        out = {
            "values": fp.allocate((1, 1, 1, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram),
            "indices": fp.allocate((1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram),
            "packed": fp.allocate((1, 1, 1, PAIR_BYTES // 4), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram),
            "row": fp.allocate(embedding.SAMPLING_CANDIDATE_ROW_SHAPE, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram),
            "greedy": fp.allocate(embedding.TOKEN_ROW_SHAPE, ttnn.float32, ttnn.TILE_LAYOUT, mesh, dram),
            "token": fp.allocate(embedding.TOKEN_ROW_SHAPE, ttnn.float32, ttnn.TILE_LAYOUT, mesh, dram),
        }
        tensors = {
            "shard_start": self.candidate_constants.shard_vocab_start,
            "tie": token_constants.owner_tie_break,
            "starts": token_constants.lm_head_vocab_starts,
            "policy": self.sampler.policy_row,
            "uniforms": self.sampler.uniforms,
            "table": self.sampler.weight_table,
            "readback": self.candidate_constants.readback_row,
            "token_io": token_row_io,
            "guard": self.sampler.guard,
            "stamps": self.res.stamps,
            **out,
        }
        history = self.sampler.history
        io = [logits.tensor, self.res.round.land, self.res.outbox.tensor, history, *tensors.values()]
        ttnn.generic_op(io, program(logits.tensor, tensors, history, self.res))
        for name, shape in (("indices", (1, 1, 1)), ("values", (1, 1, 1, 1)), ("packed", (1, 1, 1, PAIR_BYTES // 4))):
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
        return candidates, out["row"], out["greedy"], out["token"]


def _unused(*_args, **_kwargs):
    raise RuntimeError("lm_tail is called through the sampling chain's Tail object")


register(
    FusedKernel(
        name=NAME,
        replaces="the sampling chain's TAIL epilogue (greedy_tail scan + merge with the candidate row, two all_gathers, "
        "the resolve, the readback copy, sampler_tail and the token-row copy) as one program with an in-kernel line "
        "exchange; the RISC arithmetic of greedy_tail and sampler_tail (BITWISE), opt-in",
        tolerance=BITWISE,
        fused=_unused,
        composed=_unused,
    )
)
