# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""BlockTopKRouting's mean16 and fold16 reduce modes (models/tt_dit/layers/block_topk_routing.py) on device vs the CPU
reference of block scoring (models/tt_dit/layers/block_scoring_reference.py), on contiguous token layouts.

`test_reduce`, per mode and rows per device, every device with its own Q and K:

* the reduced Q and the reduced K of every device against the reference, computed in float32 from the same bf16
  inputs and rounded to bf16 (`_check` states the rule per mode), on a full request, on a shorter one whose last real
  cell is ragged and whose last shard is all padding, and, on the quick shapes, on random per-block counts;
* every device's gathered copy of a shard is the source device's reduced K, bit for bit;
* a second eager call and replays of a two-call capture reproduce the first call;
* the shorter request is written in place under the capture: the replay and an eager call honour it without a new
  program, and writing the full request back restores the first result;
* an all-gather over the same links completes afterwards.

`test_one_call_capture`: replays of a capture of ONE call, never synchronized, each with another K. Every replay
gathers into the same buffer, so the check is that no device receives a peer's shard of the next replay while it still
reads the gathered K of the current one (the start barrier of `BlockTopKRouting._gather`).

`test_mean16_bound`: mean16 on cells built against the matrix engine's rounding (`_built_cells`, `WORST_CELL`): every
element stays within MEAN_BOUND, the limit for any input.

`test_inputs_refused`: a Q or K that is not bf16 tiles of the shard's shape raises at both entry points of the reduce
modes instead of being reduced as other bytes.

Run (Galaxy): pytest models/tt_dit/tests/models/minimax_h3/test_block_reduce_modes.py -k "4x8 and quick" -s --tb=short
(the others by name: -k test_one_call_capture, -k test_mean16_bound, -k test_inputs_refused).
"""

from __future__ import annotations

import math

import pytest
import torch
from loguru import logger

import ttnn

from ....layers.block_scoring_reference import dba_fold, subblock_pool
from ....layers.block_topk_routing import BLOCK, CELL, FOLD_PLANES, BlockTopKRouting, RoutingRequest
from ....parallel.manager import CCLManager
from ....utils.tensor import from_torch
from .common import _BH_ONLY, _ring_8k

RING_4X8 = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology"),
    [
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**_ring_8k, "trace_region_size": 50_000_000},
            ttnn.Topology.Ring,
            id="4x8sp1tp0nl2_ring",
            marks=_BH_ONLY,
        ),
    ],
    indirect=["mesh_device", "device_params"],
)

HEADS = 14
HEAD_DIM = 128
# Rows the shorter request ends before the last shard: a ragged last cell of 16 - 83 % 16 = 13 real rows.
SHORT_BY = 83
QUICK_ROWS = (512, 1184)
# mean16: the largest error allowed beyond one bf16 step, as a fraction of the cell's largest term (`_check`), on the
# random inputs of `test_reduce` (measured there: up to 3e-3). It is not a limit for every input: see MEAN_BOUND.
MEAN_TOLERANCE = 2.0**-7
# mean16: the same error on any input (finite, in the normal range). The matrix engine adds the 16 weighted rows of a
# cell as two groups of 8 and rounds every term to 10 bits below the largest of its group, half a unit (2^-11 of
# that term) at most each: 14 small terms, and a few percent more from the low mantissa bits, are under 15 * 2^-11 of
# the cell's largest term. Packing to bf16 adds less than that again whenever the result is more than one step off,
# so the total is under 30 * 2^-11 < 2^-6. `WORST_CELL` reaches 1.3 * 2^-7.
MEAN_BOUND = 2.0**-6
# A full cell (bf16 bits of its 16 rows) whose mean16 result is two bf16 steps and 1.3 * 2^-7 of the largest term from
# the mean: 1 and 1, -1 lead the two groups of 8, and every other row moves the same way when it is rounded 10 bits
# below them (2^-11 counts as 2^-10, -1.9375 * 2^-12 is dropped).
WORST_CELL = (0x3F80, 0x3A00, 0x3A00, 0x3A00, 0x3A00, 0xB9F8, 0xB9F8, 0xB9F8) + (0x3F80, 0xBF80) + (0xB9F8,) * 6
# test_one_call_capture: replays per pass, and the stage between the two reads of a call's gathered K: STAGE_RUNS reduce
# programs of STAGE_ROWS rows, with real rows on the odd ring positions only (about 2.5 ms there, 1.5 ms on the even
# ones, which therefore reach the next replay first).
REPLAYS = 200
STAGE_ROWS = 2560
STAGE_RUNS = 50
ROWS = [
    pytest.param(512, id="quick-512"),
    pytest.param(1184, id="quick-1184"),
    pytest.param(4736, id="prod-4736"),
    pytest.param(9216, id="prod-9216"),
    pytest.param(13696, id="prod-13696"),
    pytest.param(9184, id="prod-9184"),
    pytest.param(13664, id="prod-13664"),
]


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int16)


def _ordinal(bits: torch.Tensor) -> torch.Tensor:
    """bf16 bit patterns (int16) as integers ordered like their values, one apart for neighbouring values."""
    b = bits.to(torch.int32)
    return torch.where(b < 0, -(b & 0x7FFF), b)


def _request(counts: torch.Tensor) -> RoutingRequest:
    """The reduce modes read only ``counts``; the routing fields are filled so that ``update`` accepts them."""
    real = counts > 0
    return RoutingRequest(counts=counts, candidate=real, exempt=torch.zeros_like(real), scored=real, k=1)


class _Case:
    """One shape on the mesh: per-device Q and K (all different) on host and device, readback and the reference."""

    def __init__(
        self, mesh_device, sp_axis: int, tp_axis: int, rows: int, mode: str, *, seed: int, data: tuple | None = None
    ) -> None:
        self.mesh_device, self.sp_axis, self.tp_axis = mesh_device, sp_axis, tp_axis
        self.shape = tuple(mesh_device.shape)
        self.sp, self.tp = self.shape[sp_axis], self.shape[tp_axis]
        self.rows, self.mode = rows, mode
        self.nb_pad = _round_up(-(-rows // BLOCK), 32)
        self.cells = rows // CELL
        self.cells_pad = _round_up(self.cells, 32)
        torch.manual_seed(seed)
        # [S, TP * HEADS, rows, D]: dim 0 is sharded along the ring, dim 1 across it, HEADS heads per device. Random
        # unless ``data`` gives Q and K.
        if data is None:
            data = tuple(torch.randn(self.sp, self.tp * HEADS, rows, HEAD_DIM).bfloat16() for _ in range(2))
        self.q, self.k = data
        self.device = [self.upload(x) for x in (self.q, self.k)]

    def upload(self, x: torch.Tensor) -> ttnn.Tensor:
        """A host tensor [S, TP * HEADS, rows, D] on the mesh, every device its own slice."""
        return from_torch(
            x.float(),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            mesh_axes=[self.sp_axis, self.tp_axis, None, None],
        )

    def counts(self, logical_rows: int) -> torch.Tensor:
        """Per-block real rows [S, nb_pad] of a sequence of ``logical_rows`` rows laid out shard after shard."""
        per_shard = (logical_rows - torch.arange(self.sp) * self.rows).clamp(0, self.rows)
        return (per_shard[:, None] - torch.arange(self.nb_pad) * BLOCK).clamp(0, BLOCK).to(torch.int32)

    def random_counts(self, seed: int) -> torch.Tensor:
        """Every block with its own count of real rows, from 0 to the rows it has."""
        capacity = (self.rows - torch.arange(self.nb_pad) * BLOCK).clamp(0, BLOCK)
        draw = torch.randint(0, BLOCK + 1, (self.sp, self.nb_pad), generator=torch.Generator().manual_seed(seed))
        return torch.minimum(draw, capacity).to(torch.int32)

    def read(self, t: ttnn.Tensor, devices: list[int] | None = None) -> torch.Tensor:
        """The bf16 bits of a mesh tensor [1, H, R, C] on ``devices`` (row-major mesh order; all by default):
        int16 [n, H, R, C]."""
        tensors = ttnn.get_device_tensors(t)
        devices = list(range(len(tensors))) if devices is None else devices
        return torch.stack([_bits(ttnn.to_torch(tensors[i])[0]) for i in devices])

    def grid(self, per_device: torch.Tensor) -> torch.Tensor:
        """[devices, H, R, C] in row-major mesh order as [S, TP * H, R, C], the layout of the host inputs."""
        out = per_device.reshape(*self.shape, *per_device.shape[1:])
        if self.sp_axis == 1:
            out = out.permute(1, 0, 2, 3, 4)
        return out.reshape(self.sp, self.tp * HEADS, *per_device.shape[2:])

    def device_order(self, grid: torch.Tensor) -> torch.Tensor:
        """The inverse of ``grid``."""
        out = grid.reshape(self.sp, self.tp, HEADS, *grid.shape[2:])
        if self.sp_axis == 1:
            out = out.permute(1, 0, 2, 3, 4)
        return out.reshape(self.sp * self.tp, HEADS, *grid.shape[2:])

    def reference(self, counts: torch.Tensor) -> dict:
        """``q`` and ``k``: the float32 reference [S, TP * H, cells_pad, C]; ``n``: real rows per cell [S, cells_pad].

        fold16: ``dba_fold`` with the missing rows as zeros. mean16: ``subblock_pool`` on full cells and, on ragged
        cells, the sum of the real rows over their number n; ``q_model`` and ``k_model`` hold what the device is to
        compute, the sum of the real rows times bf16(1 / n) (the same value on full cells), and ``q_scale`` and
        ``k_scale`` the largest term of that sum."""
        S, heads, rows, D = self.q.shape
        row = torch.arange(rows)
        valid = (row % BLOCK) < counts[:, row // BLOCK].long()
        n = valid.reshape(S, self.cells, CELL).sum(-1)
        masked = [
            torch.where(valid[:, None, :, None], x.float(), 0.0).reshape(S * heads, rows, D) for x in (self.q, self.k)
        ]
        out = {"n": torch.nn.functional.pad(n, (0, self.cells_pad - self.cells))}
        if self.mode == "fold16":
            reduced = dba_fold(*masked, CELL, torch.float32)
        else:
            per_cell = n.repeat_interleave(heads, dim=0)[:, :, None].clamp(min=1)
            means = subblock_pool(*masked, CELL, torch.float32)
            reduced = [torch.where(per_cell == CELL, mean, mean * CELL / per_cell) for mean in means]
            weight = (1.0 / per_cell).bfloat16().float()
            for name, x in zip("qk", masked):
                terms = x.reshape(S * heads, self.cells, CELL, D) * weight[..., None]
                out[f"{name}_model"] = self._pad(terms.sum(2))
                out[f"{name}_scale"] = self._pad(terms.abs().amax(2))
        for name, x in zip("qk", reduced):
            out[name] = self._pad(x)
        return out

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        """[S * heads, cells, C] as [S, heads, cells_pad, C], the pad cells zero."""
        x = x.reshape(self.sp, -1, self.cells, x.shape[-1])
        return torch.nn.functional.pad(x, (0, 0, 0, self.cells_pad - self.cells))


def _check(
    case: _Case, name: str, device: torch.Tensor, ref: dict, label: str, tolerance: float = MEAN_TOLERANCE
) -> None:
    """Device bits [S, TP * H, cells_pad, C] against the reference of tensor ``name``.

    Cells without a real row are zero in both modes. The device packs its fp32 accumulator to bf16 with ties away from
    zero, where the reference rounds to nearest-even, so equality with the reference is out of reach: about one sum
    of two bf16 values in ten is such a tie.

    fold16: every element is the reference's bf16 value or one of its two bf16 neighbours. A fold is a sum of two
    values, which the matrix engine adds exactly but for the low bits of a much smaller addend; logged are the
    fractions equal to the reference and to the float32 reference rounded with ties away from zero.

    mean16: the matrix engine sums the 16 terms of a cell keeping about 11 bits below the largest one, so a mean much
    smaller than its terms is off by more than one bf16 step (measured: up to 3e-3 of the largest term on random
    inputs). Every element is within one bf16 step of the model (the sum of the real rows times bf16(1 / n), which on
    full cells is the reference) or within ``tolerance`` of the cell's largest term: MEAN_TOLERANCE on random inputs,
    MEAN_BOUND on any input (`test_mean16_bound`). On ragged cells bf16(1 / n) is not 1 / n, and the distance to the
    true mean is logged."""
    n = ref["n"][:, None, :, None].expand_as(device)
    assert not (device[n == 0] & 0x7FFF).any(), f"{label} {name}: a cell without a real row is not zero"
    real = n > 0
    steps = (_ordinal(device) - _ordinal(_bits(ref[name].bfloat16()))).abs()
    ties_away = ((ref[name].contiguous().view(torch.int32) + 0x8000) >> 16).to(torch.int16)
    line = (
        f"{int(real.sum())} elements of real cells, {float((steps[real] == 0).float().mean()):.6f} equal to the "
        f"reference, {float((steps[real] <= 1).float().mean()):.6f} within one step, worst {int(steps.max())} steps; "
        f"{float((device == ties_away)[real].float().mean()):.6f} equal with ties away from zero"
    )
    if case.mode == "fold16":
        assert int(steps.max()) <= 1, f"{label} {name}: {int((steps > 1).sum())} elements beyond one bf16 step"
    else:
        model, scale = ref[f"{name}_model"], ref[f"{name}_scale"]
        near = (_ordinal(device) - _ordinal(_bits(model.bfloat16()))).abs() <= 1
        error = (device.contiguous().view(torch.bfloat16).float() - model).abs()
        ok = near | (error <= tolerance * scale)
        worst = float((error / scale.clamp(min=1e-30))[real & ~near].max()) if bool((real & ~near).any()) else 0.0
        line += f"; beyond one step of the model {int((~near).sum())}, at most {worst:.2e} of the largest term"
        ragged = real & (n < CELL)
        if ragged.any():
            line += (
                f"; {int(ragged.sum())} on ragged cells, at most {int(steps[ragged].max())} steps from the true mean"
            )
        assert bool(ok.all()), f"{label} {name}: {int((~ok).sum())} elements beyond the tolerance"
    logger.info(f"{label}, reduced {name} [{case.mode}, rows {case.rows}]: {line}")


def _check_gathered(case: _Case, gathered: torch.Tensor, local_k: torch.Tensor, label: str) -> None:
    """Every device's slot of shard s ([S, TP * H, S * cells_pad, C] bits) is the reduced K of the device at ring
    position s in its own row of the mesh ([S, TP * H, cells_pad, C] bits)."""
    S, heads, _, C = gathered.shape
    slots = gathered.reshape(S, heads, S, case.cells_pad, C)
    source = local_k.permute(1, 0, 2, 3)[None].expand(S, -1, -1, -1, -1)
    assert torch.equal(slots, source), f"{label}: a gathered shard differs from its source device's reduced K"


@RING_4X8
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("mode", ["mean16", "fold16"])
def test_reduce(mesh_device, sp_axis, tp_axis, num_links, topology, mode, rows, reset_seeds):
    case = _Case(mesh_device, sp_axis, tp_axis, rows, mode, seed=0)
    sp = case.sp
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    routing = BlockTopKRouting(
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        sp_axis=sp_axis,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        rows=rows,
        k_max=1,
        reduce=mode,
    )
    reduced_dim = HEAD_DIM * (FOLD_PLANES if mode == "fold16" else 1)
    assert (routing.cells_pad, routing.reduced_dim) == (case.cells_pad, reduced_dim)
    # The repeat checks read the gathered K of every device on the quick shapes, of one device per mesh row on the
    # production ones (each at another ring position).
    every = list(range(sp * case.tp))
    some = every if rows in QUICK_ROWS else [r * sp + (3 * r + 1) % sp for r in range(case.tp)]

    def check_request(out: dict, counts: torch.Tensor, label: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Every device's reduced Q, reduced K and gathered K against the reference of ``counts``; returns the
        reduced Q and the gathered K."""
        ref = case.reference(counts)
        ttnn.synchronize_device(mesh_device)
        q_red, k_red, gathered = (
            case.grid(case.read(t)) for t in (out["reduced_q"], routing._reduced[1], out["reduced_k"])
        )
        assert tuple(gathered.shape[2:]) == (sp * case.cells_pad, reduced_dim), gathered.shape
        _check(case, "q", q_red, ref, label)
        _check(case, "k", k_red, ref, label)
        _check_gathered(case, gathered, k_red, label)
        return q_red, gathered

    def check_same(out: dict, first: tuple[torch.Tensor, torch.Tensor], label: str) -> None:
        ttnn.synchronize_device(mesh_device)
        assert torch.equal(case.grid(case.read(out["reduced_q"])), first[0]), f"{label}: reduced Q differs"
        gathered = case.read(out["reduced_k"], some)
        assert torch.equal(gathered, case.device_order(first[1])[some]), f"{label}: gathered reduced K differs"

    full = case.counts(sp * rows)
    short = case.counts((sp - 1) * rows - SHORT_BY)
    routing.update(_request(full), traced=False)
    first = check_request(routing(*case.device), full, "eager")
    check_same(routing(*case.device), first, "second eager call")
    # An in-place update copies on the device: run its copy programs once before counting the program cache.
    routing.update(_request(full), traced=True)
    entries = mesh_device.num_program_cache_entries()

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outs = [routing(*case.device) for _ in range(2)]
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    for _ in range(3):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
    for i, out in enumerate(outs):
        check_same(out, first, f"call {i} of the replayed capture")

    routing.update(_request(short), traced=True)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    shorter = check_request(outs[0], short, "shorter request in place, replay")
    check_same(outs[1], shorter, "call 1 of the replay after the in-place change")
    check_same(routing(*case.device), shorter, "eager call after the in-place change")
    assert mesh_device.num_program_cache_entries() == entries, "the in-place change of the counts built a program"

    if rows in QUICK_ROWS:
        random_counts = case.random_counts(seed=1)
        routing.update(_request(random_counts), traced=True)
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        check_request(outs[1], random_counts, "random block counts in place, replay")

    routing.update(_request(full), traced=True)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    for i, out in enumerate(outs):
        check_same(out, first, f"call {i} after writing the full request back")
    ttnn.release_trace(mesh_device, trace_id)
    assert mesh_device.num_program_cache_entries() == entries, "a later call built a program"

    probe = torch.randn(sp, 1, 32, 32).bfloat16()
    gathered = ccl_manager.all_gather_persistent_buffer(
        from_torch(probe.float(), device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[sp_axis, None, None, None]),
        dim=2,
        mesh_axis=sp_axis,
    )
    ttnn.synchronize_device(mesh_device)
    expected = _bits(probe.reshape(1, sp * 32, 32))
    for i in some:
        got = _bits(ttnn.to_torch(ttnn.get_device_tensors(gathered)[i])[0])
        assert torch.equal(got, expected), "the all-gather after the replays differs"


def _ring_position(case: _Case, device: int) -> tuple[int, int]:
    """(position across the ring, ring position) of a device in row-major mesh order."""
    coord = divmod(device, case.shape[1])
    return coord[case.tp_axis], coord[case.sp_axis]


@RING_4X8
@pytest.mark.parametrize(
    ("mode", "rows"), [pytest.param("mean16", 4736, id="mean16-4736"), pytest.param("fold16", 512, id="fold16-512")]
)
def test_one_call_capture(mesh_device, sp_axis, tp_axis, num_links, topology, mode, rows, reset_seeds):
    """Replays of a capture of ONE call, with another K per replay and no synchronization between them.

    Every replay gathers into the same ping-pong buffer and the devices run their replays independently, so a device
    that is ahead must not send its shard of replay n + 1 into a neighbour's buffer while that neighbour still reads
    the gathered K of replay n. Captured: the call, a copy of its gathered K, a stage that takes about 1 ms longer on
    the odd ring positions than on the even ones, a second copy, and flag += |first copy - second copy|. After REPLAYS
    replays that alternate between two K, the flag is zero on every device and the second copy is the gathered K of
    the last K. A pass that synchronizes after every replay comes first (it checks the test itself), then two that
    never do."""
    case = _Case(mesh_device, sp_axis, tp_axis, rows, mode, seed=0)
    sp = case.sp
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)

    def make(rows: int, mode: str) -> BlockTopKRouting:
        return BlockTopKRouting(
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
            num_heads=HEADS,
            head_dim=HEAD_DIM,
            rows=rows,
            k_max=1,
            reduce=mode,
        )

    routing = make(rows, mode)
    routing.update(_request(case.counts(sp * rows)), traced=False)
    q, k_a = case.device
    k_b = case.upload(torch.randn(case.k.shape, generator=torch.Generator().manual_seed(1)).bfloat16())
    k_in = case.upload(case.k)

    def eager(k: ttnn.Tensor, label: str) -> tuple[dict, torch.Tensor]:
        """One eager call on ``k``: its output and every device's gathered K, each shard that of its source device."""
        ttnn.copy(k, k_in)
        out = routing(q, k_in)
        ttnn.synchronize_device(mesh_device)
        local, gathered = (case.read(t) for t in (routing._reduced[1], out["reduced_k"]))
        _check_gathered(case, case.grid(gathered), case.grid(local), label)
        return out, gathered

    out_a, want_a = eager(k_a, "eager, first K")
    out_b, want_b = eager(k_b, "eager, second K")

    shape = list(out_a["reduced_k"].shape)
    first, second, flag, difference, magnitude = (routing._alloc(shape) for _ in range(5))
    zero = from_torch(torch.zeros(shape), device=mesh_device, dtype=ttnn.bfloat16)

    def accumulate() -> None:
        ttnn.subtract(first, second, output_tensor=difference)
        ttnn.abs(difference, output_tensor=magnitude)
        ttnn.add(flag, magnitude, output_tensor=flag)

    def flagged() -> dict:
        """(position across the ring, ring position) of every device with a non-zero flag: its shard slots."""
        ttnn.synchronize_device(mesh_device)
        hit = (case.read(flag) & 0x7FFF) != 0
        slots = hit.reshape(hit.shape[0], HEADS, sp, -1).any(3).any(1)
        return {_ring_position(case, d): s.nonzero().flatten().tolist() for d, s in enumerate(slots) if s.any()}

    # The detector itself: the two eager results (one in each ping-pong buffer) differ in every slot of every device.
    ttnn.copy(zero, flag)
    ttnn.copy(out_a["reduced_k"], first)
    ttnn.copy(out_b["reduced_k"], second)
    accumulate()
    lit = flagged()
    assert len(lit) == len(want_a) and all(len(slots) == sp for slots in lit.values()), f"the flag misses slots: {lit}"

    stage = make(STAGE_ROWS, "mean16")
    stage_counts = torch.zeros(sp, stage.nb_pad, dtype=torch.int32)
    stage_counts[1::2, : STAGE_ROWS // BLOCK] = BLOCK
    stage.update(_request(stage_counts), traced=False)
    stage_in = from_torch(torch.zeros(1, HEADS, STAGE_ROWS, HEAD_DIM), device=mesh_device, dtype=ttnn.bfloat16)
    stage_out = [stage._alloc([1, HEADS, stage.cells_pad, HEAD_DIM]) for _ in range(2)]

    def call() -> None:
        out = routing(q, k_in)
        ttnn.copy(out["reduced_k"], first)
        for _ in range(STAGE_RUNS):
            stage._run_reduce(stage_in, stage_in, None, *stage_out)
        ttnn.copy(out["reduced_k"], second)
        accumulate()

    call()  # every program once before the capture
    ttnn.synchronize_device(mesh_device)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    call()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)

    for label, synchronized in (
        ("synchronized after every replay", True),
        ("never synchronized, first pass", False),
        ("never synchronized, second pass", False),
    ):
        ttnn.copy(zero, flag)
        for n in range(REPLAYS):
            ttnn.copy(k_b if n % 2 else k_a, k_in)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            if synchronized:
                ttnn.synchronize_device(mesh_device)
        mixed = flagged()
        assert not mixed, (
            f"{label}: the gathered K changed between the two reads of a replay on {len(mixed)} devices; "
            f"(position across the ring, ring position): shard slots = {mixed}"
        )
        last = want_b if (REPLAYS - 1) % 2 else want_a
        assert torch.equal(case.read(second), last), f"{label}: the gathered K of the last replay is not that of its K"
        logger.info(
            f"{label} [{mode}, rows {rows}]: {REPLAYS} replays of the one-call capture, the gathered K of a replay "
            f"never changed between its two reads on any of the {len(want_a)} devices"
        )
    ttnn.release_trace(mesh_device, trace_id)


def _built_cells(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Cells built against the matrix engine's rounding, one per element of ``shape``: bf16 [*shape, CELL].

    A cell has 1 to 4 large rows, (1 + m / 128) * 2^e with any sign and mantissa (m = 0 for half of them), and small
    rows around half a unit of the grid the engine rounds to, 10 bits below a large row: 2^-11 of it (counted as a
    whole unit), 1.9375 / 2 or 127 / 128 of that (dropped), 129 / 128, 1.5 or 2 times that, or any mantissa in that
    binade or the one below. In three cells of four the signs make every rounding error point the same way (rows of
    at least half a unit take the cell's sign, smaller ones the other), as in `WORST_CELL`; one small row in 16 is
    zero; e is -16 to 16. Every partial sum of a cell is exact in float32."""
    g = torch.Generator().manual_seed(seed)
    n = math.prod(shape)

    def draw(high: int, columns: int = CELL) -> torch.Tensor:
        return torch.randint(0, high, (n, columns), generator=g)

    def sign(columns: int = CELL) -> torch.Tensor:
        return (2 * draw(2, columns) - 1).float()

    large = torch.rand(n, CELL, generator=g).argsort(1) <= draw(4, 1)
    big = sign() * (1 + draw(2) * draw(128) / 128)
    half = 2.0**-11
    kind = draw(8)
    fixed = torch.tensor([1.0, 1.9375 / 2, 127 / 128, 129 / 128, 1.5, 2.0])[kind.clamp(max=5)]
    magnitude = torch.where(kind < 6, fixed, (1 + draw(128) / 128) / (1 + (kind == 7))) * half
    one_way = torch.where(magnitude >= half, 1.0, -1.0) * sign(1)
    small = torch.where(draw(4, 1) > 0, one_way, sign()) * magnitude * (draw(16) > 0)
    cells = torch.where(large, big, small) * 2.0 ** (draw(33, 1) - 16)
    return cells.reshape(*shape, CELL).bfloat16()


@RING_4X8
def test_mean16_bound(mesh_device, sp_axis, tp_axis, num_links, topology, reset_seeds):
    """mean16 on inputs built against the matrix engine's rounding: every element is within one bf16 step of the
    model or within MEAN_BOUND of the cell's largest term.

    Rows 512, Q and K alike: heads 0 and 1 of every device hold `WORST_CELL` and 2^5 times it in every cell and
    column, the other heads `_built_cells`, one cell per element of the reduced tensors. Checked on the full request
    and, written in place, on random per-block counts (ragged cells, whose weights bf16(1 / n) use every mantissa
    bit)."""
    rows = 512
    cells = rows // CELL
    sp, tp = (tuple(mesh_device.shape)[axis] for axis in (sp_axis, tp_axis))
    worst = torch.tensor(WORST_CELL, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()

    def data(seed: int) -> torch.Tensor:
        x = _built_cells((sp, tp * HEADS, cells, HEAD_DIM), seed).float()
        x[:, 0::HEADS] = worst
        x[:, 1::HEADS] = worst * 32
        return x.permute(0, 1, 2, 4, 3).reshape(sp, tp * HEADS, rows, HEAD_DIM).bfloat16()

    case = _Case(mesh_device, sp_axis, tp_axis, rows, "mean16", seed=0, data=(data(0), data(1)))
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    routing = BlockTopKRouting(
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        sp_axis=sp_axis,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        rows=rows,
        k_max=1,
        reduce="mean16",
    )
    full = case.counts(sp * rows)
    for label, counts in (("built cells", full), ("built cells, random block counts", case.random_counts(seed=1))):
        routing.update(_request(counts), traced=counts is not full)
        out = routing(*case.device)
        ttnn.synchronize_device(mesh_device)
        ref = case.reference(counts)
        q_red, k_red, gathered = (
            case.grid(case.read(t)) for t in (out["reduced_q"], routing._reduced[1], out["reduced_k"])
        )
        if counts is full:
            for name, bits in (("q", q_red), ("k", k_red)):
                for head, factor in ((0, 1), (1, 32)):
                    got = bits[:, head::HEADS, :cells].contiguous()
                    mean = float(worst.double().mean()) * factor
                    error = float((got.view(torch.bfloat16).double() - mean).abs().max())
                    logger.info(
                        f"WORST_CELL x {factor}, reduced {name}: device values "
                        f"{sorted(f'0x{b & 0xFFFF:04x}' for b in got.unique().tolist())}, mean {mean:.7f} = "
                        f"0x{int(_bits(torch.tensor([mean]).bfloat16())[0]) & 0xFFFF:04x}; error at most "
                        f"{error / (factor / CELL * MEAN_TOLERANCE):.3f} x 2^-7 of the largest term"
                    )
        _check(case, "q", q_red, ref, label, MEAN_BOUND)
        _check(case, "k", k_red, ref, label, MEAN_BOUND)
        _check_gathered(case, gathered, k_red, label)


@RING_4X8
@pytest.mark.parametrize("mode", ["mean16", "fold16"])
def test_inputs_refused(mesh_device, sp_axis, tp_axis, num_links, topology, mode, expect_error, reset_seeds):
    """`reduce` and the call of a reduce mode raise on a Q or K that is not bf16 tiles ``[1, H, rows, D]`` in
    interleaved DRAM. The reader fetches 2048 B tile pages, K with the page geometry of Q, so a bf8 K (1088 B tiles)
    used to be reduced with no error: 0.1 % of the reduced K within one bf16 step of its reference, infinities and
    NaN among the rest. After the refused calls the valid one still meets the reference."""
    rows = 512
    case = _Case(mesh_device, sp_axis, tp_axis, rows, mode, seed=0)
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    routing = BlockTopKRouting(
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        sp_axis=sp_axis,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        rows=rows,
        k_max=1,
        reduce=mode,
    )
    full = case.counts(case.sp * rows)
    routing.update(_request(full), traced=False)
    q, k = case.device

    def other(x: torch.Tensor, **spec) -> ttnn.Tensor:
        axes = [sp_axis, tp_axis, None, None]
        return from_torch(x.float(), device=mesh_device, mesh_axes=axes, **{"dtype": ttnn.bfloat16, **spec})

    others = {
        "bfloat8_b": other(case.k, dtype=ttnn.bfloat8_b),
        "row-major": other(case.k, layout=ttnn.ROW_MAJOR_LAYOUT),
        "another shape": other(case.k[:, :, : rows - 32]),
    }
    for label, wrong in others.items():
        with expect_error(ValueError, "k must be a bf16 tile-layout tensor"):
            routing.reduce(q, wrong)
        with expect_error(ValueError, "k must be a bf16 tile-layout tensor"):
            routing(q, wrong)
        with expect_error(ValueError, "q must be a bf16 tile-layout tensor"):
            routing.reduce(wrong, k)
        logger.info(f"[{mode}] K and Q as {label} refused")

    out = routing(q, k)
    ttnn.synchronize_device(mesh_device)
    ref = case.reference(full)
    q_red, k_red, gathered = (
        case.grid(case.read(t)) for t in (out["reduced_q"], routing._reduced[1], out["reduced_k"])
    )
    _check(case, "q", q_red, ref, "after the refused calls")
    _check(case, "k", k_red, ref, "after the refused calls")
    _check_gathered(case, gathered, k_red, "after the refused calls")
