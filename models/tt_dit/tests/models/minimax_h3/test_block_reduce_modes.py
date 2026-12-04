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

Run (Galaxy): pytest models/tt_dit/tests/models/minimax_h3/test_block_reduce_modes.py -k "4x8 and quick" -s --tb=short
"""

from __future__ import annotations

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
# mean16: the largest error allowed beyond one bf16 step, as a fraction of the cell's largest term (`_check`): 16 terms,
# each kept to about 11 bits below the largest.
MEAN_TOLERANCE = 2.0**-7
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

    def __init__(self, mesh_device, sp_axis: int, tp_axis: int, rows: int, mode: str, *, seed: int) -> None:
        self.mesh_device, self.sp_axis, self.tp_axis = mesh_device, sp_axis, tp_axis
        self.shape = tuple(mesh_device.shape)
        self.sp, self.tp = self.shape[sp_axis], self.shape[tp_axis]
        self.rows, self.mode = rows, mode
        self.nb_pad = _round_up(-(-rows // BLOCK), 32)
        self.cells = rows // CELL
        self.cells_pad = _round_up(self.cells, 32)
        torch.manual_seed(seed)
        # [S, TP * HEADS, rows, D]: dim 0 is sharded along the ring, dim 1 across it, HEADS heads per device.
        self.q, self.k = (torch.randn(self.sp, self.tp * HEADS, rows, HEAD_DIM).bfloat16() for _ in range(2))
        self.device = [
            from_torch(x.float(), device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[sp_axis, tp_axis, None, None])
            for x in (self.q, self.k)
        ]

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


def _check(case: _Case, name: str, device: torch.Tensor, ref: dict, label: str) -> None:
    """Device bits [S, TP * H, cells_pad, C] against the reference of tensor ``name``.

    Cells without a real row are zero in both modes. The device packs its fp32 accumulator to bf16 with ties away from
    zero, where the reference rounds to nearest-even, so equality with the reference is out of reach: about one sum
    of two bf16 values in ten is such a tie.

    fold16: every element is the reference's bf16 value or one of its two bf16 neighbours. A fold is a sum of two
    values, which the matrix engine adds exactly but for the low bits of a much smaller addend; logged are the
    fractions equal to the reference and to the float32 reference rounded with ties away from zero.

    mean16: the matrix engine sums the 16 terms of a cell keeping about 11 bits below the largest one, so a mean much
    smaller than its terms is off by more than one bf16 step (measured: up to 3e-3 of the largest term). Every element
    is within one bf16 step of the model (the sum of the real rows times bf16(1 / n), which on full cells is the
    reference) or within MEAN_TOLERANCE of the cell's largest term; on ragged cells bf16(1 / n) is not 1 / n, and the
    distance to the true mean is logged."""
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
        ok = near | (error <= MEAN_TOLERANCE * scale)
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
