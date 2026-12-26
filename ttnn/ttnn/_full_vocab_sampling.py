# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traceable full-vocabulary sampling on Blackhole and Wormhole meshes."""

from __future__ import annotations

import copy
import math
import struct
from collections.abc import Sequence
from pathlib import Path

import ttnn

_ROWS = 32
# Match the worker buffers in distributed.cpp. Each BF16 bit pattern has
# a packed count and token index. Each high byte has a 64-bit page sum.
_HISTOGRAM_BYTES = (1 << 16) * 4
_TOTALS_WORDS = 256 * 2 + 16  # Page sums, then an aligned occupancy bitmap.
_CONTROL_WORDS = 16
_Q = 1 << 32
_KERNEL = Path("cpp/ttnn/operations/reduction/sampling/device/kernels/full_vocab/distributed.cpp")


def _kernel_path() -> str:
    # Wheels bundle ttnn/cpp below the Python package. In a source checkout
    # ttnn/cpp and ttnn/ttnn are siblings.
    package = Path(__file__).resolve().parent
    bundled = package / "ttnn" / _KERNEL
    return str(bundled if bundled.is_file() else package.parent / _KERNEL)


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


# Two 256-entry Q31 tables for the fractional bytes of exp2.
_EXP2 = [round(2 ** (31 - i / scale)) for scale in (256, 65536) for i in range(256)]


def _controls(top_k, top_p, temperature, min_p, seeds, counters, active):
    import torch

    columns = (top_k, top_p, temperature, min_p, seeds, counters, active)
    if any(len(column) != _ROWS for column in columns):
        raise ValueError("Expected 32 entries in each column of sampling controls")
    records = []
    for r, (k, p, temperature, min_p, seed, counter, live) in enumerate(zip(*columns)):
        if any(type(x) is not int or not 0 <= x < _Q for x in (seed, counter)):
            raise ValueError(f"Expected uint32 seed and counter at row {r}, got {seed}, {counter}")
        if type(live) is not bool:
            raise ValueError(f"Expected a boolean active mask at row {r}, got {live}")
        try:
            p, temperature, min_p = map(_f32, (p, temperature, min_p))
        except (OverflowError, struct.error) as error:
            raise ValueError(f"Expected FP32 sampling controls at row {r}") from error
        if not (type(k) is int and -1 <= k < _Q and 0 < p <= 1 and 0 <= min_p <= 1 and 0 <= temperature < math.inf):
            raise ValueError(f"Invalid k, p, temperature or min_p at row {r}: {k}, {p}, {temperature}, {min_p}")
        inv = 1 / temperature if temperature else 0
        if inv > 3.4028234663852886e38:
            raise ValueError("Inverse temperature must fit FP32")
        # Compare the unscaled BF16 gap with -temperature * log(min_p).
        # Preserve the residual for gaps equal to the nearest FP32 value.
        bound = -temperature * math.log(min_p) if min_p else 0.0
        scale = 0.25 if bound > 3.4028234663852886e38 else 1.0
        bound = min(bound * scale, 3.4028234663852886e38)
        upper = _f32(bound)
        mantissa, exponent = math.frexp(inv * math.log2(math.e))

        # Keep 40 fractional bits through the score subtraction. A single
        # FP32 multiplier can move a top-p cutoff by an entire tied token.
        multiplier = min(round(mantissa * 2**40), 2**40 - 1)
        # One 64-byte control page per row. The kernel increments word 5,
        # reports invalid scores in word 13, and leaves the other words intact.
        records.append(
            [
                max(0, k),
                _bits(p) if p < 1 else 0,
                _bits(inv),
                _bits(upper) if min_p else 0xFF800000,
                seed,
                counter,
                multiplier >> 32,
                int(not live),
                multiplier & 0xFFFFFFFF,
                max(0, 134 - exponent),
                _bits(bound - upper),
                _bits(scale),
                round(-math.log2(min_p) * 2**24) if min_p else 0,
                0,
                0,
                0,
            ]
        )
    table = torch.tensor(_EXP2, dtype=torch.int64).view(_ROWS, _CONTROL_WORDS)
    return torch.cat((torch.tensor(records, dtype=torch.int64), table)).int()


def _allocate(device, rows, cols):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, cols]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )


class SamplingState:
    """Persistent sampling controls and workspace for a single queue and trace.

    Create this object outside capture and keep it alive until trace release.
    Each chip holds a contiguous shard of the vocabulary in increasing mesh
    order, with padding at the end of the last shard. The initial rows are
    greedy. Use update before replay to replace all controls and draw counters.
    """

    @staticmethod
    def short_eligible(*, top_k: Sequence[int], temperature: Sequence[float]) -> bool:
        """Return whether every row is greedy or has a positive k at most 64."""
        return all(t == 0 or 1 <= k <= 64 for k, t in zip(top_k, temperature, strict=True))

    @staticmethod
    def _workers_per_row(device: ttnn.MeshDevice) -> int:
        # Each Tensix contributes two data movement processors. Keep the
        # number of stages and the trace selection identical on both chips.
        return 6 if ttnn.device.is_blackhole(device) else 4

    @classmethod
    def supports_device(cls, device: ttnn.MeshDevice) -> bool:
        """Check architecture, tensor-parallel layout and compute grid before allocating state."""
        grid = device.compute_with_storage_grid_size()
        return (
            (ttnn.device.is_blackhole(device) or ttnn.device.is_wormhole_b0(device))
            and tuple(device.shape) in ((1, 1), (1, 2), (1, 4), (1, 8))
            and grid.x * grid.y * 2 >= _ROWS * cls._workers_per_row(device)
        )

    @classmethod
    def supports_layout(cls, device: ttnn.MeshDevice, *, vocab_size: int, padded_vocab_size: int) -> bool:
        """Require whole tiles per chip and 16-bit occurrence counts per worker."""
        chips = device.get_num_devices()
        return (
            cls.supports_device(device)
            # Q44 total mass must fit in 63 bits. The tie count search uses 19 bits.
            and 0 < vocab_size <= padded_vocab_size < (1 << 19)
            and padded_vocab_size % (32 * chips) == 0
            and padded_vocab_size <= 65504 * cls._workers_per_row(device) * chips
        )

    def __init__(self, device: ttnn.MeshDevice, *, vocab_size: int, shard_width: int, short: bool):
        chips = device.get_num_devices()
        if type(short) is not bool or type(shard_width) is not int or type(vocab_size) is not int:
            raise TypeError("Expected integer vocabulary and shard sizes and a boolean short")
        if not self.supports_layout(device, vocab_size=vocab_size, padded_vocab_size=shard_width * chips):
            raise ValueError(
                f"Unsupported sampling layout on {device.arch()} {device.shape} with vocabulary size {vocab_size} "
                f"and tile-aligned shard width {shard_width}"
            )
        self._workers = self._workers_per_row(device)
        units = self._workers * _ROWS
        grid = device.compute_with_storage_grid_size()
        self._device = device
        self._short = short
        self._vocab = vocab_size
        self._width = shard_width
        self._chips = chips
        self._coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(units // 2)]
        self._span = ((shard_width // 32 + self._workers - 1) // self._workers) * 32
        self._stages = (0, 5, 6) if short else tuple(range(7))
        self._sizes = (144, 0, 0, 0, 0, 16, 32) if short else (272, 272, _TOTALS_WORDS, 272, 272, 16, 32)
        # One 64K histogram per worker on the general path, plus two-byte
        # occurrence links for resolving ties on both paths.
        self._hist = _allocate(device, units * ((0 if short else 256) + (self._span + 511) // 512), 256)
        self._totals = _allocate(device, 1 if short else units, _TOTALS_WORDS)
        self._buffers = {stage: _allocate(device, units, self._sizes[stage]) for stage in self._stages[:-1]}
        self._controls = self._initial_controls()

    def for_warmup(self) -> SamplingState:
        """Share scratch buffers but use independent greedy controls for compilation.

        The caller must serialize use of the two states on the same queue.
        """
        state = copy.copy(self)
        state._controls = self._initial_controls()
        return state

    def _initial_controls(self):
        ones, zeros = [1] * _ROWS, [0] * _ROWS
        return ttnn.from_torch(
            _controls(ones, ones, zeros, zeros, zeros, zeros, [True] * _ROWS),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self._device),
            device=self._device,
        )

    @property
    def short(self) -> bool:
        return self._short

    @property
    def controls(self) -> ttnn.Tensor:
        """Device control pages for diagnostics. Use update to modify them."""
        return self._controls

    def check_errors(self) -> None:
        """Synchronize one replica and check the last draw before updating or reusing this state.

        Call outside trace capture. Inactive rows never set the error word.
        """
        replica = ttnn.get_device_tensors(self._controls)[0]
        errors = ttnn.to_torch(replica)[:_ROWS, 13].tolist()
        if any(errors):
            rows = [r for r, error in enumerate(errors) if error]
            raise RuntimeError(f"Invalid sampling logits in rows {rows}: NaN, positive infinity or no finite score")

    def read_rng_state(self) -> tuple[list[int], list[int]]:
        """Read the replicated seeds and next draw counters outside trace capture."""
        replica = ttnn.get_device_tensors(self._controls)[0]
        words = ttnn.to_torch(replica).long()[:_ROWS, 4:6] % _Q
        return words[:, 0].tolist(), words[:, 1].tolist()

    def update(
        self,
        *,
        top_k: Sequence[int],
        top_p: Sequence[float],
        temperature: Sequence[float],
        min_p: Sequence[float],
        seeds: Sequence[int],
        counters: Sequence[int],
        active: Sequence[bool],
    ) -> None:
        """Upload 32 rows outside capture, preserving the device buffer address.

        Provide one uint32 seed and pre-draw counter per slot. Zero and -1
        disable top-k. A zero temperature or k=1 selects the first maximum.
        """
        words = _controls(top_k, top_p, temperature, min_p, seeds, counters, active)
        if self.short and not self.short_eligible(top_k=top_k, temperature=temperature):
            raise ValueError("Short sampling requires greedy rows or top_k in [1, 64]")
        host = ttnn.from_torch(
            words, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self._device)
        )
        ttnn.copy_host_to_device_tensor(host, self._controls)

    def _launch(self, stage, logits, src, dst):
        in_words = self._sizes[0] if self.short and stage == 5 else self._sizes[stage - 1] if stage else 16
        out_words = self._sizes[stage]
        tensors = [logits, self._controls, self._hist, src, dst, self._totals]
        ct = [stage, self._width, self._vocab, self._workers, self._chips, in_words, out_words, 0, int(self.short)]
        for t in tensors:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        mp = ttnn.MeshProgramDescriptor()
        coords = self._coords[:32] if stage == 6 else self._coords
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        # L1 also holds the row controls, two exponent tables and alignment slack.
        control_bytes = (_CONTROL_WORDS + len(_EXP2)) * 4
        aligned_control_bytes = ((control_bytes + 511) // 512) * 512
        size = _HISTOGRAM_BYTES + aligned_control_bytes + 4 * (in_words * self._workers * self._chips + out_words)
        if stage == 0:
            size += 1024 + 4 * self._span + ((self._span + 511) // 512) * 1024
        elif stage == 5:
            size += 8192
        # Each Tensix core uses two independent data movement processors.
        # Each processor has its own L1 buffer and contiguous token range.
        processors = [(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0)]
        if stage != 6:
            processors.append((ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1))
        if size * len(processors) > 1400000:
            raise ValueError("Too much L1 scratch")
        buffers = [
            ttnn.CBDescriptor(
                total_size=size,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=size)],
            )
            for i in range(len(processors))
        ]
        for chip in range(self._chips):
            kernels = []
            for idx, (processor, noc) in enumerate(processors):
                args = ttnn.RuntimeArgs()
                ptrs = [t.buffer_address() for t in tensors]
                for i, c in enumerate(coords):
                    args[c.x][c.y] = ptrs + [i * self._workers if stage == 6 else i * 2 + idx, chip]
                ct[7] = idx
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=_kernel_path(),
                        core_ranges=cores,
                        compile_time_args=ct.copy(),
                        runtime_args=args,
                        config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc),
                    )
                )
            mc = ttnn.MeshCoordinate(0, chip)
            mp[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers)
        ttnn.generic_op(tensors, mp)


def _validate(tensor, state, shape, dtype, layout):
    if (
        not ttnn.is_tensor_storage_on_device(tensor)
        or not tensor.is_allocated()
        or tensor.device() != state._device
        or tuple(tensor.shape) != shape
        or tuple(tensor.padded_shape) != shape
        or tensor.dtype != dtype
        or tensor.layout != layout
        or tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG
    ):
        raise ValueError(f"Expected {shape} {dtype} {layout} in interleaved DRAM on the sampling mesh")


def sample_full_vocab(
    logits: ttnn.Tensor, state: SamplingState, *, output_tensor: ttnn.Tensor | None = None
) -> ttnn.Tensor:
    """Sample 32 tiled BF16 rows on a 1x1, 1x2, 1x4 or 1x8 Blackhole or Wormhole mesh.

    Each chip needs at least 96 compute cores on Blackhole or 64 on Wormhole.

    The local input shape is [1, 1, 32, shard_width]. Apply temperature,
    min-p relative to the maximum, top-k including ties, then top-p with
    increasing global ID for ties. This tie order can differ from host
    samplers that sort equal logits unstably. Weights use fixed-point
    arithmetic and the top-p cutoff uses the FP32 request value.
    Draw one ID per active stochastic row.
    The returned [1, 1, 1, 32] row-major UINT32 tensor is replicated on
    each chip. All tensors use interleaved DRAM.

    Inactive rows and rows with NaN, positive infinity or no finite score
    return zero and do not advance their counter. Invalid active rows set
    controls[row, 13] to one. Use negative infinity for masked tokens.
    Call state.check_errors() after replay for synchronous validation.
    TTNN comparison mode also checks eager calls outside capture.
    The operation mutates the state. Do not share it between concurrent calls.
    """
    _validate(logits, state, (1, 1, 32, state._width), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    if not ttnn.operations.core._is_default_tile(logits.tile):
        raise ValueError(f"Expected non-transposed 32x32 tiles, got {logits.tile}")
    if output_tensor is None:
        output_tensor = _allocate(state._device, 1, 32)
    else:
        _validate(output_tensor, state, (1, 1, 1, 32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    # Stage zero needs no preceding data. Reuse the final reduction buffer
    # for its unused source argument to keep one device-kernel signature.
    src = state._buffers[5]
    for stage in state._stages:
        dst = output_tensor if stage == 6 else state._buffers[stage]
        state._launch(stage, logits, src, dst)
        src = ttnn.all_gather(dst, dim=2) if state._chips > 1 and stage != 6 else dst
    if ttnn.CONFIG.enable_comparison_mode and not ttnn.is_trace_capture_active(state._device):
        state.check_errors()
    return output_tensor
