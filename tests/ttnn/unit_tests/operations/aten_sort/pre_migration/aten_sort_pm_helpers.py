# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the aten_sort pre-migration suite: case records, inputs, the independent torch reference and the
checks every case runs.

The reference and the comparison are the golden suite's own (``eval/golden_tests/aten_sort/helpers.py``):
``pytorch_aten_sort`` is torch on the CPU (``torch.sort(stable=True)`` / ``torch.topk``), ``check_sort`` compares
shapes, dtypes, layout, sort's indices exactly and its values bit for bit, topk's values as values with each value
the bits of x at its index and each index once per line (``sorted=False`` as sets), and zeros in both outputs' tile
padding. An ordering op has no precision to lose, so there is no PCC tolerance. Inputs come from the golden
``make_input`` distributions; x's tile padding holds the value that wins if it is ever read (``poison``).
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import ttnn

from eval.golden_tests.aten_sort import helpers as golden  # type: ignore

HERE = Path(__file__).resolve().parent

TILE = ttnn.TILE_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
F32, BF16, I32 = ttnn.float32, ttnn.bfloat16, ttnn.int32
ASC, DESC = "ascending", "descending"
DTYPE_NAME = {F32: "float32", BF16: "bfloat16", I32: "int32"}
DEFAULT_VALUES = {F32: "logits", BF16: "logits", I32: "full_range"}


def load_acceptance():
    """test_acceptance.py, loaded once under a module name of its own: the other files of the suite take its
    ``aten_sort_op`` fixture (the driver's route selection and native guard) from it."""
    name = "aten_sort_pre_migration_acceptance"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_acceptance.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@dataclass(frozen=True)
class Case:
    """One call: ``inputs`` = (mode, x shape, dim, k) as the golden suite spells it, x's dtype and the call's order
    (descending for a descending sort or a topk of the k largest)."""

    mode: str
    shape: tuple
    dim: int
    k: Optional[int]
    dtype: Any
    order: str
    sorted: bool = True
    values: Optional[str] = None  # golden make_input distribution; None: logits (float) / full_range (int32)
    src: Optional[str] = None  # torch dtype x holds ("bool", "int64"); None: x's own
    memory_config: Any = None  # the call's memory_config; None: not passed (the op's default, DRAM)
    x_memory_config: Any = field(default=None)  # where x lives; None: DRAM interleaved
    dirty: bool = False  # fill the DRAM the outputs are about to take with stale data first

    @property
    def inputs(self):
        return (self.mode, tuple(self.shape), self.dim, self.k)

    @property
    def d(self):
        return self.dim % len(self.shape)

    def kwargs(self, **override):
        kw = golden.call_kwargs(self.inputs, self.order, self.sorted)
        if self.memory_config is not None:
            kw["memory_config"] = self.memory_config
        kw.update(override)
        return kw

    def out_shape(self):
        return list(golden.out_shape(self.inputs))

    def out_buffer_type(self):
        return (self.memory_config or DRAM).buffer_type


def make_torch(case, seed=0):
    """(x in its torch dtype, x in its holder's torch twin) for the case, seeded."""
    src = case.src or DTYPE_NAME[case.dtype]
    values = case.values or DEFAULT_VALUES[case.dtype]
    x = golden.make_input(case.shape, case.d, src, values, seed=seed)
    return x, golden.to_holder(x)


def upload(held, device, case):
    """x on the device, TILE, with its tile padding holding the value that wins if it is ever read."""
    return golden.create_ttnn_input_tensor(
        held,
        device,
        dtype=case.dtype,
        layout=TILE,
        pad_value=golden.poison(case.order, case.dtype),
        memory_config=case.x_memory_config or DRAM,
    )


def expected_dispatches(op):
    """``ttnn.generic_op`` calls of one successful call: the source makes exactly one; the native route none."""
    return 1 if op.mode == "source" else 0


def same_bits(a, b):
    """Elementwise equality of x's readback with what was uploaded (any NaN matches any NaN: the host path is not the
    op's)."""
    if not a.dtype.is_floating_point:
        return a == b
    view = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[a.dtype]
    return (a.contiguous().view(view) == b.contiguous().view(view)) | (torch.isnan(a) & torch.isnan(b))


def assert_input_unchanged(x_dev, held):
    back = ttnn.to_torch(x_dev).reshape(held.shape)
    assert back.dtype == held.dtype, f"x readback dtype {back.dtype}, uploaded {held.dtype}"
    assert bool(same_bits(back, held).all()), "aten_sort changed its input x"


def check_outputs(op, outs, case, x, held, x_dev, *, check_dispatches=True):
    """Every check of one successful call: the golden comparison against torch, both outputs' placement (interleaved,
    the asked buffer type), new buffers, x untouched and the source's single dispatch."""
    expected = golden.pytorch_aten_sort(x, case.inputs, case.order)
    golden.check_sort(
        outs,
        expected,
        x=held,
        inputs=case.inputs,
        order=case.order,
        sorted_=case.sorted,
        dtype=case.dtype,
        expected_layout=TILE,
    )
    values, indices = outs
    for what, t in (("values", values), ("indices", indices)):
        mc = t.memory_config()
        assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"{what}: {mc}"
        assert mc.buffer_type == case.out_buffer_type(), f"{what}: {mc.buffer_type}, asked {case.out_buffer_type()}"
        assert t.storage_type() == ttnn.StorageType.DEVICE, f"{what} is not on the device"
        if x_dev.memory_config().buffer_type == mc.buffer_type:
            assert t.buffer_address() != x_dev.buffer_address(), f"{what} shares x's buffer"
    assert values.buffer_address() != indices.buffer_address(), "values and indices share a buffer"
    assert_input_unchanged(x_dev, held)
    if check_dispatches:
        assert op.last_dispatches == expected_dispatches(op), f"{op.last_dispatches} ttnn.generic_op dispatches"


def run_case(op, device, case, *, seed=0, **override):
    """Build x, call the op once with the case's arguments (``override`` replaces some), check it. Returns
    (outs, x_dev)."""
    x, held = make_torch(case, seed)
    x_dev = upload(held, device, case)
    if case.dirty:
        golden.dirty_output_dram(case.out_shape(), case.dtype, device, layout=TILE)
    outs = op(x_dev, **case.kwargs(**override))
    check_outputs(op, outs, case, x, held, x_dev)
    return outs, x_dev


def counted_call(op, device, x_dev, kwargs):
    """One call of the op and the program-cache entries it added (measured around the call only)."""
    before = device.num_program_cache_entries()
    outs = op(x_dev, **kwargs)
    return outs, device.num_program_cache_entries() - before


def fresh_program_cache(device):
    """A known cache state: caching on and no entry, so a first call must add its program."""
    device.enable_program_cache()
    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0
