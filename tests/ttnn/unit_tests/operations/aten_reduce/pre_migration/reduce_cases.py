# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers of the aten_reduce pre-migration suite (no tests here).

Inputs come from the golden suite's own distributions (``eval/golden_tests/aten_reduce/helpers.make_input``), with
the golden poison in x's tile padding (``helpers.poison``: NaN for a float or bool x, 2^31 - 128 or -2^31 for an int32
x, 0 for ``all``), so a kernel that reads padding into a result fails visibly. Every output is checked with the golden
suite's independent CPU reference (``helpers.pytorch_aten_reduce``: torch on the CPU, float sums / means / products in
float64 rounded once) and its comparison (``helpers.check_reduce``: output count, shape, holder dtype, layout, float
sums / means / products within ``2 sqrt(n) 2^-23 M`` (bfloat16: the rounding of such a value), everything else exact,
PCC >= 0.9999, zeros in every output's tile padding). On top of that, ``check`` asserts what the golden check leaves
out: the return container and every output's memory config; ``assert_untouched`` asserts x is not modified.
"""

from __future__ import annotations

import dataclasses

import torch
import ttnn

from eval.golden_tests.aten_reduce import helpers as golden

HOLDER_NAME = {ttnn.float32: "float32", ttnn.bfloat16: "bfloat16", ttnn.int32: "int32"}


@dataclasses.dataclass(frozen=True)
class Case:
    """One call: x of torch dtype ``src`` and ``shape`` (golden distribution ``values``), reduced by ``op`` over
    ``dims`` (a tuple, or None for every dim) with ``keepdim``."""

    shape: tuple
    dims: tuple | None
    op: str
    src: str
    keepdim: bool
    values: str | None = None

    def replace(self, **changes) -> "Case":
        return dataclasses.replace(self, **changes)

    @property
    def dims_arg(self):
        """dims as torch-tt passes them: a list, or None."""
        return None if self.dims is None else list(self.dims)

    def kwargs(self, **extra):
        """The op's keyword arguments; ``src`` only where the holder cannot tell x's torch dtype (bool, int64, ...)."""
        kwargs = {"op": self.op, "keepdim": self.keepdim}
        if self.src != HOLDER_NAME[golden.HOLDER[self.src]]:
            kwargs["src"] = self.src
        kwargs.update(extra)
        return kwargs

    def make_x(self, seed=0):
        return golden.make_input(self.shape, self.dims, self.op, self.src, values=self.values, seed=seed)


def case_id(case: Case) -> str:
    dims = "all" if case.dims is None else ",".join(str(d) for d in case.dims)
    shape = "x".join(str(d) for d in case.shape)
    return f"{case.op}-{case.src}-{shape}-d{dims}-{'keep' if case.keepdim else 'drop'}"


def upload(x, device, case: Case, *, memory_config=None, layout=ttnn.TILE_LAYOUT):
    """x (of torch dtype case.src) on the device in its holder, with the golden poison in its tile padding."""
    return golden.create_ttnn_input_tensor(
        golden.to_holder(x),
        device,
        dtype=golden.HOLDER[case.src],
        layout=layout,
        pad_value=golden.poison(case.op, golden.DTYPE_CLASS[case.src]),
        memory_config=memory_config,
    )


def outputs(result):
    return list(result) if isinstance(result, (tuple, list)) else [result]


def check(result, x, case: Case, *, memory_config=None):
    """``result`` of ``case`` on x against the golden reference and comparison, plus the container and the outputs'
    memory config (``memory_config``, or DRAM interleaved by default)."""
    if case.op in ("max", "min"):
        assert isinstance(result, tuple) and len(result) == 2, f"{case.op} returns (values, indices), got {result!r}"
    else:
        assert isinstance(result, ttnn.Tensor), f"{case.op} returns one tensor, got {type(result)}"
    expected = golden.pytorch_aten_reduce(x, case.dims, case.op, case.keepdim)
    golden.check_reduce(
        result,
        expected,
        x=x,
        dims=case.dims,
        op=case.op,
        keepdim=case.keepdim,
        src=case.src,
        expected_layout=ttnn.TILE_LAYOUT,
    )
    want = memory_config or ttnn.DRAM_MEMORY_CONFIG
    for k, out in enumerate(outputs(result)):
        got = out.memory_config()
        assert got.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"output {k}: {got} is not interleaved"
        assert got.buffer_type == want.buffer_type, f"output {k}: buffer {got.buffer_type}, expected {want.buffer_type}"


def _same(a, b):
    eq = a == b
    if a.dtype.is_floating_point:
        eq = eq | (torch.isnan(a) & torch.isnan(b))
    return eq


def assert_untouched(tx, x):
    """The device x still holds x's values (the op never writes its input)."""
    got = ttnn.to_torch(tx)
    want = golden.to_holder(x)
    assert got.dtype == want.dtype and list(got.shape) == list(want.shape), "x's readback changed form"
    assert bool(_same(got, want).all()), "aten_reduce modified its input x"
