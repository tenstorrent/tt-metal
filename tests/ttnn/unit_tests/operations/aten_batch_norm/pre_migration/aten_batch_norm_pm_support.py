# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Case construction, call and checks shared by the aten_batch_norm pre-migration files.

The oracle is the golden suite's own (eval/golden_tests/aten_batch_norm/helpers.py), independent of the op:
``pytorch_aten_batch_norm`` is torch's ``native_batch_norm`` on the CPU in float64 with the saves torch's CUDA kernel
returns, and ``check_batch_norm`` compares every output by eval.metrics' default tolerance for x's dtype (bfloat16 PCC
>= 0.995 / relative RMS <= 0.04, float32 0.999 / 0.01) and checks the structure: three outputs, shapes, dtypes, TILE,
new buffers, zeros in their tile padding, running stats untouched in eval and updated in place in training, and (with
``inputs_before``) x, weight and bias left bit-identical, padding included. Inputs are the golden ``make_input``'s, with
dirty tile padding (NaN in x / weight / bias, 2^20 in the running stats) so a kernel reading padding as data shows.

Nothing here imports the op's planner or program descriptor: the op is only ever called through the suite's
``aten_batch_norm_op`` fixture.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import ttnn

from eval.golden_tests.aten_batch_norm.helpers import (
    POISON,
    STATS_FILL,
    check_batch_norm,
    create_ttnn_input_tensor,
    make_input,
    pytorch_aten_batch_norm,
)

BF16, F32 = ttnn.bfloat16, ttnn.float32
PARAM_NAMES = ("weight", "bias", "running_mean", "running_var")


@dataclass
class Case:
    """One call of aten_batch_norm. ``memory_config`` is the op's keyword (None: not passed, so out lands in DRAM);
    ``x_memory_config`` / ``param_memory_config`` place the inputs (None: DRAM interleaved)."""

    x_shape: tuple
    mode: str  # "eval" | "train" | "train_no_stats"
    dtype: object
    param_dtype: object  # ttnn dtype, or "none" (no parameter tensor at all)
    affine: str = "weight_bias"  # "weight_bias" | "weight" | "bias" | "none"
    momentum: float = 0.1
    eps: float = 1e-5
    values: str = "randn"  # make_input's distribution: randn | small_var | constant | shifted
    memory_config: object = None
    x_memory_config: object = None
    param_memory_config: object = None

    @property
    def training(self):
        return self.mode != "eval"

    def but(self, **changes):
        return replace(self, **changes)


@dataclass
class Prepared:
    """A case's torch data, its device tensors and their readbacks before the call."""

    case: Case
    data: tuple  # (x, weight, bias, running_mean, running_var) torch tensors, None where not passed
    tensors: dict
    stats_before: dict = field(default_factory=dict)
    inputs_before: dict = field(default_factory=dict)

    def args(self):
        t, c = self.tensors, self.case
        return (t["x"], t["weight"], t["bias"], t["running_mean"], t["running_var"], c.training, c.momentum, c.eps)

    def kwargs(self):
        return {} if self.case.memory_config is None else {"memory_config": self.case.memory_config}

    def expected(self):
        c = self.case
        return pytorch_aten_batch_norm(*self.data, c.training, c.momentum, c.eps)


def padded(t):
    return t.cpu().to_torch_with_padded_shape()


def upload(t, device, dtype, fill, memory_config=None):
    if t is None:
        return None
    return create_ttnn_input_tensor(
        t, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, pad_value=fill, memory_config=memory_config
    )


def prepare(case, device, *, seed=0, data=None):
    """Device tensors of a case (fresh buffers), with the readbacks the check compares against after the call."""
    if data is None:
        data = make_input(
            case.x_shape,
            case.dtype,
            case.param_dtype,
            mode=case.mode,
            affine=case.affine,
            values=case.values,
            seed=seed,
        )
    x, weight, bias, rm, rv = data
    pd, pmc = case.param_dtype, case.param_memory_config
    tensors = {
        "x": upload(x, device, case.dtype, POISON, case.x_memory_config),
        "weight": upload(weight, device, pd, POISON, pmc),
        "bias": upload(bias, device, pd, POISON, pmc),
        "running_mean": upload(rm, device, pd, STATS_FILL, pmc),
        "running_var": upload(rv, device, pd, STATS_FILL, pmc),
    }
    prep = Prepared(case, data, tensors)
    snapshot(prep)
    return prep


def snapshot(prep):
    """Readbacks (tile padding included) of the running stats and of x, weight and bias, taken before a call."""
    t = prep.tensors
    prep.stats_before = {k: None if t[k] is None else padded(t[k]) for k in ("running_mean", "running_var")}
    prep.inputs_before = {k: padded(t[k]) for k in ("x", "weight", "bias") if t[k] is not None}


def call(op, device, prep, **extra_kwargs):
    """The op through the suite's fixture; returns (outputs, program-cache entries the call added). Only the call is
    measured: uploads happen before it and readbacks after it."""
    before = device.num_program_cache_entries()
    outs = op(*prep.args(), **{**prep.kwargs(), **extra_kwargs})
    return outs, device.num_program_cache_entries() - before


def check(prep, outs, *, expected=None, memory_config=None):
    """Every output against the independent reference, plus the placement promised by ``memory_config`` (default:
    the case's, else DRAM interleaved: the op never inherits x's memory config)."""
    c = prep.case
    check_batch_norm(
        outs,
        expected if expected is not None else prep.expected(),
        x=prep.data[0],
        mode=c.mode,
        tensors=prep.tensors,
        stats_before=prep.stats_before,
        expected_layout=ttnn.TILE_LAYOUT,
        inputs_before=prep.inputs_before,
    )
    want = memory_config or c.memory_config or ttnn.DRAM_MEMORY_CONFIG
    for name, t in zip(("out", "save_mean", "save_invstd"), outs):
        assert ttnn.is_tensor_storage_on_device(t), f"{name} is not on the device"
        assert t.memory_config() == want, f"{name} memory config {t.memory_config()} != {want}"
    for name in ("running_mean", "running_var"):
        t = prep.tensors[name]
        if t is not None:
            assert t.memory_config() == (c.param_memory_config or ttnn.DRAM_MEMORY_CONFIG), f"{name} moved"


def addresses(outs):
    return [t.buffer_address() for t in outs]


def acceptance_module():
    """test_acceptance.py (the driver's route selection and the ``aten_batch_norm_op`` fixture) as a module of its own
    name, so the other files of the suite call the op through the same fixture."""
    name = "aten_batch_norm_pm_acceptance"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("test_acceptance.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]
