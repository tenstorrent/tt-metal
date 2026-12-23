# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Runs one op call of the model on the device and checks it against the host op of
``tt_host_fallback``, from inputs made like the model's: the test files ``generate_op_tests.py``
writes call ``check_call``.
"""

import math

import pytest
import torch

import ttnn
from models.demos.vision.detection.rtdetr.quasar.tt.tt_host_fallback import (
    _FILL_MAGNITUDE,
    _TORCH_DTYPES,
    _reason,
    _tensors,
    _to_torch,
    forced,
    qttnn,
)

PCC = 0.999
# RMS of the difference allowed, as a fraction of the host output's RMS: PCC alone misses a wrong scale or
# offset, such as a dropped bias.
MAX_RMS_DIFF = 0.03
# Largest difference allowed, as a fraction of the largest host value: a few wrong tiles in a large output
# barely move the other two.
MAX_DIFF = 0.05
# Ops that only move or select values: the device output equals the host's exactly.
EXACT = {
    "concat",
    "embedding",
    "max_pool2d",
    "permute",
    "reshape",
    "slice",
    "split",
    "squeeze",
    "stack",
    "to_memory_config",
    "unsqueeze",
    "topk_large_indices",
    "to_layout",
    "upsample",
}

# Stands for the test's device in a call's arguments.
DEVICE = object()


class T:
    """An input tensor: its spec, and values from ``choices``, else integers in [``low``, ``high``]
    (``unique`` ones if asked), else floats of mean ``mean`` and spread ``std`` clipped to [``low``,
    ``high``] (whole numbers if ``integral``), ``special_share`` of them replaced by ``specials``.
    ``memory_config`` None makes a host tensor."""

    def __init__(
        self,
        shape,
        dtype,
        layout,
        memory_config,
        choices=None,
        low=0,
        high=1,
        unique=False,
        mean=0.0,
        std=1.0,
        specials=(),
        special_share=0.0,
        integral=False,
    ):
        self.shape, self.dtype, self.layout, self.memory_config = shape, dtype, layout, memory_config
        self.choices, self.low, self.high, self.unique, self.mean, self.std = choices, low, high, unique, mean, std
        self.specials, self.special_share, self.integral = specials, special_share, integral

    def values(self, generator):
        shape, torch_dtype = self.shape, _TORCH_DTYPES[self.dtype]
        if self.choices is not None:
            choices = torch.tensor(self.choices, dtype=torch.float64)
            index = torch.randint(len(self.choices), shape, generator=generator)
            return choices[index].to(torch_dtype)
        if not torch_dtype.is_floating_point:
            count = int(torch.Size(shape).numel())
            if self.unique and self.high - self.low + 1 >= count:
                drawn = torch.randperm(self.high - self.low + 1, generator=generator)[:count] + self.low
            else:
                drawn = torch.randint(self.low, self.high + 1, (count,), generator=generator)
            return drawn.reshape(shape).to(torch_dtype)
        # Spread as the model's values are, not evenly over their range: a few outliers set the range,
        # and evenly drawn q and k of an unscaled attention give logits no bf16 softmax resolves.
        drawn = self.mean + self.std * torch.randn(shape, generator=generator, dtype=torch.float64)
        drawn = drawn.clamp(self.low, self.high)
        if self.integral:
            drawn = drawn.round()
        if self.specials:
            replaced = torch.rand(shape, generator=generator) < self.special_share
            specials = torch.tensor(self.specials, dtype=torch.float64)
            drawn = torch.where(
                replaced, specials[torch.randint(len(self.specials), shape, generator=generator)], drawn
            )
        return drawn.to(torch_dtype)

    def make(self, device, generator):
        values = self.values(generator)
        if self.memory_config is None:
            return ttnn.from_torch(values, dtype=self.dtype, layout=self.layout)
        return ttnn.from_torch(
            values, dtype=self.dtype, layout=self.layout, device=device, memory_config=self.memory_config
        )


def _build(value, device, generator):
    if value is DEVICE:
        return device
    if isinstance(value, T):
        return value.make(device, generator)
    if isinstance(value, (list, tuple)):
        return type(value)(_build(item, device, generator) for item in value)
    if isinstance(value, dict):
        return {key: _build(item, device, generator) for key, item in value.items()}
    return value


def _run(name, device, args, kwargs, where, device_error=None):
    """The call's tensor outputs, args and kwargs in torch, with every device tensor of the call freed:
    the inputs fill L1 as they did in the model, which had room for one call at a time. An op that
    raises ``device_error`` is an expected failure; any other error fails the test."""
    generator = torch.Generator().manual_seed(0)
    args, kwargs = _build(args, device, generator), _build(kwargs, device, generator)
    # Before the op, which may free its input (max_pool2d's deallocate_input).
    torch_args, torch_kwargs = _to_torch(args), _to_torch(kwargs)
    with forced(where):
        try:
            result = getattr(qttnn, name)(*args, **kwargs)
        except RuntimeError as error:
            if device_error is not None and _reason(error) == device_error:
                pytest.xfail(device_error)
            raise
    outputs = result if isinstance(result, (tuple, list)) else (result,)
    # conv2d's output dims and weights are lists; the outputs to check are its tensors.
    outputs = [output for output in outputs if isinstance(output, ttnn.Tensor)]
    # The next op in the model takes the output as it is placed: the host op must place it as the device op does.
    specs = [(output.dtype, output.layout, output.memory_config()) for output in outputs]
    outputs = [ttnn.to_torch(output) for output in outputs]
    for tensor in _tensors([args, list(kwargs.values()), result]):
        if ttnn.is_tensor_storage_on_device(tensor) and tensor.is_allocated():
            ttnn.deallocate(tensor)
    return outputs, specs, torch_args, torch_kwargs


def _valid(name, i, args, kwargs, host, dev):
    """The parts of output ``i`` the device op defines."""
    if name == "max_pool2d" and host.dim() == 4 and tuple(dev.shape) == (1, 1, host.shape[:3].numel(), host.shape[3]):
        # For a DRAM input with a DRAM output the host gives the sliced path's (N, H, W, C); the device
        # gives (1, 1, NHW, C), the same rows, when one slice holds the input. The slice count follows
        # the device's L1, which the host op cannot see.
        dev = dev.reshape(host.shape)
    if name == "topk_large_indices":
        # Equal values may come in either order: the values the indices pick are checked, and each row's
        # picks are distinct. The device marks a pick of -inf with 0xFFFFFFFF.
        x, host, dev = args[0].float(), host.long(), dev.long()
        marked = 0xFFFFFFFF
        assert torch.equal(host == marked, dev == marked), "the device marks other picks than the host"
        for row in dev.reshape(-1, dev.shape[-1]):
            picks = row[row != marked]
            assert picks.unique().numel() == picks.numel(), "the device picks an index twice"
        return [torch.gather(x, -1, t.where(t != marked, 0)).where(t != marked, -math.inf) for t in (host, dev)]
    return host, dev


def _mismatch(host, dev):
    """Why the device output does not match the host output, or None."""
    if not host.is_floating_point():
        return None if torch.equal(host.long(), dev.long()) else f"{(host.long() != dev.long()).sum()} values differ"
    # float64: products of large outputs, exp's included, overflow float32.
    host, dev = host.flatten().double(), dev.flatten().double()
    both_inf = torch.isinf(host) & (host == dev)
    host, dev = torch.where(both_inf, 0, host), torch.where(both_inf, 0, dev)
    # Fills (finfo.max marking invalid entries) must stay fills; they would set the tolerance otherwise.
    fill = host.abs() >= _FILL_MAGNITUDE
    if fill.any():
        kept = (dev[fill].sign() == host[fill].sign()) & (dev[fill].abs() >= _FILL_MAGNITUDE)
        if not kept.all():
            return f"{(~kept).sum()} fill values lost"
        host, dev = host[~fill], dev[~fill]
    if torch.equal(host, dev):
        return None
    inf_nan = f"inf/nan host {host.isinf().sum()}/{host.isnan().sum()} device {dev.isinf().sum()}/{dev.isnan().sum()}"
    if not (host.isfinite().all() and dev.isfinite().all()):
        return inf_nan
    diff, scale = (host - dev).abs().max().item(), host.abs().max().item()
    if not diff <= MAX_DIFF * max(scale, 1e-6):
        return f"max diff {diff:.4g}, max host value {scale:.4g}"
    rms_diff, rms = (host - dev).pow(2).mean().sqrt().item(), host.pow(2).mean().sqrt().item()
    if not rms_diff <= MAX_RMS_DIFF * max(rms, 1e-6):
        return f"rms diff {rms_diff:.4g}, host rms {rms:.4g}"
    # A constant or one-value output has no correlation to measure; the difference check covers it.
    if host.numel() > 1 and host.std() > 0:
        pcc = torch.corrcoef(torch.stack([host, dev]))[0, 1].item()
        if not pcc >= PCC:
            return f"PCC {pcc:.5f}, max diff {diff:.4g}"
    return None


def check_call(name, device, args, kwargs, device_error=None):
    """``qttnn.<name>(*args, **kwargs)`` on the device matches the host op. ``device_error``: the
    reason the op raised on the device in the recorded run; the same error again is an xfail."""
    expected, host_specs, _, _ = _run(name, device, args, kwargs, "host")
    actual, dev_specs, torch_args, torch_kwargs = _run(name, device, args, kwargs, "device", device_error)
    assert len(actual) == len(expected), f"{len(actual)} device outputs, {len(expected)} host outputs"
    for i, (host_spec, dev_spec) in enumerate(zip(host_specs, dev_specs)):
        assert host_spec == dev_spec, f"output {i}: host {host_spec}, device {dev_spec}"
    for i, (host, dev) in enumerate(zip(expected, actual)):
        host, dev = _valid(name, i, torch_args, torch_kwargs, host, dev)
        assert host.shape == dev.shape, f"output {i}: host {tuple(host.shape)}, device {tuple(dev.shape)}"
        if name in EXACT and host.is_floating_point():
            nan = host.isnan() & dev.isnan()
            same = torch.equal(host.where(~nan, 0), dev.where(~nan, 0))
            assert same, f"output {i}: {(host != dev).sum()} values differ, exact op"
        mismatch = _mismatch(host, dev)
        assert mismatch is None, f"output {i}: {mismatch}"
