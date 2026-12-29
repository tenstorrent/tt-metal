# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Runs one op call of the model on the device and checks it against the host op of
``tt_host_fallback``, from inputs made like the model's: the test files ``generate_op_tests.py``
writes call ``check_call``.
"""

import pytest
import torch

import ttnn
from models.experimental.bevformer.quasar.tt.tt_host_fallback import (
    _FILL_MAGNITUDE,
    _TORCH_DTYPES,
    Arg,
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
# Mantissa bits of the MX output dtypes. Two correct results can round to neighbouring values, 6 to 12% apart in
# MXFP8P: each value of an MX output may differ by one step of the format at its own size.
MX_MANTISSA_BITS = {ttnn.DataType.MXFP8_E4M3: 3, ttnn.DataType.MXFP4: 1}
# Ops that only move or select values: the device output equals the host's exactly.
EXACT = {
    "clone",
    "concat",
    "concatenate_heads",
    "convert_to_hwc",
    "embedding",
    "fill_implicit_tile_padding",
    "max_pool2d",
    "pad",
    "permute",
    "repeat",
    "reshape",
    "scatter",
    "sharded_to_interleaved",
    "slice",
    "slice_write",
    "split_query_key_value_and_split_heads",
    "squeeze",
    "to_device",
    "to_memory_config",
    "transpose",
    "unsqueeze",
    "topk",
    "to_layout",
    "untilize_and_split_heads",
    "upsample",
    "reallocate",
}
# Ops whose effect is in the tile padding: their inputs get PAD_VALUE there, and their outputs are compared
# with their padding.
PADDING_OPS = {"fill_implicit_tile_padding"}
PAD_VALUE = 7.0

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

    def make(self, device, generator, pad_value=None):
        values = self.values(generator)
        if self.memory_config is None:
            return ttnn.from_torch(values, dtype=self.dtype, layout=self.layout, pad_value=pad_value)
        return ttnn.from_torch(
            values,
            dtype=self.dtype,
            layout=self.layout,
            device=device,
            memory_config=self.memory_config,
            pad_value=pad_value,
        )


def _build(value, device, generator, pad_value=None):
    if value is DEVICE:
        return device
    if isinstance(value, T):
        return value.make(device, generator, pad_value)
    if isinstance(value, (list, tuple)):
        return type(value)(_build(item, device, generator, pad_value) for item in value)
    if isinstance(value, dict):
        return {key: _build(item, device, generator, pad_value) for key, item in value.items()}
    return value


def _run(name, device, args, kwargs, where, device_error=None):
    """The call's tensor outputs, args and kwargs in torch, with every device tensor of the call freed:
    the inputs fill L1 as they did in the model, which had room for one call at a time. An op that
    raises ``device_error`` is an expected failure; any other error fails the test."""
    generator = torch.Generator().manual_seed(0)
    pad_value = PAD_VALUE if name in PADDING_OPS else None
    args = _build(args, device, generator, pad_value)
    kwargs = {
        key: args[value.index] if isinstance(value, Arg) else _build(value, device, generator, pad_value)
        for key, value in kwargs.items()
    }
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
    if name in PADDING_OPS:
        outputs = [output.cpu().to_torch_with_padded_shape() for output in outputs]
    else:
        outputs = [ttnn.to_torch(output) for output in outputs]
    for tensor in _tensors([args, list(kwargs.values()), result]):
        if ttnn.is_tensor_storage_on_device(tensor) and tensor.is_allocated():
            ttnn.deallocate(tensor)
    return outputs, specs, torch_args, torch_kwargs


def torch_tensors(value):
    """The torch tensors in nested call arguments."""
    if torch.is_tensor(value):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [t for item in value for t in torch_tensors(item)] if isinstance(value, (list, tuple)) else []


def _valid(name, i, args, kwargs, host, dev):
    """The parts of output ``i`` the device op defines."""
    if name == "convert_to_hwc":
        # The device pads channels to the L1 alignment with whatever its transpose buffer held.
        assert host.shape == dev.shape, f"output {i}: host {tuple(host.shape)}, device {tuple(dev.shape)}"
        channels = (args[0] if args else kwargs["input_tensor"]).shape[2]
        return host[..., :channels], dev[..., :channels]
    if name == "max_pool2d" and host.dim() == 4 and tuple(dev.shape) == (1, 1, host.shape[:3].numel(), host.shape[3]):
        # For a DRAM input with a DRAM output the host gives the sliced path's (N, H, W, C); the device
        # gives (1, 1, NHW, C), the same rows, when one slice holds the input. The slice count follows
        # the device's L1, which the host op cannot see.
        dev = dev.reshape(host.shape)
    if name == "topk" and i == 1:
        # Equal values may come in either order: the values the indices pick are checked.
        x, dim = args[0].float(), kwargs.get("dim", args[2] if len(args) > 2 else -1)
        # A repeated index picks a tied value twice and drops another element.
        picked = dev.long().movedim(dim, -1)
        assert picked.sort(-1).values.diff(dim=-1).ne(0).all(), f"output {i}: the device repeats an index"
        return torch.gather(x, dim, host.long()), torch.gather(x, dim, dev.long())
    if name == "fused_msda_from_offsets":
        counts = kwargs.get("num_valid_queries")
        if counts is None and kwargs.get("num_valid_queries_tensor") is not None:
            counts = kwargs["num_valid_queries_tensor"].flatten().tolist()
        if counts is not None:
            keep = torch.arange(host.shape[1])[None, :] < torch.tensor(counts).reshape(-1, 1)
            return host[keep], dev[keep]
    if name == "untilize_and_split_heads":
        # The device leaves tile padding rows in each head; the host has only the tokens.
        tokens = args[0].shape[-2]
        batch, heads = host.shape[:2]
        host = host.reshape(batch, heads, -1, host.shape[-1] // 32)[:, :, :tokens]
        dev = dev.reshape(batch, heads, -1, dev.shape[-1] // 32)[:, :, :tokens]
    return host, dev


def _whole(tensor):
    """Whether a float tensor holds only whole numbers that float32 holds exactly, fills aside."""
    finite = tensor[tensor.isfinite() & (tensor.abs() < _FILL_MAGNITUDE)]
    return bool(finite.numel() and finite.abs().max() < 2**24 and torch.equal(finite, finite.round()))


def _mismatch(host, dev, dtype=None):
    """Why the device output, of ``dtype``, does not match the host output, or None."""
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
    diffs, scale = (host - dev).abs(), host.abs().max().item()
    diff = diffs.max().item()
    allowed = torch.full_like(diffs, MAX_DIFF * max(scale, 1e-6))
    if dtype in MX_MANTISSA_BITS:
        step = 2.0 ** (torch.maximum(host.abs(), dev.abs()).log2().floor() - MX_MANTISSA_BITS[dtype])
        allowed = torch.maximum(allowed, step)
    if not (diffs <= allowed).all():
        return f"max diff {diffs[diffs > allowed].max().item():.4g}, max host value {scale:.4g}"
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
        # Row indexes and counts the model computes in float32: one off is a neighbouring row, at a relative
        # error the tolerances below pass.
        inputs = [t for t in torch_tensors([torch_args, torch_kwargs]) if t.is_floating_point()]
        if (
            dev_specs[i][0] == ttnn.float32
            and _whole(host)
            and all(t.dtype == torch.float32 and _whole(t) for t in inputs)
        ):
            wrong = (host != dev) & (host.abs() < 2**24)
            assert not wrong.any(), (
                f"output {i}: {wrong.sum()} of {host.numel()} whole numbers differ, by up to "
                f"{(host - dev)[wrong].abs().max().item():.4g}"
            )
        mismatch = _mismatch(host, dev, dev_specs[i][0])
        assert mismatch is None, f"output {i}: {mismatch}"
