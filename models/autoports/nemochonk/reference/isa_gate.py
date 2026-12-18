# SPDX-License-Identifier: Apache-2.0
"""Replay Blackhole HiFi4 BF16 gate projections on CPU. See isa_gate.md for the arithmetic and scope."""

import argparse
from pathlib import Path

import torch


def _power(x):
    """Largest power of two no greater than abs(x), with zero mapped to zero."""
    return (x.view(torch.int32) & 0x7F800000).view(torch.float32)


def _split(x, bits):
    top = (x.view(torch.int32) & (-1 << (23 - bits))).view(torch.float32)
    return top, x - top


def _lanes(weight, x):
    """Return the two aligned lane sums and the larger lane scale, in instruction order."""
    a, b = _split(weight, 4), _split(x, 6)
    product_scale = _power(weight)[None] * _power(x)[:, None, :]
    scale = product_scale.unflatten(-1, (-1, 8)).amax(-1, keepdim=True)
    # The eight products align to the same exponent even when some
    # significand chunks are zero in this particular fidelity phase.
    sums = []
    for wa, xb, shift in ((a[0], b[0], 0), (a[1], b[0], 5), (a[0], b[1], 7), (a[1], b[1], 12)):
        step = scale * 2.0 ** (-10 - shift)
        terms = (wa[None] * xb[:, None, :]).unflatten(-1, (-1, 8))
        magnitude = (terms.abs() / step.masked_fill(step == 0, 1) + 0.5).floor()
        sums.append((magnitude * terms.sign()).sum(-1) * step.squeeze(-1))

    # A K tile issues two consecutive 16-wide instructions per phase.
    def ordered(t):
        return t.unflatten(-1, (-1, 2, 2)).permute(3, 2, 4, 5, 0, 1).flatten(0, 2).contiguous()

    scales = scale.squeeze(-1).unsqueeze(2) * scale.new_tensor([1.0, 2.0**-5, 2.0**-7, 2.0**-12])[:, None]
    return ordered(torch.stack(sums, 2)), ordered(scales).amax(1)


def _add(dst, pair, scale):
    # Each alignment rounds separately. For the lane sums a half goes
    # toward positive infinity. For the accumulator it goes away from zero.
    unit = torch.maximum(scale, _power(dst)).double().clamp_min(2.0**-110) * 2.0**-23
    acc = (pair.double() / unit + 0.5).floor().sum(0)
    acc += dst.sign() * (dst.abs() / unit + 0.5).floor()
    # abs(acc) fits in 29 bits. Normalize and round the result to FP32,
    # again breaking ties away from zero, unlike a normal torch.float cast.
    fraction, exponent = torch.frexp(acc.abs())
    mantissa = (fraction * 2.0**24 + 0.5).floor()
    return (acc.sign() * torch.ldexp(mantissa, exponent - 24) * unit).float()


def project(weight, *streams):
    """One FP32 destination across ordered BF16 streams. CPU tensors are stored as FP32."""
    if not streams or weight.ndim != 2 or not weight.size(1) or weight.size(1) % 32:
        raise ValueError("Expected gate weights with a nonempty K multiple of 32 and at least one input")
    for t in (weight, *streams):
        if t.device.type != "cpu" or t.dtype != torch.float32 or t.ndim != 2:
            raise ValueError("Expected CPU FP32 matrices")
        if t.size(1) != weight.size(1) or not torch.equal(t, t.bfloat16().float()):
            raise ValueError("Operands must be exactly BF16 with the same K")
        if not ((t == 0) | ((t.abs() >= 2.0**-40) & (t.abs() <= 2.0**40))).all():
            raise ValueError("Nonzero operands must have magnitude in [2^-40, 2^40]")
    if not streams[0].size(0) or any(t.shape != streams[0].shape for t in streams):
        raise ValueError("Input streams must share a nonempty shape")
    outputs = []
    for start in range(0, len(streams[0]), 4):
        batch = slice(start, start + 4)
        dst = weight.new_zeros(len(streams[0][batch]), len(weight))
        for t in streams:
            pairs, scales = _lanes(weight, t[batch])
            for pair, scale in zip(pairs, scales, strict=True):
                dst = _add(dst, pair, scale)
        outputs.append(dst)
    return torch.cat(outputs)


def candidates(hi, lo):
    """Gate-only alternatives, preserving the separate latent input."""
    x = hi + lo
    for bits in (2, 3, 4, 5):
        rounded = ((x.view(torch.int32) + (1 << (22 - bits))) & (-1 << (23 - bits))).view(torch.float32)
        yield f"round{bits}", (rounded, (x - rounded).bfloat16().float())
    truncated, _ = _split(hi, 3)
    yield "trunc3", (truncated, (x - truncated).bfloat16().float())
    k = torch.arange(x.size(-1))
    for n in (2, 4):
        yield f"stride{n}", (*(hi * (k % n == j) for j in range(n)), lo)
    scale = _power(hi).unflatten(-1, (-1, 8))
    peaks = (scale == scale.amax(-1, keepdim=True)).flatten(-2)
    yield "peak", (hi * peaks, hi * ~peaks, lo)
    yield "exchange", (torch.where(peaks, hi, lo), torch.where(peaks, lo, hi))


def replay(q, compare=False):
    hi, lo = q["x"].unbind(1)
    weight, bias = q["gate"], q["bias"]
    pred = project(weight, hi, lo)
    truth = q["projected"]
    if pred.shape != truth.shape or truth.dtype != torch.float32:
        raise ValueError("Expected captured FP32 projections with shape [batch, experts]")
    mismatches = (pred.view(torch.int32) != truth.view(torch.int32)).sum().item()
    if mismatches:
        raise AssertionError(f"{mismatches}/{pred.numel()} raw gate logits differ from the capture")
    print(f"Exact captured logits {pred.numel()}/{truth.numel()}")
    scores = (q["fp32"] @ weight.T).sigmoid() + bias
    top = scores.topk(11)
    row = (top.values[:, 9] - top.values[:, 10]).argmin()
    first, second = top.indices[row, 9:11]
    ref = (hi + lo) @ weight.T
    delta = (truth.sigmoid() - q["sigmoid"]).abs()
    print(f"Device sigmoid error on captured logits mean={delta.mean():.9g} max={delta.max():.9g}")
    print(f"Closest fp32 boundary pos={q['positions'][row]} experts={first},{second}")
    target = top.indices[:, :10].sort().values

    def report(name, values, passes):
        error = (values.sigmoid() - ref.sigmoid()).abs()
        logits = (values - ref).square().mean().sqrt()
        selected = values.sigmoid() + bias
        changed = (selected.topk(10).indices.sort().values != target).any(-1)
        margin = selected[row, first] - selected[row, second]
        print(
            f"{name:10} passes={passes} rms={logits:.9g} mean={error.mean():.9g} max={error.max():.9g}"
            f" margin={margin:+.9g} changed={q['positions'][changed].tolist()}",
            flush=True,
        )

    report("captured", pred, 2)
    if compare:
        for name, streams in candidates(hi, lo):
            report(name, project(weight, *streams), len(streams))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--compare", action="store_true", help="Evaluate alternative high and low streams")
    args = parser.parse_args()
    torch.set_num_threads(1)
    replay(torch.load(args.capture, weights_only=True, map_location="cpu"), args.compare)
