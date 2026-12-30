# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""On-device mismatch folding for attn-res determinism tests. Source: models/demos/deepseek_v3_d_p/tests/measure/determinism.py."""

import torch

import ttnn


def deterministic_input(*shape, seed=0, scale=1.0, offset=0.0, dtype=torch.bfloat16):
    """Seeded normal draws (not a smooth pattern, which would give every TP rank the same values)."""
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=rng, dtype=dtype) * scale + offset


def device_mismatch_marker(reference, actual):
    """Non-zero on any chip where `actual` differs from `reference`."""
    mismatch = ttnn.ne(reference, actual, dtype=ttnn.bfloat16)
    marker = ttnn.max(mismatch)
    ttnn.deallocate(mismatch)
    return marker


def merge_device_mismatch_markers(current, new):
    """Fold `new` into `current`, consuming both."""
    if current is None:
        return new
    merged = ttnn.maximum(current, new)
    ttnn.deallocate(current)
    ttnn.deallocate(new)
    return merged


def fold_mismatches(marker, references, outputs):
    for reference, output in zip(references, outputs, strict=True):
        marker = merge_device_mismatch_markers(marker, device_mismatch_marker(reference, output))
    return marker


def marker_chips(marker):
    """The chips whose marker is set (the marker's one readback)."""
    shards = ttnn.get_device_tensors(ttnn.from_device(marker))
    return [chip for chip, shard in enumerate(shards) if float(ttnn.to_torch(shard).item())]


def device_mismatch_marker_is_set(marker):
    return bool(marker_chips(marker))


def mismatch_report(names, references, outputs):
    """Per-chip host diff of the outputs that came apart, for the failure message only."""
    lines = []
    for name, reference, output in zip(names, references, outputs, strict=True):
        pairs = zip(
            ttnn.get_device_tensors(ttnn.from_device(reference)), ttnn.get_device_tensors(ttnn.from_device(output))
        )
        for chip, (want, got) in enumerate(pairs):
            want, got = ttnn.to_torch(want), ttnn.to_torch(got)
            if not torch.equal(want, got):
                differs = want != got
                lines.append(
                    f"{name} chip {chip}: {int(differs.sum())}/{differs.numel()} elements differ, "
                    f"max |diff| {(want.float() - got.float()).abs().max().item():.6e}"
                )
    return "\n".join(lines) or "the marker was set but the last outputs match their references"
