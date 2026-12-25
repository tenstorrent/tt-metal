# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Determinism checks that stay on device, as in tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py: the first
run's outputs stay on device as the reference, later runs fold max(ne(reference, output)) into a marker, and each
marker is read back once at the end. Nothing syncs inside the loops, so a fast chip can get ahead of a slow one, which
is what exposes a race. ttnn.ne compares values: a NaN fails, -0 equals +0."""

import contextlib

import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.measure.timing import free
from tt_py_test_utils_common.measure.trace import drain

RUNS = 10


def tensors(output):
    """The device tensors of a step's output (a tensor or a list / tuple of them, nested), in order. Anything else is an
    error rather than skipped: a skipped tensor would be neither compared nor freed."""
    if isinstance(output, ttnn.Tensor):
        return [output]
    if isinstance(output, (list, tuple)):
        return [t for item in output for t in tensors(item)]
    raise TypeError(f"a step's output must be a tensor or a list / tuple of them, not {type(output).__name__}")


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


def device_ids(mesh_device, chips):
    """ " (device ids [...])" for mesh positions `chips` (marker_chips order, the mesh's row-major device order), or ""
    when the mesh cannot say. Mesh positions are not chips a person can find; device ids are what the DIDT runner
    joins to PCI addresses."""
    try:
        ids = list(mesh_device.get_device_ids())
        return f" (device ids {[ids[c] for c in chips]})"
    except Exception:
        return ""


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


def _start_localizer(make_localizer):
    """The localizer make_localizer() returns, or None when it cannot start (a bad ND_LOCALIZE_* setting): diagnostics
    must not cost the soak its verdict."""
    try:
        return make_localizer()
    except Exception as e:
        logger.warning(f"ND localize not started: {e!r}")
        return None


def _report_and_close(localizer, eager_marker):
    """The localizer's report, naming ops only for the chips whose eager runs the soak found differing, then its
    buffers freed. Diagnostics: logs instead of raising."""
    try:
        chips = set(marker_chips(eager_marker)) if eager_marker is not None else set()
        located = localizer.report(chips=chips)
    except Exception as e:
        located = [f"ND localize failed: {e!r}"]
    for line in located:
        logger.warning(line)
    _close(localizer)
    return located


def _close(localizer):
    try:  # a failed cleanup must not replace the verdict or skip the soak's own frees
        localizer.close()
    except Exception as e:
        logger.warning(f"ND localize close failed: {e!r}")


def check_determinism(mesh_device, step, traced, runs=RUNS, make_localizer=None):
    """`runs` eager calls back to back (a soak raises it; the marker folds as it goes, so memory does not grow), RUNS
    replays of `traced()` (a fresh TracedStep over the same step) each copied into a buffer allocated before the
    capture, and the first replay against the first eager run, all compared on device. Returns failure text, or
    None.

    make_localizer: None, or a callable that returns a Localizer
    (models/demos/deepseek_v3_d_p/tests/measure/nd_localize.py; passed in, so this shared module imports no model). With
    one, also observe the matmul-family ops of the eager runs and add, per chip that went wrong, the first op whose
    output differed and its cores to the failure text. By default (ND_LOCALIZE_MODE=hash) it hashes each such op's
    tensors tile by tile right after the op, about 2.5% of an MLA forward, and compares the hashes with run 0's after
    each run; ND_LOCALIZE_MODE=compare keeps the tensors themselves for an element-level compare. The report is made and
    the localizer's buffers freed right after the eager runs (one readback of their marker), so the trace capture and
    replays see DRAM as the plain soak leaves it."""
    if runs < 2:
        raise ValueError(f"runs must be at least 2 (the first is the reference), got {runs}")
    localizer = _start_localizer(make_localizer) if make_localizer else None
    observe = localizer.run if localizer else contextlib.nullcontext

    def eager():
        with observe():
            return tensors(step())

    reference, last, copies, markers = None, None, [], {}
    try:
        reference = eager()
        for _ in range(1, runs):
            out = eager()
            markers["eager runs"] = fold_mismatches(markers.get("eager runs"), reference, out)
            free(last)  # safe: later work reusing it runs after the queued compare (one CQ)
            last = out
        located = []
        if localizer is not None:
            located = _report_and_close(localizer, markers.get("eager runs"))
            localizer = None
        copies = [[ttnn.clone(x) for x in reference] for _ in range(RUNS)]  # before the capture
        with traced() as t:
            t.capture()
            for copy in copies:  # one CQ: each copy runs after its replay, before the next
                t.replay(sync=False)
                for src, dst in zip(tensors(t.output), copy, strict=True):
                    ttnn.copy(src, dst)
        for copy in copies[1:]:  # after the last replay
            markers["replays"] = fold_mismatches(markers.get("replays"), copies[0], copy)
        markers["traced vs eager"] = fold_mismatches(None, reference, copies[0])
        failed = {name: chips for name, marker in markers.items() if (chips := marker_chips(marker))}
        if not failed:
            return None
        try:  # a diagnostics error must not replace the failure itself
            detail = mismatch_report(
                ["eager last run", "last replay", "replay 0 vs eager"],
                [reference[0], copies[0][0], reference[0]],
                [(last or reference)[0], copies[-1][0], copies[0][0]],
            )
        except Exception as e:
            detail = f"(diagnostics failed: {e})"
        return (
            "; ".join(
                f"{name} differ on chips {chips}{device_ids(mesh_device, chips)}" for name, chips in failed.items()
            )
            + f"\n{detail}"
            + "".join(f"\n{line}" for line in located)
        )
    finally:
        drain(mesh_device)
        if localizer is not None:  # the eager runs raised before the report
            _close(localizer)
        free([reference, last, copies, list(markers.values())])
