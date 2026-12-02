# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Determinism checks that stay on device, as in tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py: a snapshot of
the first run's outputs stays on device as the reference, later runs fold max(ne(reference, output)) into a marker,
and the markers are read back at the end of each phase. Nothing syncs inside the loops, so a fast chip can get ahead
of a slow one, which is what exposes a race. ttnn.ne compares values: a NaN fails, -0 equals +0.

measure_determinism / assert_deterministic run three comparisons of one step: eager_runs (default _RUNS) eager runs
against run 0, _RUNS trace replays against replay 0, and replay 0 against eager run 0. The building blocks below serve tests that write
their own loop. A single device from the `device` fixture works: it is a 1x1 mesh."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, drain

__all__ = [
    "Mismatch",
    "Determinism",
    "measure_determinism",
    "assert_deterministic",
    "device_mismatch_marker",
    "merge_device_mismatch_markers",
    "fold_mismatches",
    "marker_chips",
    "device_mismatch_marker_is_set",
    "mismatch_report",
    "deterministic_input",
]

# The same count at every call site, on purpose. Only a soak raises the eager runs (eager_runs); the trace replays
# stay _RUNS. For a local hunt for a rare race, pass eager_runs (never committed).
_RUNS = 10

# The DIDT runner (tests/didt/runner/checks.py) reads these names from test_mla's failure lines.
_EAGER, _REPLAYS, _TRACED = "eager runs", "replays", "traced vs eager"


@dataclass(frozen=True)
class Mismatch:
    """One output that was not bit-identical in one comparison."""

    comparison: str  # "eager runs" | "replays" | "traced vs eager"
    output: str  # the output's name
    chips: tuple[int, ...]  # mesh positions where it differed in at least one run; () for a metadata change
    detail: str  # host diff of the last run on those chips, or the metadata that changed
    device_ids: tuple[int, ...] = ()  # the device ids of `chips`, () when the mesh cannot say


@dataclass(frozen=True)
class Determinism:
    """What measure_determinism found. ok is True when every comparison was bit-identical."""

    name: str
    mismatches: tuple[Mismatch, ...]

    @property
    def ok(self) -> bool:
        return not self.mismatches

    @property
    def failures(self) -> tuple[str, ...]:
        """One line per mismatch, '<name>: <comparison> differ on chips [..] (device ids [..]) in <output>: <detail>';
        empty when ok. The DIDT runner parses the part up to the device ids."""
        return tuple(
            f"{self.name}: {m.comparison} differ"
            + (f" on chips {list(m.chips)}" if m.chips else "")
            + (f" (device ids {list(m.device_ids)})" if m.device_ids else "")
            + f" in {m.output}: {m.detail}"
            for m in self.mismatches
        )


def measure_determinism(
    device: ttnn.MeshDevice,
    step: Callable[[], ttnn.Tensor | Sequence[ttnn.Tensor]],
    *,
    name: str,
    outputs: Sequence[str] | None = None,
    traced: Callable[[], TracedStep] | None = None,
    eager_runs: int = _RUNS,
) -> Determinism:
    """Run `step` eager_runs times eagerly and _RUNS times as trace replays, and compare every returned tensor on
    device. Only a soak raises eager_runs; memory does not grow with it (the markers fold as the runs go).

    `step` runs the op or block once on fixed inputs and returns everything to check: a tensor or a (nested) sequence
    of them, including the caller's buffers it writes in place. Whoever allocates frees: the helper drops its references
    to what `step` returned and never deallocates it, so fresh outputs are freed with their last reference and the
    caller's buffers stay allocated. `outputs` names the returned tensors in order (default "output 0", ...). `traced`
    builds a TracedStep of the same `step` for blocks that need more to be captured (default TracedStep(device, step)).

    Never raises because results differ: a value or metadata (count, shape, dtype, layout, memory config) change is a
    Mismatch. Raises ValueError for eager_runs < 2, a wrong `outputs` length or a step that returns nothing; an
    exception from `step` propagates."""
    if eager_runs < 2:
        raise ValueError(f"eager_runs must be at least 2 (run 0 is the reference), got {eager_runs}")
    runs = _RUNS
    reference, copies, markers, mismatches = [], [], {}, []
    try:
        first = _tensors(step())
        if not first:
            raise ValueError(f"{name}: step returned no tensors")
        names = _output_names(outputs, len(first))
        metadata = [_metadata(t) for t in first]
        reference = [_snapshot(device, t) for t in first]  # `first` may be a buffer the step writes again
        del first  # dropped, not freed: it may be the caller's buffer

        # 1. eager runs, back to back; an output whose metadata changed is reported once and not compared again
        changed, last = set(), None
        for run in range(1, eager_runs):
            out = _tensors(step())
            if len(out) != len(reference):
                mismatches.append(
                    Mismatch(_EAGER, "outputs", (), f"run {run} returned {len(out)} tensors, run 0 {len(reference)}")
                )
                break
            for i, (want, tensor) in enumerate(zip(metadata, out)):
                if i in changed:
                    continue
                if change := _metadata_change(want, tensor, f"run {run}"):
                    changed.add(i)
                    mismatches.append(Mismatch(_EAGER, names[i], (), change))
                    continue
                markers[_EAGER, i] = merge_device_mismatch_markers(
                    markers.get((_EAGER, i)), device_mismatch_marker(reference[i], tensor)
                )
            last = (run, out)  # drops the previous run: work reusing its memory runs after the queued compare (one CQ)
        # Read the eager markers now: the trace phase may overwrite a returned in-place buffer, which the eager
        # diagnostics read. The capture syncs the device anyway, so this costs no extra sync.
        mismatches += _report(_EAGER, device, names, markers, lambda i: (reference[i], last[1][i], f"run {last[0]}"))
        last = out = None

        # 2. trace replays, each copied into a snapshot allocated before the capture
        copies = [[ttnn.allocate_tensor_on_device(x.spec, device) for x in reference] for _ in range(runs)]  # in DRAM
        compared = [i for i in range(len(reference)) if i not in changed]
        with (traced or (lambda: TracedStep(device, step)))() as t:
            t.capture()
            out = _tensors(t.output)
            if len(out) != len(reference):
                mismatches.append(
                    Mismatch(_TRACED, "outputs", (), f"the trace returned {len(out)} tensors, run 0 {len(reference)}")
                )
                compared = []
            for i in list(compared):
                if change := _metadata_change(metadata[i], out[i], "the trace"):
                    compared.remove(i)
                    mismatches.append(Mismatch(_TRACED, names[i], (), change))
            for copy in copies:  # one CQ: each copy runs after its replay, before the next
                t.replay(sync=False)
                for i in compared:
                    ttnn.copy(out[i], copy[i])
            del out
        for i in compared:
            for copy in copies[1:]:
                markers[_REPLAYS, i] = merge_device_mismatch_markers(
                    markers.get((_REPLAYS, i)), device_mismatch_marker(copies[0][i], copy[i])
                )
            markers[_TRACED, i] = device_mismatch_marker(reference[i], copies[0][i])
        mismatches += _report(
            _REPLAYS, device, names, markers, lambda i: (copies[0][i], copies[-1][i], f"replay {runs - 1}")
        )
        mismatches += _report(_TRACED, device, names, markers, lambda i: (reference[i], copies[0][i], None))
        return Determinism(name, tuple(mismatches))
    finally:
        drain(device)
        free([reference, copies, list(markers.values())])  # the helper's own tensors only


def assert_deterministic(
    device: ttnn.MeshDevice,
    step: Callable[[], ttnn.Tensor | Sequence[ttnn.Tensor]],
    *,
    name: str,
    outputs: Sequence[str] | None = None,
    traced: Callable[[], TracedStep] | None = None,
    eager_runs: int = _RUNS,
) -> None:
    """measure_determinism, raising AssertionError that lists every failure."""
    result = measure_determinism(device, step, name=name, outputs=outputs, traced=traced, eager_runs=eager_runs)
    if not result.ok:
        raise AssertionError(
            f"{name} is not deterministic ({eager_runs} eager runs, {_RUNS} replays):\n" + "\n".join(result.failures)
        )


def _tensors(output):
    """The device tensors of a step's output (a tensor or a sequence of them), in order."""
    return [output] if isinstance(output, ttnn.Tensor) else [t for item in output for t in _tensors(item)]


def _snapshot(device, tensor):
    """A copy of `tensor` in DRAM: with its spec when it is in DRAM already (ttnn.clone cannot copy an ND-sharded
    tensor, such as a KV cache), DRAM interleaved when it is in L1, where 2 * _RUNS + 1 copies may not fit."""
    spec = tensor.spec
    if tensor.memory_config().buffer_type != ttnn.BufferType.DRAM:
        spec = ttnn.TensorSpec(tensor.shape, tensor.dtype, tensor.layout, ttnn.BufferType.DRAM, tensor.tile)
    copy = ttnn.allocate_tensor_on_device(spec, device)
    ttnn.copy(tensor, copy)
    return copy


def _output_names(outputs, count):
    if outputs is None:
        return [f"output {i}" for i in range(count)]
    if len(outputs) != count:
        raise ValueError(f"outputs names {len(outputs)} tensors, the step returned {count}")
    return list(outputs)


def _metadata(tensor):
    return {
        "shape": tuple(tensor.shape),
        "dtype": tensor.dtype,
        "layout": tensor.layout,
        "memory config": tensor.memory_config(),
    }


def _metadata_change(want, tensor, where):
    """'<where> has <field> <value>, run 0 <value>' for the first field that differs from run 0, else None."""
    got = _metadata(tensor)
    for field, value in want.items():
        if got[field] != value:
            return f"{where} has {field} {got[field]}, run 0 {value}"
    return None


def _report(comparison, device, names, markers, pair):
    """Mismatches of one comparison from its markers (one readback each); `pair(i)` gives the reference, the last
    compared tensor and its label, read back only for an output that differed."""
    found = []
    for (kind, i), marker in markers.items():
        if kind != comparison or not (chips := marker_chips(marker)):
            continue
        try:  # a diagnostics error must not replace the failure itself
            detail = _chip_diff(*pair(i), chips)
        except Exception as e:
            detail = f"(diagnostics failed: {e})"
        found.append(Mismatch(comparison, names[i], tuple(chips), detail, _device_ids(device, chips)))
    return found


def _chip_diff(reference, actual, label, chips):
    """Per chip that differed: elements that differ in the last compared run and the largest absolute difference."""
    want = ttnn.get_device_tensors(ttnn.from_device(reference))
    got = ttnn.get_device_tensors(ttnn.from_device(actual))
    where = f" in {label}" if label else ""
    lines = []
    for chip in chips:
        a, b = ttnn.to_torch(want[chip]), ttnn.to_torch(got[chip])
        if torch.equal(a, b):
            lines.append(f"chip {chip}: equal{where}; differed in an earlier one")
            continue
        differs = a != b
        lines.append(
            f"chip {chip}: {int(differs.sum())}/{differs.numel()} elements differ{where}, "
            f"max |diff| {(a.float() - b.float()).abs().max().item():.1e}"
        )
    return "; ".join(lines)


def _device_ids(device, chips):
    """The device ids of mesh positions `chips` (marker_chips order, the mesh's row-major device order), or () when the
    mesh cannot say. Mesh positions are not chips a person can find; device ids are what the DIDT runner joins to PCI
    addresses."""
    try:
        ids = list(device.get_device_ids())
        return tuple(ids[c] for c in chips)
    except Exception:
        return ()


def deterministic_input(*shape, seed=0, scale=1.0, offset=0.0, dtype=torch.bfloat16):
    """Seeded normal draws (not a smooth pattern, which would give every TP rank the same values)."""
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=rng, dtype=dtype) * scale + offset


def device_mismatch_marker(reference, actual):
    """Non-zero on any chip where `actual` differs from `reference`. The comparison is computed in DRAM interleaved,
    since max cannot reduce an ND-sharded tensor."""
    mismatch = ttnn.ne(reference, actual, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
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
