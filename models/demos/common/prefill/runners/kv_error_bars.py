# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-layer KV-cache error bars: PCC and NRMSE of each cache half gated per layer, its fitted gain reported beside.

One PCC floor for the whole cache is set by its deepest layer and hides a regression on a shallow one, and PCC cannot
see a uniform scale error. A launcher leg opts in by pointing ``PREFILL_KV_ERROR_BARS`` at a bar file; unset, the
producer scores its whole-cache PCC only, exactly as before. The metrics are the long-context accuracy definitions
(``windowed_errors``), pooled over every row of the half: ``pcc``, ``nrmse = ‖x − y‖ / ‖y‖`` and ``gain = Σxy / Σyy``
of the device values x on the golden y. As in the long-context scorer's tiers, PCC and NRMSE are gated (tier 1) and
the gain is a diagnostic (tier 2): it is recorded in the verdict, printed beside every breach and summarised on pass,
and has no bar.

A bar file holds the window of sequence positions its bars were derived on and one entry per layer the leg scores,
keyed by the device layer (a KV-sharing consumer's entry scores its slot against its source's golden, as its PCC
does)::

    {"window": [0, 7680], "layers": {"0": {"nope": {"pcc_min": 0.999572, "nrmse_max": 0.0327}, "pe": {...}}, ...}}

The window is part of each bar's condition: the bars score positions ``[start, end)`` whatever the request length, so a
longer request is gated on the rows its bars were measured on, and a slot whose scored span does not cover the window
(a shorter request, another PCC window) is refused, never scored on other rows.

A half whose golden is constant (a NoPE layer's all-zero pe half) has no PCC: its bar is ``"pcc_min": null`` with
``"nrmse_max": 0``, so the device half must stay exactly zero.

Other top-level keys are documentation (where the bars were measured) and are not read.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from models.demos.common.prefill.long_context_accuracy.windowed_errors import SUM_YY, gain, nrmse, pcc, row_sums

ENV = "PREFILL_KV_ERROR_BARS"
HALVES = ("nope", "pe")
BAR_KEYS = ("pcc_min", "nrmse_max")


def _fmt(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.5f}"


@dataclass(frozen=True)
class HalfErrors:
    pcc: float | None  # None: the golden half is constant (a NoPE layer's all-zero pe half), so no PCC is defined
    nrmse: float
    gain: float | None  # None: the golden half is all zero, so no gain is defined

    def __str__(self) -> str:
        return f"pcc={_fmt(self.pcc)} nrmse={self.nrmse:.5f} gain={_fmt(self.gain)}"


def half_errors(expected: torch.Tensor, actual: torch.Tensor) -> HalfErrors:
    """PCC, NRMSE and fitted gain of one cache half [rows, cols] against its golden. Against an all-zero golden the
    NRMSE is 0 when the device half is zero too and inf otherwise, and PCC and gain are undefined (None)."""
    sums = row_sums(expected, actual)
    constant = expected.numel() == 0 or bool((expected == expected.reshape(-1)[0]).all())
    return HalfErrors(
        pcc=None if constant else pcc(sums),
        nrmse=nrmse(sums),
        gain=gain(sums) if sums[:, SUM_YY].sum() > 0 else None,
    )


@dataclass(frozen=True)
class HalfBar:
    pcc_min: float | None  # None: the half's golden is constant, and so must stay
    nrmse_max: float

    def breaches(self, errors: HalfErrors) -> list[str]:
        out = []
        if self.pcc_min is None and errors.pcc is not None:
            out.append(f"PCC {errors.pcc:.5f} where the bar expects a constant golden")
        elif self.pcc_min is not None and errors.pcc is None:
            out.append("PCC undefined (constant golden) where the bar has a PCC floor")
        elif self.pcc_min is not None and not errors.pcc >= self.pcc_min:
            out.append(f"PCC {errors.pcc:.6f} < {self.pcc_min}")
        if not errors.nrmse <= self.nrmse_max:
            out.append(f"NRMSE {errors.nrmse:.5f} > {self.nrmse_max}")
        return out


def _parse_bar(where: str, entry) -> HalfBar:
    want = f"{where}: want {{'pcc_min': x or null, 'nrmse_max': y}}, got {entry!r}"
    if not isinstance(entry, dict) or set(entry) != set(BAR_KEYS):
        raise ValueError(want)
    try:
        pcc_min = None if entry["pcc_min"] is None else float(entry["pcc_min"])
        nrmse_max = float(entry["nrmse_max"])
    except (TypeError, ValueError) as exc:
        raise ValueError(want) from exc
    if not (math.isfinite(nrmse_max) and nrmse_max >= 0):
        raise ValueError(f"{where}: want a finite nrmse_max >= 0, got {entry!r}")
    if pcc_min is not None and not (math.isfinite(pcc_min) and pcc_min <= 1):
        raise ValueError(f"{where}: want a finite pcc_min <= 1, got {entry!r}")
    return HalfBar(pcc_min, nrmse_max)


class KvErrorBars:
    """One verification's bars and what it found: the layers scored and every breach."""

    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        data = json.loads(Path(path).read_text())
        layers = data.get("layers") if isinstance(data, dict) else None
        if not isinstance(layers, dict) or not layers:
            raise ValueError(f"{path}: no 'layers' map")
        window = data.get("window")
        if not (
            isinstance(window, list)
            and len(window) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in window)
            and 0 <= window[0] < window[1]
        ):
            raise ValueError(
                f"{path}: want 'window': [start, end) of the positions the bars were derived on, got {window!r}"
            )
        self.window = (window[0], window[1])
        self.bars = {
            int(layer): {half: _parse_bar(f"{path} layer {layer} {half}", (entry or {}).get(half)) for half in HALVES}
            for layer, entry in layers.items()
        }
        self.measured: dict[int, dict[str, HalfErrors]] = {}
        self.failures: list[str] = []

    @classmethod
    def from_env(cls) -> "KvErrorBars | None":
        path = os.environ.get(ENV, "").strip()
        return cls(path) if path else None

    def check(self, layer: int, halves) -> dict[str, HalfErrors]:
        """Score one layer's (golden, device) halves, in ``HALVES`` order, and record any breach with the half's
        diagnostic gain beside it. A layer the file has no bar for is a breach: the leg would otherwise gate fewer
        layers than it scores."""
        errors = {half: half_errors(*pair) for half, pair in zip(HALVES, halves)}
        self.measured[layer] = errors
        bars = self.bars.get(layer)
        if bars is None:
            self.failures.append(f"layer {layer}: no bar in {self.path}")
            return errors
        for half in HALVES:
            self.failures += [
                f"layer {layer} {half} {b} (gain {_fmt(errors[half].gain)})" for b in bars[half].breaches(errors[half])
            ]
        return errors

    def rows_of(self, start: int, length: int) -> slice:
        """The rows of a scored span of positions ``[start, start + length)`` that hold the bars' window. Refuses a span
        that does not cover the window: its bars were not derived on the rows it would score."""
        lo, hi = self.window
        if not (start <= lo and hi <= start + length):
            raise ValueError(
                f"{self.path}: the bars were derived on positions [{lo},{hi}) but this slot's KV check scores "
                f"[{start},{start + length}), which does not cover them; run a request (and PCC window) that covers "
                f"[{lo},{hi}), or derive bars for this window"
            )
        return slice(lo - start, hi - start)

    @property
    def layers_checked(self) -> list[int]:
        return sorted(self.measured)

    def gain_summary(self) -> str:
        """The diagnostic gain's range per half over the layers scored: ``nope gain [lo, hi], pe gain [lo, hi]``."""
        parts = []
        for half in HALVES:
            gains = [errors[half].gain for errors in self.measured.values() if errors[half].gain is not None]
            parts.append(f"{half} gain [{min(gains):.5f}, {max(gains):.5f}]" if gains else f"{half} gain undefined")
        return ", ".join(parts)

    def verdict(self) -> dict:
        """The verdict file's record: the bar file, the window scored, the layers scored, every breach, and the
        measured values (from which ``bars_from_verdicts`` re-derives a leg's bars)."""
        return {
            "file": self.path,
            "window": list(self.window),
            "layers": self.layers_checked,
            "failures": list(self.failures),
            "measured": {
                str(layer): {half: {"pcc": e.pcc, "nrmse": e.nrmse, "gain": e.gain} for half, e in errors.items()}
                for layer, errors in sorted(self.measured.items())
            },
        }


def bars_from_verdicts(runs: list[list[dict]], *, error_factor: float) -> dict:
    """A bar file's ``layers`` from clean runs of a leg: per layer and half, each gated error may grow by
    ``error_factor`` over the worst measured, so ``nrmse_max`` is ``error_factor`` times the largest NRMSE and
    ``1 - pcc_min`` is ``error_factor`` times the largest ``1 - PCC``. Each run is its ranks' verdicts (the
    producer's ``rank<r>.json``); every run must have scored the same layers."""
    measured_runs = []
    for verdicts in runs:
        measured = {}
        for verdict in verdicts:
            measured.update(verdict["kv_error_bars"]["measured"])
        measured_runs.append(measured)
    layers = sorted(measured_runs[0], key=int)
    if any(sorted(m, key=int) != layers for m in measured_runs):
        raise ValueError(f"the runs scored different layers: {[sorted(m, key=int) for m in measured_runs]}")
    out = {}
    for layer in layers:
        out[layer] = {}
        for half in HALVES:
            values = [m[layer][half] for m in measured_runs]
            pccs = [v["pcc"] for v in values]
            if any(p is None for p in pccs) and not all(p is None for p in pccs):
                raise ValueError(f"layer {layer} {half}: the golden is constant in some runs only: PCCs {pccs}")
            # Rounded outward: PCC to 1e-6 (a clean 1 - PCC is as small as 1e-5), NRMSE to 1e-4.
            out[layer][half] = {
                "pcc_min": None if pccs[0] is None else math.floor((1 - error_factor * (1 - min(pccs))) * 1e6) / 1e6,
                "nrmse_max": math.ceil(error_factor * max(v["nrmse"] for v in values) * 1e4) / 1e4,
            }
    return out


def main(argv: list[str] | None = None) -> None:
    """Write a leg's bar file from the verdict directories (``PREFILL_PCC_SUMMARY_DIR``) of its clean runs."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("verdict_dirs", nargs="+", help="one PREFILL_PCC_SUMMARY_DIR per clean run")
    parser.add_argument("--error-factor", type=float, required=True, help="headroom on the worst NRMSE and 1 - PCC")
    parser.add_argument("--source", required=True, help="where and when the runs were measured")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    runs = [[json.loads(p.read_text()) for p in sorted(Path(d).glob("rank*.json"))] for d in args.verdict_dirs]
    windows = {tuple(v["kv_error_bars"]["window"]) for verdicts in runs for v in verdicts}
    if len(windows) != 1:
        raise ValueError(f"the runs scored different windows: {sorted(windows)}")
    (window,) = windows
    layers = bars_from_verdicts(runs, error_factor=args.error_factor)
    source = (
        f"{args.source}; nrmse_max = {args.error_factor} x max clean NRMSE, 1 - pcc_min = {args.error_factor} x max"
        " clean (1 - PCC); the gain is a diagnostic with no bar"
    )
    # One line per layer, so a refresh reads as a per-layer diff.
    rows = ",\n".join(f"  {json.dumps(layer)}: {json.dumps(bars)}" for layer, bars in layers.items())
    header = f' "source": {json.dumps(source)},\n "window": {json.dumps(list(window))},\n'
    Path(args.out).write_text(f'{{\n{header} "layers": {{\n{rows}\n }}\n}}\n')


if __name__ == "__main__":
    main()
