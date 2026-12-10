# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-layer KV-cache error bars: NRMSE and fitted gain of each cache half, beside the producer's per-layer KV PCC.

PCC cannot see a uniform scale error, and a per-layer PCC floor set for the deepest layer hides a regression on a
shallow one. A launcher leg opts in by pointing ``PREFILL_KV_ERROR_BARS`` at a bar file; unset, the producer scores
PCC only, exactly as before. The metrics are the long-context accuracy definitions (``windowed_errors``):
``nrmse = ‖x − y‖ / ‖y‖`` and ``gain = Σxy / Σyy`` of the device values x on the golden y, pooled over every row of
the half.

A bar file holds one entry per layer the leg scores, keyed by the device layer (a KV-sharing consumer's entry scores
its slot against its source's golden, as its PCC does)::

    {"layers": {"0": {"nope": {"nrmse_max": 0.033, "gain": [0.99, 1.01]}, "pe": {...}}, ...}}

A half whose golden is all zero (a NoPE layer's pe half) has no gain: its bar is ``"gain": null`` with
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

from models.demos.common.prefill.long_context_accuracy.windowed_errors import SUM_YY, gain, nrmse, row_sums

ENV = "PREFILL_KV_ERROR_BARS"
HALVES = ("nope", "pe")


@dataclass(frozen=True)
class HalfErrors:
    nrmse: float
    gain: float | None  # None: the golden half is all zero (a NoPE layer's pe half), so no gain is defined

    def __str__(self) -> str:
        return f"nrmse={self.nrmse:.5f} gain={'undefined' if self.gain is None else f'{self.gain:.5f}'}"


def half_errors(expected: torch.Tensor, actual: torch.Tensor) -> HalfErrors:
    """NRMSE and fitted gain of one cache half [rows, cols] against its golden. Against an all-zero golden the NRMSE
    is 0 when the device half is zero too and inf otherwise, and the gain is undefined (None)."""
    sums = row_sums(expected, actual)
    return HalfErrors(nrmse=nrmse(sums), gain=gain(sums) if sums[:, SUM_YY].sum() > 0 else None)


@dataclass(frozen=True)
class HalfBar:
    nrmse_max: float
    gain: tuple[float, float] | None  # None: the half's golden is all zero, and so must stay

    def breaches(self, errors: HalfErrors) -> list[str]:
        out = []
        if not errors.nrmse <= self.nrmse_max:
            out.append(f"NRMSE {errors.nrmse:.5f} > {self.nrmse_max}")
        if self.gain is None and errors.gain is not None:
            out.append(f"gain {errors.gain:.5f} where the bar expects an all-zero golden")
        elif self.gain is not None and errors.gain is None:
            out.append("gain undefined (all-zero golden) where the bar has a gain band")
        elif self.gain is not None and not self.gain[0] <= errors.gain <= self.gain[1]:
            out.append(f"gain {errors.gain:.5f} outside [{self.gain[0]}, {self.gain[1]}]")
        return out


def _parse_bar(where: str, entry) -> HalfBar:
    try:
        nrmse_max = float(entry["nrmse_max"])
        gain = None if entry["gain"] is None else tuple(float(g) for g in entry["gain"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{where}: want {{'nrmse_max': x, 'gain': [lo, hi] or null}}, got {entry!r}") from exc
    if not (math.isfinite(nrmse_max) and nrmse_max >= 0):
        raise ValueError(f"{where}: want a finite nrmse_max >= 0, got {entry!r}")
    if gain is not None and not (len(gain) == 2 and all(map(math.isfinite, gain)) and gain[0] < gain[1]):
        raise ValueError(f"{where}: want a finite gain band lo < hi, got {entry!r}")
    return HalfBar(nrmse_max, gain)


class KvErrorBars:
    """One verification's bars and what it found: the layers scored and every breach."""

    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        data = json.loads(Path(path).read_text())
        layers = data.get("layers") if isinstance(data, dict) else None
        if not isinstance(layers, dict) or not layers:
            raise ValueError(f"{path}: no 'layers' map")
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
        """Score one layer's (golden, device) halves, in ``HALVES`` order, and record any breach. A layer the file
        has no bar for is a breach: the leg would otherwise gate fewer layers than it scores."""
        errors = {half: half_errors(*pair) for half, pair in zip(HALVES, halves)}
        self.measured[layer] = errors
        bars = self.bars.get(layer)
        if bars is None:
            self.failures.append(f"layer {layer}: no bar in {self.path}")
            return errors
        for half in HALVES:
            self.failures += [f"layer {layer} {half} {b}" for b in bars[half].breaches(errors[half])]
        return errors

    @property
    def layers_checked(self) -> list[int]:
        return sorted(self.measured)

    def verdict(self) -> dict:
        """The verdict file's record: the bar file, the layers scored, every breach, and the measured values (from
        which ``bars_from_verdicts`` re-derives a leg's bars)."""
        return {
            "file": self.path,
            "layers": self.layers_checked,
            "failures": list(self.failures),
            "measured": {
                str(layer): {half: {"nrmse": e.nrmse, "gain": e.gain} for half, e in errors.items()}
                for layer, errors in sorted(self.measured.items())
            },
        }


def bars_from_verdicts(runs: list[list[dict]], *, nrmse_factor: float, gain_margin: float) -> dict:
    """A bar file's ``layers`` from clean runs of a leg: per layer and half, ``nrmse_max`` is ``nrmse_factor`` times
    the largest NRMSE measured and the gain band is the measured gains' range widened by ``gain_margin`` on each side.
    Each run is its ranks' verdicts (the producer's ``rank<r>.json``); every run must have scored the same layers."""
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
            gains = [v["gain"] for v in values]
            if any(g is None for g in gains) and not all(g is None for g in gains):
                raise ValueError(f"layer {layer} {half}: the golden is all zero in some runs only: gains {gains}")
            out[layer][half] = {
                "nrmse_max": math.ceil(nrmse_factor * max(v["nrmse"] for v in values) * 1e4) / 1e4,
                "gain": None
                if gains[0] is None
                else [
                    math.floor((min(gains) - gain_margin) * 1e4) / 1e4,
                    math.ceil((max(gains) + gain_margin) * 1e4) / 1e4,
                ],
            }
    return out


def main(argv: list[str] | None = None) -> None:
    """Write a leg's bar file from the verdict directories (``PREFILL_PCC_SUMMARY_DIR``) of its clean runs."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("verdict_dirs", nargs="+", help="one PREFILL_PCC_SUMMARY_DIR per clean run")
    parser.add_argument("--nrmse-factor", type=float, required=True)
    parser.add_argument("--gain-margin", type=float, required=True)
    parser.add_argument("--source", required=True, help="where and when the runs were measured")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    runs = [[json.loads(p.read_text()) for p in sorted(Path(d).glob("rank*.json"))] for d in args.verdict_dirs]
    layers = bars_from_verdicts(runs, nrmse_factor=args.nrmse_factor, gain_margin=args.gain_margin)
    source = (
        f"{args.source}; nrmse_max = {args.nrmse_factor} x max clean NRMSE, gain = clean range +/- {args.gain_margin}"
    )
    # One line per layer, so a refresh reads as a per-layer diff.
    rows = ",\n".join(f"  {json.dumps(layer)}: {json.dumps(bars)}" for layer, bars in layers.items())
    Path(args.out).write_text(f'{{\n "source": {json.dumps(source)},\n "layers": {{\n{rows}\n }}\n}}\n')


if __name__ == "__main__":
    main()
