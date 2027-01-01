# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Coarse-to-Sparse (C2S) schedule maths: which token grid and which attention window each denoise
forward uses.

Host-side and standard library only (no torch, numpy or ttnn), so it imports anywhere.

Sources: "Coarse-to-Sparse Diffusion for Efficient Image and Video Generation" (arXiv 2612.10446) for the
two schedules, and SPEED (arXiv 2605.18736) for the resolution transition. The papers give the formulas.
The order of operations, the rounding and the ratio ``r`` are not printed anywhere: they follow the two
per-step tables of the C2S project page, which :func:`build_plan` reproduces step for step (see
``tests/models/minimax_h3/test_c2s_schedule_minimax_h3.py``).

Conventions
-----------
* ``sigma`` is the H3 scheduler's sigma: 1 is pure noise, 0 is clean. It equals the paper's time ``t``.
  The paper's "noise level" ``sigma_t`` is ``sigma / (1 - sigma)`` here (:func:`noise_to_signal`).
* A schedule of ``n`` sigma points gives ``n - 1`` forwards. Forward ``i`` runs at ``sigmas[i]`` and steps
  to ``sigmas[i + 1]``.
* Spatial frequency ``w``: cycles per SHORT frame side on the full-resolution latent grid. A token grid
  whose short side is ``h`` tokens (2x2 patches, so ``2h`` latents) has Nyquist index ``h``.
* Temporal frequency ``v``: cycles per clip. ``f`` latent frames have Nyquist index ``f / 2``.
* A grid is ``(frames, h_tok, w_tok)``. A window is ``(wt, wh, ww)`` in tokens, or ``None`` for dense.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

Grid = Tuple[int, int, int]
Window = Tuple[int, int, int]


# ------------------------------------------------------------------------------------------------------------- Formulas


def noise_to_signal(sigma: float) -> float:
    """The paper's noise level ``sigma_t = t / (1 - t)`` for H3 sigma ``t``; ``inf`` at sigma = 1."""
    if not 0.0 <= sigma <= 1.0:
        raise ValueError(f"sigma must be in [0, 1], got {sigma}")
    if sigma >= 1.0:
        return math.inf
    return sigma / (1.0 - sigma)


def power_law(w: float, A: float, beta: float) -> float:
    """Paper Eq. (3): clean power ``P(w) = A * w**(-beta)`` at frequency ``w > 0`` (white noise has power 1)."""
    if w <= 0:
        raise ValueError(f"frequency must be positive, got {w}")
    return A * w ** (-beta)


def activation_sigma(w: float, A: float, beta: float, delta: float) -> float:
    """Paper Eq. (5), the activation time of frequency ``w``.

    While ``sigma >= activation_sigma`` the best velocity at ``w`` is within mean squared error ``delta`` of
    pure noise, so the grid does not need to hold that frequency yet.
    """
    _check_unit_interval("delta", delta)
    p = power_law(w, A, beta)
    return 1.0 / (1.0 + math.sqrt(delta / (p * (1.0 + p - delta))))


def active_power(sigma: float, delta: float) -> float:
    """Eq. (5) solved for the power: a frequency is active at ``sigma`` when its clean power is at least this.

    ``P* = (sqrt((1 - delta)^2 + 4 delta s^2) - (1 - delta)) / 2`` with ``s = noise_to_signal(sigma)``,
    written in the form that does not cancel at small ``s``.
    """
    _check_unit_interval("delta", delta)
    s = noise_to_signal(sigma)
    if math.isinf(s):
        return math.inf
    a = 1.0 - delta
    x = 4.0 * delta * s * s
    return 0.5 * x / (math.sqrt(a * a + x) + a)


def cutoff_frequency(sigma: float, A: float, beta: float, delta: float) -> float:
    """Paper Eq. (6) in closed form: ``w_max(sigma) = (A / P*(sigma))**(1 / beta)``, the highest active
    frequency. 0 at sigma = 1 and ``inf`` at sigma = 0."""
    p = active_power(sigma, delta)
    if math.isinf(p):
        return 0.0
    if p <= 0.0:
        return math.inf
    return (A / p) ** (1.0 / beta)


def resolved_frequency(sigma: float, A: float, beta: float, eta: float) -> float:
    """Paper Eq. (10): ``w_eta(sigma) = [A eta / (s^2 (1 - eta))]**(1 / beta)``, the highest frequency whose
    remaining uncertainty is at most ``eta``. 0 at sigma = 1 and ``inf`` at sigma = 0."""
    _check_unit_interval("eta", eta)
    s = noise_to_signal(sigma)
    if math.isinf(s):
        return 0.0
    if s <= 0.0:
        return math.inf
    return (A * eta / (s * s * (1.0 - eta))) ** (1.0 / beta)


def resolved_sigma(w: float, A: float, beta: float, eta: float) -> float:
    """Inverse of Eq. (10): the sigma at which frequency ``w`` becomes eta-resolved."""
    _check_unit_interval("eta", eta)
    p = power_law(w, A, beta)
    return 1.0 / (1.0 + math.sqrt((1.0 - eta) / (eta * p)))


def growth_ratio(positions_old: int, positions_new: int) -> float:
    """``r = sqrt(N_new / N_old)``, N = number of latent positions (frames x height x width).

    Equal to SPEED's scale ratio when height and width grow by the same factor. For any other growth this
    is the factor that keeps SPEED's identity exact (tested in ``test_c2s_spectral_minimax_h3.py``).
    """
    if positions_old <= 0 or positions_new <= 0:
        raise ValueError("position counts must be positive")
    return math.sqrt(positions_new / positions_old)


def kappa(sigma: float, r: float) -> float:
    """SPEED Eq. (5): the factor the expanded latent is multiplied by, ``r / (1 + (r - 1) sigma)``."""
    return r / (1.0 + (r - 1.0) * sigma)


def aligned_sigma(sigma: float, r: float) -> float:
    """SPEED Eq. (6): the sigma the model runs at after an expansion, ``kappa * sigma``.

    Same thing: the noise level ``sigma / (1 - sigma)`` is multiplied by ``r``.
    """
    return sigma * kappa(sigma, r)


def shift_sigma(u: float, shift: float) -> float:
    """One raw sigma ``u`` through the H3 scheduler's shift: ``shift * u / (1 + (shift - 1) * u)``."""
    return shift * u / (1.0 + (shift - 1.0) * u)


def shifted_sigmas(num_points: int, shift: float) -> List[float]:
    """``linspace(1, 0, num_points)`` pushed through ``shift * u / (1 + (shift - 1) * u)``: the H3 scheduler's
    grid (video shift 12, audio shift 3), here in float64. The scheduler itself works in float32; pass its
    own ``sigmas`` to :func:`build_plan` when the exact values matter."""
    if num_points < 2:
        raise ValueError(f"need at least 2 sigma points, got {num_points}")
    if shift <= 0:
        raise ValueError(f"shift must be positive, got {shift}")
    out = []
    for i in range(num_points):
        u = 1.0 - i / (num_points - 1)
        out.append(shift_sigma(u, shift))
    return out


def _check_unit_interval(name: str, value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {value}")


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


# -------------------------------------------------------------------------------------------------------- Configuration


@dataclass(frozen=True)
class PowerLaw:
    """``P(w) = A * w**(-beta)``, fitted on normalised clean latents (orthonormal transform, noise = 1)."""

    A: float
    beta: float

    def __post_init__(self):
        if self.A <= 0 or self.beta <= 0:
            raise ValueError(f"A and beta must be positive, got A={self.A}, beta={self.beta}")

    def power(self, w: float) -> float:
        return power_law(w, self.A, self.beta)


WindowFloor = Union[None, Tuple[int, int, int], Callable[[Grid], Tuple[int, int, int]]]


@dataclass(frozen=True)
class C2SConfig:
    """Everything :func:`build_plan` needs besides the sigma list and the full grid.

    spatial        power law of the spatial spectrum (cycles per short frame side).
    delta          error tolerance of the coarse schedule, in (0, 1). ``None``: always the full grid.
    eta            uncertainty threshold of the sparse schedule, in (0, 1). ``None``: always dense.
    temporal       power law of the temporal spectrum (cycles per clip). ``None``: no temporal axis, every
                   frame is kept and the window always spans all frames.
    grids          discrete list of allowed ``(h_tok, w_tok)`` grids. The full grid is always allowed.
    min_short      continuous range instead of a list: the lowest short side in tokens.
    long_side      continuous range only: long side in tokens from the short side. Default keeps the aspect
                   of the full grid, rounded up. (Model-specific; WAN uses its own rule.)
    min_frames     lowest latent frame count. ``None``: frames are never coarsened.
    frame_counts   optional discrete list of allowed frame counts (the full count is always allowed).
    window_floor   smallest window ``(wt, wh, ww)``, or a function of the grid returning it. ``None``: 1.
    temporal_window  ``False`` keeps the time window at all frames even when a temporal law is given.
    retime         ``True`` (the paper, SPEED Eq. (6)): the first forward after an expansion runs at the aligned
                   sigma ``kappa * sigma``. ``False``: it runs at its scheduled sigma (a distilled model's own
                   grid time); the expansion still leaves the latents at the aligned sigma (``aligned_sigma``).
    """

    spatial: PowerLaw
    delta: Optional[float] = None
    eta: Optional[float] = None
    temporal: Optional[PowerLaw] = None
    grids: Optional[Sequence[Tuple[int, int]]] = None
    min_short: Optional[int] = None
    long_side: Optional[Callable[[int], int]] = None
    min_frames: Optional[int] = None
    frame_counts: Optional[Sequence[int]] = None
    window_floor: WindowFloor = None
    temporal_window: bool = True
    retime: bool = True


# --------------------------------------------------------------------------------------------------------- Plan objects


@dataclass(frozen=True)
class C2SForward:
    """One model forward of the plan."""

    index: int
    sigma: float  # scheduled sigma
    grid: Grid  # (frames, h_tok, w_tok)
    model_sigma: float  # sigma the model is called at: the aligned sigma when the grid grew and `retime`, else `sigma`
    grew: bool  # the grid is larger than at the previous forward (an expansion happens before this forward)
    ratio: float  # r = sqrt(N_new / N_old); 1.0 when the grid did not grow
    window: Optional[Window]  # (wt, wh, ww) tokens, None = dense
    stage: int  # index of the stage this forward belongs to
    cutoff: Optional[float]  # w_max at the scheduled sigma (None when delta is None)
    temporal_cutoff: Optional[float]  # v_max at the scheduled sigma (None without temporal coarsening)
    # The sigma the expansion before this forward leaves the latents at (SPEED Eq. (6)); None when the grid did not
    # grow. Equal to `model_sigma` when the plan re-times, above it when it does not.
    aligned_sigma: Optional[float] = None

    @property
    def video_tokens(self) -> int:
        return self.grid[0] * self.grid[1] * self.grid[2]

    @property
    def window_tokens(self) -> int:
        """Tokens one query attends to inside the video grid (the whole grid when dense)."""
        if self.window is None:
            return self.video_tokens
        return self.window[0] * self.window[1] * self.window[2]

    @property
    def window_fraction(self) -> float:
        """Token-level kept fraction of the window: window tokens / grid tokens (1.0 when dense).

        It counts a full window for every query, i.e. a window that is shifted to stay inside the grid at
        the borders. A window that is cut at the borders keeps less.
        """
        return self.window_tokens / self.video_tokens

    def kept_fraction(self, prefix_rows: int = 0) -> float:
        """Kept fraction of (query, key) pairs over the whole packed sequence, token level.

        ``prefix_rows`` (text, audio, condition rows) are dense both ways: every row keeps them as keys and
        they attend to everything, as the paper says for condition tokens.
        """
        if self.window is None:
            return 1.0
        video = self.video_tokens
        total = prefix_rows + video
        return (video * (prefix_rows + self.window_tokens) + prefix_rows * total) / (total * total)


@dataclass(frozen=True)
class C2SStage:
    """A maximal run of forwards on one grid.

    ``sigmas`` has ``count + 1`` values for an Euler solver: the model sigma of the first forward (the
    aligned sigma if the stage starts with an expansion and the plan re-times), the scheduled sigmas of the
    later forwards, then the scheduled sigma at which the next stage starts (the last value of the input list,
    0.0 for a full schedule, after the last forward). Forward ``j`` of the stage runs at ``sigmas[j]`` and
    steps to ``sigmas[j + 1]``.
    """

    index: int
    grid: Grid
    first: int  # index of the stage's first forward
    count: int  # number of forwards
    sigmas: Tuple[float, ...]
    windows: Tuple[Optional[Window], ...]  # one per forward
    ratio: float  # r of the expansion into this stage (1.0 for the first stage)
    entry_sigma: float  # scheduled sigma of the first forward: the expansion into this stage uses this value
    # The sigma the expansion into this stage leaves the latents at; None for the first stage. `sigmas[0]` when the
    # plan re-times (the default); without re-timing `sigmas[0]` is `entry_sigma` and this value sits above it.
    aligned_sigma: Optional[float] = None

    @property
    def last(self) -> int:
        return self.first + self.count - 1


@dataclass(frozen=True)
class C2SPrediction:
    """Predicted times from a cost model. One value per estimate of the model (``names``)."""

    names: Tuple[str, ...]
    per_forward_ms: Tuple[Tuple[float, ...], ...]
    notes: Tuple[str, ...]  # one per forward: "" or what the cost model could not credit
    total_s: Tuple[float, ...]
    baseline_s: Tuple[float, ...]  # every forward dense on the full grid, by the same model
    speedup: Tuple[float, ...]


class H3CostModel:
    """Predicted time of one forward on one Blackhole Galaxy at 130 W, fitted on one tree state. A prediction, not
    a measurement.

    * Dense, two forms (ms, ``n`` = padded rows / 10,000):
      form 1 = ``0.9546 * (116.73 n + 31.456 n^2)``, form 2 = ``0.9546 * (77.1 + 93.67 n + 32.952 n^2)``.
      Both pass within 0.1 % of the measured 4810 ms at 109,312 rows and drift apart below 37k rows, where
      nothing was measured.
    * Sparse (kept-blocks-only attention), measured only at 109,312 padded rows and kept fractions 0.06 to
      0.20: ``4810 - 50 * (73.70 - (10.91 + 59.50 f))`` = ``1670.5 + 2975 f`` ms (50 blocks; dense attention
      73.70 ms per call; sparse 10.91 ms + 59.50 ms per unit of kept fraction). A window on any other
      length, or one that keeps more than 0.20, gets the dense time (no credit) and a note. Below 0.06 the
      line is used and flagged as extrapolated.

    Call it with ``(rows, kept_fraction)``; ``kept_fraction=None`` means dense. Any callable with that
    signature returning one number or a tuple of numbers (ms) can replace it in :meth:`C2SPlan.predict`.
    """

    names = ("form1", "form2")

    def __init__(
        self,
        scale: float = 0.9546,
        form1: Tuple[float, float, float] = (0.0, 116.73, 31.456),
        form2: Tuple[float, float, float] = (77.1, 93.67, 32.952),
        pad_multiple: int = 256,
        sparse_rows: int = 109_312,
        full_ms: float = 4810.0,
        blocks: int = 50,
        dense_attention_ms: float = 73.70,
        sparse_attention_floor_ms: float = 10.91,
        sparse_attention_slope_ms: float = 59.50,
        sparse_range: Tuple[float, float] = (0.06, 0.20),
    ):
        self.scale = scale
        self.form1 = form1
        self.form2 = form2
        self.pad_multiple = pad_multiple
        self.sparse_rows = sparse_rows
        self.full_ms = full_ms
        self.blocks = blocks
        self.dense_attention_ms = dense_attention_ms
        self.sparse_attention_floor_ms = sparse_attention_floor_ms
        self.sparse_attention_slope_ms = sparse_attention_slope_ms
        self.sparse_range = sparse_range

    def padded(self, rows: int) -> int:
        m = self.pad_multiple
        return -(-rows // m) * m

    def dense_ms(self, rows: int) -> Tuple[float, float]:
        n = self.padded(rows) / 10000.0
        return tuple(self.scale * (c + a * n + b * n * n) for c, a, b in (self.form1, self.form2))

    def sparse_ms(self, kept_fraction: float) -> float:
        sparse_attention = self.sparse_attention_floor_ms + self.sparse_attention_slope_ms * kept_fraction
        return self.full_ms - self.blocks * (self.dense_attention_ms - sparse_attention)

    def note(self, rows: int, kept_fraction: Optional[float] = None) -> str:
        if kept_fraction is None or kept_fraction >= 1.0:
            return ""
        if self.padded(rows) != self.sparse_rows:
            return f"window not credited (sparse time measured only at {self.sparse_rows} padded rows)"
        if kept_fraction > self.sparse_range[1]:
            return f"window not credited (kept {kept_fraction:.3f} is above the measured range)"
        if kept_fraction < self.sparse_range[0]:
            return f"sparse line extrapolated (kept {kept_fraction:.3f} is below the measured range)"
        return ""

    def __call__(self, rows: int, kept_fraction: Optional[float] = None) -> Tuple[float, float]:
        dense = self.dense_ms(rows)
        if kept_fraction is None or kept_fraction >= 1.0:
            return dense
        if self.padded(rows) != self.sparse_rows or kept_fraction > self.sparse_range[1]:
            return dense
        sparse = self.sparse_ms(kept_fraction)
        return tuple(min(sparse, d) for d in dense)


@dataclass(frozen=True)
class C2SPlan:
    """The per-forward plan and its stages. Built by :func:`build_plan`."""

    sigmas: Tuple[float, ...]
    full_grid: Grid
    config: C2SConfig
    forwards: Tuple[C2SForward, ...]
    stages: Tuple[C2SStage, ...]

    # ---- token counts ----
    def video_tokens(self) -> List[int]:
        return [f.video_tokens for f in self.forwards]

    def rows(self, prefix_rows: int = 0) -> List[int]:
        """Packed sequence rows per forward: ``prefix_rows`` (text + audio + condition) + video tokens."""
        return [prefix_rows + f.video_tokens for f in self.forwards]

    def padded_rows(self, prefix_rows: int = 0, multiple: int = 256) -> List[int]:
        """Rows rounded up to ``multiple`` (256 = 8 sequence shards x 32-row tiles on the 4x8)."""
        return [-(-n // multiple) * multiple for n in self.rows(prefix_rows)]

    # ---- kept fractions ----
    def window_fractions(self) -> List[float]:
        return [f.window_fraction for f in self.forwards]

    def kept_fractions(self, prefix_rows: int = 0) -> List[float]:
        return [f.kept_fraction(prefix_rows) for f in self.forwards]

    # ---- predicted time ----
    def predict(
        self,
        cost_model: Optional[Callable] = None,
        prefix_rows: int = 0,
        kept_fractions: Optional[Sequence[Optional[float]]] = None,
        stage_overhead_ms: float = 0.0,
    ) -> C2SPrediction:
        """Predicted time per forward and in total.

        cost_model         ``f(rows, kept_fraction) -> ms`` or a tuple of ms; default :class:`H3CostModel`.
        prefix_rows        text + audio + condition rows that ride along at every grid.
        kept_fractions     optional override per forward (for example block-level fractions of a real
                           mask); ``None`` entries fall back to the token-level value.
        stage_overhead_ms  added once per stage (table rebuild, expansion); 0 by default, not measured.
        """
        model = cost_model if cost_model is not None else H3CostModel()
        rows = self.rows(prefix_rows)
        kept = self.kept_fractions(prefix_rows)
        if kept_fractions is not None:
            if len(kept_fractions) != len(self.forwards):
                raise ValueError("kept_fractions must hold one value per forward")
            kept = [k if o is None else float(o) for k, o in zip(kept, kept_fractions)]
        note_fn = getattr(model, "note", None)
        per, notes = [], []
        for fwd, n, k in zip(self.forwards, rows, kept):
            k_arg = None if fwd.window is None else k
            per.append(_as_tuple(model(n, k_arg)))
            notes.append(note_fn(n, k_arg) if note_fn is not None else "")
        width = len(per[0])
        names = tuple(getattr(model, "names", None) or tuple(f"estimate{j + 1}" for j in range(width)))
        overhead = stage_overhead_ms * len(self.stages)
        total = tuple((sum(p[j] for p in per) + overhead) / 1000.0 for j in range(width))
        full_rows = prefix_rows + self.full_grid[0] * self.full_grid[1] * self.full_grid[2]
        base = _as_tuple(model(full_rows, None))
        baseline = tuple(b * len(self.forwards) / 1000.0 for b in base)
        speedup = tuple(b / t if t > 0 else math.inf for b, t in zip(baseline, total))
        return C2SPrediction(names, tuple(per), tuple(notes), total, baseline, speedup)

    # ---- output ----
    def to_dict(self) -> dict:
        """JSON-serialisable form (functions in the config are left out)."""
        cfg = self.config
        return {
            "full_grid": list(self.full_grid),
            "sigmas": list(self.sigmas),
            "config": {
                "spatial": {"A": cfg.spatial.A, "beta": cfg.spatial.beta},
                "temporal": None if cfg.temporal is None else {"A": cfg.temporal.A, "beta": cfg.temporal.beta},
                "delta": cfg.delta,
                "eta": cfg.eta,
                "grids": None if cfg.grids is None else [list(g) for g in cfg.grids],
                "min_short": cfg.min_short,
                "min_frames": cfg.min_frames,
                "frame_counts": None if cfg.frame_counts is None else list(cfg.frame_counts),
                "window_floor": list(cfg.window_floor) if isinstance(cfg.window_floor, (tuple, list)) else None,
                "temporal_window": cfg.temporal_window,
                "retime": cfg.retime,
            },
            "forwards": [
                {
                    "index": f.index,
                    "sigma": f.sigma,
                    "grid": list(f.grid),
                    "model_sigma": f.model_sigma,
                    "aligned_sigma": f.aligned_sigma,
                    "grew": f.grew,
                    "ratio": f.ratio,
                    "window": None if f.window is None else list(f.window),
                    "stage": f.stage,
                }
                for f in self.forwards
            ],
            "stages": [
                {
                    "index": s.index,
                    "grid": list(s.grid),
                    "first": s.first,
                    "count": s.count,
                    "sigmas": list(s.sigmas),
                    "windows": [None if w is None else list(w) for w in s.windows],
                    "ratio": s.ratio,
                    "entry_sigma": s.entry_sigma,
                    "aligned_sigma": s.aligned_sigma,
                }
                for s in self.stages
            ],
        }

    def table(self, prefix_rows: int = 0, cost_model: Optional[Callable] = None) -> str:
        """The plan as text: one line per forward, the stages, and the predicted denoise time."""
        pred = self.predict(cost_model, prefix_rows)
        padded = self.padded_rows(prefix_rows)
        kept = self.kept_fractions(prefix_rows)
        head = "  i  sigma    model    grid        r       window      w_max    tokens  padded  kept   " + "  ".join(
            f"{n:>7}" for n in pred.names
        )
        lines = [head]
        for f, pad, k, ms, note in zip(self.forwards, padded, kept, pred.per_forward_ms, pred.notes):
            grid = "x".join(str(v) for v in f.grid)
            window = "dense" if f.window is None else "x".join(str(v) for v in f.window)
            ratio = f"{f.ratio:.4f}" if f.grew else "-"
            cutoff = "-" if f.cutoff is None else ("inf" if math.isinf(f.cutoff) else f"{f.cutoff:.2f}")
            line = (
                f"{f.index:3d}  {f.sigma:.5f}  {f.model_sigma:.5f}  {grid:<10}  {ratio:<6}  {window:<10}  "
                f"{cutoff:>7}  {f.video_tokens:6d}  {pad:6d}  {k:.3f}  " + "  ".join(f"{v:7.0f}" for v in ms)
            )
            if note:
                line += "  " + note
            lines.append(line)
        lines.append("stages (forward i of a stage runs at sigmas[i] and steps to sigmas[i + 1]):")
        for s in self.stages:
            grid = "x".join(str(v) for v in s.grid)
            first_sigma = f"{s.sigmas[0]:.5f}"
            if s.index > 0 and s.aligned_sigma is not None and s.sigmas[0] != s.aligned_sigma:
                first_sigma += (
                    f" (scheduled, not re-timed; the expansion leaves the latents at {s.aligned_sigma:.5f}, "
                    f"r {s.ratio:.4f})"
                )
            elif s.index > 0:
                first_sigma += f" (aligned from {s.entry_sigma:.5f}, r {s.ratio:.4f})"
            lines.append(
                f"  stage {s.index}: {grid:<10} forwards {s.first}-{s.last} ({s.count})  "
                f"sigmas {first_sigma} -> {s.sigmas[-1]:.5f}"
            )
        lines.append(
            "predicted denoise: "
            + ", ".join(f"{t:.1f} s ({n})" for t, n in zip(pred.total_s, pred.names))
            + "; all forwards dense on the full grid by the same model: "
            + ", ".join(f"{b:.1f} s" for b in pred.baseline_s)
            + "; speed-up "
            + ", ".join(f"{x:.2f}x" for x in pred.speedup)
        )
        return "\n".join(lines)


def _as_tuple(value) -> Tuple[float, ...]:
    if isinstance(value, (int, float)):
        return (float(value),)
    return tuple(float(v) for v in value)


# ----------------------------------------------------------------------------------------------------------- build_plan


def build_plan(sigmas: Sequence[float], full_grid: Grid, config: C2SConfig) -> C2SPlan:
    """The C2S plan for a list of scheduled sigmas.

    At forward ``i``, in the order the authors' per-step tables show:

    1. take the scheduled ``sigmas[i]``;
    2. pick the grid from the cutoff at that sigma: short side in tokens ``= floor(w_max) + 1`` (the first
       integer strictly above the cutoff, paper Eq. (7)), clipped to ``[lowest, full]`` and moved up to the
       nearest allowed grid when ``config.grids`` is a list; frames ``= floor(2 v_max) + 1`` the same way.
       The grid never shrinks;
    3. if the grid grew, the model runs this forward at the aligned sigma ``kappa * sigma`` with
       ``r = sqrt(N_new / N_old)`` (SPEED Eq. (5)-(6)); the latent is expanded at the scheduled sigma.
       With ``config.retime`` off it runs at the scheduled sigma instead (the aligned one is kept on the
       forward and the stage as ``aligned_sigma``);
    4. the window per axis is ``round(G_axis / w_eta(model sigma))`` (paper Eq. (12)), raised to the floor,
       clipped to the grid, and dense (``None``) when every axis is full.

    sigmas     ``n`` scheduled values, strictly decreasing, in [0, 1] (H3 convention); gives ``n - 1`` forwards.
    full_grid  ``(frames, h_tok, w_tok)`` of the full resolution.
    """
    sig = _check_sigmas(sigmas)
    full = _check_grid(full_grid)
    chooser = _GridChooser(config, full)

    forwards: List[C2SForward] = []
    prev: Optional[Grid] = None
    stage = 0
    for i in range(len(sig) - 1):
        s = sig[i]
        grid, w_max, v_max = chooser.grid_at(s, prev)
        grew = prev is not None and grid != prev
        if grew:
            ratio = growth_ratio(prev[0] * prev[1] * prev[2], grid[0] * grid[1] * grid[2])
            aligned = aligned_sigma(s, ratio)
            model_sigma = aligned if config.retime else s
            stage += 1
        else:
            ratio, model_sigma, aligned = 1.0, s, None
        window = _window_at(model_sigma, grid, config)
        forwards.append(C2SForward(i, s, grid, model_sigma, grew, ratio, window, stage, w_max, v_max, aligned))
        prev = grid

    stages: List[C2SStage] = []
    start = 0
    while start < len(forwards):
        end = start
        while end + 1 < len(forwards) and forwards[end + 1].stage == forwards[start].stage:
            end += 1
        first = forwards[start]
        stage_sigmas = [first.model_sigma] + [f.sigma for f in forwards[start + 1 : end + 1]] + [sig[end + 1]]
        stages.append(
            C2SStage(
                index=len(stages),
                grid=first.grid,
                first=start,
                count=end - start + 1,
                sigmas=tuple(stage_sigmas),
                windows=tuple(f.window for f in forwards[start : end + 1]),
                ratio=first.ratio,
                entry_sigma=first.sigma,
                aligned_sigma=first.aligned_sigma,
            )
        )
        start = end + 1
    return C2SPlan(tuple(sig), full, config, tuple(forwards), tuple(stages))


def _check_sigmas(sigmas: Sequence[float]) -> List[float]:
    sig = [float(s) for s in sigmas]
    if len(sig) < 2:
        raise ValueError("need at least two sigma points (one forward)")
    for a, b in zip(sig, sig[1:]):
        if not b < a:
            raise ValueError("sigmas must be strictly decreasing")
    if sig[0] > 1.0 or sig[-1] < 0.0:
        raise ValueError("sigmas must lie in [0, 1]")
    return sig


def _check_grid(grid: Sequence[int]) -> Grid:
    if len(grid) != 3:
        raise ValueError(f"a grid is (frames, h_tok, w_tok), got {grid!r}")
    out = tuple(int(v) for v in grid)
    if any(v < 1 for v in out) or any(int(v) != v for v in grid):
        raise ValueError(f"grid sizes must be positive integers, got {grid!r}")
    return out


class _GridChooser:
    """Turns a sigma into a grid, by the rules of :func:`build_plan` step 2."""

    def __init__(self, config: C2SConfig, full: Grid):
        self.config = config
        self.full = full
        frames, height, width = full
        self.landscape = height <= width
        self.full_short = min(height, width)
        self.full_long = max(height, width)
        if config.delta is not None:
            _check_unit_interval("delta", config.delta)
        if config.eta is not None:
            _check_unit_interval("eta", config.eta)

        # ---- space ----
        self.spatial = False
        self.candidates: Optional[List[Tuple[int, Tuple[int, int]]]] = None  # (short side, (h, w)), ascending
        self.lowest_short = self.full_short
        if config.grids is not None and config.min_short is not None:
            raise ValueError("give either grids (a discrete list) or min_short (a continuous range), not both")
        if config.grids is not None:
            cands = set()
            for g in config.grids:
                if len(g) != 2:
                    raise ValueError(f"a spatial grid is (h_tok, w_tok), got {g!r}")
                h, w = int(g[0]), int(g[1])
                if not (1 <= h <= height and 1 <= w <= width):
                    raise ValueError(f"grid {g!r} does not fit in the full grid {height}x{width}")
                cands.add((min(h, w), (h, w)))
            cands.add((self.full_short, (height, width)))
            ordered = sorted(cands, key=lambda c: (c[0], c[1][0] * c[1][1]))
            for a, b in zip(ordered, ordered[1:]):
                if not (a[0] < b[0] and a[1][0] <= b[1][0] and a[1][1] <= b[1][1]):
                    raise ValueError(f"grids must grow on the short side and never shrink on an axis: {a[1]} -> {b[1]}")
            self.candidates = ordered
            self.lowest_short = ordered[0][0]
            self.spatial = config.delta is not None
        elif config.min_short is not None:
            if not 1 <= config.min_short <= self.full_short:
                raise ValueError(f"min_short must be in [1, {self.full_short}], got {config.min_short}")
            self.lowest_short = int(config.min_short)
            self.spatial = config.delta is not None

        # ---- time ----
        self.temporal = False
        self.frame_candidates: Optional[List[int]] = None
        self.lowest_frames = frames
        if config.frame_counts is not None:
            counts = sorted({int(c) for c in config.frame_counts} | {frames})
            if counts[0] < 1 or counts[-1] > frames:
                raise ValueError(f"frame_counts must lie in [1, {frames}], got {list(config.frame_counts)!r}")
            self.frame_candidates = counts
            self.lowest_frames = counts[0]
        if config.min_frames is not None:
            if not 1 <= config.min_frames <= frames:
                raise ValueError(f"min_frames must be in [1, {frames}], got {config.min_frames}")
            lowest_listed = self.frame_candidates[0] if self.frame_candidates is not None else 1
            self.lowest_frames = max(int(config.min_frames), lowest_listed)
        if config.min_frames is not None or config.frame_counts is not None:
            if config.temporal is None:
                raise ValueError("coarsening frames needs the temporal power law (config.temporal)")
            self.temporal = config.delta is not None

        if config.delta is not None and not (self.spatial or self.temporal):
            raise ValueError("delta is set but there is nothing to coarsen: give grids, min_short or min_frames")

    def _spatial_grid(self, need_short: int) -> Tuple[int, int]:
        if self.candidates is not None:
            for short, hw in self.candidates:
                if short >= need_short:
                    return hw
            return self.candidates[-1][1]
        if need_short >= self.full_short:
            return (self.full[1], self.full[2])
        if self.config.long_side is not None:
            long = int(self.config.long_side(need_short))
        else:
            long = -(-need_short * self.full_long // self.full_short)  # aspect of the full grid, rounded up
        long = max(need_short, min(self.full_long, long))
        return (need_short, long) if self.landscape else (long, need_short)

    def grid_at(self, sigma: float, prev: Optional[Grid]) -> Tuple[Grid, Optional[float], Optional[float]]:
        cfg = self.config
        frames, height, width = self.full
        w_max = v_max = None
        hw = (height, width)
        if cfg.delta is not None:
            w_max = cutoff_frequency(sigma, cfg.spatial.A, cfg.spatial.beta, cfg.delta)
        if self.spatial:
            if w_max >= self.full_short:
                need = self.full_short
            else:
                need = min(self.full_short, max(self.lowest_short, int(math.floor(w_max)) + 1))
            if prev is not None:
                need = max(need, min(prev[1], prev[2]))
            hw = self._spatial_grid(need)
        f = frames
        if self.temporal:
            v_max = cutoff_frequency(sigma, cfg.temporal.A, cfg.temporal.beta, cfg.delta)
            if 2.0 * v_max >= frames:
                f = frames
            else:
                f = min(frames, max(self.lowest_frames, int(math.floor(2.0 * v_max)) + 1))
            if self.frame_candidates is not None:
                f = next((c for c in self.frame_candidates if c >= f), frames)
            if prev is not None:
                f = max(f, prev[0])
        return (f, hw[0], hw[1]), w_max, v_max


def _axis_window(size: int, frequency: float, floor: int) -> int:
    """``round(size / frequency)`` raised to ``floor`` and clipped to ``size`` (the grid wins over the floor)."""
    if frequency <= 0.0:
        window = size
    else:
        raw = size / frequency
        window = size if raw >= size else _round_half_up(raw)
    return min(size, max(int(floor), window))


def _window_at(model_sigma: float, grid: Grid, config: C2SConfig) -> Optional[Window]:
    if config.eta is None:
        return None
    frames, height, width = grid
    floor = config.window_floor
    if floor is None:
        floor_t, floor_h, floor_w = 1, 1, 1
    elif callable(floor):
        floor_t, floor_h, floor_w = floor(grid)
    else:
        floor_t, floor_h, floor_w = floor
    w_eta = resolved_frequency(model_sigma, config.spatial.A, config.spatial.beta, config.eta)
    wh = _axis_window(height, w_eta, floor_h)
    ww = _axis_window(width, w_eta, floor_w)
    wt = frames
    if config.temporal is not None and config.temporal_window:
        v_eta = resolved_frequency(model_sigma, config.temporal.A, config.temporal.beta, config.eta)
        wt = _axis_window(frames, v_eta, floor_t)
    if (wt, wh, ww) == (frames, height, width):
        return None
    return (wt, wh, ww)


# ------------------------------------------------------- Command line: the H3 plan table and the predicted denoise time

H3_FULL_GRID: Grid = (107, 24, 42)  # 15 s, 1344x768: 107 latent frames, 24 x 42 tokens per frame
H3_GRIDS: Tuple[Tuple[int, int], ...] = ((12, 21), (16, 28), (20, 35), (24, 42))  # exact-aspect token grids
H3_PREFIX_ROWS = 1245  # 39 text tokens + 2 x 603 audio latents of the baseline request
H3_SIGMA_POINTS = 50
H3_VIDEO_SHIFT = 12.0

# The laws behind the named settings (``--preset`` here; the request key ``preset`` of the H3 pipeline's mode c2s
# builds its keys from these: ``c2s_minimax_h3.C2S_PRESETS``): ``h3``, the spatial and temporal power laws fitted on
# the served latents with the delta / eta and the window floor of the device runs; ``paper-wan``, the C2S paper's WAN
# 2.2 setting (its Tables S1 / S2; no window floor), for comparison only.
C2S_PRESET_LAWS = {
    "h3": {
        "spatial": (40.81406110037094, 1.9691963311140177),
        "temporal": (2.684677, 1.017587),
        "delta": 0.002,
        "eta": 0.7,
        "window_floor": (17, 12, 21),
    },
    "paper-wan": {
        "spatial": (1392.95, 2.4977),
        "temporal": (9.9623, 1.1262),
        "delta": 0.005,
        "eta": 0.1,
        "window_floor": None,
    },
}
_UNSET = object()  # a command-line option not given (so a preset's value may fill it; "none" given is a value)


def _optional_float(text: str) -> Optional[float]:
    return None if text.lower() in ("none", "off", "") else float(text)


def _parse_dims(text: str, count: int) -> Tuple[int, ...]:
    parts = text.lower().split("x")
    if len(parts) != count:
        raise argparse.ArgumentTypeError(f"expected {count} numbers joined by 'x', got {text!r}")
    return tuple(int(p) for p in parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m models.tt_dit.pipelines.minimax_h3.c2s_schedule",
        description="Print the C2S plan for the MiniMax-H3 video schedule and the predicted denoise time.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(C2S_PRESET_LAWS),
        default=None,
        help="a named setting (c2s_minimax_h3.C2S_PRESETS): 'h3', the measured H3 setting, or 'paper-wan', the paper's "
        "WAN 2.2 setting for comparison; the options below override its values",
    )
    parser.add_argument("--A", type=float, default=None, help="spatial power law A (cycles per short side)")
    parser.add_argument("--beta", type=float, default=None, help="spatial power law exponent")
    parser.add_argument("--delta", type=_optional_float, default=_UNSET, help="coarse tolerance, or 'none'")
    parser.add_argument("--eta", type=_optional_float, default=_UNSET, help="sparse threshold, or 'none'")
    parser.add_argument("--tA", type=float, default=None, help="temporal power law A (cycles per clip)")
    parser.add_argument("--tbeta", type=float, default=None, help="temporal power law exponent")
    parser.add_argument(
        "--grids",
        default=None,
        help="allowed h_tok x w_tok grids, comma separated (default: %s)" % ",".join(f"{h}x{w}" for h, w in H3_GRIDS),
    )
    parser.add_argument(
        "--min-short", type=int, default=None, help="continuous range instead of --grids: lowest short side in tokens"
    )
    parser.add_argument("--min-frames", type=int, default=None, help="lowest latent frame count (default: all frames)")
    parser.add_argument(
        "--full", default="x".join(str(v) for v in H3_FULL_GRID), help="full grid, frames x h_tok x w_tok"
    )
    parser.add_argument("--steps", type=int, default=H3_SIGMA_POINTS, help="sigma points (forwards + 1)")
    parser.add_argument("--shift", type=float, default=H3_VIDEO_SHIFT, help="sigma shift of the schedule")
    parser.add_argument(
        "--raw-sigmas",
        default=None,
        help="a fixed grid instead of --steps: raw sigma points before the shift, comma separated and decreasing "
        "from 1 or below to 0 (a HyperFlow header grid, the FastH3 ladder); --shift is applied to them",
    )
    parser.add_argument(
        "--no-retime",
        action="store_true",
        help="run the first forward after an expansion at its scheduled sigma instead of the aligned one",
    )
    parser.add_argument("--floor", default=_UNSET, help="smallest window, wt x wh x ww tokens, or 'none'")
    parser.add_argument("--prefix-rows", type=int, default=H3_PREFIX_ROWS, help="text + audio rows in the sequence")
    parser.add_argument("--json", action="store_true", help="print the plan as JSON instead of the table")
    args = parser.parse_args(argv)

    preset = None if args.preset is None else C2S_PRESET_LAWS[args.preset]
    if (args.A is None) != (args.beta is None):
        parser.error("--A and --beta go together")
    if args.A is not None:
        spatial = PowerLaw(args.A, args.beta)
    elif preset is not None:
        spatial = PowerLaw(*preset["spatial"])
    else:
        parser.error("give --A and --beta, or --preset %s" % " | ".join(sorted(C2S_PRESET_LAWS)))
    if (args.tA is None) != (args.tbeta is None):
        parser.error("--tA and --tbeta go together")
    if args.tA is not None:
        temporal = PowerLaw(args.tA, args.tbeta)
    elif preset is not None and preset["temporal"] is not None:
        temporal = PowerLaw(*preset["temporal"])
    else:
        temporal = None
    delta = args.delta if args.delta is not _UNSET else (None if preset is None else preset["delta"])
    eta = args.eta if args.eta is not _UNSET else (None if preset is None else preset["eta"])
    if args.floor is not _UNSET:
        floor_text = None if args.floor.lower() in ("none", "off", "") else args.floor
    elif preset is not None and preset["window_floor"] is not None:
        floor_text = "x".join(str(v) for v in preset["window_floor"])
    else:
        floor_text = None
    full = _parse_dims(args.full, 3)
    if args.grids is not None and args.min_short is not None:
        parser.error("give --grids or --min-short, not both")
    if args.min_short is not None:
        grids = None
    elif args.grids is not None:
        grids = tuple(_parse_dims(g, 2) for g in args.grids.split(",") if g)
    else:
        grids = H3_GRIDS
    config = C2SConfig(
        spatial=spatial,
        delta=delta,
        eta=eta,
        temporal=temporal,
        grids=grids,
        min_short=args.min_short,
        min_frames=args.min_frames,
        window_floor=None if floor_text is None else _parse_dims(floor_text, 3),
        retime=not args.no_retime,
    )
    if args.raw_sigmas is not None:
        raw = [float(v) for v in args.raw_sigmas.split(",") if v.strip()]
        sigmas = [shift_sigma(u, args.shift) for u in raw]
        points_text = f"{len(sigmas)} sigma points from the raw grid {raw}"
    else:
        sigmas = shifted_sigmas(args.steps, args.shift)
        points_text = f"{args.steps} sigma points"
    plan = build_plan(sigmas, full, config)

    if args.json:
        print(json.dumps(plan.to_dict(), indent=1))  # noqa: T201
        return 0
    grid_text = "range from short side %d" % args.min_short if grids is None else " ".join(f"{h}x{w}" for h, w in grids)
    temporal_text = "none" if temporal is None else f"A={temporal.A:g} beta={temporal.beta:g}"
    print(  # noqa: T201
        f"C2S plan: full grid {'x'.join(str(v) for v in full)} tokens (frames x h x w), {points_text}, "
        f"shift {args.shift:g}, {len(plan.forwards)} forwards, {len(plan.stages)} stage(s)"
    )
    print(  # noqa: T201
        f"preset {args.preset or 'none'}; spatial A={spatial.A:g} beta={spatial.beta:g}; temporal {temporal_text}; "
        f"delta={delta}; eta={eta}; grids {grid_text}; window floor {floor_text}; prefix rows {args.prefix_rows}; "
        f"retime {'off' if args.no_retime else 'on'}"
    )
    print(  # noqa: T201
        "columns: sigma = scheduled, model = sigma the model runs at, r = sqrt(N_new/N_old) when the grid grew, "
        "w_max = cutoff in cycles per short side, kept = kept fraction of the whole sequence (token level), "
        "form1/form2 = predicted ms per forward (H3CostModel: 130 W, one galaxy; a prediction)"
    )
    print(plan.table(prefix_rows=args.prefix_rows))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
