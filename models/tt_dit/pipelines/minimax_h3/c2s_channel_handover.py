# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Per-channel hand-over between resolutions for the MiniMax-H3 C2S experiment: the tables, the gains of
every grid change and the re-grid function the staged pipeline calls.

Why (measured on native H3 latents, see `c2s_channel_tables.py` and the round-3 notes): a native sample has the
same spectrum per LATENT CELL at every grid, and the 24 channels have different slopes, so SPEED's expansion
carries flat channels too strong and steep ones too weak; and a pattern that is locked to the grid sits at each
grid's own last DCT row. With the pipeline's "coupled" noise the state is exactly `sigma * Z + C`, so the clean
part `C` is known at the hand-over and a gain can act on it alone (`c2s_spectral.spectral_expand_clean`).

Pure torch / numpy / stdlib, no ttnn, and nothing from the pipeline modules: `c2s_minimax_h3` may import this.

Request (inside `handover` of a mode `c2s` request with noise `coupled`):

    "channel": {"kind": "match" | "match_radial" | "slope" | "token" | "none",
                "tables": "<channel_spectra npz>",     # every kind but "none" without a moved top line
                "top": "keep" | "drop" | "move", "top_band": [rows, cols],          # DCT kinds only
                "ramp": [2.0, 4.0] | null, "clip": [0.25, 2.0], "smooth": 2, "exclude": ["<clip>", ...],
                "power": 1.0, "flat_cut": [b_max, w_start, w_end] | null,             # DCT kinds only
                "token_gain": "match" | "class" | "none", "token_mean": 1.0 | null, "token_detail": null | g}

    kind  match         (a) channel power match on the DCT plane: G_c(ky, kx) = sqrt(P_target / (r^2 P_source))
          match_radial  the same from the per-channel radial spectra
          slope         (b) channel slope law: G_c = r^(b_c / 2 - 1)
          token         the clean part is lifted on the token lattice (`c2s_spectral.token_expand_clean`)
          none          gain 1 (SPEED's expansion in the clean-part form; with `top` the top lines alone)
    top   keep / drop (gain 0 on the last `top_band` rows and columns of the carried block) / move (they go to
          the new block's last rows and columns at the power the target grid has there)
    power     exponent on every gain below 1 (2 = the carried power of an over-strong channel goes to 1 / excess
              instead of 1: a stronger shrink of the flat channels; gains above 1 are not changed)
    flat_cut  channels whose slope b_c is below `b_max` are rolled off to 0 between `w_start` and `w_end` cycles
              per short side (cos^2): the cell-level detail codes of the small grid are not carried above
              `w_end`, the structure channels are (a `b_max` above every slope cuts all channels: a keep limit).
              A catch-up then treats the coefficients with gain 0 as new ones, channel by channel (not together
              with a moved top line: there the catch-up keeps the plane mask of the move)
    token_gain   match = per token DCT coefficient, class = one number per channel and feature, none = 1;
    token_mean   the mean feature's gain (1.0 = only the details are matched; null = measured);
    token_detail a number = that gain for the three detail features of every channel instead of the measured
                 one (0 = only the token means cross)
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .c2s_schedule import growth_ratio
from .c2s_spectral import (
    CHANNEL_GAIN_CLIP,
    TOKEN_FEATURES,
    TopMove,
    band_catchup,
    channel_match_gain,
    channel_match_gain_radial,
    channel_slope_gain,
    dct_radial_frequency,
    drop_top,
    fit_channel_slopes,
    frequency_ramp,
    idct2,
    spectral_expand_clean,
    token_band_catchup,
    token_expand_clean,
    token_match_gain,
    top_move_gain,
)

_F64 = torch.float64

CHANNEL_KINDS = ("none", "match", "match_radial", "slope", "token")
CHANNEL_TOPS = ("keep", "drop", "move")
CHANNEL_TOKEN_GAINS = ("match", "class", "none")
CHANNEL_DEFAULT_RAMP = (2.0, 4.0)
_SPEC_KEYS = {
    "kind", "tables", "top", "top_band", "ramp", "clip", "smooth", "exclude", "power", "flat_cut",
    "token_gain", "token_mean", "token_detail",
}  # fmt: skip


# ---------------------------------------------------------------------------------------------- the request


def _pair(value, what: str, kind=float) -> tuple:
    try:
        first, second = (kind(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a pair, got {value!r}") from None
    return first, second


@dataclass(frozen=True)
class ChannelHandoverSpec:
    """The `handover["channel"]` field of a request, checked (see the module text for the meaning)."""

    kind: str = "match"
    tables: str | None = None
    top: str = "keep"
    top_band: tuple[int, int] = (1, 1)
    ramp: tuple[float, float] | None = CHANNEL_DEFAULT_RAMP
    clip: tuple[float, float] = CHANNEL_GAIN_CLIP
    smooth: int = 2
    exclude: tuple[str, ...] = ()
    power: float = 1.0
    flat_cut: tuple[float, float, float] | None = None
    token_gain: str = "match"
    token_mean: float | None = 1.0
    token_detail: float | None = None

    @classmethod
    def from_any(cls, value: "ChannelHandoverSpec | Mapping | None") -> "ChannelHandoverSpec | None":
        if value is None or isinstance(value, ChannelHandoverSpec):
            return value
        if not isinstance(value, Mapping) or set(value) - _SPEC_KEYS:
            raise ValueError(f"handover 'channel' must be a dict with keys from {sorted(_SPEC_KEYS)}, got {value!r}")
        kind = value.get("kind", "match")
        if kind not in CHANNEL_KINDS:
            raise ValueError(f"handover channel kind must be one of {CHANNEL_KINDS}, got {kind!r}")
        top = value.get("top", "keep")
        if top not in CHANNEL_TOPS:
            raise ValueError(f"handover channel top must be one of {CHANNEL_TOPS}, got {top!r}")
        if kind == "token" and top != "keep":
            raise ValueError(
                "handover channel kind 'token' takes no 'top' (the token lattice carries the grid-locked lines)"
            )
        top_band = _pair(value.get("top_band", (1, 1)), "handover channel top_band", int)
        if min(top_band) < 0 or (top != "keep" and sum(top_band) == 0):
            raise ValueError(
                f"handover channel top_band must be [rows, cols], not negative, not both 0, got {top_band}"
            )
        ramp = value.get("ramp", CHANNEL_DEFAULT_RAMP)
        if ramp is not None:
            ramp = _pair(ramp, "handover channel ramp")
            if not 0.0 <= ramp[0] < ramp[1]:
                raise ValueError(f"handover channel ramp must be [start, end] with 0 <= start < end, got {ramp}")
        clip = _pair(value.get("clip", CHANNEL_GAIN_CLIP), "handover channel clip")
        if not 0.0 <= clip[0] <= clip[1]:
            raise ValueError(f"handover channel clip must be [low, high] with 0 <= low <= high, got {clip}")
        smooth = int(value.get("smooth", 2))
        if smooth < 0:
            raise ValueError(f"handover channel smooth must be 0 or more passes, got {smooth}")
        exclude = value.get("exclude") or ()
        if isinstance(exclude, str):
            exclude = (exclude,)
        exclude = tuple(str(v) for v in exclude)
        token_gain = value.get("token_gain", "match")
        if token_gain not in CHANNEL_TOKEN_GAINS:
            raise ValueError(f"handover channel token_gain must be one of {CHANNEL_TOKEN_GAINS}, got {token_gain!r}")
        token_mean = value.get("token_mean", 1.0)
        if token_mean is not None:
            token_mean = float(token_mean)
            if token_mean < 0.0:
                raise ValueError(f"handover channel token_mean must not be negative, got {token_mean}")
        token_detail = value.get("token_detail")
        if token_detail is not None:
            token_detail = float(token_detail)
            if token_detail < 0.0:
                raise ValueError(f"handover channel token_detail must not be negative, got {token_detail}")
        power = float(value.get("power", 1.0))
        if power < 0.0:
            raise ValueError(f"handover channel power must not be negative, got {power}")
        flat_cut = value.get("flat_cut")
        if flat_cut is not None:
            try:
                flat_cut = tuple(float(v) for v in flat_cut)
            except (TypeError, ValueError):
                raise ValueError(
                    f"handover channel flat_cut must be [b_max, w_start, w_end], got {flat_cut!r}"
                ) from None
            if len(flat_cut) != 3 or not 0.0 <= flat_cut[1] < flat_cut[2]:
                raise ValueError(
                    f"handover channel flat_cut must be [b_max, w_start, w_end] with 0 <= w_start < w_end, got {flat_cut}"
                )
        if kind == "token" and (power != 1.0 or flat_cut is not None):
            raise ValueError("handover channel 'power' and 'flat_cut' belong to the DCT kinds, not to 'token'")
        tables = value.get("tables")
        needs_tables = (
            kind in ("match", "match_radial", "slope")
            or (kind == "token" and token_gain != "none")
            or top == "move"
            or flat_cut is not None
        )
        if needs_tables and tables is None:
            raise ValueError(
                f"handover channel kind {kind!r} (top {top!r}) needs 'tables' (the channel spectra npz file)"
            )
        return cls(
            kind=kind,
            tables=None if tables is None else str(tables),
            top=top,
            top_band=top_band,
            ramp=ramp,
            clip=clip,
            smooth=smooth,
            exclude=exclude,
            power=power,
            flat_cut=flat_cut,
            token_gain=token_gain,
            token_mean=token_mean,
            token_detail=token_detail,
        )

    def to_dict(self) -> dict:
        """Plain JSON types (for reports)."""
        return {
            "kind": self.kind,
            "tables": self.tables,
            "top": self.top,
            "top_band": list(self.top_band),
            "ramp": None if self.ramp is None else list(self.ramp),
            "clip": list(self.clip),
            "smooth": self.smooth,
            "exclude": list(self.exclude),
            "power": self.power,
            "flat_cut": None if self.flat_cut is None else list(self.flat_cut),
            "token_gain": self.token_gain,
            "token_mean": self.token_mean,
            "token_detail": self.token_detail,
        }


# ---------------------------------------------------------------------------------------------- the tables


def _log_resample(log_map: torch.Tensor, size: int, dim: int, top: int) -> torch.Tensor:
    """`log_map` along `dim` (n entries) read at the per-cell positions of a grid with `size` entries: index k
    -> k * n / size, linear between the two nearest entries; the last `top` entries map to the last `top`
    entries (a grid-locked line stays the last line)."""
    n = int(log_map.shape[dim])
    if size == n:
        return log_map
    if not 0 <= top < min(size, n):
        raise ValueError(f"top {top} does not fit sizes {n} -> {size}")
    index = torch.arange(size, dtype=_F64)
    position = (index * (n / size)).clamp(0.0, float(n - top - 1))
    if top:
        position[size - top :] = torch.arange(n - top, n, dtype=_F64)
    lower = position.floor().to(torch.int64).clamp(max=n - 1)
    upper = (lower + 1).clamp(max=n - 1)
    if top:
        upper[: size - top] = upper[: size - top].clamp(max=n - top - 1)
    fraction = (position - lower.to(_F64)).reshape([-1 if d == dim % log_map.ndim else 1 for d in range(log_map.ndim)])
    return log_map.index_select(dim, lower) * (1.0 - fraction) + log_map.index_select(dim, upper) * fraction


def resample_per_cell(power_map: torch.Tensor, hw: tuple[int, int], top: tuple[int, int] = (1, 1)) -> torch.Tensor:
    """The power map `(..., h, w)` a grid `hw` has under the per-cell law, read from the map `(..., H, W)` of
    another grid: the same frequency in cycles per latent cell, `P_hw(ky, kx) = P(ky * H / h, kx * W / w)`
    (log-linear between entries), with the last `top` rows / columns taken from the last rows / columns."""
    power = torch.as_tensor(power_map, dtype=_F64)
    if tuple(power.shape[-2:]) == (int(hw[0]), int(hw[1])):
        return power
    values = torch.log(power)
    values = _log_resample(values, int(hw[0]), -2, int(top[0]))
    values = _log_resample(values, int(hw[1]), -1, int(top[1]))
    return torch.exp(values)


class ChannelTables:
    """The measured per-channel power maps of the native grids (`c2s_channel_tables.py` writes the file), as the
    mean over the clips that are not excluded, and the map of any other grid from the per-cell law."""

    def __init__(self, path: str | Path, exclude: Sequence[str] = ()) -> None:
        self.path = str(path)
        data = np.load(self.path, allow_pickle=False)
        clips = [str(v) for v in data["clips"]]
        unknown = [name for name in exclude if name not in clips]
        if unknown:
            raise ValueError(f"{self.path}: cannot exclude {unknown}; the clips are {clips}")
        keep = [index for index, name in enumerate(clips) if name not in exclude]
        if not keep:
            raise ValueError(f"{self.path}: every clip is excluded")
        self.clips = tuple(clips[index] for index in keep)
        self.exclude = tuple(str(v) for v in exclude)
        self.grids = tuple((int(h), int(w)) for h, w in data["grids"])
        self.dct: dict[tuple[int, int], torch.Tensor] = {}
        self.tok: dict[tuple[int, int], torch.Tensor] = {}
        for h, w in self.grids:
            self.dct[(h, w)] = torch.from_numpy(data[f"dct_{h}x{w}"][keep]).to(_F64).mean(dim=0)
            self.tok[(h, w)] = torch.from_numpy(data[f"tok_{h}x{w}"][keep]).to(_F64).mean(dim=0)
        self.full = max(self.grids, key=lambda g: g[0] * g[1])
        self.channels = int(self.dct[self.full].shape[0])
        if self.exclude:
            # the stored slopes are for all clips
            self.slopes = fit_channel_slopes(self.dct[self.full], 8.0, self.full[0] / 2.0)[0]
        else:
            self.slopes = torch.from_numpy(data["slopes"]).to(_F64)
        digest = hashlib.sha256()
        with open(self.path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        self.sha256 = digest.hexdigest()

    def measured(self, grid: tuple[int, int]) -> bool:
        return (int(grid[0]), int(grid[1])) in self.dct

    def _from_law(
        self, maps: Mapping[tuple[int, int], torch.Tensor], grid: tuple[int, int], top: tuple[int, int]
    ) -> torch.Tensor:
        """Per-cell law for a grid that was not measured: every measured grid's map read at the same frequency
        per latent cell (`resample_per_cell`), then linear in ln(rows) between the two measured grids around
        it (the nearest one outside their range)."""
        ordered = sorted(maps, key=lambda g: g[0])
        below = [g for g in ordered if g[0] <= grid[0]]
        above = [g for g in ordered if g[0] >= grid[0]]
        if not below or not above:
            nearest = above[0] if not below else below[-1]
            return resample_per_cell(maps[nearest], grid, top)
        low, high = below[-1], above[0]
        if low == high:
            return resample_per_cell(maps[low], grid, top)
        weight = (math.log(grid[0]) - math.log(low[0])) / (math.log(high[0]) - math.log(low[0]))
        a = torch.log(resample_per_cell(maps[low], grid, top))
        b = torch.log(resample_per_cell(maps[high], grid, top))
        return torch.exp((1.0 - weight) * a + weight * b)

    def dct_map(self, grid: tuple[int, int], top: tuple[int, int] = (1, 1)) -> torch.Tensor:
        """`(C, H, W)` native power map of `grid`: measured, or from the per-cell law."""
        grid = (int(grid[0]), int(grid[1]))
        if grid in self.dct:
            return self.dct[grid]
        return self._from_law(self.dct, grid, top)

    def token_map(self, grid: tuple[int, int]) -> torch.Tensor:
        """`(C, 4, H / 2, W / 2)` native token-feature power map of the LATENT grid `grid`."""
        grid = (int(grid[0]), int(grid[1]))
        if grid in self.tok:
            return self.tok[grid]
        if grid[0] % 2 or grid[1] % 2:
            raise ValueError(f"the token lattice needs an even grid, got {grid}")
        halves = {(h // 2, w // 2): value for (h, w), value in self.tok.items()}
        return self._from_law(halves, (grid[0] // 2, grid[1] // 2), (0, 0))


# ---------------------------------------------------------------------------------------------- one grid change


@dataclass
class ChannelOperator:
    """Everything one grid change `src -> dst` of a `ChannelHandover` needs: the gain arrays, and how to apply
    them. `apply(x, sigma, z_new_block)` returns `(x_new, aligned sigma)`."""

    src: tuple[int, int]
    dst: tuple[int, int]
    domain: str  # "dct" or "token"
    gain: torch.Tensor | None  # dct: (C, h, w) or None; token: (C, 4, h_tok, w_tok) / (C, 4, 1, 1) or None
    move: TopMove | None
    kept_hw: tuple[int, int]  # the rectangle of the carried block that stays in place (dct domain)
    # bool, carried coefficients when they are not that rectangle: (H2, W2) for a moved top line, (C, 1, H2, W2)
    # when a `flat_cut` leaves some channels without clean part above a frequency (both broadcast to the state)
    carried: torch.Tensor | None
    info: dict

    def apply(self, x: torch.Tensor, sigma: float, z_new_block: torch.Tensor, z_old: torch.Tensor | None = None):
        if self.domain == "token":
            return token_expand_clean(x, self.dst, sigma, z_old, z_new_block, self.gain)
        return spectral_expand_clean(x, self.dst, sigma, z_old, z_new_block, self.gain, move=self.move)


class ChannelHandover:
    """The clean-part hand-over of a request: one `ChannelOperator` per (source grid, target grid), made once
    and kept. `spec` is a `ChannelHandoverSpec` (or its dict)."""

    def __init__(self, spec: ChannelHandoverSpec | Mapping, tables: ChannelTables | None = None) -> None:
        spec = ChannelHandoverSpec.from_any(spec)
        if spec is None:
            raise ValueError("a ChannelHandover needs its spec")
        self.spec = spec
        self._tables = tables
        self._operators: dict[tuple[tuple[int, int], tuple[int, int]], ChannelOperator] = {}

    @property
    def tables(self) -> ChannelTables:
        if self._tables is None:
            if self.spec.tables is None:
                raise ValueError("this hand-over has no tables file")
            self._tables = ChannelTables(self.spec.tables, self.spec.exclude)
        return self._tables

    def operator(self, src_grid: tuple[int, int], dst_grid: tuple[int, int]) -> ChannelOperator:
        key = ((int(src_grid[0]), int(src_grid[1])), (int(dst_grid[0]), int(dst_grid[1])))
        if key not in self._operators:
            self._operators[key] = self._make(*key)
        return self._operators[key]

    def _make(self, src: tuple[int, int], dst: tuple[int, int]) -> ChannelOperator:
        spec = self.spec
        h, w = src
        if dst[0] < h or dst[1] < w or dst[0] * dst[1] == h * w:
            raise ValueError(f"the grid must grow: {src} -> {dst}")
        ratio = growth_ratio(h * w, dst[0] * dst[1])
        info: dict = {"handover": "clean part", "kind": spec.kind, "top": spec.top, "ratio": round(ratio, 6)}
        uses_tables = spec.kind != "none" and not (spec.kind == "token" and spec.token_gain == "none")
        if uses_tables or spec.top == "move" or spec.flat_cut is not None:
            tables = self.tables
            info.update(
                {
                    "tables": Path(tables.path).name,
                    "tables_sha256": tables.sha256[:16],
                    "clips": list(tables.clips),
                    "measured": [tables.measured(src), tables.measured(dst)],
                }
            )
        if spec.kind == "token":
            gain = None
            if spec.token_gain != "none":
                gain = token_match_gain(
                    self.tables.token_map(src),
                    self.tables.token_map(dst),
                    per_class=spec.token_gain == "class",
                    mean_gain=spec.token_mean,
                    smooth=spec.smooth,
                    ramp=spec.ramp,
                    clip=spec.clip,
                )
            elif (spec.token_mean is not None and spec.token_mean != 1.0) or spec.token_detail is not None:
                gain = torch.ones((1, 4, 1, 1), dtype=_F64)
                if spec.token_mean is not None:
                    gain[:, 0] = spec.token_mean
            if gain is not None and spec.token_detail is not None:
                gain = gain.clone()
                gain[:, 1:] = spec.token_detail
            info["token_gain"] = spec.token_gain
            info["token_mean"] = spec.token_mean
            info["token_detail"] = spec.token_detail
            if gain is not None:
                per_feature = gain.broadcast_to((gain.shape[0], 4, h // 2, w // 2)).mean(dim=(0, 2, 3))
                info["gain_by_feature"] = {name: round(float(v), 4) for name, v in zip(TOKEN_FEATURES, per_feature)}
                info["gain_min"], info["gain_max"] = round(float(gain.min()), 4), round(float(gain.max()), 4)
            return ChannelOperator(src, dst, "token", gain, None, src, None, info)

        rows, cols = spec.top_band if spec.top != "keep" else (0, 0)
        if dst[0] == h:
            rows = 0  # an axis that does not grow has no new top line to move to, and nothing to drop for
        if dst[1] == w:
            cols = 0
        smooth_top = spec.top_band
        gain = None
        if spec.kind == "match":
            gain = channel_match_gain(
                self.tables.dct_map(src),
                self.tables.dct_map(dst),
                smooth=spec.smooth,
                top=smooth_top,
                ramp=spec.ramp,
                clip=spec.clip,
            )
        elif spec.kind == "match_radial":
            gain = channel_match_gain_radial(
                self.tables.dct_map(src), self.tables.dct_map(dst), ramp=spec.ramp, clip=spec.clip
            )
        elif spec.kind == "slope":
            gain = channel_slope_gain(h, w, ratio, self.tables.slopes, ramp=spec.ramp, clip=spec.clip)
        if gain is not None and spec.power != 1.0:
            gain = torch.where(gain < 1.0, gain.pow(spec.power), gain).clamp(min=spec.clip[0])
            info["power"] = spec.power
        if spec.flat_cut is not None:
            b_max, w_start, w_end = spec.flat_cut
            flat = self.tables.slopes < b_max
            roll = 1.0 - frequency_ramp(dct_radial_frequency(h, w), w_start, w_end)  # 1 -> 0, a half cosine
            base = gain if gain is not None else torch.ones((self.tables.channels, h, w), dtype=_F64)
            gain = torch.where(flat.reshape(-1, 1, 1), base * roll, base)
            info["flat_cut"] = list(spec.flat_cut)
            info["flat_cut_channels"] = [int(c) for c in torch.nonzero(flat).flatten()]
        move = None
        carried = None
        kept = (h, w)
        if spec.top == "drop" and rows + cols:
            base = gain if gain is not None else torch.ones((1, h, w), dtype=_F64)
            gain = drop_top(base, rows, cols)
            kept = (h - rows, w - cols)
        elif spec.top == "move" and rows + cols:
            move = top_move_gain(
                self.tables.dct_map(src), self.tables.dct_map(dst), rows, cols, smooth=spec.smooth, clip=spec.clip
            )
            kept = (h - rows, w - cols)
            carried = torch.zeros(dst, dtype=torch.bool)
            carried[: h - rows, : w - cols] = True
            if rows:
                carried[dst[0] - rows :, : w - cols] = True
            if cols:
                carried[: h - rows, dst[1] - cols :] = True
            if rows and cols:
                carried[dst[0] - rows :, dst[1] - cols :] = True
            info["move_row_gain_mean"] = None if move.row_gain is None else round(float(move.row_gain.mean()), 4)
            info["move_col_gain_mean"] = None if move.col_gain is None else round(float(move.col_gain.mean()), 4)
        if spec.flat_cut is not None and move is None:
            # What the cut (and a dropped top line) left without clean part is "new" for a catch-up, per channel.
            per_channel = torch.zeros((gain.shape[0], 1, dst[0], dst[1]), dtype=torch.bool)
            per_channel[:, 0, :h, :w] = gain.broadcast_to((gain.shape[0], h, w)) > 0.0
            carried = per_channel
            info["carried_per_channel"] = True
        info["top_band"] = [rows, cols]
        if gain is not None:
            frequency = dct_radial_frequency(h, w)
            inside = gain[..., : kept[0], : kept[1]]
            band = (frequency[: kept[0], : kept[1]] >= 4.0).broadcast_to(inside.shape)
            info.update(
                {
                    "gain_min": round(float(inside.min()), 4),
                    "gain_max": round(float(inside.max()), 4),
                    "gain_mean_w4": round(float(inside[band].mean()), 4) if bool(band.any()) else None,
                    "gain_share_at_clip": round(
                        float(((inside <= spec.clip[0] + 1e-12) | (inside >= spec.clip[1] - 1e-12)).double().mean()), 6
                    ),
                }
            )
            if gain.shape[0] > 1 and bool(band.any()):
                mask = frequency[: kept[0], : kept[1]] >= 4.0
                info["gain_by_channel_w4"] = [round(float(inside[c][mask].mean()), 3) for c in range(gain.shape[0])]
        return ChannelOperator(src, dst, "dct", gain, move, kept, carried, info)

    def describe(self, src_grid: tuple[int, int], dst_grid: tuple[int, int]) -> dict:
        return dict(self.operator(src_grid, dst_grid).info)


# ---------------------------------------------------------------------------------------------- pipeline hooks

RegridFn = Callable[..., torch.Tensor]


def make_coupled_expand_clean(
    noise_field: torch.Tensor,
    handover: ChannelHandover | ChannelHandoverSpec | Mapping,
    restart_sigma: float | None = None,
) -> RegridFn:
    """The re-grid function of a coupled-noise request with a channel hand-over (the counterpart of
    `c2s_minimax_h3.make_coupled_expand`): the state on the old grid is `sigma * idct2(field[:h, :w]) + C`; the
    new state is `sigma~ * idct2(field[:H2, :W2])` plus the lifted, gained `C`. Returns `(latents, aligned
    sigma)`. `noise_field` is `coupled_noise_field(full noise)`, `(1, C, T, H_full, W_full)` float64.

    `restart_sigma` (more noise than the minimum): when it is above the aligned sigma `sigma~`, the new state is
    the same picture at that higher sigma, `s3 * idct2(field block) + (1 - s3) / (1 - sigma~) * (lifted clean
    part)`, i.e. the state a run would hold at `s3` if its clean estimate were the lifted one, and `s3` is
    returned instead of `sigma~`. The noise is still the coupled field's; the clean part only gets one factor.
    The plan must then start the stage at `s3` (`plan_from_stage_forwards(restart_sigma=)` uses the same rule).

    After a call, `.last_gain` describes the gain (for the report) and `.last_expand` holds what a catch-up after
    the next forward needs (`make_clean_catchup`; the keys `make_catchup` reads are there too)."""
    if not isinstance(handover, ChannelHandover):
        handover = ChannelHandover(handover)
    if handover.spec.tables is not None:
        handover.tables  # read the file now: a missing or broken tables file fails before any device work
    if restart_sigma is not None and not 0.0 < float(restart_sigma) < 1.0:
        raise ValueError(f"restart_sigma must be in (0, 1), got {restart_sigma}")

    def regrid_expand_clean(latents: torch.Tensor, *, dst_grid, sigma_from, stage_index=None, **_unused):
        height, width = int(dst_grid[0]), int(dst_grid[1])
        if height > noise_field.shape[-2] or width > noise_field.shape[-1]:
            raise ValueError(f"grid {height}x{width} is larger than the coupled noise field {tuple(noise_field.shape)}")
        if tuple(noise_field.shape[:-2]) != tuple(latents.shape[:-2]):
            raise ValueError(
                f"the coupled noise field {tuple(noise_field.shape)} does not match the latents {tuple(latents.shape)}"
            )
        src = (int(latents.shape[-2]), int(latents.shape[-1]))
        operator = handover.operator(src, (height, width))
        block = noise_field[..., :height, :width]
        expanded, aligned = operator.apply(latents, float(sigma_from), block)
        gain_info = dict(operator.info)
        if restart_sigma is not None and float(restart_sigma) > aligned:
            restart = float(restart_sigma)
            noise = idct2(block)
            wide, _ = operator.apply(latents.to(_F64), float(sigma_from), block)  # the same state in float64
            scale = (1.0 - restart) / (1.0 - aligned)
            dtype = latents.dtype if latents.is_floating_point() else _F64
            expanded = (restart * noise + scale * (wide - aligned * noise)).to(dtype)
            gain_info.update({"restart_sigma": restart, "aligned_sigma": aligned, "clean_scale": round(scale, 6)})
            aligned = restart
        regrid_expand_clean.last_gain = gain_info
        regrid_expand_clean.last_expand = {
            "x": expanded,
            "sigma": aligned,
            "grid": (height, width),
            "low_hw": operator.kept_hw,
            "noise": block,
            "domain": operator.domain,
            "src_hw": src,
            "carried": operator.carried,
        }
        return expanded, aligned

    regrid_expand_clean.last_gain = {}
    regrid_expand_clean.last_expand = None
    regrid_expand_clean.handover = handover
    return regrid_expand_clean


def make_clean_catchup(expand: RegridFn, strength: float = 1.0, round_bf16: bool = True, band: str = "new") -> RegridFn:
    """`c2s_minimax_h3.make_catchup` for a `make_coupled_expand_clean` function: the catch-up after the first
    forward on the new grid, on the coefficients that expansion left without clean part. For a DCT hand-over
    those are the ones outside the kept rectangle (and outside a moved top line); for a token hand-over the
    same rule runs in the DCT domain of the token features (`c2s_spectral.token_band_catchup`). Because a
    clean-part gain leaves the noise alone, the bands `all` and `all_x0` are valid with any gain."""

    def handover_catchup_clean(latents: torch.Tensor, *, src_grid, dst_grid, sigma_from, **_unused):
        info = getattr(expand, "last_expand", None)
        if info is None:
            raise RuntimeError("catch-up without an expansion before it")
        if tuple(src_grid) != tuple(dst_grid) or tuple(dst_grid) != tuple(info["grid"]):
            raise ValueError(
                f"catch-up on grid {tuple(src_grid)} -> {tuple(dst_grid)}, the expansion went to {info['grid']}"
            )
        before = info["x"].to(torch.float32)
        sigma_before = float(torch.tensor(info["sigma"], dtype=torch.float32))  # the value the stage ran at
        if round_bf16:
            before = before.to(torch.bfloat16).to(torch.float32)
        if info.get("domain") == "token":
            out = token_band_catchup(
                before, latents, info["src_hw"], sigma_before, float(sigma_from), info["noise"], strength, band
            )
        else:
            out = band_catchup(
                before,
                latents,
                info["low_hw"],
                sigma_before,
                float(sigma_from),
                info["noise"],
                strength,
                band,
                carried=info.get("carried"),
            )
        handover_catchup_clean.last_catchup = {
            "strength": float(strength),
            "band": band,
            "domain": info.get("domain", "dct"),
            "sigma_before": sigma_before,
            "sigma_after": float(sigma_from),
            "low_hw": list(info["low_hw"]),
            "change_rms": float((out.double() - latents.double()).pow(2).mean().sqrt()),
        }
        return out

    handover_catchup_clean.last_catchup = {}
    return handover_catchup_clean


__all__ = [
    "CHANNEL_DEFAULT_RAMP",
    "CHANNEL_KINDS",
    "CHANNEL_TOKEN_GAINS",
    "CHANNEL_TOPS",
    "ChannelHandover",
    "ChannelHandoverSpec",
    "ChannelOperator",
    "ChannelTables",
    "make_clean_catchup",
    "make_coupled_expand_clean",
    "resample_per_cell",
]
