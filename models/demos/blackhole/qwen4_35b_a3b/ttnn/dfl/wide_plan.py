# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-720): the host arithmetic the W-row verify round needs on top of ``iface`` that the k <= 3 ``mtp_k`` helpers cannot give (they stop at W = 4).  Pure python + numpy + torch, NO ttnn import: the
mock-env host tests, ``model.py`` option validation and the device classes (``ttnn/mtp_wide.py``) share it.

What is here (every item is a thing the frozen ``iface`` does NOT provide or K-C / K-D / K-F handed to K-H):

* the flag: ``width_from_env`` = ``QWEN4_WIDE`` (iface, the model / QSA side) or K-F's ``QWEN4_DFL_K`` (adapter side, W = K + 1); both set must agree; K = 1 (W = 2) is the production path, not a wide width.
* the row shifts of W row groups (``shift_matrices``: group j rows ``j B .. j B + B - 1`` <-> the lanes of the users), the dead-row fill of B W < 32 live rows (K-C: padded rows route by compact row 0),
  the QSA lane permutations incl. the canonical 1x4-mesh composite (lane row ``W i + j``, no pair offset; ``iface.lane_perm_matrix`` has the pair offset 16 pair only).
* the PLE taps as a static plan (``ple_tap_kinds``: which of the 3 taps of call c read the ring and which read a stashed row of the SAME round: rows 3..7 tap one, rows 6 and 7 two at W = 8), generalising the
  k = 3 special case of ``mtp_vk.PleLaneRingK.tap``.
* the build-time facts: ``mtp_k`` default from the flag, ``paged_extra`` (K-F: ``paged_kv.EXTRA`` >= W), ``moe_stream_forced_off`` (K-C: ``stream_rows`` refuses 20 / 24 rows).
"""

from __future__ import annotations

import os

import numpy as np
import torch

from . import iface as I

ENV_WIDE = "QWEN4_WIDE"
ENV_DRAFTER = "QWEN4_DFL_DRAFTER"  # 1 with QWEN4_DFL_K=1: the drafter-fed W = 2 round (B = 16), the one K = 1 that is a wide round (ttnn/server/wide.py ENV_DRAFTER)
ENV_DFL_K = "QWEN4_DFL_K"  # K-F's adapter flag (ttnn/server/wide.py ENV); same width, K = W - 1
ENV_K2 = "QWEN4_QSA_INDEX_K2"  # K-D: the position-keyed index program; the legacy 4-slot ring corrupts at rpu >= 3 (K-D audit F1)
ENV_WIDTHS = "QWEN4_WIDE_WIDTHS"  # extra compiled round widths of ONE process (<= the compile width), e.g. "4,6,8"
SLOTS, DIL = 9, 3  # the PLE ring (iface.PLE_SLOTS / PLE_DIL)


# ---- the flag -----------------------------------------------------------------------------------------------------------------------------------------------
def _dfl_k(env) -> int | None:
    raw = str(env.get(ENV_DFL_K, "")).strip()
    if raw in ("", "0"):
        return None
    if not raw.isdigit():
        raise ValueError(f"{ENV_DFL_K}={raw!r}: an integer number of drafts K >= 1 (unset or 0 = off)")
    return int(raw)


def width_from_env(env=None) -> int | None:
    """The compiled round width W in {4, 5, 6, 8} the environment asks for, or None (= the production path, every wide code path off).

    ``QWEN4_WIDE`` = W (``iface.wide_from_env``, a compile width) or ``QWEN4_DFL_K`` = K (W = K + 1); K = 1 means width 2 = today's MTP round, which is not a wide round (None) unless QWEN4_DFL_DRAFTER=1 (the drafter-fed W = 2 round of B = 16); both set must agree.  A K that is
    not a compile target of the frozen contract (``iface.SERVED``) is NOT refused here (K-F's adapter serves any K the tile holds, and this is read at import / option time): ``check_served`` refuses it when the
    wide model is built."""
    env = os.environ if env is None else env
    w = I.wide_from_env(env)
    k = _dfl_k(env)
    kw = None
    if k is not None and (k != 1 or str(env.get(ENV_DRAFTER, "0")).strip() == "1"):
        kw = k + 1
    if w is not None and kw is not None and w != kw:
        raise ValueError(f"{ENV_WIDE}={w} and {ENV_DFL_K}={k} disagree (W = K + 1)")
    return w if w is not None else kw


def active(env=None) -> bool:
    return width_from_env(env) is not None


def default_mtp_k(env=None) -> int:
    """The ``ModelOptions.mtp_k`` default: ``QWEN4_MTP_K`` if set, else W - 1 under the wide flag, else 1 (the production value)."""
    env = os.environ if env is None else env
    if "QWEN4_MTP_K" in env:
        return int(env["QWEN4_MTP_K"])
    w = width_from_env(env)
    return 1 if w is None else w - 1


def check_mtp_k(mtp_k: int, env=None) -> int:
    """``ModelOptions`` validation: 1 | 2 | 3 (the parked MTP k path) or exactly the wide flag's K."""
    w = width_from_env(env)
    if mtp_k in (1, 2, 3) or (w is not None and mtp_k == w - 1):
        return mtp_k
    if w is None:  # the message of the production path, byte for byte
        raise ValueError(f"mtp_k (QWEN4_MTP_K) must be 1, 2 or 3, got {mtp_k!r}")
    raise ValueError(
        f"mtp_k (QWEN4_MTP_K) must be 1, 2, 3 or W - 1 = {w - 1} ({ENV_WIDE} / {ENV_DFL_K}), got {mtp_k!r}"
    )


def apply_env(env=None) -> dict:
    """The wide path's environment, applied by ``model.apply_lever_defaults`` (a no-op, {} returned, without the flag): ``QWEN4_WIDE`` is set from ``QWEN4_DFL_K`` (the QSA side reads only that), and
    ``QWEN4_QSA_INDEX_K2=1`` (K-D audit F1: the legacy 4-slot index ring corrupts the open block at rpu >= 3, p % 4 == 2, ADV = 1; qsa_wide implies K2 from ROWS8 only, not from WIDE), an explicit 0 is refused.
    Returns what was set."""
    env = os.environ if env is None else env
    w = width_from_env(env)
    if w is None:
        return {}
    if w - 1 not in I.SERVED_K:
        raise ValueError(
            f"W = {w}: the wide model compiles W in {tuple(k + 1 for k in I.SERVED_K)} only (iface.SERVED)"
        )
    if env.get(ENV_K2) == "0":
        raise ValueError(
            f"{ENV_K2}=0 with {ENV_WIDE} / {ENV_DFL_K} (W = {w}): the legacy index ring corrupts at rows_per_user >= 3 (K-D audit F1)"
        )
    out = {}
    for name, value in ((ENV_WIDE, str(w)), (ENV_K2, "1")):
        if env.get(name) != value:
            env[name] = value
            out[name] = value
    return out


def check_k2(W: int, env=None) -> None:
    """Build-time refusal: a round of W >= 3 rows per user without the K2 index program (``qsa_wide.k2_on``) is a silent wrong-index bug, never a slow path."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_wide

    if int(W) >= 3 and not qsa_wide.k2_on(os.environ if env is None else env):
        raise ValueError(
            f"a round of W = {W} rows per user needs {ENV_K2}=1 (K-D audit F1: the legacy index ring corrupts the open block); set it with the width flag"
        )


def widths_from_env(compile_w: int, env=None) -> tuple[int, ...]:
    """The round widths one process compiles: ``QWEN4_WIDE_WIDTHS`` (ascending, each a width K + 1 of ``iface.K_SET`` and <= ``compile_w``, ``compile_w`` itself always last), default ``(compile_w,)``."""
    env = os.environ if env is None else env
    raw = str(env.get(ENV_WIDTHS, "")).strip()
    ws = {int(compile_w)}
    for tok in filter(None, (t.strip() for t in raw.split(","))):
        w = int(tok)
        if w - 1 not in I.K_SET or w > compile_w:
            raise ValueError(
                f"{ENV_WIDTHS}={raw!r}: widths {[k + 1 for k in I.K_SET if k + 1 <= compile_w]} only (W = K + 1, K in {I.K_SET}, <= the compile width), got {w}"
            )
        ws.add(w)
    return tuple(sorted(ws))


def paged_extra(base: int, env=None) -> int:
    """K-F need (1): rows past a request's last token the paged pool maps = W rows of the last round; ``base`` (``paged_kv.EXTRA`` = 2, the W = 2 round) is the floor."""
    w = width_from_env(env)
    return base if w is None else max(int(base), w)


def moe_stream_forced_off(env=None) -> bool:
    """K-C finding: ``model_build.stream_rows`` accepts {2, 4, 8, 16, 32} live rows only (B W = 20 | 24 at W = 5 | 6 refuse at build) and rows >= 16 run the STOCK block anyway (D-253), so the wide path
    never builds the stream experts (``QWEN4_MOE_STREAM=1`` of the B = 4 server spec is ignored there, not an error)."""
    env_ = os.environ if env is None else env
    return (
        active(env) and env_.get("QWEN4_MOE32") != "1"
    )  # K-M: the row-group kernel builds the stream at B W = 32 (other widths: stream_rows refuses at build)


# ---- row maps beyond mtp_k's k <= 3 --------------------------------------------------------------------------------------------------------------------------
def cfg_of(B: int, W: int) -> I.Cfg:
    return I.Cfg(int(B), int(W) - 1)


def shift_matrices(cfg: I.Cfg) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """``(ups, downs, keep)`` as ``mtp_k.shift_matrices`` for W groups: ``ups[j-1] @ x`` moves compact rows ``j B .. j B + B - 1`` to ``0 .. B - 1`` (rest zero), ``downs[j-1] @ x`` the reverse, ``keep`` [32, 1]
    = 1 on rows < B.  Bit-equal to ``mtp_k.shift_matrices(k, B)`` at W <= 4 (tests)."""
    B, W, T = cfg.B, cfg.W, I.TILE_ROWS
    R = (
        cfg.padded_rows
    )  # K-V: [32, R] ups / [R, 32] downs over the compact rows of a multi-tile round (R = 32 in every frozen geometry: the same [32, 32] matrices)
    ups, downs = [], []
    for j in range(1, W):
        up, dn = torch.zeros(T, R), torch.zeros(R, T)
        for u in range(B):
            up[u, I.compact_row(cfg, u, j)] = 1
            dn[I.compact_row(cfg, u, j), u] = 1
        ups.append(up)
        downs.append(dn)
    keep = torch.zeros(T, 1)
    keep[:B] = 1
    return ups, downs, keep


def dead_fill_matrix(cfg: I.Cfg) -> torch.Tensor:
    """0/1 [32, 32]: identity on the live rows ``< B W``, compact row 0 on the padded rows (K-C: the MoE input of a padded row IS live row 0's, so it routes by row 0's logits and adds no expert).  Equals
    ``mtp_vk.dead_fill_matrix(k, B)`` (tests); the identity at B W = 32 ((4, 8), (8, 4): no padded row, the fill is off).
    """
    T, n = cfg.padded_rows, cfg.rows  # K-V: padded_rows = 32 in every frozen geometry
    fill = torch.zeros(T, T)
    fill[:n, :n] = torch.eye(n)
    fill[n:, I.PAD_SOURCE_ROW] = 1
    return fill


def lane_perm_canonical(cfg: I.Cfg, pair: int) -> np.ndarray:
    """0/1 [32, 32] composite of the canonical-rows 1x4 chain (row0 = 0 on every chip: lane row ``W i + j`` of user i of the pair, NO ``16 pair`` offset; ``mtp_v2.lane_perm_matrix(canonical=True)``'s
    generalisation): ``(P @ x)[lane row] = x[compact row j B + u]``, every other row zero."""
    P = np.zeros(
        (I.TILE_ROWS if cfg.tiles == 1 else cfg.lanes_per_pair, cfg.padded_rows), dtype=np.float32
    )  # K-V: a multi-tile pair has its own lane tile(s), no pair offset
    for i, u in enumerate(I.users_of_pair(cfg, pair)):
        for j in range(cfg.W):
            P[cfg.W * i + j, I.compact_row(cfg, u, j)] = 1
    return P


def lane_perm(cfg: I.Cfg, pair: int, canonical: bool = False) -> np.ndarray:
    return lane_perm_canonical(cfg, pair) if canonical else np.asarray(I.lane_perm_matrix(cfg, pair), dtype=np.float32)


# ---- PLE: static tap plan -------------------------------------------------------------------------------------------------------------------------------------
def ple_tap_kinds(W: int) -> list[list[tuple[str, int]]]:
    """Per row/call c (0 .. W-1), per tap i (0 .. 2): ``("ring", i)`` (the one-hot slot mask ``tap_masks[c][i]``) or ``("stash", r)`` (the stashed normalised row r of the SAME round, ``r = c - (9 - 3 i)``).
    The structure does not depend on the positions (``iface.ple_tap_plan`` carries them); at W = 8: rows 3..7 tap one stash (i = 2), rows 6 and 7 two (i = 1 and 2).
    """
    out = []
    for c in range(I.check_w(W)):
        taps = []
        for i in range(3):
            back = SLOTS - DIL * i
            taps.append(("stash", c - back) if c - back >= 0 else ("ring", i))
        out.append(taps)
    return out


def stash_taps(W: int) -> int:
    """Same-round taps in a round of width W (sizing / tests)."""
    return sum(kind == "stash" for row in ple_tap_kinds(W) for kind, _ in row)


# ---- opts / sizes ---------------------------------------------------------------------------------------------------------------------------------------------
def check_served(B: int, W: int) -> I.Cfg:
    """(B, W) must be a compile target of the frozen contract (``iface.SERVED``): B = 4 with W in {4, 5, 6, 8}, B = 8 with W = 4, B = 16 with W = 2."""
    return I.compile_cfg(B, W - 1)


def rounds_snapshots_bytes(cfg: I.Cfg) -> int:
    """V1 dense snapshots per chip (W - 1 slots per lane x 30 GDN layers), what ``GdnShard.enable_vk`` allocates as separate per-layer tensors: 441 MB at (4, 8)."""
    return I.snapshot_bytes_per_chip(cfg.W, cfg.B)
