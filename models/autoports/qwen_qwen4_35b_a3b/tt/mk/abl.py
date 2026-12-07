# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Timing ablations (QMK_ABL_<STAGE>=<bitmask>, default 0 = off): a set bit skips that part of a stage's payload or
math but keeps all of its synchronisation (CB reserve / push / wait / pop, barriers, semaphores, epochs), so the
traced step time bounds what removing that work could gain. OUTPUT IS INVALID with any bit set: timing only.

Each stage reads its mask with `abl(stage)` into its builder config (C::ABL, a compile-time constant: part of the
generated kernel source, so the JIT program hash differs per mask). Bits (doc/MK_DESIGN.md, the stage sections):
  GDN  1 all SFPU math, 2 recurrence pass1 / pass2 math, 4 reader input scatter, 8 state DMA (read + write back),
       16 conv / gate math (gdn_pre conv, silu, g, beta; gdn_prep; gdn_norm gated norm)
  GR   1 x feed, 2 n feed, 4 norm partials exchange, 8 h feed (QMK_GR_ABL is an alias)
  QSA  tt/mk/qsa_stage.py ABL_BITS (QSA_DBG_NOKC / NOGATHER / NOCOMPUTE flags count as bits 1 / 2 / 4)
Served paths call `assert_off(where)`: an ablated program must never reach an eval."""

import os
import re

_ALIASES = {"GR": ("QMK_GR_ABL",)}  # older mask names
_FLAGS = {"QSA": {1: "QSA_DBG_NOKC", 2: "QSA_DBG_NOGATHER", 4: "QSA_DBG_NOCOMPUTE"}}  # older 0 / 1 flags (qsa_stage)
_shown = set()


def masks() -> dict:
    """{stage: mask} of every non-zero QMK_ABL_<STAGE> (and alias) in the environment."""
    out = {}
    for k, v in os.environ.items():
        m = re.fullmatch(r"QMK_ABL_([A-Z0-9_]+)", k)
        if m and int(v, 0):
            out[m.group(1)] = int(v, 0)
    for st, names in _ALIASES.items():
        for n in names:
            if st not in out and int(os.environ.get(n, "0"), 0):
                out[st] = int(os.environ[n], 0)
    for st, bits in _FLAGS.items():
        for bit, n in bits.items():
            if os.environ.get(n) == "1":
                out[st] = out.get(st, 0) | bit
    return out


def abl(stage: str) -> int:
    """The stage's ablation mask (0 = off); prints the one-line notice once per process when any mask is set."""
    ms = masks()
    if ms and not _shown:
        _shown.add(1)
        print("[abl] " + " ".join(f"{k}=0x{v:x}" for k, v in sorted(ms.items())) + " (timing only, output invalid)")
    return ms.get(stage, 0)


def assert_off(where: str):
    ms = masks()
    if ms:
        raise RuntimeError(f"{where}: timing ablations set ({ms}): output invalid, refusing to serve")
