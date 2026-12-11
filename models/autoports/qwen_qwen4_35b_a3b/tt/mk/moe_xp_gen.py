# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generates the MoE experts mover `xpm_io` from the routed-experts stage's `xp_io` (kernels/stages/experts.hpp) at
build time, so the MoE variant stays in step with the experts stage as it evolves (a hand copy would silently diverge
from xp_stream / xp_compute). A substitution that no longer applies raises: adapt the patterns here.

Changes vs xp_io:
  SHARED     the shared expert rides the routed-expert machinery as expert id 256 (its per-chip slice has the routed
             experts' shapes: gate / up [2048, 128], down [128, 2048]): always in the union (last, after the routed ids
             ascending), streamed from the runtime arg after xp_io's own (bank-local address), routing weight per row
             = the shared gate sg[b] = sigmoid(x . w_sg) at word 512 + b of the top-k buffer. The D accumulators then
             hold routed + sg * shared of this chip's TP slice: the chip's partial of the MoE output.
  OUT_MODE 2 the output tiles go as packed bf16 rows straight into the all-reduce lanes' CB_OWN (as stages/far_mv.hpp
             far_mv_io: address from ADDR_SEM, lane / offset from LANES, S, QT, V, BROWS), then every reader
             increments DEST_SEM (the lanes' OWN_SEM) on every lane once. Out args: LANES x (lane noc x, y).
QMK_MOE_XP_REV=<git rev>: take experts.hpp from that revision (inlined as a snapshot in place of the working tree's)
while the working tree's experts stage is mid-edit.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess

from .builder import KDIR

CACHE = os.path.join(os.path.expanduser("~"), ".cache", "qmk_moe")

SHARED_INSERT = """    if constexpr (C::SHARED) {  // MoE: the shared expert, id 256, last in the union, routing weight sg per row
        // IDDEAL 2: group TOPK % RPB (rank TOPK of every row: one row's 9 experts evenly dealt, = n % RPB at one row)
        if ((C::IDDEAL == 2 ? C::TOPK % C::RPB : C::IDDEAL ? 256 % C::RPB : n % C::RPB) == grp) {
            wl[1 + m] = sh_addr;
            wl[1 + 256 + m] = 256;
            ++m;
        }
        ++n;
    }
    wl[0] = m;"""

LANE_WRITE = """if constexpr (C::OUT_MODE == 2) {  // MoE: packed rows into the all-reduce lanes (as far_mv_io)
            uint32_t own;
            volatile tt_l1_ptr uint32_t* s = qmk::sem_ptr(C::ADDR_SEM);
            while ((own = *s) == 0) {
                invalidate_l1_cache();
            }
            for (uint32_t c = grp; c < 8; c += groups) {  // this group's reduced tiles (xp_io: each group writes its own)
                const uint32_t n = 8 * bank + c;
                const uint32_t r = n % C::S;
                const uint32_t h = r / C::QT;
                const uint32_t off = ((n / C::S) * C::QT + r % C::QT) * C::V;
                const uint64_t dst =
                    get_noc_addr(get_arg_val<uint32_t>(D0 + 2 * h), get_arg_val<uint32_t>(D0 + 2 * h + 1), own + off);
                const uint32_t t = src + c * C::OUT_TB;
                if constexpr (C::BROWS >= 32) {
                    noc_async_write(t, dst, C::OUT_TB);
                } else {
                    noc_async_write(t, dst, 32 * C::BROWS);
                    noc_async_write(t + C::FACE1, dst + 32 * C::BROWS, 32 * C::BROWS);
                }
            }
        } else if constexpr (C::OUT_MODE == 0) {"""

LANE_SIGNAL = """if constexpr (C::OUT_MODE == 2) {  // MoE: every reader signals every lane once
        noc_async_write_barrier();
        for (uint32_t h = 0; h < C::LANES; ++h) {
            qmk::sem_inc(get_arg_val<uint32_t>(D0 + 2 * h), get_arg_val<uint32_t>(D0 + 2 * h + 1), C::DEST_SEM);
        }
    } else if constexpr (C::OUT_MODE == 1) {"""


def _experts_text(rev: str | None) -> str:
    if not rev:
        with open(os.path.join(KDIR, "stages", "experts.hpp")) as f:
            return f.read()
    rel = os.path.relpath(os.path.join(KDIR, "stages", "experts.hpp"), _git_root())
    return subprocess.check_output(["git", "show", f"{rev}:{rel}"], cwd=_git_root(), text=True)


def _git_root() -> str:
    return subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=KDIR, text=True).strip()


def _sub(text: str, pattern: str, repl, what: str, count: int = 1, last: bool = False) -> str:
    ms = list(re.finditer(pattern, text, flags=re.M))
    if not ms:
        raise RuntimeError(f"moe_xp_gen: xp_io changed, pattern for {what!r} not found: adapt tt/mk/moe_xp_gen.py")
    if last:
        ms = ms[-1:]
    else:
        ms = ms[:count]
    out, pos = [], 0
    for m in ms:
        out.append(text[pos : m.start()])
        out.append(repl(m) if callable(repl) else m.expand(repl))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def xpm_io_source(experts_text: str) -> str:
    """the xpm_io function text (NCRISC section) derived from experts.hpp's xp_io"""
    if "no hop through group 0" not in experts_text:
        raise RuntimeError("moe_xp_gen: LANE_WRITE assumes xp_io's per-group output write (c = grp; c += groups)")
    m = re.search(r"^template <class C>\nFORCE_INLINE void xp_io\(\) \{\n", experts_text, flags=re.M)
    if not m:
        raise RuntimeError("moe_xp_gen: xp_io not found in experts.hpp")
    end = experts_text.index("\n}\n", m.end()) + 3
    s = experts_text[m.start() : end]
    s = s.replace("FORCE_INLINE void xp_io() {", "FORCE_INLINE void xpm_io() {")
    s = _sub(s, r"^(\s*)constexpr uint32_t D0 = (C::RT \+ \d+);",
             r"\1const uint32_t sh_addr = get_arg_val<uint32_t>(\2);  // MoE: the shared expert's bank-local address"
             "\n" r"\1constexpr uint32_t D0 = \2 + 1;", "D0")  # fmt: skip
    s = _sub(s, r"^(\s*)volatile tt_l1_ptr uint32_t\* wts = ids \+ 256;",
             r"\g<0>" "\n" r"\1volatile tt_l1_ptr uint32_t* sgw = ids + 512;  // MoE: sg per row", "wts")  # fmt: skip
    s = _sub(s, r"^    wl\[0\] = m;", lambda _: SHARED_INSERT, "wl[0]")
    s = _sub(s, r"if \(r < C::BATCH\) \{", lambda _: "if (r < C::BATCH && e == 256) {  // MoE: the shared gate\n"
             "                    v = sgw[r];\n                } else if (r < C::BATCH) {", "routing weight")  # fmt: skip
    s = _sub(s, r"if constexpr \(C::OUT_MODE == 0\) \{", lambda _: LANE_WRITE, "output write")
    s = _sub(s, r"if constexpr \(C::OUT_MODE == 1\) \{", lambda _: LANE_SIGNAL, "output signal", last=True)
    return s


def headers() -> tuple:
    """(experts header, generated xpm_io header) as builder header names (absolute paths are inlined as given)"""
    rev = os.environ.get("QMK_MOE_XP_REV")
    text = _experts_text(rev)
    body = xpm_io_source(text)
    src = ("// generated by tt/mk/moe_xp_gen.py from stages/experts.hpp xp_io" + (f" @ {rev}" if rev else "") +
           "\n#pragma once\n#include <cstdint>\n#if defined(COMPILE_FOR_NCRISC)\n" + body + "#endif\n")  # fmt: skip
    os.makedirs(CACHE, exist_ok=True)
    h = hashlib.sha1(src.encode()).hexdigest()[:12]
    gen = os.path.join(CACHE, f"moe_xp_{h}.hpp")
    if not os.path.exists(gen):
        with open(gen + ".tmp", "w") as f:
            f.write(src)
        os.replace(gen + ".tmp", gen)
    exp = "stages/experts.hpp"
    if rev:
        exp = os.path.join(CACHE, f"experts_{hashlib.sha1(text.encode()).hexdigest()[:12]}.hpp")
        if not os.path.exists(exp):
            with open(exp + ".tmp", "w") as f:
                f.write(text)
            os.replace(exp + ".tmp", exp)
    return exp, gen
