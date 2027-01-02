# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
hal-coverage — HAL call sites the other checks could NOT see (Blackhole).

hal.py turns each `hal::` call into the raw instruction / store / wait facts it stands
for, so the other checks work on HAL code. This check lists where that did not happen.
It reports no hazard: each finding is a place the other checks' silence says nothing
about, so read the call by hand for every class that applies to it.

Hints:
  HAL_CALL_UNMODELED      a call that no instance of its function makes that clang could
                          compile (an SFPU function, a template argument that is not in
                          use), so nothing says what it does there
  HAL_OPERAND_UNRESOLVED  a call whose effect is known, except for an operand that a check
                          needs (a wait condition, a bank release, a config word, the
                          instruction word itself) or for whether it happens: it is a
                          run-time value, or depends on a template parameter of which not
                          every value was tried. Also what the extractor does not
                          understand: a HAL function without a body or one that could not
                          be inlined, a call through a pointer, an asm statement, an
                          access to an unknown address
  HAL_CALL_UNPARSED       a use of the HAL in a statement that clang dropped because of an
                          error
  MMIO_MEMBER_UNCLASSIFIED a store through a pointer-to-volatile data member that
                          registry.CFG_MEMBER_POINTERS does not list
"""

from __future__ import annotations

from .. import hal, registry
from ..factbase import FactBase
from .base import Check, Finding


class HalCoverage(Check):
    name = "hal-coverage"
    description = "Blackhole HAL calls the other checks cannot see or fully resolve"
    blind_spots = (
        "An operand no check reads (an address modifier, a row, a value) is not "
        "reported when it does not resolve, nor is a RISC load of a config word or of a "
        "debug register (KNOWN_GAPS L19). An integer template parameter is tried with the "
        "values the parsed code uses, one other, and those around the constants that HAL "
        "code compares it with, or with a few samples: a result that only another value "
        "gives is not noticed (KNOWN_GAPS L16)."
    )

    def run(self, fb: FactBase) -> list[Finding]:
        out: list[Finding] = []
        for f in fb.family(hal.UNRESOLVED_FAMILY):
            reason = f.get("reason", "")
            out.append(
                self._finding(
                    f,
                    f.get("name", ""),
                    "HAL_OPERAND_UNRESOLVED" if reason else "HAL_CALL_UNMODELED",
                    (
                        f"{f['name']}: {reason} — not known statically, so no check "
                        "relied on it"
                        if reason
                        else f"{f['name']} is in no instance of its function that "
                        "compiles: what it does here is unknown to every check"
                    ),
                    f.get("text", ""),
                )
            )
        # The same site can be unparsed in one translation unit and fine in another.
        seen = {(c["file"], c["off"]) for c in fb.family("hal_reached")}
        for f in fb.family(hal.UNPARSED_FAMILY):
            if (f["file"], f["off"]) in seen:
                continue
            out.append(
                self._finding(
                    f,
                    "unparsed",
                    "HAL_CALL_UNPARSED",
                    "clang dropped this statement because of an error, so the HAL "
                    "call in it reached no check",
                    f.get("text", ""),
                )
            )
        for pw in fb.family("pointer_write"):
            if registry.is_unclassified_member_store(pw):
                out.append(
                    self._finding(
                        pw,
                        "pointer_write",
                        "MMIO_MEMBER_UNCLASSIFIED",
                        f"store through the volatile pointer member {pw['producer']}, "
                        "which registry.CFG_MEMBER_POINTERS does not classify",
                        f"{pw['producer']}[{pw.get('index_text', '')}]",
                    )
                )
        return out

    def _finding(self, f, kind, hint, detail, text) -> Finding:
        return Finding(
            file=f["file"],
            line=f.get("line", 0),
            function=f.get("function", ""),
            kind=kind,
            hint=hint,
            detail=detail,
            evidence=[self._ev(f, " ".join(text.split())[:100])],
        )
