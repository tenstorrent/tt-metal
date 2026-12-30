# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
hal-coverage — HAL call sites the other checks could NOT see (Blackhole).

hal.py turns each `hal::` call into the raw instruction / store / wait facts it stands
for, so the other checks work on HAL code. This check lists where that did not happen.
It reports no hazard: each finding is a place the other checks' silence says nothing
about, so read the call by hand for every class that applies to it.

Hints:
  HAL_CALL_UNMODELED      a hal:: function hal.py has no entry for
  HAL_OPERAND_UNRESOLVED  a known call, but an operand that decides what it issues (a
                          wait condition, a bank release, a config field, an instruction
                          word) depends on a template parameter or run-time value
  HAL_CALL_UNPARSED       clang could not resolve a call, so it is in no fact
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
        "Lists only what the extractor saw: a header that fails to parse before a call "
        "loses the call without a finding (see parse_errors / out/parse.log). A HAL call "
        "made through a function pointer or a generic lambda's own parameter is not "
        "named hal:: and is not listed. An operand no check reads (an address modifier, "
        "a row, a value) is not reported when it does not resolve. The modeled calls "
        "rest on hal.py's reading of each HAL definition: a HAL function whose BODY "
        "changes keeps its old meaning here until that file is edited."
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
                        else f"{f['name']} has no entry in hal.py: what it issues is "
                        "unknown to every check"
                    ),
                    f.get("text", ""),
                )
            )
        # The same site can be unparsed in one translation unit and fine in another.
        seen = {
            (c["file"], c["off"])
            for c in fb.family("call")
            if c.get("qual") is not None
        }
        for f in fb.family(hal.UNPARSED_FAMILY):
            if (f["file"], f["off"]) in seen or not hal.is_hal_text(f.get("text", "")):
                continue
            out.append(
                self._finding(
                    f,
                    "unparsed",
                    "HAL_CALL_UNPARSED",
                    "clang could not resolve this expression, so the HAL call in it "
                    "reached no check",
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
