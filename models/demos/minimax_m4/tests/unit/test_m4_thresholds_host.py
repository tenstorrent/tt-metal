# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: every gate a test asks for exists for both weights modes, and no test hard-codes a PCC gate."""

from __future__ import annotations

import re
import tokenize
from pathlib import Path

from models.demos.minimax_m4.reference import thresholds
from models.demos.minimax_m4.reference.weights_source import REAL, SYNTHETIC

TESTS = Path(__file__).resolve().parents[1]


def _used_checks():
    pat = re.compile(r"""threshold\(\s*["']([a-z_.]+)["']""")
    return {m for p in TESTS.rglob("*.py") for m in pat.findall(p.read_text())}


def test_all_used_checks_defined_for_both_modes():
    used = _used_checks()
    assert used, "no test uses reference/thresholds.py"
    for c in used:
        for mode in (SYNTHETIC, REAL):
            v = thresholds.threshold(c, mode)
            assert 0 < v <= 1, (c, mode, v)


def _code_lines(path: Path) -> dict:
    """{line number: code text} without strings and comments (docstrings may quote numbers)."""
    out = {}
    with open(path) as f:
        for tok in tokenize.generate_tokens(f.readline):
            if tok.type in (tokenize.STRING, tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE):
                continue
            out[tok.start[0]] = out.get(tok.start[0], "") + " " + tok.string
    return out


def test_no_inline_pcc_gates_in_device_tests():
    """Gates come from thresholds.py: no comp_pcc(..., 0.99) / >= 0.99 literals in the gated tests' code
    (probes, marked m4_probe, are exempt; reported-only comparisons are allowed)."""
    lit = re.compile(r"(comp_pcc \(.*, 0\.9\d*|(>=|>) 0\.9\d+)")
    offenders = []
    for p in TESTS.glob("test_m4_*.py"):
        if "m4_probe" in p.read_text():
            continue
        for i, code in _code_lines(p).items():
            if lit.search(code) and "quantile" not in code and "sim >" not in code:
                offenders.append(f"{p.name}:{i}: {code.strip()}")
    assert not offenders, "inline gates:\n" + "\n".join(offenders)
