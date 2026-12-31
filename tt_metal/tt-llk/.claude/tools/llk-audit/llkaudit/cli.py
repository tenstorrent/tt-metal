# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
CLI: load a merged fact base, run the selected checks, emit one advisory JSON
envelope.

  python -m llkaudit.cli --arch wormhole --facts merged.jsonl [--checks a,b]

The fact-base input is the concatenated per-file JSON the extractor prints
(run.sh produces it). Output envelope:

  { tool, arch, authority: "advisory", parse_errors, scoped_to_changed,
    changed_files? (diff-scoped only),
    degraded? (list of degradation notes — e.g. empty fact base, unreadable
               cfg_defines, a diff-scoped changed file that parsed to 0 facts, an
               external coverage-hole note (--degraded-note), or uncertain
               attribution under partial parse; present ONLY when the run is
               degraded, so a degraded result can never read as a clean audit),
    checks: { <name>: { description, blind_spots, count,
      findings: [ { file, line, function, kind, hint, detail, evidence,
                    safety? (a sub-annotation like SAFE_BY_MASKING /
                    POTENTIAL_CLOBBER / UNRESOLVED_COWRITER / LOW_CONFIDENCE /
                    FLUSH_NOT_BARRIER / POSTED_FLUSH_ONLY — never a pass/fail) } ] } } }

A successful run exits 0 (augmentor, never a gate — it does not fail on findings).
Argument errors (unknown check, unreadable --facts, bad --arch) exit 2 via
argparse, as usual.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import hal, registry
from .checks import ALL
from .factbase import FactBase


def _find_metal_root(start: str) -> str | None:
    d = os.path.abspath(start)
    while True:
        if os.path.isdir(os.path.join(d, "tt_metal", "hw", "inc")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _is_path(fact_file: str, changed: str) -> bool:
    """True if the (absolute) path of a fact is the repo-relative `changed`."""
    return os.path.normpath(fact_file).endswith("/" + changed) or fact_file == changed


def scope_to_changed(findings: list, changed_files: list, labels=None) -> list:
    """Diff-scoped filter: keep only findings that TOUCH a changed file — either
    the anchor file, or any evidence line (so a cross-thread shared word whose
    partner writer is in a changed file surfaces even when anchored elsewhere).
    The fact base is still built over the whole tree; only OUTPUT is scoped.
    Empty `changed_files` = no scoping (return all).

    `labels` ({path: evidence name}, FactBase.labels) makes the match exact: two files
    with one basename have different names in evidence lines, and the anchor is compared
    by path. A changed file the fact base has no fact of matches nothing (the caller
    reports it); without `labels` files are matched by basename."""
    if not changed_files:
        return findings
    if labels is None:
        base = {os.path.basename(c) for c in changed_files}
        anchored = lambda file: os.path.basename(file) in base
    else:
        paths = {p for p in labels if any(_is_path(p, c) for c in changed_files)}
        base = {labels[p] for p in paths}
        anchored = lambda file: file in paths

    def touches(fd: dict) -> bool:
        if anchored(fd.get("file", "")):
            return True
        # Every evidence line starts with "name:line…", so anchor to that
        # PREFIX (startswith), not a bare substring — otherwise scoping to
        # `params.h` would leak a finding whose evidence is `..._sfpu_params.h:12`
        # (its basename ends with, but isn't, `params.h`).
        return any(
            ev.startswith(f"{cb}:") for ev in fd.get("evidence", []) for cb in base
        )

    return [f for f in findings if touches(f)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="llkaudit")
    # --arch/--facts are needed for an audit but NOT for --list, so they are not
    # argparse-`required` (that would make `--list` exit 2 before it runs); they
    # are validated manually below once --list is handled.
    ap.add_argument("--arch", choices=("wormhole", "blackhole", "quasar"))
    ap.add_argument(
        "--facts",
        help="file of concatenated per-file extractor JSON (- for stdin)",
    )
    ap.add_argument(
        "--checks",
        default="all",
        help="comma-separated check names, or 'all' (default)",
    )
    ap.add_argument(
        "--metal-root",
        default=None,
        help="repo root for cfg_defines.h (auto-detected if omitted)",
    )
    ap.add_argument(
        "--changed-files",
        default="",
        help="comma-separated file paths (diff-scoped mode). When set, only "
        "findings that touch one of these files (anchor OR any evidence line) "
        "are reported. run.sh --changed populates this from git.",
    )
    ap.add_argument("--list", action="store_true", help="list checks and exit")
    ap.add_argument(
        "--degraded-note",
        action="append",
        default=[],
        metavar="MSG",
        help="append an EXTERNAL degradation note to the envelope's `degraded` list — "
        "for coverage holes this process can't see from the merged fact base (e.g. "
        "bootstrap.sh reporting N kernel TUs that failed to parse/extract). Repeatable; "
        "keeps a coverage-holed run from reading as a clean all-clear to a JSON consumer.",
    )
    args = ap.parse_args(argv)

    if args.list:
        for name, cls in ALL.items():
            print(f"{name:22} {cls.description}")
        return 0

    # Not listing -> an audit; now --arch and --facts are required.
    if not args.arch:
        ap.error("--arch is required (choices: wormhole, blackhole, quasar)")
    if not args.facts:
        ap.error("--facts is required (- for stdin)")

    if args.facts == "-":
        text = sys.stdin.read()
    else:
        try:
            with open(args.facts) as fh:
                text = fh.read()
        except OSError as e:
            ap.error(f"cannot read --facts {args.facts!r}: {e}")
    fb = FactBase.from_concatenated_json(args.arch, text)

    # Resolve cfg_defines.h ADDR32 words (for cfg-word-overlap). Best-effort.
    root = args.metal_root or _find_metal_root(os.getcwd())
    rel = registry.CFG_DEFINES_REL.get(args.arch)
    if root and rel:
        fb.addr32 = registry.load_addr32(os.path.join(root, rel))

    if args.checks == "all":
        selected = list(ALL.keys())
    else:
        selected = [c.strip() for c in args.checks.split(",") if c.strip()]
        for c in selected:
            if c not in ALL:
                ap.error(f"unknown check '{c}'. Available: {', '.join(ALL)}")
        # An empty/whitespace/comma-only --checks must be a hard error, never a
        # silent 0-check "clean" pass (the worst outcome for a recall augmentor).
        if not selected:
            ap.error("no checks selected (--checks was empty). Use 'all' or names.")

    changed = [c.strip() for c in args.changed_files.split(",") if c.strip()]

    # Input-degradation guards — surface each as a stderr WARNING and an envelope
    # `degraded` entry so a degraded run can never read as a clean audit (the
    # false-all-clear the augmentor must refuse). run.sh/bootstrap.sh pre-guard the
    # empty case before invoking the CLI, but the CLI is a documented standalone
    # entry point (`python -m llkaudit.cli --facts ...`), so it carries the guard too.
    degraded: list = []
    # (1) Empty fact base — 0 facts parsed from --facts (empty/failed extraction):
    # every check would report count 0 with parse_errors 0, indistinguishable from a
    # genuinely clean audit.
    if not fb.facts:
        print(
            "llk-audit: WARNING empty fact base — 0 facts parsed from --facts. Every "
            "check will report 0; this is NOT a clean audit (nothing was analyzed).",
            file=sys.stderr,
        )
        degraded.append(
            "empty fact base: 0 facts parsed — nothing analyzed, not a clean audit"
        )
    # (2) cfg-word-overlap loses its CROSS_THREAD_SHARED_WORD detection (only
    # UNRESOLVED, exit 0) when the cfg_defines header can't be read (addr32 empty)
    # though the arch HAS a CFG_DEFINES_REL entry (header/root not found).
    cfgword_degraded = "cfg-word-overlap" in selected and bool(rel) and not fb.addr32
    if cfgword_degraded:
        print(
            f"llk-audit: WARNING cfg-word-overlap DEGRADED — could not load cfg "
            f"defines ({rel}); field masks unresolved, so CROSS_THREAD_SHARED_WORD "
            f"detection is OFF (only UNRESOLVED emitted). This is NOT a clean "
            f"'no shared words' result — check --metal-root / the header path.",
            file=sys.stderr,
        )
        degraded.append(
            f"cfg-word-overlap: cfg_defines ({rel}) unreadable — field masks "
            "unresolved, CROSS_THREAD_SHARED_WORD detection OFF"
        )
    # (3) Diff-scoped run whose changed file(s) contributed NO facts. The fact base
    # is built over the whole tree and only OUTPUT is scoped, so a clean 0-finding
    # result can mean the changed file was never analyzed (a .cpp/test/build file, or
    # a header the extractor emitted nothing for) — NOT that it is race-free.
    if changed:
        missing = sorted(
            c for c in set(changed) if not any(_is_path(p, c) for p in fb.labels)
        )
        if missing:
            print(
                "llk-audit: WARNING changed file(s) contributed NO facts: "
                f"{', '.join(missing)} — either not parsed or with no modeled "
                "construct; a 0-finding result for them is NOT 'race-free'.",
                file=sys.stderr,
            )
            degraded.append(
                "diff-scoped: changed file(s) with 0 facts (verify they parsed): "
                + ", ".join(missing)
            )

        # What a change in a HAL header means shows at its call sites, in files that did
        # not change: the scope leaves those findings out.
        impl = sorted(c for c in changed if hal.HAL_IMPL_RE.search("/" + c))
        if impl:
            note = (
                f"diff-scoped: HAL implementation changed ({', '.join(impl)}) — its "
                "effect shows at its callers, which the scope leaves out: compare "
                "unscoped runs"
            )
            print(f"llk-audit: WARNING {note}", file=sys.stderr)
            degraded.append(note)

    # (4) EXTERNAL degradation notes — coverage this process can't see from the merged
    # fact base (e.g. the kernel-tier capture reporting per-kernel parse/extract
    # failures via bootstrap.sh). Surfaced in the envelope so a coverage-holed run
    # can't read as a clean all-clear to a JSON-only consumer.
    for note in args.degraded_note:
        print(f"llk-audit: WARNING (external) {note}", file=sys.stderr)
        degraded.append(note)

    # (5) UNCERTAIN attribution under partial parse — the "double collapse" residual.
    # When a fact's own function AND an enclosing one both lost their end location, the
    # C++ leaves function="" and the repaired (guessed) extents can't recover the true
    # owner, so the fact was filled from a REPAIRED function. Which checker scope it
    # lands in is then untrustworthy — a function-keyed checker that gates on the
    # enclosing function (e.g. noc-atomic-exit's kernel-entry gate) may drop it. The end
    # locations are gone, so we CANNOT resolve it; we surface it as a coverage hole so an
    # ambiguously-scoped fact never reads as a clean 0-findings. Naturally 0 on the
    # multi-TU tt-llk run (the dedup merge fills empties from a resolved TU before the
    # re-attribution), so this fires only on the single-TU kernel tier.
    if fb.uncertain_attribution:
        note = (
            f"{fb.uncertain_attribution} fact(s) attributed to a function whose extent "
            "collapsed during parse (a nested end-location was dropped) — ambiguous "
            "scope; a checker that gates on the enclosing function (e.g. noc-atomic-exit's "
            "kernel-entry gate) may under-report for these. NOT a clean all-clear — verify "
            "the affected kernel TU's atomics/credits manually."
        )
        print(f"llk-audit: WARNING {note}", file=sys.stderr)
        degraded.append(note)

    # (6) HAL calls -> the raw facts they stand for (Blackhole; see hal.py). After the
    # guards above: it adds names to fb.addr32, which guard (2) tests for emptiness.
    note = hal.lower(fb, root)
    if note:
        print(f"llk-audit: WARNING {note}", file=sys.stderr)
        degraded.append(note)

    out = {
        "tool": "llk-audit",
        "arch": args.arch,
        "authority": "advisory",
        "parse_errors": fb.parse_errors,
        "scoped_to_changed": bool(changed),
        "checks": {},
    }
    if degraded:
        out["degraded"] = degraded
    if changed:
        out["changed_files"] = sorted(set(changed))
    for name in selected:
        chk = ALL[name]()
        findings = scope_to_changed(
            [f.to_dict() for f in chk.run(fb)], changed, fb.labels
        )
        out["checks"][name] = {
            "description": chk.description,
            "blind_spots": chk.blind_spots,
            "count": len(findings),
            "findings": findings,
        }
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
