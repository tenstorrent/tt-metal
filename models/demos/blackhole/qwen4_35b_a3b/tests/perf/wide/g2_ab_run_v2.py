# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-740 follow-up) G2 verify-offset A/B v2: ``g2_ab_run_v1.py`` (stub / replay / probes around K-E's ``g2_run.DraftInLoop``; imported, never edited) plus a GAP in the stub hook.

The clean production-shaped run (D-741, traced mesh drafter) has ``verify`` 18.60 ms against G1's 16.06 for the same WideRound.wall_s: +2.5 ms that the eager drafter's host dispatch (D-740: -1.1 ms) does not explain.  In that loop
the device sits IDLE for ~5 ms (the drafter's A trace 2.5 ms, the host merge 3.8 ms, B 1.0 ms, one blocking read) between the commit and the next verify launch; G1's loop runs the commit trace while the host prepares the next
launch.  ``--gap-ms X`` makes the stub hook WAIT X ms (``time.sleep``; ``--gap-spin``: a busy loop, the host keeps one core busy as the real merge does) after it has computed its drafts, with NO device work: the verify is
launched on an idle device after the same host-visible gap, nothing else changes.  idle_short - stub_short is then the cost of the idle gap alone; real_short - idle_short is what the drafter's own device / host activity adds.

Everything else (``--stub none|zero|replay``, the probes, ``median``, ``selfcheck``) is v1's.  ``report`` here reads the ``g2ab2_`` cell files and adds the idle terms."""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g2_ab_run_v1 as V1  # noqa: E402  (the module of the same directory: a plain import keeps one copy of the stub / replay loop)

PROG = V1.PROG
MAIN_ROUNDS = (
    f"{PROG}/dfl_kh/g2/g2v4_1215_1905Z_main_rounds.jsonl"  # D-741: the CLEAN traced production-shaped run (clean run A)
)
MAIN_IDS = f"{PROG}/dfl_kh/g2/g2v4_1215_1905Z_ids.json"
LABELS = ("stub_short", "stub_g1cfg", "idle_short", "spin_short", "real_short", "stub_long", "idle_long")
GAP_MS_DEFAULT = (
    5.1  # the drafter's draft_ms of D-741 (5.121): the host-visible gap between the commit and the next verify launch
)


def wait_ms(ms: float, spin: bool = False, clock=time.perf_counter, sleep=time.sleep) -> float:
    """Wait ``ms`` milliseconds; returns the measured wait in ms.  ``spin``: a busy loop (the host core stays busy), else ``sleep`` (the core is released)."""
    t0 = clock()
    end = t0 + ms / 1e3
    if spin:
        while clock() < end:
            pass
    else:
        sleep(ms / 1e3)
        while clock() < end:  # sleep may return early: finish the last bit exactly
            pass
    return (clock() - t0) * 1e3


def gap_loop_class(base, gap_ms: float, spin: bool = False, waiter=wait_ms):
    """``base`` (a V1 ProbeLoop) whose stub hook waits ``gap_ms`` after computing its drafts; ``mode none`` (the real drafter) is refused: its own hook already is the gap."""

    class GapLoop(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if self.mode == "none":
                raise SystemExit(
                    "g2_ab_run_v2: --gap-ms goes with --stub zero|replay (the real drafter's hook is the gap)"
                )
            self.gap_total_ms = 0.0

        def hook(self, rnd, emitted, d):
            r = super().hook(rnd, emitted, d)
            self.gap_total_ms += waiter(gap_ms, spin)
            return r

    return GapLoop


def attribute2(cells: dict, g1: float, main_same_q: float | None) -> dict:
    """V1's terms + the idle-gap terms; ``components`` = the partition of (main - G1) into harness / depth / idle gap / the drafter's own activity (long-depth cells when they exist, else the short ones)."""
    att = V1.attribute(cells, g1, main_same_q)
    med = {k: c.get("verify_med") for k, c in cells.items() if c.get("n")}
    t = {}
    if "idle_short" in med and "stub_short" in med:
        t["idle gap, short depth: idle_short - stub_short"] = med["idle_short"] - med["stub_short"]
    if "real_short" in med and "idle_short" in med:
        t["  the drafter's own activity beyond the idle gap, short depth: real_short - idle_short"] = (
            med["real_short"] - med["idle_short"]
        )
    if "spin_short" in med and "idle_short" in med:
        t["  host-busy gap vs sleeping gap: spin_short - idle_short"] = med["spin_short"] - med["idle_short"]
    if "idle_long" in med and "stub_long" in med:
        t["idle gap, long depth: idle_long - stub_long"] = med["idle_long"] - med["stub_long"]
    if main_same_q is not None and "idle_long" in med:
        t["  the drafter's own activity beyond the idle gap, long depth: main - idle_long"] = (
            main_same_q - med["idle_long"]
        )
    att["terms"].update({k: round(v, 3) for k, v in t.items()})
    comp = {}
    if "stub_short" in med:
        comp["harness (stub, G1 depth) - G1"] = med["stub_short"] - g1
    if "stub_long" in med and "stub_short" in med:
        comp["depth + real text + accept pattern"] = med["stub_long"] - med["stub_short"]
    if "idle_long" in med and "stub_long" in med:
        comp["idle gap (long)"] = med["idle_long"] - med["stub_long"]
        if main_same_q is not None:
            comp["the drafter's own activity (long)"] = main_same_q - med["idle_long"]
    elif "idle_short" in med and "stub_short" in med:
        comp["idle gap (short)"] = med["idle_short"] - med["stub_short"]
        if "real_short" in med:
            comp["the drafter's own activity (short)"] = med["real_short"] - med["idle_short"]
    att["components"] = {k: round(v, 3) for k, v in comp.items()}
    return att


def render2(cells: dict, att: dict) -> str:
    L = [V1.render(cells, att)]
    comp = att.get("components") or {}
    if comp:
        L.append("  COMPONENTS of (main - G1) [harness + depth + idle gap + the drafter's own activity]:")
        L += [f"    {v:+8.3f} ms  {k}" for k, v in sorted(comp.items(), key=lambda kv: -abs(kv[1]))]
        k, v = max(comp.items(), key=lambda kv: abs(kv[1]))
        L.append(f"  LARGEST COMPONENT: {k} ({v:+.2f} ms)")
    return "\n".join(L)


def report(d: str, stamp: str, labels=LABELS, g1_path: str = V1.G1_REF, main_path: str = MAIN_ROUNDS) -> tuple:
    cells, quartets = {}, set()
    for lab in labels:
        rounds = V1.read_jsonl(f"{d}/g2ab2_{stamp}_{lab}_rounds.jsonl")
        if not rounds:
            continue
        cells[lab] = V1.cell_stats(rounds, V1.read_jsonl(f"{d}/g2ab2_{stamp}_{lab}_probe.jsonl"))
        if lab == "stub_long":
            quartets = {r["q"] for r in rounds}
    main = V1.main_verify_for(quartets, main_path) if quartets else None
    return cells, attribute2(cells, V1.g1_launch_read(g1_path), main)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "report":
        ap = argparse.ArgumentParser()
        ap.add_argument("--dir", required=True)
        ap.add_argument("--stamp", required=True)
        ap.add_argument("--g1", default=V1.G1_REF)
        ap.add_argument("--main-rounds", default=MAIN_ROUNDS)
        ap.add_argument("--json", default=None)
        a = ap.parse_args(argv[1:])
        cells, att = report(a.dir, a.stamp, g1_path=a.g1, main_path=a.main_rounds)
        print(render2(cells, att))
        if a.json:
            import json

            json.dump(dict(cells=cells, attribution=att), open(a.json, "w"), indent=1)
        return 0 if cells else 2
    if argv and argv[0] in ("median", "selfcheck"):
        return V1.main(argv)
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("--gap-ms", type=float, default=0.0)
    ap.add_argument("--gap-spin", action="store_true")
    mine, rest = ap.parse_known_args(argv)
    if mine.gap_ms > 0:
        plain = V1.probe_loop_class
        V1.probe_loop_class = lambda *a, **kw: gap_loop_class(plain(*a, **kw), mine.gap_ms, mine.gap_spin)
        print(
            f"g2_ab_run_v2: GAP {mine.gap_ms} ms ({'spin' if mine.gap_spin else 'sleep'}) in the stub hook: an idle device, no draft work",
            flush=True,
        )
    return V1.main(rest)


if __name__ == "__main__":
    sys.exit(main())
