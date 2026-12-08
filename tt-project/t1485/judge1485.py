#!/usr/bin/env python3
"""Task 1485: the rows of look1485.py read by Addendum 15 of /home/smarton/fasth3/private/head-dip/RULE.txt
(written 2026-12-07 22:58 PST, before the job's clips existed). Run only after the crop sheet was opened.

  judge1485.py <rows1485.json>

Check first (no line is read when it fails): each base clip carries the known first-draw hashes of its seed and a D
within 3 px of the known one, with the unchanged step-noise generators (seed + 1, seed + 1001); each redraw clip
carries the first-draw and refine-draw hashes of its base clip and the generators the cell names (seed + 1 + k and
seed + 1001 + k, k = 1 for n2, 2 for n3); no clip carries a driver warning.
Lines, on the export's D (the lossless frames' beside it):
  'follows the step noise'  the clips of one seed hold both a D under 3 px and a D of 6 px or more
  'fixed'                   every redraw of the three seeds (6 clips) reads within 3 px of its unchanged clip
  'as measured, no verdict' anything else, and when export and lossless fall on different lines
With fewer than 9 clips kept 'follows the step noise' may still be read; 'fixed' may not.
Prints one line a cell and `JUDGE {json}`.
"""
import json
import sys

SEEDS = (44, 43, 42)
CELLS = (("base", 0), ("n2", 1), ("n3", 2))
# first-draw hashes (picture, sound) and the known D: job 990 for seeds 44 and 43 (rows1480.json), RULE-DIP.txt
# part 1 for seed 42 (prefixes, as the rule has them)
KNOWN = {44: {"video": "3cf73970d8b8d41b", "audio": "2661cf4b2d127018", "D": 15},
         43: {"video": "43ac775f2b95f8c3", "audio": "42c49f4b98ad97d3", "D": 9},
         42: {"video": "8373e3a614", "audio": "349daab088", "D": 0}}  # fmt: skip


def check(rows):
    bad = []
    for seed in SEEDS:
        base = rows.get(f"s{seed}-base")
        for cell, k in CELLS:
            r = rows.get(f"s{seed}-{cell}")
            if r is None:
                continue
            tag, draws = f"s{seed}-{cell}", r.get("noise_sha256") or []
            if r.get("seed") != seed or len(draws) != 2:
                bad.append(f"{tag}: seed {r.get('seed')}, {len(draws)} draws")
                continue
            if not (draws[0]["video"].startswith(KNOWN[seed]["video"]) and draws[0]["audio"].startswith(KNOWN[seed]["audio"])):
                bad.append(f"{tag}: first draw {draws[0]} is not seed {seed}'s known one")
            want = [seed + 1 + k, seed + 1001 + k]
            if [x.get("seed") for x in r.get("step_noise") or []] != want:
                bad.append(f"{tag}: step-noise generators {r.get('step_noise')}, expected {want}")
            if (r.get("redraw") or {}).get("k", 0) != k:
                bad.append(f"{tag}: the record's redraw is {r.get('redraw')}")
            if r.get("start_noise_change"):
                bad.append(f"{tag}: a start-noise change ran")
            if r.get("warnings"):
                bad.append(f"{tag}: driver warnings {r['warnings']}")
            if cell == "base":
                for src in ("export", "lossless"):
                    if abs(r[src]["D"] - KNOWN[seed]["D"]) > 3:
                        bad.append(f"{tag}: {src} D {r[src]['D']} is not within 3 px of the known {KNOWN[seed]['D']}")
            elif base is None:
                bad.append(f"{tag}: its unchanged clip is not kept")
            elif (base.get("noise_sha256") or [])[:2] != draws:
                bad.append(f"{tag}: draws {draws} differ from the base clip's {base.get('noise_sha256')}")
    return bad


def line(rows, src):
    """The addendum's line on one source (export or lossless)."""
    d = {(seed, cell): rows[f"s{seed}-{cell}"][src]["D"] for seed in SEEDS for cell, _ in CELLS if f"s{seed}-{cell}" in rows}
    follows = [seed for seed in SEEDS if (seed, "base") in d
               and min(v for (s, _), v in d.items() if s == seed) < 3
               and max(v for (s, _), v in d.items() if s == seed) >= 6]  # fmt: skip
    if follows:
        return "follows the step noise", {"seeds": follows}
    if len(d) == 9 and all(abs(d[(seed, cell)] - d[(seed, "base")]) <= 3 for seed in SEEDS for cell in ("n2", "n3")):
        return "fixed", {}
    return "as measured, no verdict", {"clips": len(d)}


def main():
    rows = json.load(open(sys.argv[1]))
    for seed in SEEDS:
        for cell, _ in CELLS:
            r = rows.get(f"s{seed}-{cell}")
            if r is None:
                print(f"s{seed}-{cell}: not kept")
                continue
            e, lo = r["export"], r["lossless"]
            print(f"s{seed}-{cell}: D export {e['D']} lossless {lo['D']} | dy 1-12 export {e['dy_1_12']} | "
                  f"generators {[x.get('seed') for x in r.get('step_noise') or []]} | render {r.get('render_s')} s | job {r.get('job')}")
    bad = check(rows)
    out = {"clips": len(rows), "check": "ok" if not bad else bad,
           "D": {src: {str(seed): [rows.get(f"s{seed}-{cell}", {}).get(src, {}).get("D") for cell, _ in CELLS]
                       for seed in SEEDS} for src in ("export", "lossless")}}  # fmt: skip
    if bad:
        out["outcome"] = "check failed: no line read"
    else:
        (le, why_e), (ll, why_l) = line(rows, "export"), line(rows, "lossless")
        out.update(export_line=le, lossless_line=ll, why={"export": why_e, "lossless": why_l},
                   outcome=le if le == ll else "as measured, no verdict")
    print("JUDGE " + json.dumps(out))


if __name__ == "__main__":
    main()
