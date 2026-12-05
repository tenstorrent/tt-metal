#!/usr/bin/env python3
"""Task 1328, rule line D5 (e) of RULE-SHARP2P.txt: the pose jump at frames 1-2 over task 1324's 10 seeds.

  jump1328.py <result folder> [<task 1324 result folder>]

Reads task 1324's per-clip rows (read only). J = the larger of the head window's distance from its frame-0 place
at frame 1 and at frame 2 (export reading, 48 px search; lossless beside). A clip of the cut has a pose jump beyond
the served clip's own when J(cut) >= 3.0 px and J(cut) - J(served, same seed) > 1.0 px. Writes JUMP.json and prints
the table (JUMP.txt is that print).
"""
import json
import math
import sys
from pathlib import Path

ARMS = {"SRV": "f4-eu", "3+1 Euler": "f3r1-2e", "3+1 LCM": "f3r1-2p"}
SEEDS = range(42, 52)
SIZE, FLOOR = 3.0, 1.0


def jump(row, reading):
    sh = row[reading]["r48"]["shift"]
    d = {n: math.hypot(*sh[str(n)][:2]) for n in (1, 2)}
    return max(d.values()), sh["1"][:2], sh["2"][:2]


def main(argv):
    out = Path(argv[0])
    src = Path(argv[1] if len(argv) > 1 else "/home/smarton/fasth3/private/head-dip-rate")
    rows = {}
    for arm, tok in ARMS.items():
        for s in SEEDS:
            rows[arm, s] = json.loads((src / "rows" / f"srv-ex4fl-10-{tok}-s{s}.json").read_text())
    res = {"rule": "RULE-SHARP2P.txt D5 (e)", "size_px": SIZE, "floor_px": FLOOR, "arms": {}}
    print("Pose jump at frames 1-2 (rule line D5 (e)): J = larger head distance from frame 0 at frames 1 and 2, px;")
    print("task 1324's rows, export reading (48 px search) | lossless reading; (dx,dy) at frame 1 and frame 2, dy > 0 down.")
    for arm in ("3+1 Euler", "3+1 LCM"):
        per, n_rule, n_floor, n_rule_ll = [], 0, 0, 0
        print(f"\n{arm} against as served, same noise")
        print("seed | served J  f1      f2      | cut J  f1      f2      | diff  | jump beyond served's own")
        for s in SEEDS:
            js, s1, s2 = jump(rows["SRV", s], "export")
            ja, a1, a2 = jump(rows[arm, s], "export")
            jsl = jump(rows["SRV", s], "lossless")[0]
            jal = jump(rows[arm, s], "lossless")[0]
            hit = ja >= SIZE and ja - js > FLOOR
            hit_ll = jal >= SIZE and jal - jsl > FLOOR
            n_rule += hit; n_rule_ll += hit_ll; n_floor += ja - js > FLOOR
            per.append({"seed": s, "J_srv": round(js, 2), "J_cut": round(ja, 2), "J_srv_lossless": round(jsl, 2),
                        "J_cut_lossless": round(jal, 2), "f1_srv": s1, "f2_srv": s2, "f1_cut": a1, "f2_cut": a2,
                        "jump": bool(hit), "jump_lossless": bool(hit_ll)})
            f = lambda p: "(%+d,%+d)" % (round(p[0]), round(p[1]))
            print(f"  {s} | {js:4.1f}|{jsl:4.1f} {f(s1):8}{f(s2):8}| {ja:4.1f}|{jal:4.1f} {f(a1):8}{f(a2):8}| {ja - js:+5.1f} | "
                  f"{'JUMP' if hit else '-'}{'' if hit == hit_ll else ' (lossless reading: ' + ('JUMP' if hit_ll else '-') + ')'}")
        srv_big = sum(1 for p in per if p["J_srv"] >= SIZE)
        print(f"  clips with a pose jump beyond the served clip's own: {n_rule} of 10 (lossless reading {n_rule_ll}); "
              f"by the 1.0 px difference alone: {n_floor} of 10; served clips with J >= 3.0 px: {srv_big} of 10; "
              f"cut clips with J >= 3.0 px: {sum(1 for p in per if p['J_cut'] >= SIZE)} of 10")
        res["arms"][arm] = {"jumps": n_rule, "jumps_lossless": n_rule_ll, "by_floor_alone": n_floor,
                            "served_J_ge_size": srv_big, "per_seed": per}
    (out / "JUMP.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
