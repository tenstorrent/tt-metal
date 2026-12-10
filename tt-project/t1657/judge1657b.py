"""t1657: reads the rows of the job with the serving callbacks (out2/results.jsonl), checks them against job 485's
twins (out/results.jsonl) and applies RULE-cb.md. Prints the table, the verdict lines and one FIRST: line."""
import json
import statistics
import sys

R = "/home/smarton/fasth3/data/t1657"
NAMED, CLEARED, LOAD_GAP = 0.45, 0.30, 10.0
TWIN = {"K": "K", "S7": "K", "S9": "K", "T7": "A"}  # the arm of job 485 whose frames each arm must repeat
BAND_HOLD = {"S7": False, "S9": True, "T7": False}


def rows(path):
    return [json.loads(line) for line in open(path)]


def judge(new, old):
    twins = {(r["arm"], r["seed"]): r["video_sha"] for r in old if r["kind"] == "timed"}
    bad, arms = [], {}
    for r in new:
        if r["kind"] != "timed":
            continue
        arm, seed = r["arm"], r["seed"]
        arms.setdefault(arm, []).append(r)
        if r.get("video_sha") != twins[TWIN[arm], seed]:
            bad.append(f"{arm} seed {seed}: frames {r.get('video_sha')} are not job 485's {twins[TWIN[arm], seed]}")
        if not r.get("two_pass"):
            bad.append(f"{arm} seed {seed}: not two passes with 11 forwards")
        if arm in BAND_HOLD and (r.get("band_hold") is not BAND_HOLD[arm] or r.get("broken")):
            bad.append(f"{arm} seed {seed}: band_hold {r.get('band_hold')}, broken {r.get('broken')}")
    med = {}
    for arm, rs in arms.items():
        med[arm] = {
            "decode": statistics.median(r["decode_profile"]["total"] for r in rs),
            "blend": statistics.median(r["decode_profile"]["blend"] for r in rs),
            "wall": statistics.median(r["wall_s"] for r in rs),
            "feed": statistics.median(r.get("feed_s", 0.0) for r in rs),
            "load": statistics.median(r["load1"] for r in rs),
            "n": len(rs),
        }
    for arm in TWIN:
        if med.get(arm, {}).get("n") != 3:
            bad.append(f"{arm}: {med.get(arm, {}).get('n', 0)} timed clips, not 3")
    return bad, med


def verdict(name, med, arm, base):
    d = med[arm]["decode"] - med[base]["decode"]
    word = "named" if d >= NAMED else "cleared" if d <= CLEARED else "neither named nor cleared"
    weak = ", weak: host loads differ by more than 10" if abs(med[arm]["load"] - med[base]["load"]) > LOAD_GAP else ""
    blend = med[arm]["blend"] - med[base]["blend"]
    return f"{name}: decode {arm} - {base} = {d:+.3f} s (blend {blend:+.3f} s): {word}{weak}"


if __name__ == "__main__":
    BOX = sys.argv[2] if len(sys.argv) > 2 else "blx04"
    new = rows(sys.argv[1] if len(sys.argv) > 1 else f"{R}/out2/results.jsonl")
    bad, med = judge(new, rows(f"{R}/out/results.jsonl"))
    print("arm  decode_s  blend_s  wall_s  callback_s  load1  clips")
    for arm in TWIN:
        if arm in med:
            m = med[arm]
            print(f"{arm:3}  {m['decode']:8.3f}  {m['blend']:7.3f}  {m['wall']:6.2f}  {m['feed']:10.3f}  {m['load']:5.1f}  {m['n']}")
    if bad:
        print("ROWS DO NOT COUNT:\n  " + "\n  ".join(bad))
        print("FIRST: t1657 callback job: rows do not count (" + bad[0] + ")")
        sys.exit(1)
    lines = [verdict("the tree's trim", med, "T7", "S7"), verdict("the server's band hold", med, "S9", "S7")]
    print("\n".join(lines))
    cells = "; ".join(f"{a} decode {med[a]['decode']:.2f} blend {med[a]['blend']:.2f} load {med[a]['load']:.0f}" for a in TWIN)
    print(f"FIRST: t1657 callback job ({BOX}, medians of 3 clips, s): {cells}. {lines[0]}. {lines[1]}.")
