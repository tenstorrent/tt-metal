# Task 1965 gate on job a2 (the A/B on the exact land head) against job a1 (the land head less a docstring):
# every clip of a2 has the bytes of a1's clip at the same place, every `on` clip was stepped on the device, and the
# denoise section of the timed clips is at least 0.1 s shorter with the switch on. Prints one GATE line; exit 0 = pass.
#   python3 gate1965.py <out/a1-1> <out/a2-N>
import json
import sys
from pathlib import Path


def clips(folder):
    rows = [json.loads(line) for line in (Path(folder) / "rows.jsonl").read_text().splitlines()]
    return [r for r in rows if r.get("row") == "clip"]


def mean(values):
    return sum(values) / len(values)


def main(a1, a2):
    one, two = clips(a1), clips(a2)
    key = lambda r: (r["arm"], r["round"], r["kind"], r["seed"], r["n"])
    ref = {key(r): (r["sha"], r["audio_sha"]) for r in one}
    same = [ref.get(key(r)) == (r["sha"], r["audio_sha"]) for r in two]
    on = [r for r in two if r["arm"] == "on"]
    stepped = [any("stepped on the device" in line for line in r["log"]) for r in on]
    off_host = [not any("stepped on the device" in line for line in r["log"]) for r in two if r["arm"] == "off"]
    timed = {arm: [r for r in two if r["arm"] == arm and r["kind"] == "timed"] for arm in ("off", "on")}
    out = {"clips": [len(one), len(two)], "same_bytes": sum(same), "on_stepped": sum(stepped), "on_clips": len(on)}
    for arm, rows in timed.items():
        out[arm] = {
            "n": len(rows),
            "denoise_s": round(mean([r["sections_s"]["denoising"] for r in rows]), 3),
            "sections_sum_s": round(mean([sum(r["sections_s"].values()) for r in rows]), 3),
            "load1": [min(r["load1"] for r in rows), max(r["load1"] for r in rows)],
            "aiclk": sorted({c for r in rows for c in r["aiclk"]}),
        }
    out["saved_s"] = round(out["off"]["denoise_s"] - out["on"]["denoise_s"], 3)
    done = (Path(a2) / "done").exists()
    ok = (
        done
        and len(two) == len(one)
        and all(same)
        and all(stepped)
        and all(off_host)
        and out["off"]["n"] == out["on"]["n"] == 6
        and out["saved_s"] >= 0.1
    )
    out["done"], out["pass"] = done, ok
    print("GATE " + json.dumps(out))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
