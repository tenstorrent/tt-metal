#!/usr/bin/env python3
"""t857: the spec's stop condition on one batched job's out folder, model-free.

  gate857.py <out dir> [<table.json>]
Prints the arm table and exits 0 when every arm ran with the switches it names and each stage gains at least 38 ms
a steady step (mean over the warm clips; a cold clip is each arm's first of the process and is not timed).
Exit 1: a check failed (the line starting FAIL says which). Stage order as measured here: off -> mid is LoFi alone
(stage 2 of #769), mid -> default is the balanced pins on top (stage 1).
"""
import glob
import json
import sys

MIN_GAIN_MS = 38.0
EXPECT = {  # arm -> (pins are balanced, fidelity of FF up and to_qkv)
    "default": (True, "MathFidelity.LoFi"),
    "mid": (False, "MathFidelity.LoFi"),
    "off": (False, "MathFidelity.HiFi2"),
}


def main(out, table_path=None):
    fails, table = [], {}
    for arm, (balanced, fid) in EXPECT.items():
        try:
            rec = json.load(open(f"{out}/arm_{arm}.json"))
        except OSError as e:
            fails.append(f"{arm}: no arm record ({e})")
            continue
        if rec.get("distinct") != 1:
            fails.append(f"{arm}: switches changed inside the arm (distinct {rec.get('distinct')})")
        for when in ("first", "mid", "last"):
            s = rec.get(when) or {}
            pins = [s.get("ff1_pins"), s.get("qkv_pins")]
            is_bal = all(isinstance(p, dict) for p in pins)
            is_table = all(p == "table" for p in pins)
            if (balanced and not is_bal) or (not balanced and not is_table):
                fails.append(f"{arm}/{when}: pins {pins}")
            if s.get("ff_up_fidelity") != fid or s.get("qkv_fidelity") != fid:
                fails.append(f"{arm}/{when}: fidelity {s.get('ff_up_fidelity')} / {s.get('qkv_fidelity')}, want {fid}")
        clips = []
        for f in sorted(glob.glob(f"{out}/gen_{arm}_*.json")):
            g = json.load(open(f))
            if g.get("cold"):
                continue
            st = g["steps"]
            sec = g["sections"]
            steady = 1000.0 * sum(st[1:]) / len(st[1:])
            clips.append(
                {
                    "seed": g["seed"],
                    "steady_ms": round(steady, 1),
                    "first_s": st[0],
                    "setup_s": round(st[0] - steady / 1000.0, 3),
                    "denoise_s": sec["denoising"],
                    "steps_sum_s": round(sum(st), 3),
                    "encoder_s": sec["encoder"],
                    "audio_s": sec["audio"],
                    "vae_s": sec["vae"],
                    "wall_s": g["wall_s"],
                    "residue_s": round(g["wall_s"] - sum(sec.values()), 3),
                    "load1": g.get("load1"),
                    "mem_avail_gb": g.get("mem_avail_gb"),
                }
            )
        if len(clips) < 2:
            fails.append(f"{arm}: {len(clips)} warm clips, want 2")
        mean = sum(c["steady_ms"] for c in clips) / len(clips) if clips else None
        table[arm] = {"steady_ms_mean": round(mean, 1) if mean else None, "clips": clips}
        print(arm, "steady ms/step", table[arm]["steady_ms_mean"], json.dumps(clips))
    m = {a: table.get(a, {}).get("steady_ms_mean") for a in EXPECT}
    gains = {}
    if all(m.values()):
        gains = {
            "lofi_off_to_mid_ms": round(m["off"] - m["mid"], 1),
            "pins_mid_to_default_ms": round(m["mid"] - m["default"], 1),
            "both_ms": round(m["off"] - m["default"], 1),
        }
        for k in ("lofi_off_to_mid_ms", "pins_mid_to_default_ms"):
            if gains[k] < MIN_GAIN_MS:
                fails.append(f"gain {k} {gains[k]} under {MIN_GAIN_MS}")
    else:
        fails.append("an arm has no warm clips")
    print("gains", json.dumps(gains))
    if table_path:
        json.dump({"out": out, "arms": table, "gains": gains, "fails": fails}, open(table_path, "w"), indent=1)
    for f in fails:
        print("FAIL", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
