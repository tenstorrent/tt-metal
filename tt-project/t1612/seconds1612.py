#!/usr/bin/env python3
"""Task 1612: the seconds rows of the batch on tree a29b7b89691c, each clip's wall time in parts that sum to it.

  seconds1612.py [out.json]   reads the three results.jsonl of the two chains, prints one line per arm

Parts as in bin/fasth3_ab.py split(): a stage's set-up is its first step's end minus one steady forward (the median
of its later ones). Stages: arm l = 2 low-res forwards, then the rest; arm a (Sol) = 3 dense, then 5 sparse; else one.
Warm-up clips (each arm's first clip in a process) are left out. `other` is the residue: call_s minus every part."""
import json
import statistics
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data")
SETS = [("hf8 yyz2-d30u08", D / "t1612-d30/out/t1612-hf"), ("flash yyz2-d30u08", D / "t1612-d30/out/t1612-flash"),
        ("flash yyz2-c21u08", D / "t1612/out/t1612-flash")]
ARM = {"s": "default", "l": "low-res first 2", "a": "Sol last 5", "d": "decoder fidelity off", "r": "padded to 76800"}


def split(r):
    m, st = r["marks"], r["step_t"]
    n = len(st)
    stages = {"l": [2, n - 2], "a": [3, n - 3]}.get(r["arm"], [n])
    setup, fw, a, prev = [], [], 0, m["denoising:start"]
    for k in stages:
        later = [st[i] - st[i - 1] for i in range(a + 1, a + k)]
        setup.append(st[a] - prev - statistics.median(later))
        fw.append(statistics.median(later))
        prev, a = st[a + k - 1], a + k
    p = {"text encode": m["encoder:end"] - m["encoder:start"], "set-up": sum(setup),
         "forwards": st[-1] - m["denoising:start"] - sum(setup), "denoise other": m["denoising:end"] - st[-1],
         "audio": m["audio:end"] - m["audio:start"], "decode": m["vae:end"] - m["vae:start"]}
    p["other"] = r["call_s"] - sum(p.values())
    p.update({"clip": r["call_s"], "decode device": r["decode_device_s"], "decode joining": r["decode_blend_s"],
              "load1": r["host"]["load1"], "setup_by_stage": setup, "forward_by_stage": fw, "stages": stages})
    return p


def main():
    out = {}
    for name, folder in SETS:
        rows = [json.loads(line) for line in open(folder / "results.jsonl") if line.strip()]
        groups = {}
        for r in rows:
            if not r["warm_up_clip"]:
                kind = "text" if r["start_picture"] is None else "start picture"
                groups.setdefault((kind, r["arm"], r["bucket"]), []).append((r, split(r)))
        for (kind, arm, bucket), rs in groups.items():
            mean = lambda k: statistics.mean(p[k] for _, p in rs)
            parts = ["text encode", "set-up", "forwards", "denoise other", "audio", "decode", "other"]
            row = {k: round(mean(k), 3) for k in parts + ["clip", "decode device", "decode joining"]}
            row.update(seeds=[r["seed"] for r, _ in rs], clip_by_seed=[round(p["clip"], 2) for _, p in rs],
                       load1=[round(p["load1"], 1) for _, p in rs], length=bucket, jobs=sorted({r["job"] for r, _ in rs}),
                       stages=rs[0][1]["stages"],
                       forward_s=[round(statistics.mean(p["forward_by_stage"][i] for _, p in rs), 3) for i in range(len(rs[0][1]["stages"]))],
                       setup_s=[round(statistics.mean(p["setup_by_stage"][i] for _, p in rs), 3) for i in range(len(rs[0][1]["stages"]))],
                       noise=[r["noise_sha256"]["video"][:8] for r, _ in rs], frames_sha=[r["frames_sha256"][:12] for r, _ in rs])
            # per-forward x forwards + stages against the whole clip: what the medians leave over
            row["model_s"] = round(sum(n * f for n, f in zip(row["stages"], row["forward_s"])) + sum(row["setup_s"])
                                   + sum(row[k] for k in parts if k not in ("set-up", "forwards", "other")), 3)
            row["residue_s"] = round(row["clip"] - row["model_s"], 3)
            out["%s | %s | %s | %d" % (name, kind, ARM[arm], bucket)] = row
            print("%-18s %-13s %-20s %5d seeds %s clip %.2f (%s) load %s = enc %.2f + set-up %s + %s + den-other %.2f + audio %.2f"
                  " + decode %.2f (device %.2f, joining %.2f) + other %.2f; residue %.3f" % (
                      name, kind, ARM[arm], bucket, row["seeds"], row["clip"], " / ".join("%.2f" % c for c in row["clip_by_seed"]),
                      "-".join("%.0f" % x for x in (min(row["load1"]), max(row["load1"]))), row["text encode"],
                      "+".join("%.2f" % s for s in row["setup_s"]),
                      " + ".join("%d x %.2f" % (n, f) for n, f in zip(row["stages"], row["forward_s"])), row["denoise other"],
                      row["audio"], row["decode"], row["decode device"], row["decode joining"], row["other"], row["residue_s"]))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
