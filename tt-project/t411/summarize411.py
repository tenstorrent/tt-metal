"""Summarize numerics411.json: which arm is closer to the float64 reference, per layer and per step."""

import json
import sys

d = json.load(open(sys.argv[1]))
rows = d["rows"]
arms = ("host", "dev", "dev_wlsb", "dev_trunc", "dev_noisy")
blocks = [r for r in rows if r["layer"] < 50]
final = [r for r in rows if r["layer"] == 50]

print("temb max abs err vs f64 per step:", json.dumps(d["temb_err"]))
for label, sel in (("blocks 0-49", blocks), ("final layer", final)):
    print(f"\n{label}: {len(sel)} (layer, step) pairs")
    print(f"{'arm':10s} {'mean rms':>10s} {'mean rel_rms':>12s} {'worst max':>10s} {'>1 ulp':>8s}")
    for a in arms:
        n = len(sel)
        print(
            f"{a:10s} {sum(r[a]['rms'] for r in sel)/n:10.3e} {sum(r[a]['rel_rms'] for r in sel)/n:12.3e} "
            f"{max(r[a]['max'] for r in sel):10.3e} {sum(r[a]['gt_1ulp'] for r in sel)/n:8.4f}"
        )
    wins = sum(r["host"]["rms"] < r["dev"]["rms"] for r in sel)
    print(f"host rms < dev rms in {wins}/{len(sel)} pairs")
    print(
        f"elements: host!=dev {sum(r['host_ne_dev_frac'] for r in sel)/len(sel):.3f}, "
        f"host closer {sum(r['host_closer_frac'] for r in sel)/len(sel):.3f}, "
        f"dev closer {sum(r['dev_closer_frac'] for r in sel)/len(sel):.3f}"
    )
    ratio = [r["dev"]["rms"] / r["host"]["rms"] for r in sel]
    print(f"dev/host rms ratio: min {min(ratio):.2f} mean {sum(ratio)/len(ratio):.2f} max {max(ratio):.2f}")

print("\nper step (blocks): mean rms host / dev, host wins")
for s in sorted({r["step"] for r in blocks}):
    sel = [r for r in blocks if r["step"] == s]
    print(
        f"step {s}: {sum(r['host']['rms'] for r in sel)/len(sel):.3e} / {sum(r['dev']['rms'] for r in sel)/len(sel):.3e}"
        f"  {sum(r['host']['rms'] < r['dev']['rms'] for r in sel)}/{len(sel)}"
    )

names = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")
print("\nper param (blocks): mean rms host / dev")
for p, n in enumerate(names):
    h = sum(r["host_per_param"][p] for r in blocks) / len(blocks)
    v = sum(r["dev_per_param"][p] for r in blocks) / len(blocks)
    print(f"{n:10s} {h:.3e} / {v:.3e}")

print("\nper layer (mean over steps): rms host / dev")
for layer in range(51):
    sel = [r for r in rows if r["layer"] == layer]
    print(
        f"L{layer:02d} {sum(r['host']['rms'] for r in sel)/len(sel):.3e} / {sum(r['dev']['rms'] for r in sel)/len(sel):.3e}"
        f"  max {max(r['host']['max'] for r in sel):.3e} / {max(r['dev']['max'] for r in sel):.3e}"
    )
