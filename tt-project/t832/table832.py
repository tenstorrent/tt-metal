# t832: the report table from rows832.py's --json file: one line per arm, reconciled.
# Usage: table832.py <rows.json>
#   whole clip = start + n_low x low step + switch + n_full x full step + rest + residue,
#   rest = encoder + audio + VAE + tail + gaps between stages; every figure is the median of the timed gens of seed 0.
import json
import sys

NAME = {"eros": "10Eros-Max", "base": "standard H3", "hyperflow": "HyperFlow", "lightx2v": "LightX2V"}
print("| model | clip | attention | forwards | arm | whole clip s | saved s | start | low steps | switch | full steps | rest (VAE) | residue | other seed s | job, node |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in json.load(open(sys.argv[1])):
    rest = r["encoder"] + r["audio"] + r["vae"] + r["tail"] + r["gaps"]
    parts = r["start"] + r["n_low"] * r["low_step"] + r["switch"] + r["n_full"] * r["full_step"] + rest
    arm = f"first {r['k']} at {r['scale']}" if r["k"] else "default"
    low = f"{int(r['n_low'])} x {r['low_step']:.3f}" if r["k"] else "-"
    others = ", ".join(f"{v:.2f}" for v in r["other_seed_walls"].values()) or "-"
    print(
        f"| {NAME.get(r['model'], r['model'])} | {'10 s' if r['frames'] == 243 else '6 s'} | {'Sol' if r['env'].get('H3_SOL_ATTN') == '1' else 'dense'}"
        f" | {r['forwards']} | {arm} | {r['wall']:.2f} | {-r['d_wall']:.2f} |" if "d_wall" in r else
        f"| {NAME.get(r['model'], r['model'])} | {'10 s' if r['frames'] == 243 else '6 s'} | {'Sol' if r['env'].get('H3_SOL_ATTN') == '1' else 'dense'}"
        f" | {r['forwards']} | {arm} | {r['wall']:.2f} | - |",
        f"{r['start']:.2f} | {low} | {r['switch']:.2f} | {int(r['n_full'])} x {r['full_step']:.3f} | {rest:.2f} ({r['vae']:.2f})"
        f" | {r['wall'] - parts:+.3f} | {others} | {r['job']}, {r['host']} |",
    )
