"""Task 1874: fp32 CPU oracle of the ring attention op on selected Q rows against all valid K/V rows, and the rows.

Reads a job's ctl folder (ctl1874.py: q.pt k.pt v.pt as passed to the op, <control>.pt, ctl.json) and writes
rows.json and rows.txt to --out: per control and row group the error against the oracle (same inputs), against the
original call, and against the authors' attention result before to_out (task 1843's dumps: their own inputs).
"""

import argparse
import json
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("ctl")
ap.add_argument("--out", required=True)
ap.add_argument("--auth", default="/mnt/raid/smarton/fasth3-t1843")
ap.add_argument("--video-step", type=int, default=16)
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)

ctl, out = Path(a.ctl), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
facts = json.loads((ctl / "ctl.json").read_text())
R = facts["rows"]
SEQ, L, AU = R["seq"], R["condition"], R["audio"]
H = facts["heads"]["per_device"] * facts["heads"]["tp_devices"]
SCALE = facts["scale_used"]
GROUPS = {"condition": (0, L), "audio": (L, L + AU), "video": (L + AU, SEQ)}


def load(path):
    t = torch.load(path, map_location="cpu")
    return t.reshape(-1, t.shape[-1])


def stats(x, o):
    x, o = x.double(), o.double()
    d = x - o
    xm, om = x - x.mean(), o - o.mean()
    return {
        "rel_l2_pct": round(100 * float(d.norm() / o.norm()), 4),
        "max_abs": round(float(d.abs().max()), 5),
        "pcc": round(float((xm * om).sum() / (xm.norm() * om.norm())), 7),
    }


def by_group(x, o):
    return {g: stats(x[s:e], o[s:e]) for g, (s, e) in GROUPS.items()}


# selected rows: every condition and audio row, every --video-step-th video row and the last one
pick = {
    "condition": torch.arange(0, L),
    "audio": torch.arange(L, L + AU),
    "video": torch.unique(torch.cat([torch.arange(L + AU, SEQ, a.video_step), torch.tensor([SEQ - 1])])),
}
sel = torch.cat(list(pick.values()))
span, n = {}, 0
for g, idx in pick.items():
    span[g] = (n, n + len(idx))
    n += len(idx)

q, k, v = (load(ctl / f"{name}.pt").float() for name in "qkv")
D = q.shape[1] // H
oracle = torch.empty(len(sel), H * D)
own = []  # the fp32 oracle against the same sum in float64, on the condition rows
for h in range(H):
    c = slice(h * D, (h + 1) * D)
    oracle[:, c] = torch.softmax((q[sel, c] @ k[:, c].T) * SCALE, dim=-1) @ v[:, c]
    if h % 8 == 0:
        rows = pick["condition"]
        exact = torch.softmax((q[rows, c].double() @ k[:, c].double().T) * SCALE, dim=-1) @ v[:, c].double()
        own.append(float((oracle[: len(rows), c].double() - exact).norm() / exact.norm()))

auth = {}
for side in ("bf16", "fp32"):
    folder = Path(a.auth) / f"b0steps-{side}"
    if (folder / "sdpa.pt").exists():
        t = load(folder / "sdpa.pt")
        if t.shape == (SEQ, H * D):  # another layout: no row against the authors rather than a wrong one
            auth[side] = t.float()
res = {
    "ctl": str(ctl),
    "libs": facts.get("libs"),
    "rows": R,
    "heads": H,
    "scale": SCALE,
    "selected": {g: len(idx) for g, idx in pick.items()},
    "oracle_fp32_vs_float64_rel_l2_pct_max": round(100 * max(own), 6),
    "controls": [],
}
if "bf16" in auth and (Path(a.auth) / "b0steps-bf16/v.pt").exists():
    # same layout check: our V against the authors' bf16 V (task 1843's to_v row says about 0.8 % on video)
    t = load(Path(a.auth) / "b0steps-bf16/v.pt")
    if t.shape == v.shape:
        res["v_vs_authors_bf16"] = by_group(v, t.float())
if len(auth) == 2:
    res["authors_bf16_vs_fp32"] = by_group(auth["bf16"], auth["fp32"])
del q, k

orig = load(ctl / "orig.pt").float() if (ctl / "orig.pt").exists() else None
for rec in facts["controls"]:
    name, path = rec["name"], ctl / f"{rec['name']}.pt"
    row = {
        "name": name,
        "program_config": rec["program_config"],
        "compute_kernel_config": rec["compute_kernel_config"],
        "error": (rec.get("error") or "")[:400] or None,
        "skipped": rec.get("skipped"),
        "sha256": [r["sha256"] for r in rec["runs"]],
        "repeat_bit_equal": [r.get("bit_equal_to_run_1") for r in rec["runs"][1:]],
        "new_program_on_run": [r["cache_entries"][1] - r["cache_entries"][0] for r in rec["runs"]],
    }
    if path.exists():
        t = load(path).float()
        row["non_finite"] = int((~torch.isfinite(t)).sum())
        row["vs_oracle"] = {g: stats(t[pick[g]], oracle[span[g][0] : span[g][1]]) for g in pick}
        if orig is not None:
            row["bit_equal_to_orig"] = bool(torch.equal(t, orig))
            row["vs_orig"] = by_group(t, orig)
        for side, ref in auth.items():
            row[f"vs_authors_{side}"] = by_group(t, ref)
    res["controls"].append(row)
(out / "rows.json").write_text(json.dumps(res, indent=1))

lines = [
    f"Ring attention op, dense Flash block 0, forward 1 (text, seed 42): controls on the same Q/K/V ({ctl})",
    f"oracle: fp32 CPU softmax(Q K^T * {SCALE:.6f}) V per head over all {SEQ} K rows; selected Q rows: {res['selected']}; "
    f"fp32 oracle against float64: at most {res['oracle_fp32_vs_float64_rel_l2_pct_max']} %",
    "cells: rel L2 % / max abs / PCC against the oracle; then rel L2 % against the original call and against the "
    "authors' result before to_out (their own inputs), as condition, audio, video",
    "",
    f"{'control':24} | {'condition':28} | {'audio':28} | {'video':28} | nonfin | repeat | vs orig c,a,v      | "
    f"vs authors bf16 c,a,v | vs authors fp32 c,a,v",
]
for row in res["controls"]:
    if "vs_oracle" not in row:
        lines.append(f"{row['name']:24} | no result: {row['skipped'] or (row['error'] or '')[:220]!r}")
        continue
    cells = [
        f"{s['rel_l2_pct']:7.3f} / {s['max_abs']:7.4f} / {s['pcc']:.6f}" for s in (row["vs_oracle"][g] for g in pick)
    ]

    def three(key):
        return ", ".join(f"{row[key][g]['rel_l2_pct']:.3f}" for g in GROUPS) if key in row else "-"

    repeat = "equal" if row["repeat_bit_equal"] == [True] else str(row["repeat_bit_equal"])
    lines.append(
        f"{row['name']:24} | {cells[0]:28} | {cells[1]:28} | {cells[2]:28} | {row['non_finite']:6} | {repeat:6} | "
        f"{three('vs_orig'):18} | {three('vs_authors_bf16'):21} | {three('vs_authors_fp32')}"
    )
if "authors_bf16_vs_fp32" in res:
    lines.append("")
    lines.append(
        "authors' bf16 against authors' fp32 (their own inputs), rel L2 % c,a,v: "
        + ", ".join(f"{res['authors_bf16_vs_fp32'][g]['rel_l2_pct']:.3f}" for g in GROUPS)
    )
if "v_vs_authors_bf16" in res:
    lines.append(
        "layout check, our V against the authors' bf16 V, rel L2 % c,a,v: "
        + ", ".join(f"{res['v_vs_authors_bf16'][g]['rel_l2_pct']:.3f}" for g in GROUPS)
    )
(out / "rows.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
