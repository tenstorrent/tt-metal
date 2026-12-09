#!/usr/bin/env python3
"""t1609: tables from the replay's JSON files (no torch, no device).

  table1609.py [--out DIR]     writes halves-table.md beside this script from DIR/halves-bNN.json (DIR default: ./out)
  table1609.py --curve FILE    also puts the authors' bf16 curve beside the device's in FILE
                               (task 1577's blocks-table.md), between two marker lines, before its verdict
"""
import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(HERE, "out"))
ap.add_argument("--curve")
ap.add_argument("--dev-rows", default=os.path.join(HERE, "..", "t1577", "blocks-rows.json"))
ap.add_argument("--reading", default=os.path.join(HERE, "reading.md"))
a = ap.parse_args()


def pct(v, digits=2):
    if v is None:
        return "-"
    v *= 100
    return f"{v:.{digits}f}" if v >= 0.1 else f"{v:.3f}" if v >= 0.001 else f"{v:.1e}"


def num(v, f="{:.2f}"):
    return "-" if v is None else f.format(v)


def jload(name):
    p = os.path.join(a.out, name)
    return json.load(open(p)) if os.path.exists(p) else None


HALF = (("attn", "attention"), ("ff", "feed-forward"), ("block", "whole block"))
blocks = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.out, "halves-b??.json")))]
fwd32, fwd16, curve = jload("fwd32.json"), jload("fwd16.json"), jload("curve-rows.json")

L = ["# Task 1609: HyperFlow Flash forward 0, the device's own error per half against the error it is given", ""]
L += ["Seed 42, 4 s hedgehog ex4, forward 0. Device tensors: task 1577's dump (arm flashorefp, blx04 job 350). "
      "CPU side: the authors' code in float32 and in bf16 (torch 2.14.0+cpu), run on f201's host CPUs. No device job.",
      "",
      "For each half, on the device's own input of that half (attention half: the device's block input; "
      "feed-forward half: the device's attention-half output), the authors' half was run in float32 and in bf16:", "",
      "- **given**: the error of the half's input, device against the float32 run, relative to the float32 run.",
      "- **total**: the error of the device's output of the half against the float32 run's.",
      "- **own (device)**: device output against the authors' float32 half on the same input: what the device adds.",
      "- **own (bf16)**: the authors' bf16 half against their float32 half on the same input: what plain bf16 adds.",
      "- **given, after**: the float32 half on the device's input against the float32 run: the given error after the "
      "half; **gain** = that error divided by the given error, both as absolute sizes (1.00: passed on unchanged).",
      "- **own share**: own (device) squared over total squared; the rest is the given error after the half and the "
      "cross term (cos: the cosine between the own and the given error; 0 means they add in squares).",
      "- **own, % of update**: own error beside the size of the half's float32 update on that input.",
      "", "All errors are relative L2 in % of the float32 run's output of that half, summed over the rows of the group.",
      ""]
checks = []
if fwd32:
    checks.append(f"float32 forward run again on f201 against task 1577's float32 forward of blx04: velocity "
                  f"{pct(fwd32.get('v_vs_same_run_on_blx04'))} %, audio {pct(fwd32.get('va_vs_same_run_on_blx04'))} % off")
for b in blocks:
    c = b.get("selfcheck_f32_on_cpu_input") or {}
    checks.append(f"device block {b['device_block']}: the float32 halves on the float32 run's own inputs give its "
                  f"outputs to {pct(c.get('attn'))} % (attention) and {pct(c.get('ff'))} % (feed-forward)")
if fwd16:
    checks.append(f"bf16 forward on f201: velocity {pct(fwd16.get('v_vs_f32'))} % off the float32 run "
                  f"(task 1517's bf16 run of blx04: {pct(fwd16.get('t1517_v_vs_f32'))} %; the two bf16 runs differ by "
                  f"{pct(fwd16.get('v_vs_same_run_on_blx04'))} %)")
if checks:
    L += ["Checks:", ""] + [f"- {c}" for c in checks] + [""]

groups = [g for g in ("video", "audio", "text", "all") if blocks and g in blocks[0].get("attn", {})]
for g in groups:
    L += [f"## {g.capitalize()} rows" + (f" ({blocks[0]['attn'][g]['rows']})" if blocks else ""), "",
          "| device block (authors') | half | given % | total % | own (device) % | own (bf16) % | device ÷ bf16 | "
          "given, after % | gain | own share % | cos | own, % of update: device | bf16 | device vs bf16 % |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in blocks:
        for key, name in HALF:
            m = (b.get(key) or {}).get(g)
            if not m:
                continue
            share = None if not m["total"] else (m["own_dev"] / m["total"]) ** 2
            L.append(f"| {b['device_block']} ({b['authors_block']}) | {name} | {pct(m['in_err'])} | {pct(m['total'])} | "
                     f"{pct(m['own_dev'])} | {pct(m['own_bf16'])} | {num(m['own_over_bf16'])} | {pct(m['given_after'])} | "
                     f"{num(m['gain'])} | {pct(share, 1)} | {num(m['cos_own_given'], '{:+.2f}')} | "
                     f"{pct(m['own_dev_upd'])} | {pct(m['own_bf16_upd'])} | {pct(m['dev_vs_bf16'])} |")
    L.append("")
if os.path.exists(a.reading):
    L += [open(a.reading).read().rstrip(), ""]
with open(os.path.join(HERE, "halves-table.md.tmp"), "w") as f:
    f.write("\n".join(L) + "\n")
os.replace(os.path.join(HERE, "halves-table.md.tmp"), os.path.join(HERE, "halves-table.md"))
print(f"halves-table.md: {len(blocks)} blocks, groups {groups}")

if a.curve and curve:
    dev = {r["dev_block"]: r for r in json.load(open(a.dev_rows))["rows"] if r["kind"] == "out"}
    devv = [r for r in json.load(open(a.dev_rows))["rows"] if r["kind"] in ("v", "va")]
    B, E = "<!-- t1609 bf16 curve: begin -->", "<!-- t1609 bf16 curve: end -->"
    S = [B, "## The authors' bf16 forward 0 beside the device (task 1609)", "",
         "Same forward, same inputs, the authors' code in bf16 on host CPUs (f201, torch 2.14.0+cpu), a dump per block; "
         "each against the float32 run, like the device rows above. The per-block bf16 dump is on f201: "
         f"`{(curve.get('dump') or {}).get('bf16')}` ({(curve.get('dump') or {}).get('files')} block files).", "",
         "| device block (authors') | device video relL2 | bf16 video relL2 | device ÷ bf16 | device audio relL2 | "
         "bf16 audio relL2 | device all relL2 | bf16 all relL2 |", "|---|---|---|---|---|---|---|---|"]
    g = lambda r, k: (r.get(k) or {}).get("rel") if isinstance(r.get(k), dict) else (r.get(k) or [None])[0]  # noqa: E731
    for r in curve["rows"]:
        i = r["device_block"]
        if i is None:
            continue
        d = dev.get(i, {})
        dv, bv = g(d, "video"), g(r, "video")
        S.append(f"| {i} ({r['authors_block']}) | {num(dv, '{:.5f}')} | {num(bv, '{:.5f}')} | "
                 f"{num(dv / bv if dv and bv else None)} | {num(g(d, 'audio'), '{:.5f}')} | {num(g(r, 'audio'), '{:.5f}')} | "
                 f"{num(g(d, 'all'), '{:.5f}')} | {num(g(r, 'all'), '{:.5f}')} |")
    fin = curve.get("fwd16") or {}
    dvv = next((g(r, "video") for r in devv if r["kind"] == "v"), None)
    dva = next((g(r, "audio") for r in devv if r["kind"] == "va"), None)
    S += ["", f"Final output against the float32 run: velocity: device {num(dvv, '{:.5f}')} (video rows), the bf16 run "
          f"{num(fin.get('v_vs_f32'), '{:.5f}')} (whole tensor; task 1517's bf16 run of blx04: "
          f"{num(fin.get('t1517_v_vs_f32'), '{:.5f}')}); audio: device {num(dva, '{:.5f}')}, the bf16 run "
          f"{num(fin.get('va_vs_f32'), '{:.5f}')}.", E, ""]
    text = open(a.curve).read()
    if B in text and E in text:
        text = text[:text.index(B)] + text[text.index(E) + len(E):].lstrip("\n")
    at = text.index("## Verdict") if "## Verdict" in text else len(text)
    text = text[:at] + "\n".join(S) + "\n" + text[at:]
    with open(a.curve + ".tmp", "w") as f:
        f.write(text)
    os.replace(a.curve + ".tmp", a.curve)
    print(f"curve: {len(curve['rows'])} rows put in {a.curve}")
