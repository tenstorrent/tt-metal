"""Task 1190: apply RULE.txt to left.json and print the tables of BLOCKS-2.txt. Reads json only (no torch).

  python3 -I read1190.py [--left F] [--force F] [--extras F] [--rule F] [--out F]

Blocks are 0-based in the files and 1-based in the text (block n = k + 1). The margin and the order of the steps
are RULE.txt's; nothing here changes a verdict from a listed-only figure."""
import argparse
import datetime
import hashlib
import json
import sys
import zoneinfo
from pathlib import Path

W = "/home/smarton/fasth3/data/t1190"
P = "/home/smarton/fasth3/private/lightx2v-text-fwd1"
ap = argparse.ArgumentParser()
ap.add_argument("--left", default=f"{W}/cpu-left/left.json")
ap.add_argument("--force", default="/home/smarton/fasth3/data/t1161/cpu-force/force.json")
ap.add_argument("--extras", default=f"{W}/cpu-left/extras.json")
ap.add_argument("--rule", default=f"{P}/blocks-left/RULE.txt")
ap.add_argument("--out", default="")
a = ap.parse_args()

RATIO, FLOOR = 2.0, 0.005          # RULE.txt, MARGIN
KINDS = ("video", "audio", "text")
OPS = (("norm1", "norm1"), ("attention", "attention"), ("norm2", "norm2"), ("ff", "feed-forward"))
STEP2 = (0, 36, 48, 49)            # RULE.txt step 2: block 1 and blocks 37, 49, 50

left = json.loads(Path(a.left).read_text())
force = json.loads(Path(a.force).read_text())
extras = json.loads(Path(a.extras).read_text()) if Path(a.extras).exists() else None
rule_sha = hashlib.sha256(Path(a.rule).read_bytes()).hexdigest()
nb = 50
lines = []


def out(s=""):
    lines.append(s)


def above(d, av):
    return d > RATIO * av and d > FLOOR


def ratio(d, av):
    if d != d or av != av:
        return float("nan")
    return d / av if av > 0 else float("inf")


def judged(k, kind):
    return not (k == nb - 1 and kind == "text")


def f4(v):
    return f"{v:6.4f}"


def f2(v):
    return f"{v:5.2f}" if v < 99.995 else f"{v:5.0f}"


def verdict(k, quad):
    """(text, list of kinds above the margin among the judged ones, list of unjudged kinds that would be above)."""
    up = [kind for kind in KINDS if judged(k, kind) and above(quad["D"][kind]["rel"], quad["A"][kind]["rel"])]
    listed = [kind for kind in KINDS if not judged(k, kind) and above(quad["D"][kind]["rel"], quad["A"][kind]["rel"])]
    text = "at level" if not up else "ABOVE: " + ", ".join(up)
    none = [kind for kind in KINDS if judged(k, kind) and (quad["D"][kind]["rel"] != quad["D"][kind]["rel"]
                                                             or quad["A"][kind]["rel"] != quad["A"][kind]["rel"])]
    if none:
        text += f" (NO NUMBER: {', '.join(none)}; not judged)"
    if listed:
        text += f" (not judged: {', '.join(listed)} would be above)"
    return text, up, listed


now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles"))
blocks = sorted(left["blocks"], key=lambda r: r["block"])
done = len(blocks)
complete = bool(left.get("complete")) and done == nb

out("Base H3 + LightX2V, forward 1: each device block against the authors' block, given the device's time embedding")
out(f"(task #1190, tables written {now:%H:%M} PST {now:%m-%d}; CPU only, from the rows task #1161 saved; no device job)")
if not complete:
    out(f"*** PARTIAL: {done} of {nb} blocks in left.json; no verdict below is final ***")
out()
out("What is compared")
out("  device   blx04 job 274 (task #1161): ltx-rt 3159993419c8, text clip c4, seed 42, 448x256, 124 frames, the authors'")
out("           prompt embeddings fed in, bfloat16, full attention, HiFi4 matmuls; its rows before and after each of")
out("           the 50 blocks, and after norm1, attention and norm2 for blocks 1, 2, 13, 25, 37, 49, 50.")
out("  authors  the authors' block (diffusers MiniMaxH3TransformerBlock) on CPU, the adapter merged and rounded as the")
out("           port does it, so both sides hold the same weights. Every block is given the device's own input rows")
out("           of that block and the device's time embedding (job 301's readback of the device embedder at t = 0).")
out("  D        the device's block against the authors' block in fp32: rms of the difference over the rms of the")
out("           authors' block's change of the rows.")
out("  A        the authors' block in bf16 (torch CPU bfloat16; time embedding and RoPE table fp32, as the authors'")
out("           bf16 pipeline keeps them) against the same fp32 block, same rows, same time embedding.")
out(f"  rule     {a.rule}")
out(f"           sha256 {rule_sha}; written before the run.")
out(f"           at the authors' level: D <= {RATIO:.1f} x A, or D <= {FLOOR}. Above the margin: D > {RATIO:.1f} x A and D > {FLOOR}.")
out("           Block 50's text rows are listed, not judged.")
out(f"  source   {a.left}")
out()

out("Controls")
t = left.get("temb")
if t:
    out(f"  the device's time embedding against the authors': rel {f4(t['rel'])}, gain {f4(t['gain'])} (rms {t['rms_dev']:.6f} "
        f"against {t['rms_auth']:.6f}); the authors' is {t['dtype_auth']}.")
w = left.get("block0_weights_bf16_exact")
if w:
    out(f"  block 1's weights in the fp32 arm are bf16 values: {'yes, all' if w['all'] else 'NO: ' + ', '.join(w['not'][:6])} "
        "(so A is arithmetic alone, not weight rounding).")
x_ok = all(r["x_bf16_exact"] and r["o_dev_bf16_exact"] for r in blocks)
out(f"  the device's rows are bf16 values in every block read: {'yes' if x_ok else 'NO'}.")
i = left.get("input")
if i:
    out("  the device's rows entering block 1 against this code's own: " + ", ".join(
        f"{kind} rel {f4(i[kind]['rel'])}" for kind in KINDS) + ".")
if left.get("adaln_index_of_kind"):
    out(f"  AdaLN table row of each kind: {left['adaln_index_of_kind']}; rows per kind {left.get('rows_per_kind')}.")
out(f"  CPU bf16 instructions: {', '.join(left.get('cpu_bf16_flags') or ['none'])}.")
f_own = {r["block"]: r["own"] for r in force["blocks"]}
for key in sorted(left.get("check", {})):
    k, c = int(key), left["check"][key]
    if k in f_own:
        out(f"  block {k + 1} with the authors' own time embedding, this run against task #1161's force.json: " + ", ".join(
            f"{kind} {f4(c[kind]['rel'])} / {f4(f_own[k][kind]['rel'])}" for kind in KINDS) + ".")
st0 = left.get("stages", {})
if st0:
    worst = max(st0[key]["whole_block_from_ops_fp32"][kind]["rel"] for key in st0 for kind in KINDS)
    out(f"  the fp32 ops put together from the device's op rows against the fp32 block run whole: at most {f4(worst)} "
        "(not 0: each op here starts from the device's rows before it).")
out()

out("TABLE 1: each block alone, of the block's change of the rows (rel; v = video, a = audio, t = text rows)")
out("  '1161' is task #1161's figure: the same comparison with the authors' own time embedding given to the block.")
out("          1161 (authors' temb)    D (device's temb)       A (authors' bf16)       D / A")
out("block    v      a      t         v      a      t         v      a      t         v     a     t      by the rule")
up_blocks = []
for r in blocks:
    k, own = r["block"], r["own"]
    text, up, _ = verdict(k, own)
    if up:
        up_blocks.append((k, up))
    old = f_own.get(k)
    o = "  ".join(f4(old[kind]["rel"]) for kind in KINDS) if old else "   -       -       -  "
    d = "  ".join(f4(own["D"][kind]["rel"]) for kind in KINDS)
    av = "  ".join(f4(own["A"][kind]["rel"]) for kind in KINDS)
    q = " ".join(f2(ratio(own["D"][kind]["rel"], own["A"][kind]["rel"])) for kind in KINDS)
    out(f"{k + 1:>4}   {o}    {d}    {av}    {q}   {text}")
out()

stages = left.get("stages", {})
out("TABLE 2: the ops of the blocks whose op rows the device saved, each op given the device's rows before it")
out("  norm1, norm2: the norm's output after the AdaLN scale and shift. attention, feed-forward: the update they add")
out("  to the rows, gate included. Blocks 1, 37, 49, 50 are judged in the rule's step 2; blocks 2, 13, 25 are listed.")
out("                        D                       A                       D / A")
out("block op            v      a      t         v      a      t         v     a     t      by the rule")
up_ops = []
for key in sorted(stages):
    k = int(key)
    for name, label in OPS:
        qd = stages[key][name]
        text, up, _ = verdict(k, qd)
        if k in STEP2:
            for kind in up:
                up_ops.append((ratio(qd["D"][kind]["rel"], qd["A"][kind]["rel"]), k, label, kind,
                               qd["D"][kind]["rel"], qd["A"][kind]["rel"]))
        elif up:
            text += " (listed)"
        d = "  ".join(f4(qd["D"][kind]["rel"]) for kind in KINDS)
        av = "  ".join(f4(qd["A"][kind]["rel"]) for kind in KINDS)
        q = " ".join(f2(ratio(qd["D"][kind]["rel"], qd["A"][kind]["rel"])) for kind in KINDS)
        out(f"{k + 1:>4}  {label:<12}  {d}    {av}    {q}   {text}")
out()

out("BY THE RULE (mechanical; the wording of the conclusion is in CONCLUSION.txt)")
if not complete:
    out(f"  not final: {done} of {nb} blocks read.")
if not up_blocks:
    out("  step 1 (stop check): every block and judged kind is at the authors' level.")
else:
    out(f"  step 1 (stop check): {len(up_blocks)} of {done} blocks are above the margin: " + "; ".join(
        f"{k + 1} ({', '.join(up)})" for k, up in up_blocks) + ".")
    if up_ops:
        up_ops.sort(reverse=True)
        r0 = up_ops[0]
        out(f"  step 2: {len(up_ops)} op figures of blocks 1, 37, 49, 50 are above the margin. Largest D / A: {r0[2]} of block "
            f"{r0[1] + 1}, {r0[3]} rows: D {f4(r0[4])}, A {f4(r0[5])}, D / A {r0[0]:.2f}.")
        for q, k, label, kind, d, av in up_ops[1:]:
            out(f"          also above: {label} of block {k + 1}, {kind} rows: D {f4(d)}, A {f4(av)}, D / A {q:.2f}.")
    else:
        out("  step 2: no op of blocks 1, 37, 49, 50 is above the margin.")
        out("  step 3: not decided by the saved op rows.")
out()

out("LISTED ONLY (not part of the rule; no verdict above depends on these)")
out("  floor: the authors' fp32 output with only its last rounding to bf16. direct: the device against the authors'")
out("  bf16 block. gain: the device's change of the rows projected on the authors' fp32 one. pcc: their correlation.")
out("          floor                   direct (device, bf16)   gain of D               pcc of D")
out("block    v      a      t         v      a      t         v      a      t         v        a        t")
for r in blocks:
    k, own = r["block"], r["own"]
    fl = "  ".join(f4(own["floor"][kind]["rel"]) for kind in KINDS)
    di = "  ".join(f4(own["direct"][kind]["rel"]) for kind in KINDS)
    g = "  ".join(f4(own["D"][kind]["gain"]) for kind in KINDS)
    p = "  ".join(f"{own['D'][kind]['pcc']:.5f}" for kind in KINDS)
    out(f"{k + 1:>4}   {fl}    {di}    {g}    {p}")
out()
out("  The ops' floor, direct and gain (same blocks and order as TABLE 2):")
out("                        floor                   direct                  gain of D")
out("block op            v      a      t         v      a      t         v      a      t")
for key in sorted(stages):
    k = int(key)
    for name, label in OPS:
        qd = stages[key][name]
        fl = "  ".join(f4(qd["floor"][kind]["rel"]) for kind in KINDS)
        di = "  ".join(f4(qd["direct"][kind]["rel"]) for kind in KINDS)
        g = "  ".join(f4(qd["D"][kind]["gain"]) for kind in KINDS)
        out(f"{k + 1:>4}  {label:<12}  {fl}    {di}    {g}")
out()
out("  How far the device's time embedding moves the authors' AdaLN tables (rel of each table made from the device's")
out("  time embedding against the one made from the authors'), and bf16 against fp32 for the same table:")
out("block   shift1  scale1  gate1   shift2  scale2  gate2   | bf16: shift1  scale1  gate1   shift2  scale2  gate2")
names = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")
for r in blocks:
    k = r["block"]
    if k in STEP2 or f"{k:02d}" in stages or k % 10 == 9:
        tb = r["tables"]
        m = "  ".join(f4(tb[nm]["dev_temb_vs_this_temb"]) for nm in names)
        b = "  ".join(f4(tb[nm]["bf16_vs_fp32"]) for nm in names)
        out(f"{k + 1:>4}    {m}  |       {b}")
out()

if extras:
    out("  The device's AdaLN scale, shift and gate recovered from its own rows (extras1190.py; a straight-line fit per")
    out("  feature of the device's op output on the authors' fp32 op output before the table is applied):")
    out("    table   what the device's fitted tables alone change of the op's figure (the fitted line against the")
    out("            authors' fp32 output with the authors' table from the device's time embedding)")
    out("    rest    the device's op output against its own fitted line (the op itself and rounding)")
    out("    'bf16'  the same two for the authors' bf16 arm")
    out("block op            kind    device: table   rest     bf16: table   rest     fitted table against the authors' made")
    out("                                                                           from the device's temb / the authors' temb")
    for key in sorted(extras.get("blocks", {})):
        k = int(key)
        for name, label in OPS:
            e = extras["blocks"][key].get(name)
            if not e:
                continue
            for kind in KINDS:
                v = e.get(kind)
                if not v:
                    continue
                if "dev" not in v:
                    out(f"{k + 1:>4}  {label:<12}  {kind:<6}  {v.get('skipped', '-')}")
                    continue
                fit = "; ".join(f"{nm} {v['fit_vs_dev_temb'][nm]:.4f} / {v['fit_vs_this_temb'][nm]:.4f} "
                                f"(bf16 arm's fit {v['bf16_fit_vs_dev_temb'][nm]:.4f})" for nm in v["fit_vs_dev_temb"])
                out(f"{k + 1:>4}  {label:<12}  {kind:<6}  {f4(v['dev']['table'])}   {f4(v['dev']['rest'])}   "
                    f"{f4(v['bf16']['table'])}   {f4(v['bf16']['rest'])}   {fit}")
    out()

text = "\n".join(lines) + "\n"
if a.out:
    tmp = Path(a.out + ".tmp")
    tmp.write_text(text)
    tmp.rename(a.out)
    print(f"read1190: wrote {a.out} ({len(lines)} lines); complete {complete}")
else:
    sys.stdout.write(text)
