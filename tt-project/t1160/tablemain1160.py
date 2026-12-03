#!/usr/bin/env python3
"""tablemain1160.py: append the tt-metal main pair's part of task 1160 to TABLE.txt as a dated addition at the end.

Numbers are copied by this script from size-length/rows.txt (written by post1160.py), zoom-main.log and edge-main.log;
none is typed here. The sentences on what the crops show are the worker's own read of the stills (run 4331).
Nothing above the addition is changed: the file is copied aside first, and the new file is the old bytes plus the addition.
Usage: python3 -I -B tablemain1160.py [--dry]
"""
import hashlib
import re
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

D = Path(__file__).resolve().parent
HF8 = Path("/home/smarton/fasth3/private/hyperflow-8fwd")
TABLE = HF8 / "TABLE.txt"
ROWS = HF8 / "size-length" / "rows.txt"
RULE = HF8 / "RULE-SIZE-LENGTH.txt"
BEFORE = Path("/home/smarton/fasth3/data/t1160/TABLE.before-1160-main.txt")
COPY = D / "table-section-main.txt"
MARK = "== size-length-1344x768, addition: the tt-metal main pair"
PST = timezone(timedelta(hours=-8))


def block(rows, name):
    out, on = [], False
    for line in rows:
        if line.startswith("-- "):
            on = line.startswith(f"-- {name}:")
        if on:
            out.append(line)
    if not out:
        sys.exit(f"no rows of {name} in {ROWS}")
    return out


def one(pattern, lines, what):
    hits = [m for m in (re.search(pattern, line) for line in lines) if m]
    if len(hits) != 1:
        sys.exit(f"{what}: {len(hits)} lines match, 1 expected")
    return hits[0]


def arm(lines, label):
    i = next(k for k, line in enumerate(lines) if line.strip().startswith(label))
    j = next((k for k in range(i + 1, len(lines)) if re.match(r"\s+(HyperFlow|LightX2V) ", lines[k])), len(lines))
    part = lines[i:j]
    f120 = one(r"lossless f0 \d+, f24 \d+, f120 (\d+);", part, f"{label} f120").group(1)
    win = one(r"windows at frame 120, share of the start picture's own \(lossless\): sign text ([\d.]+); leaves ([\d.]+); centre ([\d.]+)", part, f"{label} windows")
    luma = one(r"luma against the start picture.*: f0 ([\d.]+ x \+[\d.]+); f8 [^;]+; f24 [^;]+; f120 ([\d.]+ x \+[\d.]+)", part, f"{label} luma")
    share = one(r"share of the start picture's own \(lossless\): f0 ([\d.]+), f24 ([\d.]+), f120 ([\d.]+);", part, f"{label} share")
    job = one(r"device job (\d+);", part, f"{label} job").group(1)
    return {"f120": f120, "sign": win.group(1), "leaves": win.group(2), "centre": win.group(3), "luma0": luma.group(1),
            "luma120": luma.group(2), "s0": share.group(1), "s24": share.group(2), "s120": share.group(3), "job": job}


def ratios(lines):
    m = one(r"LightX2V / HyperFlow \(lossless\): frame 0 ([\d.]+), frame 24 ([\d.]+), frame 120 R120 ([\d.]+), mean of frames 100-123 ([\d.]+); windows at frame 120: sign text ([\d.]+), leaves ([\d.]+), centre ([\d.]+)\s+=> by the number: (.*)$", lines, "ratio line")
    return {"r0": m.group(1), "r24": m.group(2), "r120": m.group(3), "mean": m.group(4), "sign": m.group(5), "leaves": m.group(6),
            "centre": m.group(7), "says": m.group(8).strip()}


def main():
    dry = "--dry" in sys.argv[1:]
    old = TABLE.read_bytes()
    if MARK.encode() in old:
        sys.exit(f"{TABLE} already has the addition")
    rows = ROWS.read_text().splitlines()
    mrows, lrows = block(rows, "pair-main-10s"), block(rows, "pair-10s")
    hf, lx, r = arm(mrows, "HyperFlow 8 forwards"), arm(mrows, "LightX2V 4 forwards"), ratios(mrows)
    lr = ratios(lrows)
    if not (float(r["r120"]) >= 1.25 and float(lr["r120"]) >= 1.25):
        sys.exit("an R120 is under 1.25: the sentences below were written for a gap on both trees; rewrite them")
    zoom = [line for line in (D / "zoom-main.log").read_text().splitlines() if line.startswith("pair-main-10s")]
    edge = [line for line in (D / "edge-main.log").read_text().splitlines()
            if line.startswith("pair-main-10s") and " line (rows" not in line]
    now = datetime.now(PST).strftime("%Y-%m-%d %H:%M PST")
    rule_sha = hashlib.sha256(RULE.read_bytes()).hexdigest()
    a = [
        f"{MARK} (task 1160, appended {now}; nothing above this line was changed)",
        f"  rule: {RULE} (sha256 {rule_sha}), written before any clip of this task existed, not rewritten since",
        "  clips: tt-metal main commit ef845e9eb28a370e7f7c19f3cba6dd46803dddc5, base H3, case ex4 (hedgehog start frame), seed 44, 1344x768, 243 frames (10 s: the ltx-rt pair showed the gap at both lengths, so the rule's '10 s if both do'), the same start noise as the ltx-rt pair-10s, main's own defaults, one blx04 job a clip",
        "  verdict by the rule (tt-metal main):",
        f"    pair-main-10s (jobs {hf['job']} and {lx['job']}): R120 = {lx['f120']} / {hf['f120']} = {r['r120']} (1.25 or over: {r['says']}); mean of frames 100-123 {r['mean']}; crops: sign text and leaves hold crisper edges in LightX2V (two of three), centre level => the gap shows",
        f"    main beside ltx-rt at 10 s: R120 main {r['r120']}, ltx-rt {lr['r120']}; the same verdict by the rule on both => main shows the same gap. The gap is not something ltx-rt added.",
        f"    windows at frame 120, LightX2V / HyperFlow: sign text main {r['sign']}, ltx-rt {lr['sign']}; leaves main {r['leaves']}, ltx-rt {lr['leaves']}; centre main {r['centre']}, ltx-rt {lr['centre']}",
        f"    why, as far as the readings carry it (the same as on ltx-rt): on the static sign text HyperFlow holds the start picture's own sharpness ({hf['sign']} of it) and LightX2V is sharpened beyond it ({lx['sign']}); leaves HyperFlow {hf['leaves']}, LightX2V {lx['leaves']}. Whole frame, share of the start picture's own at frames 0, 24, 120: HyperFlow {hf['s0']}, {hf['s24']}, {hf['s120']}; LightX2V {lx['s0']}, {lx['s24']}, {lx['s120']}. This does not say why inside the model.",
        f"    darkening on main, still pixels against the start picture (faithful 0.859 x + 16): HyperFlow {hf['luma0']} at frame 0, {hf['luma120']} at frame 120; LightX2V {lx['luma0']} at frame 0, {lx['luma120']} at frame 120. Main darkens too.",
        "  what I saw in main's crops (an AI's read of the sheet, 4x crops, 8x zooms, Laplacian maps and difference stills at frames 24 and 120): LightX2V's sign letters are a little brighter with slightly steeper edges, already at frame 24; its leaf edges are a little crisper (marginal); HyperFlow is a touch softer with every letter held and nothing smeared away; on the flat wall of the centre crop I see no difference. In the difference stills only the two animals move; the background is alike in both. The two clips move differently (the animals' poses differ at frame 120), so only the still parts compare.",
        "  who looked: an AI read stills and crops. Nobody watched motion. No shimmer number here is a verdict.",
        "  readings added after the rule; they decide nothing by themselves (zoom-main.log, edge-main.log of tt-project/t1160):",
        *[f"    {line}" for line in zoom],
        *[f"    {line}" for line in edge],
        "  correction to the section above: it says job 290 was cut 'by its own 600 s limit'. It was cut by its own test timeout of 555 s (first error line of /var/log/tt-device-broker/2026-12-02_234957_290.log, line 1037: 'E       Failed: Timeout (>555.0s) from pytest-timeout.'), after main had converted the HyperFlow weights in memory (no saved copy made by main exists). Job 302 was the second try and the task's 7th job, one over the spec's 6: the chain had misread job 290 as never started (fixed in chain1160.sh).",
        "  not checked: motion (nobody watched the clips play), audio, VBench, other seeds and scenes, the authors' code on CPU at 1344x768 (task 1124 ran it at 448x256 only).",
        "  rows (size-length/rows.txt, written by post1160.py from the job records and job logs):",
        *[f"    {line}" for line in mrows],
        "",
    ]
    text = "\n".join(a)
    COPY.write_text(text)
    if dry:
        print(text)
        return
    BEFORE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TABLE, BEFORE)
    new = old + (b"" if old.endswith(b"\n") else b"\n") + text.encode()
    tmp = TABLE.with_name(TABLE.name + ".tmp1160")
    tmp.write_bytes(new)
    tmp.replace(TABLE)
    back = TABLE.read_bytes()
    assert back.startswith(old) and back == new
    print(f"appended {len(a)} lines to {TABLE}: before sha256 {hashlib.sha256(old).hexdigest()} (copy {BEFORE}), after sha256 {hashlib.sha256(new).hexdigest()}; text copy {COPY}")


if __name__ == "__main__":
    main()
