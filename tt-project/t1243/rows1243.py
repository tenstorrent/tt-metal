"""rows1243.py <data root> <rows dir> <table.txt>: the rows of task #1243, CPU only.
Reads the driver's records (<data root>/out/dl0|dl1/<name>.json), first.py's lines (first.txt), method.py's numbers
(method.json), dark.py's lines (dark.txt), the frame checksums (sha.txt) and look1243.py's numbers (look-f6.json,
look-f4.json), and writes the table. Numbers only: no verdict word is written here (RULE-DL.txt needs the look first)."""
import glob
import json
import os
import re
import statistics
import sys

root, rows, table = sys.argv[1:4]
VAL = {"dl0": "0", "dl1": "1"}
recs = {}
for lab in VAL:
    for p in glob.glob(os.path.join(root, "out", lab, lab + "-ex4s-*.json")):
        r = json.load(open(p))
        recs[r["name"]] = r
    log = os.path.join(root, "out", lab, "renders.jsonl")
    if os.path.exists(log):
        order = 0
        for line in open(log):
            x = json.loads(line)
            if x.get("name") in recs and "error" not in x and "order" not in recs[x["name"]]:
                recs[x["name"]]["job"] = x.get("job")
                recs[x["name"]]["order"] = order
                order += 1
first = {}
if os.path.exists(os.path.join(rows, "first.txt")):
    for line in open(os.path.join(rows, "first.txt")):
        m = re.match(r"(\S+)\.mp4.*static text ([\d.]+) leaves ([\d.]+)", line)
        if m:
            first[m.group(1)] = (float(m.group(2)), float(m.group(3)), line.rstrip())
method = {}
if os.path.exists(os.path.join(rows, "method.json")):
    method = {m["clip"][:-4]: m for m in json.load(open(os.path.join(rows, "method.json")))}
sha = {}
if os.path.exists(os.path.join(rows, "sha.txt")):
    for line in open(os.path.join(rows, "sha.txt")):
        h, p = line.split()[:2]
        sha[os.path.basename(p)[:-4]] = h[:16]


def key(n):
    lab, f, rep = re.match(r"(dl\d)-ex4s-10-f(\d)-eu-s44(?:-r(\d))?$", n).groups()
    return -int(f), lab, int(rep or 1)


def title(n):
    f, lab, rep = key(n)
    return f"ErosMax {-f} forwards, MINIMAX_H3_DYNAMIC_LENGTH={VAL[lab]}, clip {rep}"


names = sorted(recs, key=key)
out = []
out.append("ErosMax (10Eros-Max, low-step file v1t), hedgehog case ex4 start picture, seed 44, 10 s (243 frames), 1344x768, Euler, blx04,")
out.append("ltx-rt 51a4e808fa4c, load switches as serving sends them for ErosMax (ltx-server release f5249e447), one process per value of")
out.append("MINIMAX_H3_DYNAMIC_LENGTH: 0 (what serving sends) and 1 (tt-metal main's value on the 4x8 mesh). Frames as decoded: serving's")
out.append("frame-0 pin and tone hold (host side, after the decode) are not applied. Measured on the served export (x264 veryfast crf 17,")
out.append("no sharpen) of the lossless frames.")
out.append("")
out.append("A. Flicker (mean change per frame in grey levels, frames 24..last, the window's own mean step removed: chat-run/first.py):")
out.append("clip | sign text (1150,300,192) | leaves (0,270,192) | the same windows by chat-run/method.py (whole-frame mean step removed): sign text; leaves; still pixels")
for n in names:
    a = first.get(n)
    m = method.get(n)
    out.append(f"{title(n)} | {a[0]:.2f} | {a[1]:.2f} | " + (f"{m['static_text']:.2f}; {m['static_leaves']:.2f}; {m['static_still']:.2f}" if m else "not measured") if a else f"{title(n)} | not measured")
for extra in ("v1t-ex4s-10-f6-eu-s44", "v1t-ex4s-10-f4-eu-s44", "v1t-ex4i-10-f6-t-s44"):
    if extra in first:
        what = {"v1t-ex4s-10-f6-eu-s44": "task #1230's clip, 6 forwards, value 0 (blx04 job 430)", "v1t-ex4s-10-f4-eu-s44": "task #1230's clip, 4 forwards, value 0 (blx04 job 430)",
                "v1t-ex4i-10-f6-t-s44": "blx04 job 155's clip, 6 forwards, value 0, tree 3159993419c8, 3 of 6 forwards sparse, the four speed defaults on"}[extra]
        m = method.get(extra)
        out.append(f"{what} | {first[extra][0]:.2f} | {first[extra][1]:.2f} | " + (f"{m['static_text']:.2f}; {m['static_leaves']:.2f}; {m['static_still']:.2f}" if m else "not measured"))
out.append("")
out.append("B. Per forwards count (first clip of each process; ratio = sign-text flicker at the value 1 / at the value 0; repeat spread = this")
out.append("task's value-0 clip against task #1230's value-0 clip of the same forwards count, same noise, another process):")
for f in (6, 4):
    a, b, o = first.get(f"dl0-ex4s-10-f{f}-eu-s44"), first.get(f"dl1-ex4s-10-f{f}-eu-s44"), first.get(f"v1t-ex4s-10-f{f}-eu-s44")
    ra, rb = recs.get(f"dl0-ex4s-10-f{f}-eu-s44"), recs.get(f"dl1-ex4s-10-f{f}-eu-s44")
    if not (a and b and ra and rb):
        out.append(f"{f} forwards: an arm is missing (value 0: {'kept' if a else 'none'}, value 1: {'kept' if b else 'none'}): not a pair")
        continue
    na, nb = ra["noise_sha256"], rb["noise_sha256"]
    line = f"{f} forwards: start noise {'the same' if na == nb else 'NOT the same'} ({na[0]['video']} / {nb[0]['video']}; audio {na[0]['audio']} / {nb[0]['audio']})"
    line += f"; sign text {a[0]:.2f} at the value 0, {b[0]:.2f} at the value 1, ratio {b[0] / a[0]:.2f}, gap {abs(a[0] - b[0]):.2f}"
    if o:
        line += f"; repeat spread {abs(a[0] - o[0]):.2f} (twice: {2 * abs(a[0] - o[0]):.2f})"
    line += f"; leaves {a[1]:.2f} / {b[1]:.2f}, ratio {b[1] / a[1]:.2f}"
    lk = os.path.join(rows, f"look-f{f}.json")
    if os.path.exists(lk):
        k = json.load(open(lk))
        line += f"; sign text by quarter of the clip (frames {k['spans']}): value 0 {k['text_by_span']['dl0']}, value 1 {k['text_by_span']['dl1']}"
        line += f"; the two arms' frames differ by {k['arm_diff_mean']:.1f} grey levels on average (sign window {k['arm_diff_sign']:.1f})"
    out.append(line)
out.append("")
out.append("C. Luma and detail against the start picture (chat-run/method.py; luma offset = whole-frame mean luma minus the picture's, grey")
out.append("levels; detail = Laplacian variance as a share of the picture's own):")
out.append("clip | luma offset f0 f8 f24 f120 | gain on still pixels f0 f8 f24 f120 | detail f0 f1 f2 f3 f4 f6 f8 f12 f16 f24 | f120")
for n in names:
    m = method.get(n)
    if not m:
        out.append(f"{title(n)} | not measured")
        continue
    fr = [x for x in ("0", "8", "24", "120") if x in m["luma"]]
    out.append(f"{title(n)} | " + " ".join("%+.1f" % m["luma"][x]["mean"] for x in fr) + " | " + " ".join("%.2f" % m["luma"][x]["a"] for x in fr) + " | "
               + " ".join("%.2f" % m["sharp"][x] for x in ("0", "1", "2", "3", "4", "6", "8", "12", "16", "24") if x in m["sharp"]) + " | " + ("%.2f" % m["sharp"]["120"] if "120" in m["sharp"] else "-"))
out.append("chat-run/dark.py's lines (luma fit against the start picture and frame 0) are in dark.txt beside this table; first.py's whole lines in first.txt.")
out.append("")
out.append("D. Time per clip, from this check's own blx04 jobs, in the order the clips ran in each process (the first clip of a process")
out.append("carries its warm-up). Sections as the pipeline times them; residue = whole clip minus the sections.")
out.append("clip | job, place in the process | whole clip s | text encode | start-picture encode | denoise (to the first step; steps; steady step = median without the first) | audio decode | video decode (device part) | residue | program cache misses | trace captures | frames sha256")
for lab in VAL:
    for n in sorted((x for x in recs if x.startswith(lab)), key=lambda x: recs[x].get("order", 99)):
        r = recs[n]
        st = r.get("step_s") or []
        steady = statistics.median(st[1:]) if len(st) > 1 else float("nan")
        s = r.get("sections_s") or {}
        res = r["render_s"] - sum(s.values()) if s else float("nan")
        dp = r.get("decode_profile") or {}
        out.append(f"{title(n)} | job {r.get('job')}, clip {r.get('order', '?')} | {r['render_s']:.3f} | {s.get('encoder', float('nan')):.3f} | {s.get('vae_encode', float('nan')):.3f} | "
                   f"{s.get('denoising', float('nan')):.3f} ({r.get('to_denoise_s')}; {st}; {steady:.3f}) | {s.get('audio', float('nan')):.3f} | {s.get('vae', float('nan')):.3f} ({dp.get('device', '-')}) | "
                   f"{res:.3f} | {r.get('program_cache_misses')} | {len(r.get('trace_captures') or [])} | {sha.get(n, '-')}; latent {r.get('latent_sha256')}; host load {r.get('host', {}).get('load1', 0):.0f}")
    su = os.path.join(root, "out", lab, "setup.jsonl")
    if os.path.exists(su):
        for line in open(su):
            x = json.loads(line)
            if x.get("kind") == "load":
                keep = ("load_s", "value", "denoise_path", "bucket_denoise", "encoder_dynamic_length", "trace_audio_as_built", "trace_denoise", "transformer_cache", "switches")
                out.append(f"  process of {lab}: " + json.dumps({k: x.get(k) for k in keep})[:900])
            elif x.get("kind") != "end":
                out.append(f"  process of {lab}: " + json.dumps(x)[:300])
out.append("")
out.append("E. Bit repeat inside a process (clip 2 against clip 1, same noise): " + "; ".join(
    f"{title(n)[8:]}: {'the same frames' if sha.get(n) and sha.get(n) == sha.get(n.split('-r')[0]) else 'frames differ' if sha.get(n) else 'not checked'}" for n in names if "-r" in n))
open(table, "w").write("\n".join(out) + "\n")
print("\n".join(out))
