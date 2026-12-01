#!/usr/bin/env python3
"""t1106 like-for-like alley row: the device upscaler against the host upscaler on the SAME first pass.

m1106.py's alley rule row sets job 990's one-request clip beside task 1101's two-call clip, whose first passes
differ (PCC 0.902), so its 1.259x window ratio does not isolate the upscaler. Job 994 rendered 2ph-1024-fl-ca-s6:
the same request with the host upscaler's output of job 990's first pass swapped in (prep1106h.py; the first pass
of that request is bit-equal to job 990's). This measures that clip the same way (m1106.py's functions, same
window, same export) and sets the device clip beside it: shimmer, PSNR of the lossless copies, background
against the dense anchor, stills and a pair. Writes measures/like-for-like.txt. Resumable.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile

import m1106 as m

CS, KIND = "ca-s6", "hostsw"
CLIP = f"{m.EXP}/v1tm025-2ph-1024-fl-{CS}.mp4"
base = m.clip_of
m.clip_of = lambda kind, cs: CLIP if kind == KIND else base(kind, cs)


def psnr():
    a, b = (f"{m.EXP}/v1tm025-{n}-1024-fl-{CS}.qp0.mp4" for n in ("2pl", "2ph"))
    p = subprocess.run([m.FF, "-v", "info", "-threads", "4", "-i", a, "-i", b, "-lavfi", "psnr", "-f", "null", "-"],
                       capture_output=True, text=True)
    return float(re.search(r"average:([0-9.]+|inf)", p.stderr).group(1))


def bg():
    out = f"{m.OUT}/bg/{KIND}-{CS}.jsonl"
    if not os.path.exists(out):
        with tempfile.TemporaryDirectory(dir=f"{m.OUT}/tmp") as scr:
            open(f"{scr}/pairs.txt", "w").write(f"{KIND}-{CS} {base('anchor', CS)} {CLIP}\n")
            subprocess.run([m.PY, f"{m.HERE}/../t990/bgstab.py", "--pairs", f"{scr}/pairs.txt", "--out", out + ".tmp",
                            "--viz", f"{m.OUT}/bg/viz"], cwd=scr, check=True, capture_output=True)
            os.replace(out + ".tmp", out)
    rows = {k: json.loads(open(f"{m.OUT}/bg/{k}-{CS}.jsonl").read().splitlines()[-1]) for k in ("dev", KIND)}
    return {k: (r["arm"]["swim_mean"] / r["dense"]["swim_mean"], r["arm"]["swim_p95"] / r["dense"]["swim_p95"]) for k, r in rows.items()}


def looks():
    x, y = m.LOOK
    clips = (("host upscale, same first pass", CLIP), ("dense anchor", base("anchor", CS)), ("DEVICE upscale", base("dev", CS)))
    for n in m.GHOST:
        path = f"{m.GIVE}/ghost-{CS}.same-first-pass.f{n}.jpg"
        if os.path.exists(path):
            continue
        ins, parts = [], []
        for i, (kind, clip) in enumerate(clips):
            ins += ["-i", clip]
            small = f"drawtext=fontfile={m.FONT}:text='{kind} f{n}':x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6"
            parts.append(f"[{i}:v]select='eq(n,{n})',crop=448:384:{x}:{y},{small}[v{i}]")
        vf = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(3)) + "hstack=inputs=3[v]"
        m.ff("-threads", "4", *ins, "-filter_complex", vf, "-map", "[v]", "-vsync", "0", "-frames:v", "1", "-q:v", "2", path)
    dst = f"{m.GIVE}/clips/{KIND}-{os.path.basename(CLIP)}"
    if not os.path.exists(dst):
        shutil.copyfile(CLIP, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    full = f"{m.GIVE}/pairs/v1tm025-2p-learned-1024-{CS}.same-first-pass.host-left.device-right.mp4"
    if not os.path.exists(full):
        vf = (f"[0:v]{m.text('HOST learned upscaler, same first pass (job 994)')}[a];"
              f"[1:v]{m.text('DEVICE learned upscaler, one request (job 990)')}[b];[a][b]hstack=inputs=2[v]")
        m.ff("-i", CLIP, "-i", base("dev", CS), "-filter_complex", vf, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", "-threads", "4", full + ".tmp.mp4")
        os.replace(full + ".tmp.mp4", full)


if __name__ == "__main__":
    m.shimmer_one(KIND, CS)
    rec = {r["id"]: r for r in m.load(f"{m.OUT}/measures.jsonl")}
    p90 = lambda k, part: float(rec[f"{k}-{CS}"][part]["shimmer_p90"])  # noqa: E731
    ratios = [p90("dev", part) / max(p90(KIND, part), 1e-9) for part in ("full", "window")]
    lines = [f"like-for-like alley row (same first pass, bit-equal), measured {m.stamp()} (tt-project/t1106/m1106h.py)",
             "export: x264 veryfast crf 17 yuv420p, no sharpen, from lossless frames; every forward dense (H3_SOL_ATTN=0)",
             f"  {CS}  dev     {p90('dev', 'full'):.4f} / {p90('dev', 'window'):.4f}   v1tm025-2pl-1024-fl-{CS}.mp4 (job 990)",
             f"  {CS}  hostsw  {p90(KIND, 'full'):.4f} / {p90(KIND, 'window'):.4f}   {os.path.basename(CLIP)} (job 994)",
             f"  {CS}  device / host on the same first pass: {ratios[0]:.3f}x whole frame, {ratios[1]:.3f}x window (rule: both at or under 1.10x)",
             "  verdict on the same first pass: " + ("same as the host upscaler" if all(x <= 1.10 for x in ratios) else "MISS")]
    open(f"{m.OUT}/like-for-like.txt", "w").write("\n".join(lines) + "\n")
    for what, fn in (("psnr", lambda: lines.append(f"  PSNR of the two clips' lossless frames: {psnr():.2f} dB")),
                     ("background", lambda: lines.append("  background swim against the dense anchor (mean / p95 ratio): " + ", ".join(
                         f"{k} {a:.3f} / {b:.3f}" for k, (a, b) in bg().items()))), ("looks", looks)):
        m.step(what, fn)
    open(f"{m.OUT}/like-for-like.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
