"""mkpage1321.py: the page specs of task #1321's three-seed pages (PAGE3-s<seed>.json for lx1321.py page) and the
index page that links them. Usage: mkpage1321.py specs | index"""
import datetime
import html
import json
import os
import sys
import zoneinfo
from pathlib import Path

T = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/private/lx-frame0-pin")
X = OUT / "exports3"
FR = Path("/home/smarton/fasth3/data/t1321/out/lxh")
CHAT = Path("/home/smarton/chat-run")
PST = zoneinfo.ZoneInfo("America/Los_Angeles")
SEEDS = (44, 42, 43)


def sha(p):
    import hashlib

    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pst(ts, fmt="%Y-%m-%d %H:%M PST"):
    return datetime.datetime.fromtimestamp(ts, PST).strftime(fmt)


def renders():
    out = {}
    for line in open(FR / "renders.jsonl"):
        r = json.loads(line)
        out[r["seed"]] = r
    return out


def tables():
    out, cur = {}, None
    for line in open(T / "tables3.txt"):
        if line.startswith("=== seed "):
            cur = int(line.split()[2])
            out[cur] = []
        elif cur is not None:
            out[cur].append(line.rstrip("\n"))
    return {k: "\n".join(v).strip("\n") for k, v in out.items()}


def specs():
    rn, tb = renders(), tables()
    for s in SEEDS:
        if s not in tb or s not in rn:
            continue
        r = rn[s]
        when = pst(os.path.getmtime(FR / f"lxh-ex4s-n243-f4-a-s{s}.yuv"))
        spec = {
            "title": f"LightX2V frame 0, seed {s}: pinned, level match only, raw, and TT Console (task 1321)",
            "facts": [
                f"Hedgehog case ex4, start picture, seed {s}, 10 s 1344x768 (243 frames). Ours: base H3 + LightX2V adapter "
                "v1.3, 4 forwards, shift 6/3, as serving renders h3-fast (Sol attention off, no low-res steps).",
                f"Our frames were rendered {when} on blx04 (broker job {r['job']} of task 1321), tree ltx-rt "
                f"{r['commit'][:12]}, and kept lossless before any pin or level match. The three seeds are one job and "
                "one model load.",
                "pin, nopin and raw are exports of those same frames, made on CPU with a copy of serving's functions "
                "(ltx-server main aca13af825f1): x264 veryfast crf 17, mbtree=0. pin = level match, then the picture as "
                "frame 0 with the 8-frame hand-off (as served). nopin = level match only. raw = neither (as Console).",
                "'raw Console export' is the raw frames at x264 superfast, film tune, crf 23, which is what the header "
                "of Console's file reads.",
                f"Console = TT Console's LightX2V clip of seed {s} as the chat saved it (ttc-s{s}.mp4; adapter v1.2 on "
                "tt-metal main; rendered by TT Console, not by this task). Its frame 0 matches a plain stretch of the "
                "whole 1920x1088 picture to 1344x768; ours uses serving's crop, so the two are not pixel-aligned.",
                "Under each colour video is its difference video: |frame minus the frame before| on the stored luma, times 8; "
                "black = no change. A flash or a jump shows as one bright frame.",
                f"Every video here is one re-encode of the decoded clip (x264 veryfast crf 14). Page built "
                f"{pst(datetime.datetime.now().timestamp())} on blx04 by task 1321 (an AI). The look named in the answer "
                "is an AI's; no person has looked yet.",
            ],
            "tools": [
                "Detail D is the chat's measure (Laplacian variance of the stored Y plane over the picture's), read after "
                "the chat's tools were fixed at 02:50 PST 12-05 (true units). sha256 of the chat's tools as used: "
                f"perframe.py {sha(CHAT / 'perframe.py')}, first.py {sha(CHAT / 'first.py')}, bands.py {sha(CHAT / 'bands.py')}.",
                f"Rule written before any clip was read: RULE-PIN.txt beside this folder (sha256 {sha(T / 'RULE-PIN.txt')}).",
            ],
            "columns": [
                ["pin", str(X / f"v13-s{s}-pin.mp4"), "as served: level match, picture as frame 0, hand-off over frames 1-7"],
                ["nopin", str(X / f"v13-s{s}-nopin.mp4"), "level match only"],
                ["raw", str(X / f"v13-s{s}-raw.mp4"), "no pin, no level match, crf 17"],
                ["raw Console export", str(X / f"v13-s{s}-raw23sf.mp4"), "raw frames at superfast, film tune, crf 23"],
                ["Console", str(CHAT / "cb" / "b1" / f"ttc-s{s}.mp4"), "TT Console's clip, adapter v1.2"],
            ],
            "tables": tb[s],
        }
        y12 = FR.parent / "lxh12" / f"lxh12-ex4s-n243-f4-a-s{s}.yuv"
        if (X / f"v12-s{s}-raw.mp4").exists() and y12.exists():  # adapter v1.2 on our stack, same noise
            spec["columns"][3:3] = [["raw v1.2", str(X / f"v12-s{s}-raw.mp4"), "adapter v1.2 (Console's file) on our stack, same noise: raw frames, crf 17"]]
            spec["facts"].append(f"Column 'raw v1.2': adapter minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16 on the same tree, box and switches, "
                                 f"rendered {pst(os.path.getmtime(y12))} (label lxh12).")
        json.dump(spec, open(T / f"PAGE3-s{s}.json", "w"), indent=1)
        print(f"spec PAGE3-s{s}.json (job {r['job']}, rendered {when})")


def index():
    rn = renders()
    done = [s for s in SEEDS if (OUT / "page3" / f"s{s}" / "index.html").exists()]
    e = html.escape
    parts = [
        "<!doctype html><meta charset=utf-8><title>LightX2V frame 0: the pin against a rendered frame 0 (task 1321)</title>",
        "<style>body{font-family:sans-serif;max-width:1100px;margin:2em auto}pre{background:#f4f4f4;padding:1em;overflow-x:auto;font-size:12px}</style>",
        "<h1>LightX2V frame 0: the pin against a rendered frame 0 (task 1321)</h1>",
        f"<p>Built {pst(datetime.datetime.now().timestamp())} on blx04 by task 1321 (an AI). Frames: blx04 broker job(s) "
        f"{', '.join(sorted({str(rn[s]['job']) for s in done}))}, tree ltx-rt {rn[done[0]]['commit'][:12] if done else '?'}. "
        "Each seed's page has four exports of the same frames (pinned, level match only, raw, raw at Console's export "
        "recipe) beside TT Console's clip, a difference video under each, and 2x fur crops.</p>",
        "<ul>",
    ]
    for s in done:
        parts.append(f'<li><a href="page3/s{s}/index.html">seed {s}</a></li>')
    parts.append("</ul>")
    for name, title in (("decide3.txt", "The rule's decisions, read off the rows"), ("tables3.txt", "Tables per seed"),
                        ("RULE-PIN.txt", "The rule (written before any clip was read)")):
        p = OUT / name
        if p.exists():
            parts.append(f'<h2>{e(title)}</h2><p><a href="{name}">{name}</a></p><pre>{e(p.read_text())}</pre>')
    parts.append('<p>Earlier page of seed 44 from another job\'s frames (same noise): <a href="page-s44/index.html">page-s44</a>.</p>')
    tmp = OUT / "index.html.tmp"
    tmp.write_text("\n".join(parts))
    tmp.rename(OUT / "index.html")
    print(f"index {OUT / 'index.html'}: seeds {done}")


if __name__ == "__main__":
    {"specs": specs, "index": index}[sys.argv[1]]()
