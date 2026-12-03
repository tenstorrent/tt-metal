#!/usr/bin/env python3
"""page1200.py: index.html of task #1200's result folder. Model-free; rerun after each new row.

usage: python -I page1200.py ROW=CLIPNAME=LABEL [ROW=CLIPNAME=LABEL ...]
  ROW is the read's row name (read1200.sh), CLIPNAME the clip's file name in the result folder.
It shows main's clip (job 334) and ours with every change off (job 343, bit-identical to job 226's) from task 1186's
folder beside each new clip, each with its frame-difference video, then each row's sheets, then TABLE.txt and, when
they exist, CONCLUSION.txt and PROPOSAL.txt, and the authors'-code sheet and table. It writes index.html by renaming a temp file over it; deletes nothing.
"""
import html
import os
import sys

OUT = "/home/smarton/fasth3/private/sulphur3/hf8-cause"
KNOWN = [
    ("tt-metal main", "blx04 job 334, main ef845e9eb28a, main's own defaults: the banner stays", "../hf8-main/s3hf-ex4s-10-f8-e-s44.mp4", "../hf8-main/diff/fd-s3hf-ex4s-10-f8-e-s44.mp4"),
    ("our branch, every switchable change off", "blx04 job 343, ltx-rt b6a77fd244e6, bit-identical to job 226's clip: the banner dissolves", "../hf8-main/s3hf-ex4s-10-f8-d2-s44.mp4", "../hf8-main/diff/fd-s3hf-ex4s-10-f8-d2-s44.mp4"),
]
STYLE = ("body{font:14px sans-serif;margin:16px;background:#111;color:#ddd}a{color:#8cf}table{border-collapse:collapse}"
         "td,th{border:1px solid #444;padding:4px 8px;vertical-align:top;text-align:left}video{width:440px;display:block}"
         "img{max-width:100%}pre{white-space:pre-wrap;background:#1b1b1b;padding:8px}small{color:#999}")


def cell(title, sub, clip, diff):
    e = html.escape
    out = f"<td><b>{e(title)}</b><br><small>{e(sub)}</small>"
    for src in (clip, diff):
        if os.path.exists(os.path.join(OUT, src)):
            out += f"<video src='{e(src)}' controls loop muted preload='metadata'></video>"
    return out + f"<small><a href='{e(clip)}'>{e(os.path.basename(clip))}</a></small></td>"


def text(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return ""
    with open(p, encoding="utf-8") as f:
        return f"<h3>{html.escape(name)}</h3><pre>{html.escape(f.read())}</pre>"


def main():
    rows = [a.split("=", 2) for a in sys.argv[1:]]
    e = html.escape
    h = ["<!doctype html><meta charset='utf-8'><title>Sulphur 3 + HyperFlow 8: what dissolves the banner</title>",
         f"<style>{STYLE}</style>",
         "<h2>Sulphur 3 + HyperFlow 8 (8 forwards), hedgehog start picture, seed 44, 1344x768, 10 s: what dissolves the green banner</h2>",
         "<p>Every seed-44 clip is one request from one start noise (job 226's); rows e42 and d42 are the second seed (42), "
         "from a start noise of their own, equal on both. Under each clip is its frame-difference video "
         "(|frame n - frame n-1| x8). An AI read numbers, stills and crops; nobody watched the motion and the sound was "
         "not listened to. Files: <a href='RULE.txt'>RULE.txt</a> (written before the first clip), "
         "<a href='TABLE.txt'>TABLE.txt</a>, <a href='read/'>read/</a>, <a href='tcrop/'>tcrop/</a>.</p>",
         text("CONCLUSION.txt"), text("PROPOSAL.txt"), "<table><tr>"]
    h += [cell(*k) for k in KNOWN]
    for row, clip, label in rows:
        h.append(cell(label, f"row {row}", clip, f"diff/fd-{clip}"))
    h.append("</tr></table>")
    for row, clip, label in rows:
        h.append(f"<h3>{e(label)} (row {e(row)})</h3>")
        for name, what in (("sheet-banner", "the banner at frames 60 to 200"), ("sheet-change", "frames 100 to 160"),
                           ("sheet-scene", "the whole picture"), ("legs-vs-main", "against main, with the x8 difference"),
                           ("legs-vs-226", "against ours with every change off, with the x8 difference")):
            src = f"tcrop/read/{row}-{name}.jpg"
            if os.path.exists(os.path.join(OUT, src)):
                h.append(f"<p><small>{e(what)}</small><br><a href='{e(src)}'><img src='{e(src)}'></a></p>")
        crops = sorted(f for f in os.listdir(os.path.join(OUT, "tcrop")) if f.startswith(f"{row}-banner-") and f.endswith(".jpg"))
        if crops:
            h.append("<p><small>temporal crops (8 frames a strip): " + " ".join(f"<a href='tcrop/{e(c)}'>{e(c)}</a>" for c in crops) + "</small></p>")
    tw = "tcrop/read/tw-sheet-authors.jpg"
    if os.path.exists(os.path.join(OUT, tw)):
        h.append("<h3>The authors' code on CPU beside main and ours (448x256, 22 frames, one start noise)</h3>"
                 f"<p><small>frames 0, 7, 14, 21 of the three legs</small><br><a href='{tw}'><img src='{tw}'></a></p>")
    h.append(text("authors-vs-device-f8.txt"))
    h.append(text("TABLE.txt"))
    tmp = os.path.join(OUT, "index.html.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(x for x in h if x) + "\n")
    os.replace(tmp, os.path.join(OUT, "index.html"))
    print(f"page: {os.path.join(OUT, 'index.html')} rows {[r[0] for r in rows]}")


if __name__ == "__main__":
    main()
