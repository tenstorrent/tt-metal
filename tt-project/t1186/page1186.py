#!/usr/bin/env python3
"""t1186: TABLE.txt and the pair page (index.html) of the result folder.

Reads only the text files of the result folder (read/*.txt, RULE.txt, CONCLUSION.txt) and writes TABLE.txt and
index.html beside them. No clip is opened here. Run with `python3 -I` from another folder:
  fasth3-cpu python3 -I tt-project/t1186/page1186.py /home/smarton/fasth3/private/sulphur3/hf8-main
"""
import html
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
READ = OUT / "read"

# the legs of the pair, in page order: key, clip (relative to the result folder), frame-difference video, title, how
LEGS = [
    ("e", "s3hf-ex4s-10-f8-e-s44.mp4", "diff/fd-s3hf-ex4s-10-f8-e-s44.mp4", "tt-metal main",
     "blx04 job 334, main ef845e9eb28a, main's own defaults, nothing of our tree"),
    ("d2", "s3hf-ex4s-10-f8-d2-s44.mp4", "diff/fd-s3hf-ex4s-10-f8-d2-s44.mp4", "our branch, every switchable change off",
     "blx04 job 343, ltx-rt b6a77fd244e6 (today's head); bit-identical to job 226's clip"),
    ("d", "../clips/s3hf-ex4s-10-f8-d-s44.mp4", "diff/fd-s3hf-ex4s-10-f8-d-s44.mp4", "our branch, job 226 (the clip in question)",
     "blx04 job 226, ltx-rt b6a097564b9a, every switchable change off"),
    ("b", "../clips/beside/hf-ex4-i2v-10s-s44.mp4", "diff/fd-hf-ex4-i2v-10s-s44.mp4", "base H3 + HyperFlow 8 as served",
     "not Sulphur 3: the yardstick for a banner that does not change"),
]

# rows of the head table: what, main, ours (job 343 = job 226), base H3 + HyperFlow 8 as served
ROWS = [
    ("banner-l, lowest pcc against the clip's own frame 60 (frames 60-242)", "0.999", "0.349", "0.999"),
    ("banner-r, lowest pcc against the clip's own frame 60", "0.999", "0.194", "0.965"),
    ("banner-l, first frame from which pcc stays under 0.5", "none", "129 (falls from 115)", "none"),
    ("banner-r, first frame from which pcc stays under 0.5", "none", "125 (falls from 114)", "none"),
    ("frame difference x8 in banner-l, frames 24-99 / 100-160 / 161-242", "1.4 / 1.3 / 1.2", "1.4 / 6.7 / 1.4", "1.0 / 0.9 / 0.8"),
    ("frame difference x8 in banner-r, frames 24-99 / 100-160 / 161-242", "1.4 / 1.4 / 1.4", "1.4 / 7.2 / 1.4", "1.0 / 1.0 / 1.2"),
    ("frame difference x8, whole picture, same ranges", "8.9 / 9.2 / 6.6", "9.0 / 10.6 / 7.2", "6.4 / 7.8 / 6.4"),
    ("step inside the temporal crop at frame 117, banner-l / banner-r", "0.106 / 0.105", "1.608 / 1.782", "0.079 / 0.095"),
    ("first frame: mean luma; static text / leaves (first.py)", "123.1; 0.18 / 0.14", "123.0; 0.18 / 0.18", "126.2; 0.14 / 0.18"),
    ("first frame against the start picture (dark.py)", "0.850*pic + 13.8", "0.845*pic + 14.4", "0.860*pic + 15.1"),
    ("sharpness at frames 0 / 24 / 120 (method.py)", "0.95 / 0.95 / 1.08", "0.93 / 0.93 / 1.06", "1.06 / 1.13 / 1.27"),
    ("VBench subject / background / imaging", "0.9832 / 0.9909 / 0.7894", "0.9805 / 0.9591 / 0.7848", "0.9765 / 0.9831 / 0.7889"),
]

PAIR = [
    ("main against ours (job 226 and job 343 give the same numbers), PSNR at frames 0 / 8 / 24 / 60 / 120 / 180 / 242",
     "46.8 / 34.7 / 31.8 / 30.3 / 24.1 / 20.3 / 19.4 dB; lowest 18.2 dB at frame 214; median 23.7 dB"),
    ("main against ours, mean |A-B| at the same frames", "0.7 / 1.4 / 1.8 / 2.2 / 7.4 / 11.2 / 13.0"),
    ("job 343 (today's head) against job 226", "108.1 dB at every frame, |A-B| 0.0; same latent sha256 a2fb0dd10aaa7a09, "
     "same frame crc32 e25b1dc9, same audio sha256 b4451730f3ad59b8"),
    ("start noise on both legs", "video sha256 3cf73970d8b8d41b, audio 2661cf4b2d127018 (job 226's tensors)"),
    ("request on both legs", "case ex4 (hedgehog start picture), seed 44, 1344x768, 243 frames, prompt sha256 f5588a0c87f7, "
     "HyperFlow's 9-point grid from the file (8 forwards), video shift 12, audio shift 3, all 8 forwards dense"),
]

ORDER = ["banner.txt", "tcrop.txt", "diff-s3hf-ex4s-10-f8-e-s44.txt", "diff-s3hf-ex4s-10-f8-d2-s44.txt",
         "diff-s3hf-ex4s-10-f8-d-s44.txt", "diff-hf-ex4-i2v-10s-s44.txt", "legs-226.txt", "legs-today.txt",
         "legs-today-vs-226.txt", "first.txt", "dark.txt", "method.txt", "sheet.txt"]

SHEETS = [
    ("tcrop/read/sheet-banner.jpg", "The banner at frames 60, 80, 100, 121, 160, 200 on each leg"),
    ("tcrop/read/sheet-change.jpg", "Frames 100 to 160 on each leg"),
    ("tcrop/read/sheet-scene.jpg", "The whole picture at frames 0, 24, 60, 120, 200, 242 on each leg"),
    ("tcrop/read/s3hf8-banner-l-f117-zoom.jpg", "Left banner window from frame 117, each leg over its frame difference"),
    ("tcrop/read/s3hf8-banner-r-f117-native.jpg", "Right banner window, frames 117 to 122"),
    ("tcrop/read/s3hf8-banner-r-f200-zoom.jpg", "Right banner window from frame 200"),
]


def table_txt() -> str:
    w = max(len(r[0]) for r in ROWS)
    out = ["Sulphur 3 + HyperFlow 8, case ex4 seed 44, 1344x768, 10 s: tt-metal main against our branch from job 226's start noise",
           "(task 1186; every number below is copied from the files under read/, which follow verbatim)", "",
           f"{'':{w}}  {'tt-metal main (job 334)':24}  {'ours, all off (343 = 226)':26}  base H3 + HyperFlow 8 as served"]
    for what, e, d, b in ROWS:
        out.append(f"{what:{w}}  {e:24}  {d:26}  {b}")
    out.append("")
    for what, val in PAIR:
        out.append(f"{what}:")
        out.append(f"    {val}")
    out.append("")
    out.append("No speed number is read or reported (RULE.txt).")
    for name in ORDER:
        p = READ / name
        if p.exists():
            out += ["", "=" * 100, f"read/{name}", "=" * 100, p.read_text().rstrip("\n")]
    return "\n".join(out) + "\n"


def page() -> str:
    e = html.escape
    conclusion = (OUT / "CONCLUSION.txt").read_text() if (OUT / "CONCLUSION.txt").exists() else "(CONCLUSION.txt not written yet)"
    h = ["<!doctype html><meta charset='utf-8'><title>Sulphur 3 + HyperFlow 8: tt-metal main against our branch</title>",
         "<style>body{font:14px sans-serif;margin:16px;background:#111;color:#ddd}a{color:#8cf}"
         "table{border-collapse:collapse}td,th{border:1px solid #444;padding:4px 8px;vertical-align:top;text-align:left}"
         "video{width:440px;display:block}img{max-width:100%}pre{white-space:pre-wrap;background:#1b1b1b;padding:8px}"
         "small{color:#999}</style>",
         "<h2>Sulphur 3 + HyperFlow 8 (8 forwards), hedgehog start picture, seed 44, 1344x768, 10 s</h2>",
         "<p>One request from one start noise (job 226's), on tt-metal main and on our branch with every switchable change off. "
         "Under each clip is its frame-difference video (|frame n - frame n-1| x8). "
         "Files: <a href='RULE.txt'>RULE.txt</a> (written before any render), <a href='CONCLUSION.txt'>CONCLUSION.txt</a>, "
         "<a href='TABLE.txt'>TABLE.txt</a>, <a href='read/'>read/</a>, <a href='tcrop/'>tcrop/</a>.</p>",
         "<table><tr>"]
    for _, clip, fd, title, how in LEGS:
        h.append(f"<td><b>{e(title)}</b><br><small>{e(how)}</small>"
                 f"<video src='{e(clip)}' controls loop muted preload='metadata'></video>"
                 f"<video src='{e(fd)}' controls loop muted preload='metadata'></video>"
                 f"<small><a href='{e(clip)}'>{e(clip)}</a></small></td>")
    h.append("</tr></table>")
    h.append("<h3>Conclusion</h3><pre>" + e(conclusion) + "</pre>")
    h.append("<h3>Numbers</h3><table><tr><th></th><th>tt-metal main (job 334)</th><th>ours, all off (job 343 = job 226)</th>"
             "<th>base H3 + HyperFlow 8 as served</th></tr>")
    for what, a, d, b in ROWS:
        h.append(f"<tr><td>{e(what)}</td><td>{e(a)}</td><td>{e(d)}</td><td>{e(b)}</td></tr>")
    h.append("</table><table style='margin-top:8px'>")
    for what, val in PAIR:
        h.append(f"<tr><td>{e(what)}</td><td>{e(val)}</td></tr>")
    h.append("</table>")
    h.append("<h3>Stills and crops</h3>")
    for src, cap in SHEETS:
        if (OUT / src).exists():
            h.append(f"<p>{e(cap)} (<a href='{e(src)}'>{e(src)}</a>)<br><img src='{e(src)}' loading='lazy'></p>")
    h.append("<p>Full temporal crops (large): " + ", ".join(
        f"<a href='tcrop/s3hf8-banner-{s}-f{f}.jpg'>banner-{s} from frame {f}</a>" for s in ("l", "r") for f in (60, 117, 200)) + "</p>")
    return "\n".join(h) + "\n"


if __name__ == "__main__":
    (OUT / "TABLE.txt").write_text(table_txt())
    (OUT / "index.html").write_text(page())
    print(f"page1186: wrote {OUT / 'TABLE.txt'} and {OUT / 'index.html'}")
