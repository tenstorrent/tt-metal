#!/usr/bin/env python3
"""Task #1123: the comparison page of the adapter arms beside the full-steps clips and the front-door clips.

  fasth3-cpu python3 -I page1123.py        (run from another directory)

Writes pages/index.html in the output folder. Each card is a clip with its difference video directly below it
(each frame minus the one before, absolute value per colour channel, times 8), its render date, box, release and
source. Clips of other tasks and of the chat agent are copied (read there, never written) into clips/beside/ and
diff/beside/, so the folder plays on its own. Verdicts are TABLE.txt's; this script reads no clip and judges none.
"""
import html
import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

OUT = Path("/home/smarton/fasth3/private/lightx2v-10eros")
S3 = Path("/home/smarton/fasth3/private/sulphur3")
FS = Path("/home/smarton/fasth3/private/full-steps")
CHAT = Path("/home/smarton/chat-run/hf")
TREE = "tree b6a097564b9a"
DENSE = "our driver; every forward dense, the four speed defaults off"
FRONT = "front door (chat agent); as served"

# (job, rendered) of this task's clips, from TABLE.txt and the files' times
MINE = {"s3m100-alley": ("183", "12-02 08:05 PST"), "s3m100-ex4s": ("228", "12-02 10:17 PST"),
        "s3m025-alley": ("194", "12-02 09:17 PST"), "s3m025-ex4s": ("194", "12-02 09:17 PST"),
        "s3m025lx": ("268", "12-02 about 15:20 PST"), "s3m025hf": ("287", "12-02 about 16:25 PST"),
        "v1nlx": ("314", "12-02 about 18:32 PST"), "v1nhf": ("329", "12-02 about 20:13 PST")}
VERDICT = {
    "s3m100": "full steps: does not hold on either clip (RULE-MYSTIC-ON-S3.txt)",
    "s3m025": "full steps: the alley holds; the hedgehog does not hold, by a small margin",
    "s3m025lx": "not clean (hedgehog: blur); shimmer unclear on both clips",
    "s3m025hf": "not clean (hedgehog: blur); shimmer unclear on both clips",
    "v1nlx": "not clean (hedgehog: blur); no shimmer seen on the hedgehog's still sign, unclear on the alley",
    "v1nhf": "not clean (hedgehog: blur); no shimmer seen on the hedgehog's still sign, unclear on the alley",
    "v1nm025lx": "not clean (hedgehog: blur); no shimmer seen on the hedgehog's still sign, unclear on the alley; "
                 "no flicker seen in the crop frames",  # task #1197's two rows: TABLE.txt's verdicts
    "v1nm025hf": "not clean (hedgehog: blur); no shimmer seen on the hedgehog's still sign, unclear on the alley; "
                 "no flicker seen in the crop frames",
}
SHEETS = {"s3m025lx": "s3m025", "s3m025hf": "s3m025", "v1nlx": "v1n", "v1nhf": "v1n",
          "v1nm025lx": "v1nm025", "v1nm025hf": "v1nm025"}
TASKOF = {"v1nm025lx": 1197, "v1nm025hf": 1197}  # the task that rendered an arm, where it is not #1123
LATER = (("v1nm025lx", "f4", "ErosMax full + Mystic 0.25 + LightX2V, 4 forwards"),
         ("v1nm025hf", "f8", "ErosMax full + Mystic 0.25 + HyperFlow, 8 forwards"))


def pst(path):
    return datetime.fromtimestamp(path.stat().st_mtime, ZoneInfo("America/Los_Angeles")).strftime("%m-%d %H:%M PST")


def beside(src, kind):
    """Copy a clip or difference video of another task into this folder; return its link from pages/."""
    dst = OUT / kind / "beside" / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        tmp = dst.with_suffix(".part")
        shutil.copyfile(src, tmp)
        tmp.rename(dst)
    return f"../{kind}/beside/{src.name}"


def index_job(name):
    """The blx04 job of one of our clips: the last record of that name in clips/index.jsonl."""
    job = "not recorded"
    for line in (OUT / "clips" / "index.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("name") == name and r.get("job"):
            job = str(r["job"])
    return job


def mine(arm, case, tail, label):
    name = f"{arm}-{case}-10-{tail}"
    if arm in MINE or f"{arm}-{case}" in MINE:
        job, when = MINE.get(arm) or MINE[f"{arm}-{case}"]
    else:  # a row of task #1197: the job from the clip's record, the time the exported file's
        job, when = index_job(name), pst(OUT / "clips" / f"{name}.mp4")
    extra = [f"verdict of the arm (TABLE.txt): {VERDICT[arm]}"]
    if arm in SHEETS:
        st = SHEETS[arm]
        extra.append(f"<a href='../pairs/{name}-vs-full.mp4'>pair (full steps left)</a>, crop sheets "
                     f"<a href='../crops/adapters/{st}-{case}-frames.png'>frames</a> "
                     f"<a href='../crops/adapters/{st}-{case}-A.png'>A</a> "
                     f"<a href='../crops/adapters/{st}-{case}-B.png'>B</a>")
    else:
        extra.append(f"<a href='../pairs/{name}-vs-s3.mp4'>pair (plain Sulphur 3 left)</a>")
    return dict(label=label, name=name, clip=f"../clips/{name}.mp4", diff=f"../diff/{name}-diff.mp4",
                meta=f"rendered {when} on blx04, job {job}, {TREE}; {DENSE}; task #{TASKOF.get(arm, 1123)}", extra=extra)


def sibling(root, name, dname, label, job, task, when=None):
    clip = root / "clips" / f"{name}.mp4"
    return dict(label=label, name=name, clip=beside(clip, "clips"), diff=beside(root / "diff" / dname, "diff"),
                meta=f"rendered {when or pst(clip)} on blx04, job {job}, {TREE}; {DENSE}; task #{task}", extra=[])


def front(src, key, label, release, meta):
    clip = CHAT / src
    m = meta[key]
    box = m.get("box") or "box not recorded"
    took = f", render {m['render_s']} s" if m.get("render_s") else ""
    return dict(label=label, name=clip.stem, clip=beside(clip, "clips"),
                diff=beside(CHAT / "page" / f"diff-{key}.mp4", "diff"),
                meta=f"written {pst(clip)}, {box}{took}, release {release}; {FRONT}", extra=[])


def card(c):
    v = "controls loop muted preload=metadata"
    extra = "".join(f"<br><small>{e}</small>" for e in c["extra"])
    return (f"<div class=c><b>{html.escape(c['label'])}</b><br><small>{c['name']}</small>"
            f"<video {v} src='{c['clip']}'></video><video {v} src='{c['diff']}'></video>"
            f"<small>{c['meta']}</small>{extra}</div>")


def main():
    meta = json.loads((CHAT / "page" / "meta.json").read_text())
    rel_h3, rel_e = "67bad3cb6", "585a80615"
    scenes = []
    for case, fcase, k, seed, title, kind in (
            ("ex4s", "ex4-i2v", "hh", 44, "Hedgehog start frame (ex4), seed 44", "start frame"),
            ("alley", "alley", "al", 6, "Alley, text prompt, seed 6", "text")):
        s = f"s{seed}"
        fdir = "row44" if case == "ex4s" else "alley"
        full = [
            sibling(FS, f"h3-{case}-10-f49-d-{s}", f"diff-h3-{case}-10-f49-d-{s}.mp4", "Base H3, 49 forwards", "231", 1143),
            sibling(S3, f"s3-{case}-10-f49-d-{s}", f"s3-{case}-10-f49-d-{s}.mp4", "Sulphur 3, 49 forwards",
                    "142" if case == "ex4s" else "140", 1140, "12-02 04:25 PST" if case == "ex4s" else "12-02 04:16 PST"),
            mine("s3m025", case, f"f49-d-{s}", "Sulphur 3 + Mystic 0.25, 49 forwards"),
            mine("s3m100", case, f"f49-d-{s}", "Sulphur 3 + Mystic 1.0, 49 forwards"),
            sibling(FS, f"v1n-{case}-10-f49-d-{s}", f"diff-v1n-{case}-10-f49-d-{s}.mp4", "ErosMax full, 49 forwards", "159", 1143),
            sibling(FS, f"v1nm025-{case}-10-f49-d-{s}", f"diff-v1nm025-{case}-10-f49-d-{s}.mp4",
                    "ErosMax full + Mystic 0.25, 49 forwards", "152", 1143),
        ]
        lx = [front("live/lx-ex4-i2v-10s-s44.mp4" if case == "ex4s" else "alley/lightx2v-alley-s6.mp4", f"{k}-lightx2v",
                    "Base H3 + LightX2V, 4 forwards (the clean end)", rel_h3, meta)]
        hf = [front("live/hf-ex4-i2v-10s-s44.mp4" if case == "ex4s" else "alley/hyperflow-alley-s6.mp4", f"{k}-hyperflow",
                    "Base H3 + HyperFlow, 8 forwards", rel_h3, meta)]
        if case == "ex4s":  # task #1140 rendered plain Sulphur 3 with the adapters on the hedgehog only
            lx.append(sibling(S3, "s3lx-ex4s-10-f4-d-s44", "s3lx-ex4s-10-f4-d-s44.mp4", "Sulphur 3 + LightX2V, 4 forwards", "193", 1140))
            hf.append(sibling(S3, "s3hf-ex4s-10-f8-d-s44", "s3hf-ex4s-10-f8-d-s44.mp4", "Sulphur 3 + HyperFlow, 8 forwards", "226", 1140))
        lx += [mine("s3m025lx", case, f"f4-d-{s}", "Sulphur 3 + Mystic 0.25 + LightX2V, 4 forwards"),
               mine("v1nlx", case, f"f4-d-{s}", "ErosMax full + LightX2V, 4 forwards"),
               front(f"{fdir}/erosmax4-{fcase}-{s}.mp4", f"{k}-erosmax4", "ErosMax low-step file, 4 forwards", rel_e, meta),
               front(f"{fdir}/mystic4-{fcase}-{s}.mp4", f"{k}-mystic4", "ErosMax low-step file + Mystic 0.25, 4 forwards", rel_e, meta)]
        hf += [mine("s3m025hf", case, f"f8-d-{s}", "Sulphur 3 + Mystic 0.25 + HyperFlow, 8 forwards"),
               mine("v1nhf", case, f"f8-d-{s}", "ErosMax full + HyperFlow, 8 forwards"),
               front(f"{fdir}/erosmax8-{fcase}-{s}.mp4", f"{k}-erosmax8", "ErosMax low-step file, 8 forwards (the shimmer end)", rel_e, meta),
               front(f"{fdir}/mystic8-{fcase}-{s}.mp4", f"{k}-mystic8", "ErosMax low-step file + Mystic 0.25, 8 forwards", rel_e, meta)]
        for (arm, f, label), cards in zip(LATER, (lx, hf)):  # after the ErosMax full arm, before the front-door clips
            if (OUT / "clips" / f"{arm}-{case}-10-{f}-d-{s}.mp4").exists():
                cards.insert(len(cards) - 2, mine(arm, case, f"{f}-d-{s}", label))
        scenes.append((title, kind, full, lx, hf))
    absent = [label for arm, f, label in LATER if not any((OUT / "clips").glob(f"{arm}-*.mp4"))]
    clean = [arm for arm in SHEETS if VERDICT[arm].startswith("clean")]

    out = ["<!doctype html><meta charset=utf-8><title>Tasks #1123 and #1197: finetunes on the step adapters</title>",
           "<style>body{font:14px sans-serif;background:#111;color:#ddd;margin:16px;max-width:2000px}"
           "video{width:640px;display:block;margin:2px 0}.c{display:inline-block;vertical-align:top;width:650px;"
           "margin:0 10px 24px 0}small{color:#aaa}h2{margin-top:28px}a{color:#8bf}</style>",
           "<h1>Tasks #1123 and #1197: Sulphur 3 + Mystic, ErosMax and ErosMax + Mystic on LightX2V (4 forwards) and "
           "HyperFlow (8 forwards)</h1>",
           "<p>Under each clip is its difference video: each frame minus the one before, absolute value per colour "
           "channel, times 8. Shimmer shows there as lit texture on things that stand still.</p>",
           "<p>Verdicts are TABLE.txt's, read by RULE.txt, which was written before the clips. "
           + ("Clean by the rule: " + ", ".join(clean) + "." if clean else "No adapter arm is clean.")
           + " An AI read stills, strips and crops. Nobody watched the clips in motion, and nobody judged these "
           "difference videos: they are here for your own look.</p>",
           "<p>All clips: 10 s (243 frames), 1344x768. Our driver's clips ran with every forward dense and the four "
           "speed defaults off. The front-door clips are the chat agent's, rendered as served (serving pins frame 0 "
           "to the start picture), copied here unchanged. "
           + ("Not rendered: " + "; ".join(absent) + ". " if absent else "The ErosMax full + Mystic 0.25 arms "
              "are task #1197's. ")
           + "Files: <a href='../TABLE.txt'>TABLE.txt</a>, "
           "<a href='../RULE.txt'>RULE.txt</a>, <a href='../BESIDE-ARMS.txt'>BESIDE-ARMS.txt</a>, "
           "<a href='../ADDON-EROSMAX.txt'>ADDON-EROSMAX.txt</a>.</p>"]
    n = 0
    for title, kind, full, lx, hf in scenes:
        for head, cards in ((f"{title}: full steps (the references)", full), (f"{title}: LightX2V, 4 forwards", lx),
                            (f"{title}: HyperFlow, 8 forwards", hf)):
            out.append(f"<h2>{html.escape(head)} <small>prompt kind: {kind}</small></h2>")
            out += [card(c) for c in cards]
            n += len(cards)
    page = OUT / "pages" / "index.html"
    page.parent.mkdir(exist_ok=True)
    tmp = page.with_suffix(".part")
    tmp.write_text("\n".join(out) + "\n")
    tmp.rename(page)
    missing = [c[k] for _, _, a, b, d in scenes for c in a + b + d for k in ("clip", "diff") if not (page.parent / c[k]).exists()]
    print(f"wrote {page}: {n} cards, {len(missing)} missing files {missing}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
