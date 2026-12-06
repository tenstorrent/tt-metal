#!/usr/bin/env python3
"""Task 1388, the coordinator's dated addition (c) of 12:15 PST 12-05 to the blur rule of 06:25 PST: beside every
fur-window row a second row on the chest-fur-only window, BOX=270,520,120,90 MARGIN=16, by the same perframe.py call on
the same export at frames 8 / 24 / 120, per seed and as the mean, named 'chest fur'. The first-written window
(BOX=100,330,320,240) is the 'head window' in new tables. A second view: it decides nothing.

    chest1388.py rows     perframe on the chest window for the arm's 10 raw and 10 as-served exports (served's too, from
                          this task's own job; Console's rows are task 1357's, copied into the result folder)
    chest1388.py sheets   2x crops of the chest window at frames 8 / 24 / 120 (the check that the chest fills it)
    chest1388.py table    twopass/CHEST-<arm>.txt

The arm is T1388_ARM (a31, b41 or tx), as in measure1388.py. No render, no device. Writes only under the result folder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure1388 as m  # noqa: E402

CHEST = (270, 520, 120, 90)
BOX = ",".join(map(str, CHEST))


def cmd_rows():
    d = m.G / "pf" / "chest"
    d.mkdir(parents=True, exist_ok=True)
    clips = [m.CONSOLE[s] for s in (44, 42, 43)]
    clips += [m.clip(a, s, e) for e in ("raw", "as8") for a in m.ARMS for s in m.SEEDS]
    for c in clips:
        dst = d / (Path(c).stem + ".txt")
        if dst.exists() or not Path(c).exists():
            continue
        text = m.tool(m.CHAT / "perframe.py", [m.PIC, c], {"MARGIN": "16", "BOX": BOX})
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.rename(dst)
        print("pf chest", text.splitlines()[0] if text else "(empty)", flush=True)


def cmd_sheets():
    sys.path.insert(0, str(m.HERE.parent / "t1332"))
    import sheet1332 as sh
    from PIL import Image, ImageDraw

    cell, pad = (CHEST[2] * 2, CHEST[3] * 2), 4
    cols = [(a, f) for a in m.ARMS for f in m.FR]
    sheet = Image.new("RGB", (len(cols) * (cell[0] + pad), len(m.SEEDS) * (cell[1] + pad)), "white")
    d = ImageDraw.Draw(sheet)
    for j, s in enumerate(m.SEEDS):
        for a in m.ARMS:
            for f, im in zip(m.FR, sh.frames(m.clip(a, s), CHEST, m.FR)):
                at = (cols.index((a, f)) * (cell[0] + pad), j * (cell[1] + pad))
                sheet.paste(im.resize(cell, Image.NEAREST), at)
                sh.tag(d, (at[0] + 4, at[1] + 4), f"{a} s{s} f{f}")
    dst = m.G / "crops" / f"q7a-chest-2x-sv-{m.ARM}.jpg"
    sheet.save(dst, quality=93)
    print("chest sheet", dst, sheet.size, flush=True)
    sheet = Image.new("RGB", (len(m.FR) * (cell[0] + pad), 3 * (cell[1] + pad)), "white")
    d = ImageDraw.Draw(sheet)
    for j, s in enumerate((44, 42, 43)):
        for i, im in enumerate(sh.frames(m.CONSOLE[s], CHEST, m.FR)):
            at = (i * (cell[0] + pad), j * (cell[1] + pad))
            sheet.paste(im.resize(cell, Image.NEAREST), at)
            sh.tag(d, (at[0] + 4, at[1] + 4), f"Console s{s} f{m.FR[i]}")
    dst = m.G / "crops" / "console-chest-2x.jpg"
    sheet.save(dst, quality=93)
    print("chest sheet", dst, sheet.size, flush=True)
    # where the window sits in the frame: seed 44, frame 24, both arms, both windows outlined
    for a in m.ARMS:
        im = sh.frames(m.clip(a, 44), (0, 0, m.W, m.H), (24,))[0]
        d = ImageDraw.Draw(im)
        d.rectangle((100, 330, 100 + 320, 330 + 240), outline="yellow", width=2)
        d.rectangle((CHEST[0], CHEST[1], CHEST[0] + CHEST[2], CHEST[1] + CHEST[3]), outline="red", width=2)
        dst = m.G / "crops" / f"q7a-{a}-s44-f24-windows.jpg"
        im.save(dst, quality=90)
        print("windows", dst, flush=True)


def cmd_where():
    """Where both windows sit on the subject at frame 120, where the chest crops show a shadow corner: Console's three
    clips and one seed of each arm."""
    sys.path.insert(0, str(m.HERE.parent / "t1332"))
    import sheet1332 as sh
    from PIL import Image, ImageDraw

    view = (0, 230, 700, 470)
    clips = [(f"Console s{s} f120", m.CONSOLE[s]) for s in (44, 42, 43)]
    clips += [(f"{a} s42 f120", m.clip(a, 42)) for a in m.ARMS]
    sheet = Image.new("RGB", (view[2], len(clips) * (view[3] + 4)), "white")
    d = ImageDraw.Draw(sheet)
    for j, (name, c) in enumerate(clips):
        im = sh.frames(c, view, (120,))[0]
        y = j * (view[3] + 4)
        sheet.paste(im, (0, y))
        d.rectangle((100, 330 - view[1] + y, 420, 570 - view[1] + y), outline="yellow", width=2)
        d.rectangle((CHEST[0], CHEST[1] - view[1] + y, CHEST[0] + CHEST[2], CHEST[1] + CHEST[3] - view[1] + y),
                    outline="red", width=2)
        sh.tag(d, (4, y + 4), name)
    dst = m.G / "crops" / "chest-window-f120-where.jpg"
    sheet.save(dst, quality=90)
    print("where", dst, sheet.size, flush=True)


MOVES = [(dx, dy) for dy in (0, 30) for dx in (0, 30, 60, 90)]
MOVED = m.G / "pf" / "chest" / "console-f120-moved.json"
PICKED = {44: (30, 0)}  # by the look of console-chest-f120-moved-2x.jpg: the shift that leaves fur only; 42, 43 stay


def cmd_moved():
    """Console's chest window at frame 120, where the subject has moved under the fixed window: the frame's window is
    shifted by (dx, dy) while the start picture's window stays on the chest (BOX), the detail computed as perframe.py
    computes it (variance of the Laplacian of the stored Y plane over that of the start picture's BT.601 luma). The
    shift (0, 0) at frames 8 / 24 / 120 must print perframe.py's own figures: the check of this copy of its formula."""
    import json
    import math
    import subprocess

    import numpy as np
    from PIL import Image, ImageDraw

    sys.path.insert(0, str(m.HERE.parent / "t1332"))
    import sheet1332 as sh

    def lap(f):
        return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())

    x, y, bw, bh = CHEST
    pic = Image.open(m.PIC).convert("RGB")
    sc = max(m.W / pic.width, m.H / pic.height)  # perframe.py's cover crop
    nw, nh = max(m.W, math.ceil(pic.width * sc)), max(m.H, math.ceil(pic.height * sc))
    cx, cy = (nw - m.W) // 2, (nh - m.H) // 2
    rgb = np.asarray(pic.resize((nw, nh), Image.LANCZOS).crop((cx, cy, cx + m.W, cy + m.H)), dtype=np.float32)
    yp = 16 + (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 219 / 255
    ref = lap(yp[y:y + bh, x:x + bw])
    cell, pad = (bw * 2, bh * 2), 4
    sheet = Image.new("RGB", (4 * (cell[0] + pad), 3 * 2 * (cell[1] + pad)), "white")
    d = ImageDraw.Draw(sheet)
    res = {}
    for j, s in enumerate((44, 42, 43)):
        c = m.CONSOLE[s]
        assert sh.size(c) == (m.W, m.H), sh.size(c)
        sel = "+".join(f"eq(n\\,{t})" for t in m.FR)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(c), "-vf",
                              f"select='{sel}',extractplanes=y", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray",
                              "-"], capture_output=True, check=True).stdout
        Y = np.frombuffer(raw, np.uint8).reshape(len(m.FR), m.H, m.W).astype(np.float32)
        same = [lap(Y[i][y:y + bh, x:x + bw]) / ref for i in range(len(m.FR))]
        res[str(s)] = {"fixed": same, "moved": {}}
        print(f"Console s{s} fixed window, frames 8 / 24 / 120: {three(same)}", flush=True)
        for k, (dx, dy) in enumerate(MOVES):
            v = lap(Y[2][y + dy:y + dy + bh, x + dx:x + dx + bw]) / ref
            res[str(s)]["moved"][f"{dx},{dy}"] = v
            im = sh.frames(c, (x + dx, y + dy, bw, bh), (120,))[0]
            at = ((k % 4) * (cell[0] + pad), (2 * j + k // 4) * (cell[1] + pad))
            sheet.paste(im.resize(cell, Image.NEAREST), at)
            sh.tag(d, (at[0] + 4, at[1] + 4), f"Console s{s} f120 +{dx},+{dy}: {v:.2f}")
    MOVED.write_text(json.dumps(res, indent=1) + "\n")
    dst = m.G / "crops" / "console-chest-f120-moved-2x.jpg"
    sheet.save(dst, quality=93)
    print("moved", dst, sheet.size, MOVED, flush=True)


def three(v):
    return " / ".join("%.2f" % x if x is not None else "n/a" for x in v)


def cmd_table():
    def row(view, name):
        r = m.pf(view, name)
        return r and ([r["detail"][f] for f in m.FR], r["flicker"], r["still"])

    out = []
    def p(line):
        out.append(line.replace("g31", m.ARM))

    p("Task 1388, second view (decides nothing; the chest window of task 1367): chest fur beside the head window.")
    p("chest fur   = BOX=270,520,120,90 MARGIN=16 (chest fur only)")
    p("head window = BOX=100,330,320,240 MARGIN=16 (the first-written fur window; it also holds the head, the raised")
    p("              arm, spines, flowers and the shelf). Same perframe.py call (sha256 %s)," % m.sha(m.CHAT / "perframe.py"))
    p("same exports, detail at frames 8 / 24 / 120. The chest row decides nothing: no line was written for it before")
    p("a read. The first-written line (Console - 0.30 on the head window: 2.09 / 2.15 / 2.01) and every verdict stand.")
    p("Old Eros (h3-10eros, q7a), hedgehog ex4, first+last frame, 10 s, 1344x768, seeds 42-51; sv = served grid")
    p(f"(nodes {m.NODES['sv']}; this job's served clips), g31 = nodes {m.NODES[m.ARM]}; raw export unless said.")
    p("")
    p("  seed   chest fur sv         chest fur g31        g31 - sv              | head window sv      head window g31")
    mean = {}
    for s in m.SEEDS:
        c = {a: row("chest", m.stem(a, s) + "-raw") for a in m.ARMS}
        h = {a: row("fur", m.stem(a, s) + "-raw") for a in m.ARMS}
        if not all(c.values()) or not all(h.values()):
            p(f"  {s}     rows missing")
            continue
        for k, v in (("c", c), ("h", h)):
            for a in m.ARMS:
                mean.setdefault((k, a), []).append(v[a])
        dl = " / ".join("%+.2f" % (y - x) for x, y in zip(c["sv"][0], c[m.ARM][0]))
        p(f"  {s}     {three(c['sv'][0])}   {three(c[m.ARM][0])}   {dl}   | {three(h['sv'][0])}  {three(h[m.ARM][0])}")
        if s in m.CONSOLE:
            cc, ch = row("chest", m.CONSOLE[s].stem), row("fur", m.CONSOLE[s].stem)
            p(f"         TT Console seed {s}: chest fur {three(cc[0])} | head window {three(ch[0])}")

    def mrow(key, exp=None):
        v = mean.get(key) if exp is None else [row("chest" if key[0] == "c" else "fur", m.stem(key[1], s) + "-" + exp)
                                               for s in m.SEEDS]
        if not v or not all(v):
            return None
        n = len(v)
        return [sum(x[0][i] for x in v) / n for i in range(3)], sum(x[1] for x in v) / n, sum(x[2] for x in v) / n, n

    con = {k: [row(k, m.CONSOLE[s].stem) for s in (44, 42, 43)] for k in ("chest", "fur")}
    conm = {k: ([sum(x[0][i] for x in v) / 3 for i in range(3)], sum(x[1] for x in v) / 3, sum(x[2] for x in v) / 3)
            for k, v in con.items()}
    p("")
    for a in m.ARMS:
        c, h = mrow(("c", a)), mrow(("h", a))
        c8, h8 = mrow(("c", a), "as8"), mrow(("h", a), "as8")
        p(f"  mean {a:3s} raw   chest fur {three(c[0])} | head window {three(h[0])}   ({c[3]} seeds)")
        p(f"       {a:3s} as8   chest fur {three(c8[0])} | head window {three(h8[0])}   (as served)")
    p(f"  TT Console      chest fur {three(conm['chest'][0])} | head window {three(conm['fur'][0])}   (its own clips, seeds 44 42 43)")
    cs, cg = mrow(("c", "sv")), mrow(("c", m.ARM))
    hs, hg = mrow(("h", "sv")), mrow(("h", m.ARM))
    p("  g31 - served, mean: chest fur " + " / ".join("%+.2f" % (y - x) for x, y in zip(cs[0], cg[0]))
      + " | head window " + " / ".join("%+.2f" % (y - x) for x, y in zip(hs[0], hg[0])))
    p("  g31 - Console, mean: chest fur " + " / ".join("%+.2f" % (y - x) for x, y in zip(conm["chest"][0], cg[0]))
      + " | head window " + " / ".join("%+.2f" % (y - x) for x, y in zip(conm["fur"][0], hg[0])))
    if MOVED.exists():
        import json

        mv = json.loads(MOVED.read_text())
        f120 = [mv[str(s)]["moved"]["%d,%d" % PICKED.get(s, (0, 0))] for s in (44, 42, 43)]
        p("  TT Console frame 120, window moved with the subject (crops/console-chest-f120-moved-2x.jpg): "
          + ", ".join("seed %d %.2f (%s)" % (s, v, "moved %+d,%+d px, fixed %.2f" % (*PICKED[s], mv[str(s)]["fixed"][2])
                                              if s in PICKED else "not moved: fur only")
                      for s, v in zip((44, 42, 43), f120)))
        p("    its mean at frame 120: %.2f moved, %.2f fixed; g31 - Console at frame 120 against the moved row: %+.2f"
          % (sum(f120) / 3, conm["chest"][0][2], cg[0][2] - sum(f120) / 3))
    p("")
    p("Still-pixel flicker (perframe 'flicker', frames 24-end, raw export), 10-seed means; still share in brackets")
    p(f"  chest fur:   served {cs[1]:.3f} [{cs[2]:.0f}%], g31 {cg[1]:.3f} [{cg[2]:.0f}%], ratio {cg[1] / cs[1]:.3f};"
      f" Console {conm['chest'][1]:.3f} [{conm['chest'][2]:.0f}%]")
    p(f"  head window: served {hs[1]:.3f} [{hs[2]:.0f}%], g31 {hg[1]:.3f} [{hg[2]:.0f}%], ratio {hg[1] / hs[1]:.3f};"
      f" Console {conm['fur'][1]:.3f} [{conm['fur'][2]:.0f}%]")
    p("  per seed chest fur served " + " ".join("%.2f" % x[1] for x in mean[("c", "sv")]))
    p("  per seed chest fur g31    " + " ".join("%.2f" % x[1] for x in mean[("c", m.ARM)]))
    p("  flicker per unit of detail (mean of 8, 24, 120): chest fur served %.3f, g31 %.3f, Console %.3f"
      % (cs[1] / (sum(cs[0]) / 3), cg[1] / (sum(cg[0]) / 3), conm["chest"][1] / (sum(conm["chest"][0]) / 3)))
    look = m.G / f"chest-look-{m.ARM}.txt"
    p("")
    p("Does the chest fur fill the window at frames 8, 24, 120 (2x crops: crops/q7a-chest-2x-sv-g31.jpg, crops/console-chest-2x.jpg)?")
    p(look.read_text().rstrip() if look.exists() else "  not looked at yet")
    text = ("\n".join(out) + "\n").replace(m.OLD, m.ARM)
    (m.G / f"CHEST-{m.ARM}.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    {"rows": cmd_rows, "sheets": cmd_sheets, "where": cmd_where, "moved": cmd_moved, "table": cmd_table}[sys.argv[1]]()
