#!/usr/bin/env python3
"""Task 1407 post step helpers (CPU only; run with -I through harness/bin/fasth3-cpu).

  pair OUT.mp4 LT LEFT.mp4 RT RIGHT.mp4      pair video, 1280 wide: colour on top, frame minus previous x8 under each
  frame OUT.png CLIP.yuv N [X,Y,W,H]         one lossless frame (or its window at 2x) as a PNG
  crops OUT.png X,Y,W,H F,F,... label=CLIP.yuv ...   2x crops of a window at the given frames, one row a clip
  table                                      the rows by RULE-NEARCOPY (env R = results folder, O = the job's output)
"""
import glob, json, os, re, subprocess, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this folder's own scripts (under -I it is not on the path)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
W, H = 1344, 768
R = os.environ.get("R", "/home/smarton/fasth3/private/mystic-twopass")
O = os.environ.get("O", "/home/smarton/fasth3/data/t1407/out/mys")
# the one pass as served an arm is judged against (RULE-NEARCOPY and its additions)
REF = {"H3": "H1", "H4p": "H14", "H4t": "H14", "H4e": "H14", "H4x": "H14",
       "A2": "A1", "Fe": "A1", "Fb": "A1", "Fr2": "A1", "Fd2": "A1"}
BESIDE = {"H2": "H1", "A3": "A1", "H14": "H1"}  # told beside, no line
WHAT = {"H1": "one pass 8 Euler, text alone (as served)", "H2": "one pass 8 Euler, picture in the prompt",
        "H3": "8+3 LCM, text alone", "H4p": "4+3 LCM, picture in the prompt", "H4t": "4+3 LCM, text alone",
        "H14": "one pass 4 Euler, picture in the prompt (as served)", "H4e": "4+3 Euler, picture in the prompt",
        "H4x": "4+3 Euler, text alone", "A1": "one pass 4 Euler (as served)", "A2": "4+3 LCM", "A3": "one pass 8 Euler",
        "Fe": "4+3 Euler", "Fb": "4+3 LCM, bicubic upscale", "Fr2": "4+2 LCM", "Fd2": "4+3 LCM, refine denoise 0.2"}


def clean(s):
    return re.sub(r"[^A-Za-z0-9 +._=/()-]", "", s)


def pair(out, lt, left, rt, right):
    tile = "scale=640:366,format=yuv420p"
    box = "fontfile=%s:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4:x=8:y=8" % FONT
    diff = "format=gray,tblend=all_mode=difference,lutyuv=y='clip(val*8,0,255)',format=yuv420p"

    def txt(s):
        return "drawtext=%s:text='%s'" % (box, clean(s))

    fc = (f"[0:v]{tile},split[l0][l1];[1:v]{tile},split[r0][r1];[l0]{txt(lt)}[lt];[r0]{txt(rt)}[rt];"
          f"[l1]{diff},{txt('frame minus previous x8 ' + lt)}[ld];[r1]{diff},{txt('frame minus previous x8 ' + rt)}[rd];"
          "[lt][rt]hstack=inputs=2[top];[ld][rd]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]")
    tmp = out + ".tmp.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", left, "-i", right, "-filter_complex", fc,
                    "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-x264-params", "mbtree=0", "-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, out)
    print("pair video", out, os.path.getsize(out), flush=True)


def yuv_rgb(path, i):
    from PIL import Image
    fs = W * H * 3 // 2
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    b = np.asarray(mm[i * fs:(i + 1) * fs])
    y = b[:W * H].reshape(H, W)
    u = b[W * H:W * H + W * H // 4].reshape(H // 2, W // 2)
    v = b[W * H + W * H // 4:].reshape(H // 2, W // 2)
    im = Image.merge("YCbCr", (Image.fromarray(y), Image.fromarray(u).resize((W, H), Image.BILINEAR),
                               Image.fromarray(v).resize((W, H), Image.BILINEAR)))
    return im.convert("RGB")


def frame(out, clip, n, box=None):
    from PIL import Image
    im = yuv_rgb(clip, n)
    if box:
        x, y, w, h = box
        im = im.crop((x, y, x + w, y + h)).resize((2 * w, 2 * h), Image.LANCZOS)
    im.save(out)
    print("frame", out, im.size)


def crops(out, box, frames, items):
    from PIL import Image, ImageDraw, ImageFont
    x, y, w, h = box
    font = ImageFont.truetype(FONT, 15)
    sheet = Image.new("RGB", (len(frames) * (2 * w + 4) + 4, len(items) * (2 * h + 26) + 4), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for r, it in enumerate(items):
        label, _, clip = it.partition("=")
        for c, f in enumerate(frames):
            im = yuv_rgb(clip, f).crop((x, y, x + w, y + h)).resize((2 * w, 2 * h), Image.LANCZOS)
            px, py = 4 + c * (2 * w + 4), 4 + r * (2 * h + 26)
            dr.text((px, py + 2), f"{label} f{f}", fill=(255, 255, 255), font=font)
            sheet.paste(im, (px, py + 22))
    sheet.save(out)
    print("crops", out, sheet.size)


# ---------------------------------------------------------------- table
def pf(win, n):
    p = f"{R}/pf/{win}/{n}.txt"
    if not os.path.exists(p):
        return {}
    out, fr = {}, []
    for ln in open(p):
        t = ln.split()
        if "flicker" in t:
            out["still"] = float(t[t.index("still") + 1].rstrip("%"))
            out["flicker"] = float(t[t.index("flicker") + 1])
        elif t[:2] == ["frame", ":"]:
            fr = [int(v) for v in t[2:]]
        elif t[:1] == ["detail:"]:
            out["detail"] = dict(zip(fr, [float(v) for v in t[1:]]))
        elif t[:2] == ["luma", ":"]:
            out["luma"] = dict(zip(fr, [float(v) for v in t[2:]]))
    return out


def load():
    from sul1407 import sul
    nc = {}
    p = f"{R}/rows/nearcopy.jsonl"
    for l in open(p) if os.path.exists(p) else []:
        r = json.loads(l)
        if "error" not in r:
            nc[os.path.basename(r["path"])[:-4]] = r
    cad = {}
    p = f"{R}/rows/cadence.txt"
    for l in open(p) if os.path.exists(p) else []:
        m = re.match(r"(\S+?)-raw\.mp4\s+frames (\d+) pulse ([\d.]+) held (\d+)% period (\d+) \(x([\d.]+)\)", l)
        if m:
            cad[m.group(1)] = {"pulse": float(m.group(3)), "held": int(m.group(4)), "period": int(m.group(5)), "ratio": float(m.group(6))}
    clips = {}
    for j in sorted(glob.glob(f"{O}/mys-*.json")):
        rec = json.load(open(j))
        n = rec["name"]
        case, _, arm, seed = rec["token"].split("-")
        c = {"name": n, "case": case, "arm": arm, "seed": int(seed[1:]), "rec": rec}
        if n in nc:
            d = np.asarray(nc[n]["whole"]["d"], float)
            s = sul(d)
            c.update(near25=100 * s["near25"], near15=100 * s["near15"], period=s["period"], share=s["share"], ph3=s["ph3"],
                     ph4=s["ph4"], bar3=s["bar3"], meand=float(d.mean()), median=float(np.median(d)),
                     win25=100 * nc[n]["win"]["near_share"])
        c["cad"] = cad.get(n)
        b = f"{R}/bg/{n}.json"
        if os.path.exists(b):
            c["kept"] = json.load(open(b)).get("kept_min")
        fur, whole = pf("fur", n), pf("whole", n)
        if fur:
            c["fur_flicker"], c["fur_detail"] = fur.get("flicker"), fur.get("detail", {})
        if whole:
            c["luma120"], c["whole_flicker"] = whole.get("luma", {}).get(120), whole.get("flicker")
        f1 = f"{R}/first/{n}.txt"
        if os.path.exists(f1):
            m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", open(f1).read())
            if m:
                c["text"], c["leaves"] = float(m.group(1)), float(m.group(2))
        y = f"{O}/{n}.yuv"
        if case == "alley" and os.path.exists(y):
            mm = np.memmap(y, dtype=np.uint8, mode="r")
            fs = W * H * 3 // 2
            c["ymean"] = {f: round(float(mm[f * fs:f * fs + W * H].mean()), 2) for f in (0, 120, 242)}
        ns = rec.get("noise_sha256") or [{}]
        ls = rec.get("lowres_noise_sha256") or [{}]
        c["noise"] = (ns[0].get("video") or "")[:10]
        c["low_noise"] = (ls[0].get("out") or "")[:10]
        clips[(case, arm, c["seed"])] = c
    return clips


def g(c, k, fmt="%.2f", miss="   -"):
    v = c.get(k) if c else None
    return miss if v is None else fmt % v


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def table():
    clips = load()
    out = {"clips": {}, "lines": {}, "seconds": {}}
    for case, title in (("ex4", "HEDGEHOG (ex4 start picture)"), ("alley", "ALLEY (text job)")):
        seeds = sorted({k[2] for k in clips if k[0] == case})
        arms = [a for a in WHAT if any((case, a, s) in clips for s in seeds)]
        if not arms:
            continue
        print(f"\n== {title}: 10 s 1344x768, v1tm025, tree f0920c13c067, decode overlap 32; near-copy and motion from the lossless frames,")
        print("   flicker / kept / luma / detail from the raw export (x264 veryfast crf 17, mbtree=0, no filter, no sharpen)")
        for s in seeds:
            one = {clips[(case, a, s)]["noise"] for a in arms if (case, a, s) in clips and not clips[(case, a, s)]["rec"].get("two_passes")}
            two = {clips[(case, a, s)]["low_noise"] for a in arms if (case, a, s) in clips and clips[(case, a, s)]["rec"].get("two_passes")}
            print(f"\n seed {s}: one-pass noise {sorted(one)} | two-pass small-pass noise {sorted(two)}"
                  + ("" if len(one) <= 1 and len(two) <= 1 else "   <-- UNEQUAL NOISE: cannot be decided"))
            if case == "ex4":
                print("  arm  what                                             | near25 near15 | period(share) | mod-3 phases   bar | cadence.py held per(x)   | fur fl  text leaves | kept_min | luma120 | fur detail 8/24/120 | sec")
            else:
                print("  arm  what                                             | near25 near15 | period(share) | mod-3 phases   bar | cadence.py held per(x)   | mean diff | kept_min | Y mean f0/120/242     | sec")
            for a in arms:
                c = clips.get((case, a, s))
                if not c:
                    continue
                rec = c["rec"]
                cd = c.get("cad") or {}
                ph = " ".join("%.2f" % v for v in c.get("ph3", [])) or "-"
                head = (f"  {a:4s} {WHAT[a][:48]:48s} | {g(c, 'near25', '%5.1f')}% {g(c, 'near15', '%5.1f')}% | {g(c, 'period', '%5.2f')} ({g(c, 'share', '%.2f')}) | "
                        f"{ph:14s} {'holds' if c.get('bar3') else 'MISS ' if 'bar3' in c else '  -  '} | "
                        f"held {cd.get('held', '-'):>2}% p{cd.get('period', '-')} (x{cd.get('ratio', 0):.2f}) pulse {cd.get('pulse', 0):.2f} | ")
                sec = f"{rec['render_s']:.1f}" + ("" if rec.get("timed") else "*")
                if case == "ex4":
                    fd = c.get("fur_detail") or {}
                    print(head + f"{g(c, 'fur_flicker')} {g(c, 'text')} {g(c, 'leaves')} | {g(c, 'kept', '%.4f')} | {g(c, 'luma120', '%6.2f')} | "
                          + "/".join("%.2f" % fd[f] if f in fd else "-" for f in (8, 24, 120)) + f" | {sec}")
                else:
                    ym = c.get("ymean") or {}
                    print(head + f"{g(c, 'meand', '%.3f')} | {g(c, 'kept', '%.4f')} | " + "/".join(str(ym.get(f, "-")) for f in (0, 120, 242)) + f" | {sec}")
                out["clips"][c["name"]] = {k: v for k, v in c.items() if k not in ("rec",)} | {
                    "render_s": rec["render_s"], "timed": rec.get("timed"), "warnings": rec.get("warnings")}
        # the rule's lines per arm
        print(f"\n -- lines of RULE-NEARCOPY, {title.split()[0].lower()} (arm against its one pass as served, same seeds)")
        for a in arms:
            ref = REF.get(a) or BESIDE.get(a)
            if not ref:
                continue
            both = [s for s in seeds if (case, a, s) in clips and (case, ref, s) in clips]
            if not both:
                print(f"  {a} against {ref}: no seed with both clips: cannot be decided")
                continue
            A = [clips[(case, a, s)] for s in both]
            B = [clips[(case, ref, s)] for s in both]
            L = {}
            L["a1"] = all(x.get("near25") is not None and y.get("near25") is not None and x["near25"] <= y["near25"] + 1.0 for x, y in zip(A, B))
            L["a2"] = all(x.get("near15") is not None and y.get("near15") is not None and x["near15"] <= y["near15"] + 1.0
                          and (x.get("bar3") or not y.get("bar3")) for x, y in zip(A, B))
            cells = [f"(a1) near25 " + " ".join(f"s{s} {g(x, 'near25', '%.1f')}/{g(y, 'near25', '%.1f')}" for s, x, y in zip(both, A, B)) + (" holds" if L["a1"] else " MISS"),
                     f"(a2) near15 " + " ".join(f"s{s} {g(x, 'near15', '%.1f')}/{g(y, 'near15', '%.1f')} bar {'ok' if x.get('bar3') else 'no'}/{'ok' if y.get('bar3') else 'no'}"
                                                 for s, x, y in zip(both, A, B)) + (" holds" if L["a2"] else " MISS")]
            if case == "ex4":
                for key, lab in (("fur_flicker", "fur flicker"), ("text", "sign-text flicker"), ("leaves", "leaves flicker")):
                    ma, mb = mean([x.get(key) for x in A]), mean([y.get(key) for y in B])
                    ok = ma is not None and mb is not None and ma < 1.03 * mb
                    L["c:" + key] = ok
                    cells.append(f"(c) {lab} {ma if ma is None else round(ma, 3)}/{mb if mb is None else round(mb, 3)}" + (" holds" if ok else " MISS"))
                ma, mb = mean([x.get("kept") for x in A]), mean([y.get("kept") for y in B])
                L["d"] = ma is not None and mb is not None and mb - ma < 0.005
                cells.append(f"(d) kept_min {ma if ma is None else round(ma, 4)}/{mb if mb is None else round(mb, 4)}" + (" holds" if L["d"] else " MISS"))
                ma, mb = mean([x.get("luma120") for x in A]), mean([y.get("luma120") for y in B])
                L["e"] = ma is not None and mb is not None and ma >= mb - 2.0
                cells.append(f"(e) luma f120 {ma if ma is None else round(ma, 2)}/{mb if mb is None else round(mb, 2)}" + (" holds" if L["e"] else " MISS"))
            else:
                ma, mb = mean([x.get("meand") for x in A]), mean([y.get("meand") for y in B])
                L["f"] = ma is not None and mb is not None and ma >= 0.8 * mb
                cells.append(f"(f) motion {ma if ma is None else round(ma, 3)}/{mb if mb is None else round(mb, 3)}" + (" holds" if L["f"] else " MISS"))
                cells.append("(b) face: by the look (crops)")
            kind = "told beside, no line" if a in BESIDE else ("every measured line holds" if all(L.values()) else "MISS: " + ",".join(k for k, v in L.items() if not v))
            print(f"  {a} against {ref} on seeds {both} (arm/one pass): " + "; ".join(cells) + f"  => {kind}")
            out["lines"][f"{case}:{a}"] = {"ref": ref, "seeds": both, "lines": L, "beside": a in BESIDE}
        # seconds a clip, timed clips only, with the reconcile
        print(f"\n -- seconds a clip, {title.split()[0].lower()} (render_s of the timed clips: the first clip of the process and of each shape left out)")
        for a in arms:
            T = [clips[(case, a, s)]["rec"] for s in seeds if (case, a, s) in clips and clips[(case, a, s)]["rec"].get("timed")]
            if not T:
                print(f"  {a}: no timed clip")
                continue
            r = T[-1]
            steps = sum(r["step_s"])
            sec = r.get("sections_s") or {}
            resid = r["render_s"] - r["to_denoise_s"] - steps
            ms = mean([x["render_s"] for x in T])
            print(f"  {a:4s} mean {ms:.2f} s over {len(T)} clips; last: {r['render_s']:.2f} = to first forward {r['to_denoise_s']:.2f} + {len(r['step_s'])} forwards {steps:.2f} "
                  f"({' '.join('%.2f' % x for x in r['step_s'])}) + after the last forward {resid:.2f}; sections {json.dumps(sec)}")
            out["seconds"][f"{case}:{a}"] = {"mean_s": round(ms, 3), "n": len(T), "last": {"render_s": r["render_s"], "to_denoise_s": r["to_denoise_s"],
                                             "step_s": r["step_s"], "after_s": round(resid, 3), "sections_s": sec}}
    os.makedirs(f"{R}/rows", exist_ok=True)
    json.dump(out, open(f"{R}/rows/table.json", "w"), indent=1, default=str)
    warn = [(c["name"], c["rec"].get("warnings")) for c in clips.values() if c["rec"].get("warnings")]
    print("\nwarnings in the records:", warn or "none")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "pair":
        pair(*a[1:6])
    elif a[0] == "frame":
        frame(a[1], a[2], int(a[3]), [int(v) for v in a[4].split(",")] if len(a) > 4 else None)
    elif a[0] == "crops":
        crops(a[1], [int(v) for v in a[2].split(",")], [int(v) for v in a[3].split(",")], a[4:])
    elif a[0] == "table":
        table()
    else:
        sys.exit(__doc__)
