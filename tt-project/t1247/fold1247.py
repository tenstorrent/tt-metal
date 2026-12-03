#!/usr/bin/env python3
"""fold1247.py: task #1247's step 4 (RULE.txt sections c and d). CPU only, through fasth3-cpu. The ex6 chain this task
rendered (G: reset when far as a guard, driver arm mrlev085) beside task #1226's kept chains (B as served, C the pick
mlev085; read only), all on their client exports (x264 veryfast crf 17, no sharpen, from the lossless frames).
  export        clip 8 of chain G gets its client export (the driver makes one only for a clip that is a source), in this
                task's own tmp/chainmeas, by the driver copy's own client_frame
  lasts X...    a sheet of the last frames of the named chains' clips, for the scene labels (S1), before any number
  measure X...  rows of the named chains (B, C, G) into rows.json, each under both conversions: "default" (ffmpeg's
                default, as the rows on record) and "accurate" (-vf scale=flags=accurate_rnd+full_chroma_int)
  table         rows.json + labels.txt + labels-g.txt -> the rows by scene (S2, S3, S5, S4's first pass), printed
  guard         what the guard did on each hop of chain G, from the clips' own records
  sheets        per clip of G: last and middle frame beside B's clip of the same number, whole and 1:1 (S4's look)
  early         frame 12 of clips 3, 5, 6, 7, 8, B beside G (extra stills after the look; no clause reads them)
  pair          as served (B, left) against G (right), all 8 clips, the change from the frame before under each
Measure (RULE.txt c): D = variance of the 4-neighbour Laplacian of the grey frame at 672x384 as a share of the first
start picture's (tt-project/t1215/stat8.py's lap and reference); tone = tt-project/t1220/tone1220.py's formulas."""
import json, os, subprocess, sys, types
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
R = Path("/home/smarton/fasth3/data/t1247")
MEAS = R / "tmp" / "chainmeas"
Q = Path("/home/smarton/fasth3/data/t1226")  # read only
OUT = Path("/home/smarton/fasth3/private/lx-chain-runaway/t1247")
REF = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex6/first.jpg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
W, H = 672, 384
ACC = "flags=accurate_rnd+full_chroma_int"
CONV = {"default": ("scale=672:384", None), "accurate": (f"scale=672:384:flags=bicubic+{ACC[6:]}", f"scale={ACC}")}
CHAINS = {"B": ("as served", [Q / "out" / "lxhc", Q / "tmp" / "chainmeas"], "lxhc-ex6_a"),
          "C": ("the pick (mlev085)", [Q / "out" / "lxhc", Q / "tmp" / "chainmeas"], "lxhc-ex6_mlev085"),
          "G": ("reset when far (mrlev085)", [R / "out" / "lxhc", MEAS], "lxhc-ex6_mrlev085")}
LIMIT_ON_RECORD = 1.89  # ex6 join limit of RULE-1244.txt section S (1.5 x chain B's median, default conversion)


def clip(chain, k):
    _, folders, stem = CHAINS[chain]
    name = "lxhc-ex6_a-k1" if k == 1 else f"{stem}-k{k}"
    for f in folders:
        if (f / f"{name}.client.mp4").exists():
            return f / f"{name}.client.mp4"
    return None


def run(cmd):
    return subprocess.run(cmd, capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout


def lap(y):
    y = y.astype(np.float32)
    return float((-4 * y[1:-1, 1:-1] + y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]).var())


def grey(p, conv):
    raw = run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(p), "-vf", CONV[conv][0], "-pix_fmt", "gray", "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def grab(p, conv="accurate", n=None):
    """Frame n at full size as RGB (None: the last frame)."""
    vf = ([f"select=eq(n\\,{n})"] if n is not None else []) + ([CONV[conv][1]] if CONV[conv][1] else [])
    cmd = ["ffmpeg", "-v", "error", "-threads", "4"] + (["-sseof", "-1"] if n is None else []) + ["-i", str(p)]
    cmd += (["-vf", ",".join(vf)] if vf else []) + (["-vsync", "0", "-frames:v", "1"] if n is not None else [])
    raw = run(cmd + ["-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    return np.frombuffer(raw[-1344 * 768 * 3:], np.uint8).reshape(768, 1344, 3)


def tone(a8):
    im = Image.fromarray(a8)
    y = np.asarray(im.convert("L"), np.float32)
    return {"luma": float(y.mean()), "spread": float(y.std()), "sat": float(np.asarray(im.convert("HSV"), np.float32)[..., 1].mean()),
            "dark": 100 * float((y < 24).mean()), "bright": 100 * float((y > 232).mean())}


def cover(img, w=1344, h=768):  # tone1220.py's cover crop
    s = max(w / img.width, h / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    x, y = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))


def measure(chains):
    path = HERE / "rows.json"
    table = json.loads(path.read_text()) if path.exists() else {}
    ref = lap(np.asarray(Image.open(REF).convert("L").resize((W, H), Image.LANCZOS)))
    table["first_picture"] = {"file": REF, "lap": ref, **tone(np.asarray(cover(Image.open(REF).convert("RGB"))))}
    for chain in chains:
        out, prev = {"label": CHAINS[chain][0], "clips": {}}, {}
        for k in range(1, 9):
            p = clip(chain, k)
            if p is None:
                print(f"measure {chain}: clip {k} has no client export, stopped there"); break
            row = {"file": str(p)}
            for conv in CONV:
                f = grey(p, conv)
                assert len(f) == 243, f"{p}: {len(f)} frames"
                r = {"d_first": lap(f[0]) / ref, "d_mid": lap(f[121]) / ref, "d_last": lap(f[-1]) / ref,
                     "first25": float(np.mean([lap(x) for x in f[:25]])) / ref}
                if conv in prev:
                    r["join"] = float(np.abs(f[0].astype(np.int16) - prev[conv].astype(np.int16)).mean())
                prev[conv] = f[-1].copy()
                r.update(tone(grab(p, conv)))
                row[conv] = {a: round(b, 3) for a, b in r.items()}
            out["clips"][str(k)] = row
            print(f"measure {chain} clip {k}: D last default {row['default']['d_last']:.3f} accurate {row['accurate']['d_last']:.3f}", flush=True)
        table[chain] = out
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(table, indent=1)); os.replace(tmp, path)


def labels():
    lab = {}
    for name in ("labels.txt", "labels-g.txt"):
        if not (HERE / name).exists():
            continue
        for line in (HERE / name).read_text().splitlines():
            t = line.split("|")[0].split()
            if len(t) >= 5 and t[0] == "ex6" and t[1] in CHAINS and t[2].isdigit():
                lab[(t[1], int(t[2]))] = t[3]
    for c in ("C", "G"):
        lab[(c, 1)] = lab[("B", 1)]  # clip 1 is shared
    return lab


def bands(a, b):  # clause (g) between two clips' last frames
    miss = []
    if abs(b["luma"] - a["luma"]) > 8: miss.append(f"luma {b['luma'] - a['luma']:+.1f}")
    if abs(b["spread"] / a["spread"] - 1) > 0.10: miss.append(f"spread x{b['spread'] / a['spread']:.2f}")
    if abs(b["sat"] / a["sat"] - 1) > 0.10: miss.append(f"sat x{b['sat'] / a['sat']:.2f}")
    if abs(b["dark"] - a["dark"]) > 3: miss.append(f"under24 {b['dark'] - a['dark']:+.1f}pt")
    if abs(b["bright"] - a["bright"]) > 3: miss.append(f"over232 {b['bright'] - a['bright']:+.1f}pt")
    return miss


def show():
    table, lab = json.loads((HERE / "rows.json").read_text()), labels()
    fp = table["first_picture"]
    print(f"first picture {fp['file']}: luma {fp['luma']:.1f} spread {fp['spread']:.1f} sat {fp['sat']:.1f} under24 {fp['dark']:.1f}% over232 {fp['bright']:.1f}%")
    for conv in CONV:
        print(f"\n===== conversion: {conv} ({'ffmpeg default, as the rows on record' if conv == 'default' else '-vf scale=' + ACC}) =====")
        med_b = float(np.median([r[conv]["join"] for r in table["B"]["clips"].values() if "join" in r[conv]]))
        print(f"join limit: 1.5 x chain B's median join ({med_b:.2f}) = {1.5 * med_b:.2f} under this conversion; on record {LIMIT_ON_RECORD}")
        for chain in CHAINS:
            if chain not in table:
                continue
            rows = {int(k): r[conv] for k, r in table[chain]["clips"].items()}
            print(f"\nchain {chain}, {table[chain]['label']} ({len(rows)} clips)")
            print(" clip scene      D last  D mid  D 0-24  join   luma  spread   sat  under24 over232")
            for k, r in rows.items():
                print(f"  {k}   {lab.get((chain, k), '?'):10s} {r['d_last']:6.2f} {r['d_mid']:6.2f} {r['first25']:6.2f}  {r.get('join', float('nan')):5.2f}  "
                      f"{r['luma']:5.1f}  {r['spread']:5.1f}  {r['sat']:5.1f}  {r['dark']:5.1f}%  {r['bright']:5.1f}%")
            top = max(rows, key=lambda k: rows[k]["d_last"])
            print(f" S2 no clip above 1.6: highest D last {rows[top]['d_last']:.2f} (clip {top}) -> {'ok' if rows[top]['d_last'] <= 1.6 else 'MISS'}")
            if len(rows) == 8:
                print(f" clip 8 against clip 1 (reported, not judged): {rows[8]['d_last'] / rows[1]['d_last']:.2f}")
            scenes = []
            for k in rows:
                s = lab.get((chain, k))
                if s and s != "mixed" and s not in scenes:
                    scenes.append(s)
            for s in scenes:
                ks = [k for k in rows if lab.get((chain, k)) == s]
                if len(ks) < 2:
                    print(f" scene {s}: ends one clip ({ks[0]}), no read"); continue
                a, b = ks[0], ks[-1]
                ratio = rows[b]["d_last"] / rows[a]["d_last"]
                miss = bands(rows[a], rows[b])
                print(f" scene {s} (clips {ks}): D last {' '.join('%.2f' % rows[k]['d_last'] for k in ks)}; S2 last/first {ratio:.2f} -> "
                      f"{'ok' if 0.8 <= ratio <= 1.25 else 'MISS'}{' (short read: under 4 clips apart)' if b - a < 4 else ''}; "
                      f"S3 tone clip {a} -> {b}: {'ok' if not miss else 'MISS ' + '; '.join(miss)}")
            if not any(len([k for k in rows if lab.get((chain, k)) == s]) >= 2 for s in scenes):
                print(" S2: no scene ends two clips: not readable")
            joins = {k: r["join"] for k, r in rows.items() if "join" in r}
            over = [k for k, v in joins.items() if v > 1.5 * med_b]
            print(f" S5 joins into clips {list(joins)}: {' '.join('%.2f' % v for v in joins.values())}; over {1.5 * med_b:.2f}: {over or 'none'}; "
                  f"over {LIMIT_ON_RECORD}: {[k for k, v in joins.items() if v > LIMIT_ON_RECORD] or 'none'}")
            if chain != "B":
                b_rows = {int(k): r[conv] for k, r in table["B"]["clips"].items()}
                flags = []
                for k, r in rows.items():
                    s = lab.get((chain, k))
                    same = [j for j in rows if lab.get((chain, j)) == s and s not in (None, "mixed")]
                    f1 = r["first25"] / b_rows[k]["first25"] if k in b_rows else float("nan")
                    f2 = r["d_last"] / rows[same[0]]["d_last"] if same else float("nan")
                    flags.append(f"clip {k}: 0-24 {f1:.2f} of B's{' <0.8' if f1 < 0.8 else ''}, last {f2:.2f} of the scene's first{' <0.8' if f2 < 0.8 else ''}")
                print(" S4 first pass (orders the look only):\n   " + "\n   ".join(flags))


def guard():
    for k in range(2, 9):
        p = R / "out" / "lxhc" / f"lxhc-ex6_mrlev085-k{k}.json"
        if not p.exists():
            print(f"clip {k}: not kept"); continue
        sp = json.loads(p.read_text())["start_picture"]
        g = sp.get("guard") or {}
        m = g.get("would_need") if g.get("reset") else g
        what = "RESET: no tone match, the frame as sent is the new reference" if g.get("reset") else "MATCH to the current reference"
        print(f"clip {k} (starts from clip {k - 1}'s last frame): {what}; full match {'would need' if g.get('reset') else 'made'} offset "
              f"{m.get('luma_offset', float('nan')):+.2f} luma gain {m.get('luma_gain', float('nan')):.3f} colour gain {m.get('colour_gain', float('nan')):.3f}; "
              f"reference {Path(str(g.get('ref_before') or g.get('ref'))).name}; level {json.dumps(sp.get('level'))[:160]}")


def export():
    name = "lxhc-ex6_mrlev085-k8"
    MEAS.mkdir(parents=True, exist_ok=True)
    os.environ.update(T1247_ROOT=str(MEAS), T1247_DEADLINE="0", T1247_LABEL="lxhc", T1247_FRAME=str(R / "frames" / "ex4-first.png"),
                      T1247_END=str(R / "frames" / "ex4-last.png"))
    for mod in ("ttnn", "models", "models.tt_dit", "models.tt_dit.pipelines", "models.tt_dit.pipelines.minimax_h3",
                "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3", "models.tt_dit.pipelines.minimax_h3.policy",
                "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo", "models.tt_dit.tests", "models.tt_dit.tests.models",
                "models.tt_dit.tests.models.minimax_h3", "models.tt_dit.tests.models.minimax_h3.common",
                "models.tt_dit.tests.models.minimax_h3.common_av"):
        sys.modules[mod] = types.ModuleType(mod)
    sys.modules["models.tt_dit.pipelines.minimax_h3"].pipeline_minimax_h3 = sys.modules["models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3"]
    sys.modules["models.tt_dit.pipelines.minimax_h3"].policy = sys.modules["models.tt_dit.pipelines.minimax_h3.policy"]
    sys.modules["models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo"].MiniMaxH3TurboPipeline = object
    sys.modules["models.tt_dit.tests.models.minimax_h3.common"].GALAXY_MESHES = [((4, 8), {})]
    sys.modules["models.tt_dit.tests.models.minimax_h3.common_av"].weights_dir = lambda *a, **k: None
    sys.path.insert(0, str(HERE))
    import drive_t1247 as d
    src = R / "out" / "lxhc"
    assert (src / f"{name}.json").exists(), f"{name}: not kept (no json)"
    for ext in ("yuv", "pin.png"):
        dst = MEAS / f"{name}.{ext}"
        if not dst.is_symlink():
            os.symlink(src / f"{name}.{ext}", dst)
    rgb = d.client_frame(name)
    print(f"export {name}: {MEAS / (name + '.client.mp4')} last frame mean {rgb.mean():.2f}")


def tile(a8, text, size=None, box=None):
    im = Image.fromarray(a8)
    im = im.crop(box) if box else im
    im = im.resize(size, Image.LANCZOS) if size else im
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 16)
    d.rectangle((0, 0, d.textlength(text, font=f) + 10, 24), fill=(0, 0, 0))
    d.text((5, 3), text, fill=(255, 255, 255), font=f)
    return im


def grid(tiles, cols, path):
    w, h = tiles[0].size
    im = Image.new("RGB", (w * cols, h * ((len(tiles) + cols - 1) // cols)))
    for i, t in enumerate(tiles):
        im.paste(t, ((i % cols) * w, (i // cols) * h))
    im.save(path, quality=92)
    print(f"sheet {path} ({im.size[0]}x{im.size[1]}, {len(tiles)} tiles, {cols} a row)")


def lasts(chains):
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    for chain in chains:
        ks = [k for k in range(1, 9) if clip(chain, k)]
        grid([tile(grab(clip(chain, k)), f"{chain} clip {k} last frame", size=(448, 256)) for k in ks], 4, OUT / "sheets" / f"t1247-{chain}-lasts.jpg")


def sheets():
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    mid = (336, 192, 1008, 576)  # the middle 672x384 at 1:1
    for k in range(2, 9):
        b, g = clip("B", k), clip("G", k)
        if not (b and g):
            print(f"sheets: clip {k} missing"); continue
        fr = {(c, n): grab(p, n=n) for c, p in (("B", b), ("G", g)) for n in (242, 121)}
        name = {242: "last frame", 121: "middle frame"}
        order = [("B", 242), ("G", 242), ("B", 121), ("G", 121)]
        grid([tile(fr[c, n], f"{c} clip {k} {name[n]}", size=(672, 384)) for c, n in order], 2, OUT / "sheets" / f"t1247-c{k}-whole.jpg")
        grid([tile(fr[c, n], f"{c} clip {k} {name[n]} 1:1", box=mid) for c, n in order], 2, OUT / "sheets" / f"t1247-c{k}-crop.jpg")


def early(ks=(3, 5, 6, 7, 8), n=12):
    """Added after the look of S4 (which reads last and middle frames): frame n of the clips S4's first pass named on
    frames 0-24, B beside G, whole and 1:1. Extra stills, no clause of RULE.txt reads them."""
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    mid = (336, 192, 1008, 576)
    fr = {(c, k): grab(clip(c, k), n=n) for k in ks for c in "BG"}
    order = [(c, k) for k in ks for c in "BG"]
    grid([tile(fr[c, k], f"{c} clip {k} frame {n}", size=(672, 384)) for c, k in order], 2, OUT / "sheets" / f"t1247-early-f{n}-whole.jpg")
    grid([tile(fr[c, k], f"{c} clip {k} frame {n} 1:1", box=mid) for c, k in order], 2, OUT / "sheets" / f"t1247-early-f{n}-crop.jpg")


def side(inputs, label, tag):  # tt-project/t1226/fold1226.py's side: colour on top, the change from the frame before x 8 under it
    text = lambda t: f"drawtext=fontfile={FONT}:text='{t}  %{{n}}':x=6:y=4:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.4"
    return ("".join(inputs) + f"concat=n={len(inputs)}:v=1,scale=640:366,format=yuv420p,split=3[{tag}t][{tag}x][{tag}y];"
            f"[{tag}t]{text(label)}[{tag}top];"
            f"[{tag}y]tpad=start=1:start_mode=clone[{tag}yd];"
            f"[{tag}x][{tag}yd]blend=all_mode=difference:shortest=1,lutyuv=y='min(16+val*8,235)':u=128:v=128,{text('change from the frame before x 8')}[{tag}bot];")


def pair(ks=None):
    (OUT / "pairs").mkdir(parents=True, exist_ok=True)
    ks = ks or list(range(1, 9))
    cmd, fc = ["ffmpeg", "-v", "error", "-y", "-threads", "4"], ""
    for c in ("B", "G"):
        for k in ks:
            cmd += ["-i", str(clip(c, k))]
    span = f"clips {ks[0]}-{ks[-1]} (a join every 243 frames)" if len(ks) > 1 else f"clip {ks[0]}"
    for s, (tag, name) in enumerate((("l", "as served"), ("r", "reset when far"))):
        fc += side([f"[{s * len(ks) + i}:v]" for i in range(len(ks))], f"{name}, {span}", tag)
    fc += "[ltop][rtop]hstack[top];[lbot][rbot]hstack[bot];[top][bot]vstack[v]"
    out = OUT / "pairs" / (f"t1247-ex6-chainpair-as-served-vs-reset-when-far{'' if len(ks) == 8 else '-c' + '-'.join(map(str, ks))}.mp4")
    tmp = out.with_suffix(".tmp.mp4")
    subprocess.run(cmd + ["-filter_complex", fc, "-map", "[v]", "-an", "-r", "24", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                          "-pix_fmt", "yuv420p", str(tmp)], check=True, stdin=subprocess.DEVNULL)
    os.replace(tmp, out)
    print(f"pair {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    {"export": export, "measure": lambda: measure(args), "table": show, "guard": guard, "lasts": lambda: lasts(args), "sheets": sheets, "early": early,
     "pair": lambda: pair([int(a) for a in args])}[what]()
