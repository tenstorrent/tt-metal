#!/usr/bin/env python3
"""fold1226.py: task #1226's chains read on the chat's scale and checked against RULE-EXT.txt, RULE.txt and RULE-TONE.txt.
CPU only, no device, no model. Reads task #1205's kept clips (read only) and this task's own; writes only under
/home/smarton/fasth3/data/t1226/tmp/chainmeas (the client export of a chain's last clip) and
/home/smarton/fasth3/private/lx-chain-runaway/t1226 (links, rows, sheets) and .../pairs (the pair).

  fold1226.py export <clip name> [...]   a chain's last clip as a client gets it (the driver's own client_frame, unchanged,
                                         imported on stubs: frame-0 pin, x264 veryfast crf 17, ffmpeg's default grab)
  fold1226.py measure [chain ...]        D, first25, joins (tt-project/t1215/stat8.py), tone (tt-project/t1220/tone1220.py),
                                         static flicker (t1215/flick.py's formula), the join glide (t1220/dip1220.py's),
                                         then the rule clauses; rows.json and rows.txt
  fold1226.py sheets [chain ...]         stills for the look: whole frames, 1:1 crops, both sides of each join
  fold1226.py pair                       the same-noise pair on the second picture, as served | the pick

The grab is ffmpeg's default colour conversion, as in task #1205's as-served arm: it loses about 1.3 grey levels of mean
luma a hop (tasks #1216, #1205), so luma mean is printed raw and net (plus 1.3 x (k-1) for clip k).
Run every call through tt-project/harness/bin/fasth3-cpu with the tree's python_env."""
import hashlib, json, os, subprocess, sys, types
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
R = Path("/home/smarton/fasth3/data/t1226")
MEAS = R / "tmp" / "chainmeas"
SRC = [R / "out" / "lxhc", MEAS, Path("/home/smarton/fasth3/data/t1205/out/lxhc"), Path("/home/smarton/fasth3/data/t1205/tmp/chainmeas")]
P = Path("/home/smarton/fasth3/private/lx-chain-runaway")
OUT = P / "t1226"
INPUTS = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs"
HOP = 1.3  # grey levels of mean luma the default grab loses a hop
NET_PLAIN = f"raw + {HOP} x hops: the default ffmpeg grab's loss adds up along an untreated chain"
NET_MATCH = "same as raw: the tone match sets each fed-back picture's mean back to the first picture's, so the grab's loss does not add up"
CHAINS = {
    "ex4-mlev085": {"case": "ex4", "n": 16, "arm": "mlev085", "first": "lxhc-a-k1", "stem": "lxhc-mlev085",
                    "label": "A  hedgehog (ex4), the pick"},
    "ex6-a": {"case": "ex6", "n": 8, "arm": "a", "first": "lxhc-ex6_a-k1", "stem": "lxhc-ex6_a",
              "label": "B  second picture (ex6), as served"},
    "ex6-mlev085": {"case": "ex6", "n": 8, "arm": "mlev085", "first": "lxhc-ex6_a-k1", "stem": "lxhc-ex6_mlev085",
                    "label": "C  second picture (ex6), the pick"},
    "ex4-mlev080": {"case": "ex4", "n": 16, "arm": "mlev080", "first": "lxhc-a-k1", "stem": "lxhc-mlev080",
                    "label": "D  hedgehog (ex4), target 0.80"},
    "ex4-s2-mlev085": {"case": "ex4", "n": 8, "arm": "mlev085", "first": "lxhc-s2_a-k1", "stem": "lxhc-s2_mlev085",
                       "label": "E  hedgehog (ex4), the pick, second seed list (144-151)"},
}
# static-background windows (x, y, side) of the 1344x768 frame: ex4's are flick.py's; ex6's are the stone wall right of the
# window frame and the far slope at the left edge (chosen on the first picture, before any clip)
WIN = {"ex4": {"sign": (1150, 300, 192), "leaves": (0, 270, 192)}, "ex6": {"wall": (1100, 540, 192), "slope": (0, 330, 192)}}
JOIN_LIMIT_EX4 = 2.01  # RULE.txt (f): 1.5 x the as-served chain's median join on ex4 (task #1215)
PICK = [0, 2, 4, 6, 8, 12, 16, 24]

sys.path.insert(0, str(HERE.parent / "t1215")); sys.path.insert(0, str(HERE.parent / "t1220"))


def ref_of(case):
    return f"{INPUTS}/{case}/first.jpg"


def clip_name(c, k):
    return c["first"] if k == 1 else f"{c['stem']}-k{k}"


def find(name, ext):
    for root in SRC:
        p = root / f"{name}.{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def link(src, dst):
    if dst.is_symlink() and os.readlink(dst) == str(src):
        return
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def link_chain(key):
    """OUT/<chain>/c<k>.mp4 and last<k>.png for every clip whose client export exists, in order from clip 1."""
    c, d = CHAINS[key], OUT / key
    k, kept_without_export = 1, None
    while k <= c["n"]:
        name = clip_name(c, k)
        mp4 = find(name, "client.mp4")
        if mp4 is None:
            if find(name, "json") is not None:
                kept_without_export = name
            break
        d.mkdir(parents=True, exist_ok=True)
        link(mp4, d / f"c{k}.mp4")
        png = find(name, "client.png")
        if png is not None:
            link(png, d / f"last{k}.png")
        k += 1
    for extra in range(k, c["n"] + 1):
        for f in (d / f"c{extra}.mp4", d / f"last{extra}.png"):
            if f.is_symlink():
                f.unlink()
    return k - 1, kept_without_export


# ---- export -------------------------------------------------------------------------------------------------------------
def export(names):
    MEAS.mkdir(parents=True, exist_ok=True)
    os.environ.update(T1226_ROOT=str(MEAS), T1226_DEADLINE="0", T1226_LABEL="lxhc",
                      T1226_FRAME=str(R / "frames" / "ex4-first.png"), T1226_END=str(R / "frames" / "ex4-last.png"))
    for name in ("ttnn", "models", "models.tt_dit", "models.tt_dit.pipelines", "models.tt_dit.pipelines.minimax_h3",
                 "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3", "models.tt_dit.pipelines.minimax_h3.policy",
                 "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo", "models.tt_dit.tests", "models.tt_dit.tests.models",
                 "models.tt_dit.tests.models.minimax_h3", "models.tt_dit.tests.models.minimax_h3.common",
                 "models.tt_dit.tests.models.minimax_h3.common_av"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["models.tt_dit.pipelines.minimax_h3"].pipeline_minimax_h3 = sys.modules["models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3"]
    sys.modules["models.tt_dit.pipelines.minimax_h3"].policy = sys.modules["models.tt_dit.pipelines.minimax_h3.policy"]
    sys.modules["models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo"].MiniMaxH3TurboPipeline = object
    sys.modules["models.tt_dit.tests.models.minimax_h3.common"].GALAXY_MESHES = [((4, 8), {})]
    sys.modules["models.tt_dit.tests.models.minimax_h3.common_av"].weights_dir = lambda *a, **k: None
    sys.path.insert(0, str(HERE))
    import drive_t1226 as d
    for name in names:
        if (R / "out" / "lxhc" / f"{name}.client.png").exists():
            print(f"export {name}: the device job already made it"); continue
        if not (R / "out" / "lxhc" / f"{name}.json").exists():
            print(f"export {name}: not kept yet (no json), skipped"); continue
        for ext in ("yuv", "pin.png"):
            link(R / "out" / "lxhc" / f"{name}.{ext}", MEAS / f"{name}.{ext}")
        rgb = d.client_frame(name)
        print(f"export {name}: {MEAS / (name + '.client.mp4')} last frame mean {rgb.mean():.2f}", flush=True)


# ---- measure ------------------------------------------------------------------------------------------------------------
def frames_full(clip):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(clip), "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 768, 1344)


def measure_chain(key, n):
    import stat8, tone1220, dip1220
    c, d = CHAINS[key], OUT / key
    ref_path = ref_of(c["case"])
    stat8.REF = ref_path
    ref = stat8.lap(np.asarray(Image.open(ref_path).convert("L").resize((stat8.W, stat8.H), Image.LANCZOS)))
    rows = stat8.stat(str(d))[:n]
    first25, flick, glide = [], {w: [] for w in WIN[c["case"]]}, []
    for k in range(1, n + 1):
        f = stat8.frames(str(d / f"c{k}.mp4"))
        first25.append(round(float(np.mean([stat8.lap(x) for x in f[:25]])) / ref, 3))
        g = frames_full(d / f"c{k}.mp4")[24:].astype(np.int16)
        step = g[1:] - g[:-1]
        mean = step.reshape(len(step), -1).mean(axis=1)[:, None, None]
        for w, (x, y, s) in WIN[c["case"]].items():
            flick[w].append(round(float(np.abs(step[:, y:y + s, x:x + s] - mean).mean()), 3))
        del g, step
        if k > 1:
            last = dip1220.frames(str(d / f"c{k - 1}.mp4"))[-1]
            h = dip1220.frames(str(d / f"c{k}.mp4"), head=25)
            glide.append({"clip": k, "before": round(stat8.lap(last) / ref, 3), "d": [round(stat8.lap(h[i]) / ref, 3) for i in PICK],
                          "cut": round(float(np.abs(h[0].astype(np.int16) - last.astype(np.int16)).mean()), 2),
                          "blend": round(float(np.abs(h[8].astype(np.int16) - h[0].astype(np.int16)).mean()), 2)})
    tone = [tone1220.tone(tone1220.last_frame(str(d / f"c{k}.mp4"))) for k in range(1, n + 1)]
    return {"clips": n, "case": c["case"], "label": c["label"], "ref": ref_path,
            "first_picture_tone": tone1220.tone(tone1220.cover(Image.open(ref_path).convert("RGB"))),
            "d_last": [r["d_last"] for r in rows], "d_mid": [r["d_mid"] for r in rows], "d_first": [r["d_first"] for r in rows],
            "d_min": [r["d_min"] for r in rows], "grey_last": [r["grey_last"] for r in rows], "first25": first25,
            "join": [r["join"] for r in rows if "join" in r], "join_d_step": [r["join_d_step"] for r in rows if "join_d_step" in r],
            "tone": tone, "luma_net": [round(t["luma_mean"] + (0 if c["arm"].startswith("m") else HOP * i), 1) for i, t in enumerate(tone)],
            "luma_net_how": NET_MATCH if c["arm"].startswith("m") else NET_PLAIN, "flicker": flick, "glide": glide,
            "sources": [str(os.readlink(d / f"c{k}.mp4")) for k in range(1, n + 1)]}


def tone_fail(a, b, luma_a=None, luma_b=None):
    out = []
    la, lb = (a["luma_mean"], b["luma_mean"]) if luma_a is None else (luma_a, luma_b)
    if abs(lb - la) > 8:
        out.append(f"luma mean {lb - la:+.1f}")
    for k, name in (("luma_spread", "spread"), ("saturation", "saturation")):
        r = b[k] / a[k] - 1
        if abs(r) > 0.10:
            out.append(f"{name} {r * 100:+.0f}%")
    for k, name in (("dark_share", "under 24"), ("bright_share", "over 232")):
        x = (b[k] - a[k]) * 100
        if abs(x) > 3:
            out.append(f"{name} {x:+.1f} points")
    return out


def judge(key, r, table):
    """The measured clauses of RULE-EXT.txt (1, 2, 4, 5) and RULE.txt a-d, f with RULE-TONE.txt g. Clause 3 / e is the look."""
    d, t, n = r["d_last"], r["tone"], r["clips"]
    full = n == CHAINS[key]["n"]
    over = [i + 1 for i, x in enumerate(d) if x > 1.6]
    ratio = d[-1] / d[0]
    level = 0.8 <= ratio <= 1.25 and not over
    tf = tone_fail(t[0], t[-1])
    tf_net = tone_fail(t[0], t[-1], r["luma_net"][0], r["luma_net"][-1])
    if r["case"] == "ex4":
        limit, limit_from = JOIN_LIMIT_EX4, "task #1215's as-served chain on ex4"
    else:
        b = table.get("ex6-a")
        limit = round(1.5 * float(np.median(b["join"])), 2) if b and b["join"] else None
        limit_from = "1.5 x the as-served row's median join on ex6" + (f" ({float(np.median(b['join'])):.2f})" if limit else " (not measured yet)")
    j = r["join"]
    j_over = [i + 2 for i, x in enumerate(j) if limit is not None and x > limit]
    g = r["grey_last"]
    v = {"clips": n, "full": full, "last_over_first": round(ratio, 3), "highest": max(d), "lowest": min(d), "over_1.6_at": over,
         "ext1_level": level, "ext1_text": ("holds" if level else (f"passes 1.6 at clip {over[0]}" if over else f"last/first {ratio:.2f} outside 0.8-1.25")),
         "ext2_tone_raw": not tf, "ext2_fail_raw": tf, "ext2_tone_net": not tf_net, "ext2_fail_net": tf_net,
         "first25_under_0.8": [i + 1 for i, x in enumerate(r["first25"]) if x < 0.8],
         "d_mid_under_0.8": [i + 1 for i, x in enumerate(r["d_mid"]) if x < 0.8],
         "join_limit": limit, "join_limit_from": limit_from, "ext4_joins": limit is not None and not j_over, "joins_over_at_clip": j_over,
         "rule_a": min(d) >= 0.8 and max(d) <= 1.6, "rule_b_d8": (d[7] <= 1.25 * d[0]) if n >= 8 else None, "rule_b_last": d[-1] <= 1.25 * d[0],
         "rule_c": abs(g[-1] - g[0]) <= 8, "rule_c_grey": [g[0], g[-1]], "rule_d": min(r["d_mid"]) >= 0.8,
         "rule_f": limit is not None and not j_over, "rule_g": not tf}
    if key == "ex6-a":
        v["ext5_control_runs_away"] = not (d[-1] < 1.25 * d[0] and not over)
    return v


def fmt(v, p=2):
    return " ".join(f"{x:.{p}f}" for x in v)


def show(key, r, v):
    t, f = r["tone"], r["first_picture_tone"]
    yn = lambda c: "yes" if c else "NO"
    print(f"\n{r['label']}  [{key}]  {r['clips']} clips{'' if v['full'] else ' (PARTIAL: ' + str(CHAINS[key]['n']) + ' planned)'}")
    print(f"  first picture: luma mean {f['luma_mean']:.1f}, spread {f['luma_spread']:.1f}, saturation {f['saturation']:.1f}, "
          f"under 24 {100 * f['dark_share']:.1f}%, over 232 {100 * f['bright_share']:.1f}%")
    print(f"  D (last frame)   {fmt(r['d_last'])}")
    print(f"  D middle frame   {fmt(r['d_mid'])}")
    print(f"  D frames 0-24    {fmt(r['first25'])}")
    print(f"  D lowest (1/8)   {fmt(r['d_min'])}")
    print(f"  luma mean raw    {fmt([x['luma_mean'] for x in t], 1)}")
    print(f"  luma mean net    {fmt(r['luma_net'], 1)}   ({r['luma_net_how']})")
    print(f"  luma spread      {fmt([x['luma_spread'] for x in t], 1)}")
    print(f"  saturation       {fmt([x['saturation'] for x in t], 1)}")
    print(f"  under 24 %       {fmt([100 * x['dark_share'] for x in t], 1)}")
    print(f"  over 232 %       {fmt([100 * x['bright_share'] for x in t], 1)}")
    for w, x in r["flicker"].items():
        print(f"  flicker {w:8s} {fmt(x)}")
    print(f"  join change      {fmt(r['join'])}   limit {v['join_limit']} ({v['join_limit_from']})")
    print(f"  join D step      {fmt(r['join_d_step'])}")
    print("  glide after each join (D before | frames " + " ".join(map(str, PICK)) + " | cut, blend):")
    for g in r["glide"]:
        print(f"    clip {g['clip']:2d}: {g['before']:.2f} | {fmt(g['d'])} | cut {g['cut']:.2f} blend {g['blend']:.2f}")
    print(f"  RULE-EXT 1 level: {yn(v['ext1_level'])}: {v['ext1_text']} (last/first {v['last_over_first']:.2f}, range {v['lowest']:.2f}-{v['highest']:.2f})")
    print(f"  RULE-EXT 2 tone (g), raw: {yn(v['ext2_tone_raw'])} {', '.join(v['ext2_fail_raw'])}; net of the grab: {yn(v['ext2_tone_net'])} {', '.join(v['ext2_fail_net'])}")
    print(f"     luma {t[0]['luma_mean']:.1f} -> {t[-1]['luma_mean']:.1f} raw ({r['luma_net'][-1]:.1f} net), spread {t[0]['luma_spread']:.1f} -> {t[-1]['luma_spread']:.1f} "
          f"({(t[-1]['luma_spread'] / t[0]['luma_spread'] - 1) * 100:+.1f}%), saturation {t[0]['saturation']:.1f} -> {t[-1]['saturation']:.1f} "
          f"({(t[-1]['saturation'] / t[0]['saturation'] - 1) * 100:+.1f}%), under 24 {100 * t[0]['dark_share']:.1f} -> {100 * t[-1]['dark_share']:.1f}%, "
          f"over 232 {100 * t[0]['bright_share']:.1f} -> {100 * t[-1]['bright_share']:.1f}%")
    print(f"  RULE-EXT 3 first pass: frames 0-24 under 0.8 at clips {v['first25_under_0.8'] or 'none'}; middle frame under 0.8 at clips {v['d_mid_under_0.8'] or 'none'} (the look decides)")
    print(f"  RULE-EXT 4 joins: {yn(v['ext4_joins'])}{' over the limit into clips ' + str(v['joins_over_at_clip']) if v['joins_over_at_clip'] else ''}")
    if "ext5_control_runs_away" in v:
        print(f"  RULE-EXT 5 control: as served {'RUNS AWAY' if v['ext5_control_runs_away'] else 'does not run away'} on this picture")
    print(f"  RULE.txt a {yn(v['rule_a'])} ({v['lowest']:.2f}-{v['highest']:.2f}); b D_8 {yn(v['rule_b_d8']) if v['rule_b_d8'] is not None else '-'}, last {yn(v['rule_b_last'])} "
          f"({v['last_over_first']:.2f}); c {yn(v['rule_c'])} (grey {v['rule_c_grey'][0]:.0f} -> {v['rule_c_grey'][1]:.0f}); d {yn(v['rule_d'])} "
          f"({min(r['d_mid']):.2f}-{max(r['d_mid']):.2f}); f {yn(v['rule_f'])} ({min(r['join']):.2f}-{max(r['join']):.2f}); g {yn(v['rule_g'])}")


def measure(keys):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "rows.json"
    table = json.loads(path.read_text()) if path.exists() else {}
    for key in keys:
        n, waiting = link_chain(key)
        if n < 2:
            print(f"\n[{key}] {n} clip(s) with a client export" + (f"; {waiting} is kept, its export is not made (fold1226.py export {waiting})" if waiting else ""))
            continue
        src = [str(os.readlink(OUT / key / f"c{k}.mp4")) for k in range(1, n + 1)]
        if not (table.get(key) and table[key].get("sources") == src and "luma_net_how" in table[key]):
            table[key] = measure_chain(key, n)
        if waiting:
            print(f"\n[{key}] NOTE: {waiting} is kept but has no client export yet: the row below ends before it")
    for key in CHAINS:  # judged after every chain is measured: ex6's join limit comes from its as-served row
        if key in table:
            table[key]["verdict"] = judge(key, table[key], table)
    tmp = OUT / "rows.json.tmp"
    tmp.write_text(json.dumps(table, indent=1)); os.replace(tmp, path)
    for key in CHAINS:
        if key in table:
            show(key, table[key], table[key]["verdict"])
    # the driver's own client frame of clip 8 against task 1205's CPU export of the same clip (the chain continues from it)
    a, b = SRC[0] / "lxhc-mlev085-k8.client.png", SRC[3] / "lxhc-mlev085-k8.client.png"
    if a.exists() and b.exists():
        print(f"\nclip 8's client frame, this task's against task 1205's: {'identical' if sha(a) == sha(b) else 'DIFFERENT'}")
    old = P / "t1205" / "rows.json"
    if old.exists() and "ex4-mlev085" in table:
        o = json.loads(old.read_text()).get("mlev085", {}).get("d_last", [])
        m = min(len(o), 8)
        print(f"clips 1-{m} of the pick against task 1220's fold: " + ("same" if o[:m] == table["ex4-mlev085"]["d_last"][:m] else f"DIFFER: {o[:m]}"))


# ---- sheets and the pair ------------------------------------------------------------------------------------------------
def grab(clip, n=None, last=False):
    cmd = ["ffmpeg", "-v", "error", "-threads", "4"] + (["-sseof", "-0.5"] if last else []) + ["-i", str(clip)]
    if not last:
        cmd += ["-vf", f"select=eq(n\\,{n or 0})", "-vsync", "0", "-frames:v", "1"]
    raw = subprocess.run(cmd + ["-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return Image.fromarray(np.frombuffer(raw[-1344 * 768 * 3:], np.uint8).reshape(768, 1344, 3))


def grid(tiles, cols, path):
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    im = Image.new("RGB", (w * cols, h * rows))
    for i, t in enumerate(tiles):
        im.paste(t, ((i % cols) * w, (i // cols) * h))
    im.save(path, quality=92)
    print(f"sheet {path} ({im.size[0]}x{im.size[1]}, {len(tiles)} tiles, {cols} a row)")


def sheets(keys):
    import tone1220
    S = P / "sheets"
    table = json.loads((OUT / "rows.json").read_text())
    for key in keys:
        if key not in table:
            continue
        c, d, n = CHAINS[key], OUT / key, table[key]["clips"]
        box = (448, 192, 896, 576)  # the middle 448x384 at 1:1 (armsheet1220.sh's crop)
        soft = (150, 150, 822, 630)  # softsheet1220.sh's 672x480 crop
        first = tone1220.cover(Image.open(ref_of(c["case"])).convert("RGB"))
        picks = sorted({1, 4, 8, 12, 16} & set(range(1, n + 1)) | {n})
        lasts = {k: grab(d / f"c{k}.mp4", last=True) for k in picks}
        grid([first.resize((448, 256), Image.LANCZOS)] + [lasts[k].resize((448, 256), Image.LANCZOS) for k in picks], len(picks) + 1,
             S / f"t1226-{key}-whole.jpg")
        print(f"  whole: first picture, then the last frame of clips {picks}")
        grid([first.crop(box)] + [lasts[k].crop(box) for k in picks], (len(picks) + 2) // 2, S / f"t1226-{key}-crops.jpg")
        print(f"  1:1 crops (middle 448x384): first picture, then the last frame of clips {picks}")
        mids = [k for k in (1, 8, 12, 16) if k <= n]
        grid([grab(d / f"c{k}.mp4", 12).crop(soft) for k in mids] + [grab(d / f"c{k}.mp4", 121).crop(soft) for k in mids], len(mids),
             S / f"t1226-{key}-soft.jpg")
        print(f"  1:1 crops (672x480 at 150,150): frame 12 of clips {mids} above frame 121 of the same clips")
        joins = list(range(9, n + 1)) if key == "ex4-mlev085" else list(range(2, n + 1))
        for a in range(0, len(joins), 4):
            part = joins[a:a + 4]
            tiles = [grab(d / f"c{k - 1}.mp4", last=True).crop(box) for k in part] + [grab(d / f"c{k}.mp4", 0).crop(box) for k in part]
            grid(tiles, len(part), S / f"t1226-{key}-joins-{part[0]}-{part[-1]}.jpg")
            print(f"  joins into clips {part}: the last frame before (top) above the first frame after (bottom), 1:1")


def side(inputs, label, tag):
    """One side of a pair in task 1205's layout: the clips one after the other at 640x366 with a label and frame number
    (top), and the change from the frame before x 8 in grey (bottom)."""
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    text = lambda t: f"drawtext=fontfile={font}:text='{t}  %{{n}}':x=6:y=4:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.4"
    return ("".join(inputs) + f"concat=n={len(inputs)}:v=1,scale=640:366,format=yuv420p,split=3[{tag}t][{tag}x][{tag}y];"
            f"[{tag}t]{text(label)}[{tag}top];"
            f"[{tag}y]tpad=start=1:start_mode=clone[{tag}yd];"
            f"[{tag}x][{tag}yd]blend=all_mode=difference:shortest=1,lutyuv=y='min(16+val*8,235)':u=128:v=128,{text('change from the frame before x 8')}[{tag}bot];")


def pair_1205(a, b, n, out, tail):
    """Task 1205's pair layout (1280x732): as served left, the pick right. tail: the last 2 s (48 frames) of clip n-1,
    then clip n (join at frame 48); else all n clips."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-threads", "4"]
    ks = [n - 1, n] if tail else list(range(1, n + 1))
    for d in (a, b):
        for k in ks:
            cmd += ["-i", str(d / f"c{k}.mp4")]
    m, fc = len(ks), ""
    for s, (tag, name) in enumerate((("l", "as served"), ("r", "the pick"))):
        ins = [f"[{s * m + i}:v]" for i in range(m)]
        if tail:
            fc += f"[{s * m}:v]trim=start_frame=195,setpts=PTS-STARTPTS[{tag}c];"
            ins[0] = f"[{tag}c]"
        label = f"{name}, clip {n - 1} end + clip {n} (join at 48)" if tail else f"{name}, clips 1-{n} (a join every 243 frames)"
        fc += side(ins, label, tag)
    fc += "[ltop][rtop]hstack[top];[lbot][rbot]hstack[bot];[top][bot]vstack[v]"
    tmp = out.with_suffix(".tmp.mp4")
    subprocess.run(cmd + ["-filter_complex", fc, "-map", "[v]", "-an", "-r", "24", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                          str(tmp)], check=True, stdin=subprocess.DEVNULL)
    os.replace(tmp, out)


def pair(keys=("ex6-a", "ex6-mlev085"), stem="t1226-ex6"):
    """Same seeds and start noise, as served (left) against the pick (right), in task 1205's layout: the short pair (the
    last 2 s of clip n-1, then clip n), all n clips, and clip n alone as the middle 672x768 of each side at 1:1."""
    a, b = OUT / keys[0], OUT / keys[1]
    n = 0
    while (a / f"c{n + 1}.mp4").exists() and (b / f"c{n + 1}.mp4").exists():
        n += 1
    assert n >= 2, f"the two rows {keys} are not linked yet (run measure first)"
    (P / "pairs").mkdir(exist_ok=True)
    short = P / "pairs" / f"{stem}-chainpair-as-served-vs-pick-join{n - 1}{n}-clip{n}.mp4"
    full = P / "pairs" / f"{stem}-chainpair-as-served-vs-pick.mp4"
    pair_1205(a, b, n, short, True)
    pair_1205(a, b, n, full, False)
    # clip n alone at full size, the two arms side by side cropped to the middle 672x768 of each (no resize)
    one = P / "pairs" / f"{stem}-c{n}-as-served_vs_pick-crop.mp4"
    tmp = one.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", str(a / f"c{n}.mp4"), "-i", str(b / f"c{n}.mp4"), "-filter_complex",
                    "[0:v]crop=672:768:336:0[l];[1:v]crop=672:768:336:0[r];[l][r]hstack[v]", "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "17", "-pix_fmt", "yuv420p", str(tmp)], check=True, stdin=subprocess.DEVNULL)
    os.replace(tmp, one)
    for f in (short, full, one):
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames,duration", "-of", "csv=p=0", str(f)],
                               capture_output=True, text=True).stdout.strip()
        print(f"pair {f} ({probe})")


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "export":
        export(args)
    elif cmd == "measure":
        measure(args or list(CHAINS))
    elif cmd == "sheets":
        sheets(args or list(CHAINS))
    elif cmd == "pair":
        pair()
    else:
        print(__doc__); sys.exit(2)
