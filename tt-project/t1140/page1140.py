#!/usr/bin/env python3
"""page1140.py: the model accuracy method's page of task #1140 (Sulphur 3 on H3), under /home/smarton/fasth3/private/sulphur3.

Run it from another directory with `python -I` through fasth3-cpu; a rerun adds the clips that are new and keeps the rest.
Columns: every clip in clips/index.jsonl (ours, facts from its record), then the front-door clips of the same case and
seed listed in task #1123's BESIDE-ARMS.txt (facts copied from that file, clips copied to clips/beside/).
Per clip: the difference video (diff/), method1140's numbers, first.py's and dark.py's own lines, the scene cuts (a
whole-frame change over 6 times the clip's median and over 8 grey levels), the two static windows up to the first cut,
the crops (crops/), and one strip in the row's look picture (look/). Then numbers.json, TABLE.txt and pages/index.html.
What I saw goes in seen1140.json beside this script (key: clip name or row name) and is printed on the page as written.
"""
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # -I leaves the script's folder out
import method1140 as M  # noqa: E402
import switch1140 as S  # noqa: E402

OUT = Path("/home/smarton/fasth3/private/sulphur3")
CACHE = Path("/home/smarton/fasth3/data/t1140/page")
BESIDE = Path("/home/smarton/fasth3/private/lightx2v-10eros/BESIDE-ARMS.txt")
PICTURE = {"ex4": "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"}
CHAT = "/home/smarton/chat-run"
PY = sys.executable
CASES = {"alley": "the alley with the sitting person (text, seed 6)", "ex4": "the hedgehog start frame (ex4, seed 44)",
         "c4": "text cell case 4 (seed 42)",
         "ex4o": "the hedgehog start frame, seed 44, the prompt in base H3's official format (cut check)"}
# A leg's switches are never typed here: switch1140.py copies them from the clip's job records (title and facts below).
# The alley: where the face and the potted plants are at frame 150, per scene (read off look/alley-f150-grid.jpg).
ALLEY = {"s3": ((816, 436), (440, 390)), "h3full": ((532, 430), (240, 400)), "erosmaxfull": ((820, 428), (500, 390)),
         "mysticfull": ((826, 424), (490, 380)),
         # each leg of the text clip draws the person elsewhere: per clip name (read off R/judgeA/*-f150-grid.jpg)
         "s3h-alley-10-f49-e-s6": ((804, 420), (440, 400)), "s3-alley-10-f49-a-s6": ((806, 422), (470, 390))}
LOOK_FRAMES = (0, 8, 24, 60, 120, 180, 242)


def merged(label):
    """How many adapter targets were merged, from the label's load records (only the job that converts the weights merges)."""
    got = []
    model = label.split(".")[0]
    for lab in dict.fromkeys((label, model + ".d", model)):
        f = Path("/home/smarton/fasth3/data/t1140/out") / lab / "setup.jsonl"
        for line in f.read_text().splitlines() if f.exists() else []:
            x = json.loads(line)
            if x.get("kind") == "load" and x.get("merged_targets") is not None:
                got.append(f"{x['merged_targets']} (job {x.get('job')}, label {lab})")
    log = json.loads((Path(__file__).parent / "merged1140.json").read_text()).get(model)
    if not got and log:
        got.append(f"{log['merged_targets']} (the converting job {log['job']}'s log: \"merged {log['merged_targets']} targets, "
                   f"strength {log['strength']}\")")
    of, more = (316, " The other 4 are HyperFlow's time-embedder targets: the tree adds them onto base H3's time embedder, "
                "which Sulphur 3 keeps (its 8-wide table equals it within 2.14e-4), and stops with an error if they are not "
                "exactly those 4. So all 316 were applied and none left out.") if model == "s3hf" else (
                312, " The tree stops with an error on a target it does not find, so all 312 were applied and none left out.")
    return (f"adapter merged in the tree onto the folder copy of Sulphur 3 at strength 1; targets merged into the transformer "
            f"weights, of {of}: " + (", ".join(dict.fromkeys(got)) or "not recorded") + "." + more)


def rowcase(r):
    """The page row of a clip of ours. tt-metal main's driver names the hedgehog case ex4s: the same cell as ex4.
    Another seed is other start noise and the base-format prompt other text: rows of their own."""
    c = {"ex4s": "ex4", "ex4so": "ex4o"}.get(r["case"], r["case"])
    if c in ("ex4", "ex4o") and r.get("seed") != 44:
        c += f"s{r['seed']}"
        CASES.setdefault(c, f"the hedgehog start frame, seed {r['seed']} (cut check: other start noise)")
    return c


def columns():
    """Rows of the page: (case, 'full' or 'low') -> list of columns."""
    rows = {}
    seen = {}
    for line in open(OUT / "clips" / "index.jsonl"):
        r = json.loads(line)
        seen[r["name"]] = r  # a later record of a name replaces the earlier one
    for r in seen.values():
        if not Path(r["clip"]).exists():
            continue
        ad = r.get("adapter")
        ad = ad if isinstance(ad, str) else (ad or {}).get("name") if ad else None
        title = "Sulphur 3" + (f" + {ad}" if ad else "") + f", {r['forwards']} forwards, " + S.short(r)
        noise = r.get("noise_sha256") or [{}]
        facts = [f"ours, driver clip (frame 0 is the model's own), job {r.get('job')}, tree {str(r.get('commit'))[:12]}",
                 S.line(r),
                 f"start noise sha256 video {noise[0].get('video')} audio {noise[0].get('audio')}",
                 f"shift {r.get('video_shift')}/{r.get('audio_shift')}, steps {r.get('num_inference_steps')}, low-res forwards "
                 f"{r.get('lowres_forwards')}, sparse schedule {r.get('sol_schedule')}, LoFi matmul {r.get('ring_matmul_lofi')}",
                 f"render {r.get('render_s')} s (not a timing run)"]
        if ad:
            facts.append(merged(r["label"]))
        rows.setdefault((rowcase(r), "full" if r["forwards"] >= 40 else "low"), []).append(
            {"name": r["name"], "title": title, "clip": r["clip"], "ours": True, "facts": facts, "scene": "s3", "record": r})
    text = BESIDE.read_text().splitlines()
    for i, line in enumerate(text):
        if not line.startswith("/") or not line.endswith(".mp4") or i + 2 >= len(text):
            continue
        a, b = text[i + 1].strip(), text[i + 2].strip()
        m = re.match(r"(alley text|hedgehog ex4 start frame), seed (\d+), (.*?) \(serving mode ([^)]*)\), (\d+)", a)
        if not m or not Path(line).exists():
            continue
        case = "alley" if m[1].startswith("alley") else "ex4"
        dst = OUT / "clips" / "beside" / Path(line).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != Path(line).stat().st_size:
            shutil.copyfile(line, dst)
        rows.setdefault((case, "full" if int(m[5]) >= 40 else "low"), []).append(
            {"name": "fd-" + dst.stem, "title": m[3], "clip": str(dst), "ours": False, "scene": dst.stem.split("-")[0],
             "facts": [f"front door (serving mode {m[4]}), rendered by the chat agent; copy of {line}", b,
                       "frame 0 is the start picture put in by serving" if case == "ex4" else "start noise: same seed, same draw code (BESIDE-ARMS.txt)"]})
    return rows


def rgb(clip, w, h):
    raw = subprocess.run([M.FFMPEG, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def tool(script, *args):
    """first.py and dark.py as they are, from another directory."""
    r = subprocess.run([PY, "-I", f"{CHAT}/{script}", *args], capture_output=True, text=True, cwd="/tmp")
    return (r.stdout.strip() or r.stderr.strip()[-400:]).splitlines()


def window(g, x0, y0, side, a, b):
    d = np.diff(g[a:b, y0 : y0 + side, x0 : x0 + side], axis=0)
    return round(float(np.abs(d - d.mean((1, 2), keepdims=True)).mean()), 3) if len(d) else None


def tile(img, scale):
    return Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)


def sheet(tiles, across, labels=None):
    w, h = tiles[0].size
    down = -(-len(tiles) // across)
    out = Image.new("RGB", (across * w, down * (h + 14)), "black")
    for i, t in enumerate(tiles):
        out.paste(t, ((i % across) * w, (i // across) * (h + 14) + 14))
        if labels:
            ImageDraw.Draw(out).text(((i % across) * w + 3, (i // across) * (h + 14) + 1), labels[i], fill="white")
    return out


def one(col, case):
    """Everything of one clip; cached on the clip's size and time."""
    clip = Path(col["clip"])
    stamp = f"{clip.stat().st_size}-{int(clip.stat().st_mtime)}"
    cache = CACHE / f"{col['name']}.json"
    if cache.exists() and json.loads(cache.read_text()).get("stamp") == stamp:
        return json.loads(cache.read_text())
    w, h = M.size(clip)
    pic = PICTURE["ex4"] if case.startswith("ex4") else PICTURE.get(case)
    n = M.method(str(clip), picture=pic, still_camera=True)
    g = M.read(str(clip), w, h, "gray")
    whole = np.abs(np.diff(g, axis=0)).mean((1, 2))
    limit = max(8.0, 6 * float(np.median(whole)))
    n["cuts"] = [int(t) + 1 for t in np.nonzero(whole > limit)[0]]
    end = min([c for c in n["cuts"] if c > 30] or [len(g)])
    for name, (x0, y0, side) in M.WINDOWS.items():
        n[f"static_{name}_to_cut"] = window(g, x0, y0, side, 24, end)
    sharp = [M.lap(f) for f in g[:73]]
    later = float(np.mean(sharp[48:73]))
    n["sharpness_f0_24_share_of_f48_72"] = [round(s / later, 3) for s in sharp[:25]]
    n["luma_fall_f0_f120"] = round(n["mean_luma"][0] - n["mean_luma"][120], 2)
    n["first_py"] = tool("first.py", str(clip))
    n["dark_py"] = tool("dark.py", pic, str(clip)) if pic else []
    f = rgb(clip, w, h)
    (OUT / "diff").mkdir(exist_ok=True)
    M.difference_video(f, OUT / "diff" / f"{col['name']}.mp4")
    d8 = lambda t, box: (np.abs(f[t + 1][box].astype(np.int16) - f[t][box]) * 8).clip(0, 255).astype(np.uint8)  # noqa: E731
    (OUT / "crops").mkdir(exist_ok=True)
    tiles, labels = [], []
    if case == "alley" and (col["name"] in ALLEY or col["scene"] in ALLEY):
        (fx, fy), (px, py) = ALLEY.get(col["name"]) or ALLEY[col["scene"]]
        face = (slice(max(0, fy - 64), fy + 64), slice(max(0, fx - 64), fx + 64))
        plants = (slice(py, py + 192), slice(px, px + 192))
        for t in range(148, 156):
            tiles.append(tile(f[t][face], 3)), labels.append(f"face f{t} x3")
        for t in (150, 151):
            tiles.append(tile(f[t][plants], 2)), labels.append(f"plants f{t} x2")
        tiles.append(tile(d8(150, plants), 2)), labels.append("|f151-f150| x8")
        tiles.append(tile(d8(151, plants), 2)), labels.append("|f152-f151| x8")
        gp = g[:, plants[0], plants[1]]
        n["face_sharpness_f120_180"] = round(float(np.mean([M.lap(x) for x in g[120:181, face[0], face[1]]])), 1)
        n["plants_change_f24_last"] = window(g, px, py, 192, 24, len(g))
        n["plants_second_difference"] = round(float(np.abs(gp[2:] - 2 * gp[1:-1] + gp[:-2])[24:].mean()), 3)
    else:
        p = np.asarray(M.cover(Image.open(pic).convert("RGB"), w, h)) if pic else None
        for name, (x0, y0, side) in M.WINDOWS.items():
            box = (slice(y0, y0 + side), slice(x0, x0 + side))
            if p is not None:
                tiles.append(tile(p[box], 2)), labels.append(f"{name}: start picture")
            for t in (0, 8, 24):
                tiles.append(tile(f[t][box], 2)), labels.append(f"{name} f{t} x2")
            if p is None:
                tiles.append(tile(f[60][box], 2)), labels.append(f"{name} f60 x2")
            tt = min(100, end - 3)
            tiles.append(tile(f[tt][box], 2)), labels.append(f"{name} f{tt}")
            tiles.append(tile(d8(tt, box), 2)), labels.append(f"|f{tt + 1}-f{tt}| x8")
            tiles.append(tile(d8(tt + 1, box), 2)), labels.append(f"|f{tt + 2}-f{tt + 1}| x8")
            tiles.append(tile(f[min(200, len(f) - 1)][box], 2)), labels.append(f"{name} f{min(200, len(f) - 1)}")
    sheet(tiles, 4, labels).save(OUT / "crops" / f"{col['name']}.jpg", quality=92)
    strip = [Image.fromarray(f[min(t, len(f) - 1)]).resize((448, 256), Image.LANCZOS) for t in LOOK_FRAMES]
    (CACHE / "strips").mkdir(parents=True, exist_ok=True)
    sheet(strip, len(strip), [f"{col['name']} f{t}" for t in LOOK_FRAMES]).save(CACHE / "strips" / f"{col['name']}.jpg", quality=88)
    n["stamp"] = stamp
    cache.write_text(json.dumps(n))
    return n


def verdicts(n, col, case):
    """RULE.txt's thresholds by number only; the page says the difference video and crops decide."""
    out = []
    cut = min([c for c in n["cuts"] if c > 30] or [10**6])
    if case.startswith("ex4"):
        for k in ("text", "leaves"):
            v = n[f"static_{k}_to_cut"]
            out.append(f"{k} window {v}: " + ("still" if v <= 0.20 else "borderline" if v <= 0.30 else "over 0.30"))
        s = n["sharpness_f0_24_share_of_picture"]
        first = 0 if col["ours"] else 1
        low = min(s[first:])
        out.append(f"sharpness f{first}-24 against the start picture: lowest {low:.2f}" + (" (under 0.60)" if low < 0.60 else "")
                   + (f"; f0 {s[0]:.2f} to f8 {s[8]:.2f}" + (" (drops over a third)" if s[8] < s[0] * 2 / 3 else "") if col["ours"] else ""))
        for k, v in n["luma_fit_against_picture"].items():
            if k == "f0" or (int(k[1:]) >= cut):
                continue
            bad = v["gain"] < 0.80 or v["gain"] > 0.92 or abs(v["offset"] - 16) > 4
            out.append(f"luma {k}: {v['gain']:.3f} x {v['offset']:+.1f}" + (" (outside 0.80-0.92 or 16 +-4)" if bad else ""))
    else:
        s = n["sharpness_f0_24_share_of_f48_72"]
        out.append(f"sharpness f0-24 against the clip's own f48-72: lowest {min(s):.2f}" + (" (under 0.60)" if min(s) < 0.60 else ""))
    if cut > 120:
        fall = n["luma_fall_f0_f120"]
        out.append(f"mean luma f0 to f120: {-fall:+.1f}" + (" (falls over 4)" if fall > 4 else ""))
    if n["cuts"]:
        out.append(f"scene cut at frame {', '.join(map(str, n['cuts']))}: windows and fits count only before it")
    return out


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    seen = json.loads((HERE / "seen1140.json").read_text()) if (HERE / "seen1140.json").exists() else {}
    rows, numbers, table, body = columns(), {}, [], []
    for (case, steps), cols in sorted(rows.items()):
        if not any(c["ours"] for c in cols):
            continue  # a row is only on the page once a Sulphur 3 clip of ours is in it
        row = f"{case}-{steps}"
        cells = []
        for col in cols:
            n = one(col, case)
            v = verdicts(n, col, case)
            numbers[col["name"]] = {"row": row, "title": col["title"], "clip": col["clip"], "facts": col["facts"], "verdicts_by_number": v,
                                    **{k: n[k] for k in n if k != "stamp"}}
            table.append(f"{row:10s} {col['name']:34s} {col['title']}\n" + "".join(f"    {x}\n" for x in v + n["first_py"]))
            rel = "../" + str(Path(col["clip"]).relative_to(OUT))
            extra = [f"{k}: {n[k]}" for k in ("face_sharpness_f120_180", "plants_change_f24_last", "plants_second_difference") if k in n]
            cells.append(
                f"<td><h3>{html.escape(col['title'])}</h3><p class=f>{'<br>'.join(html.escape(x) for x in col['facts'])}</p>"
                f"<video src='{rel}' controls loop muted preload=metadata></video><br>"
                f"<video src='../diff/{col['name']}.mp4' controls loop muted preload=metadata></video>"
                f"<p class=f>above: the clip; below it: its difference video (|frame - the one before| x 8)</p>"
                + (f"<p class=s>{html.escape(seen[col['name']])}</p>" if col["name"] in seen else "")
                + f"<pre>{html.escape(chr(10).join(v + extra + M.lines(n) + n['first_py'] + n['dark_py']))}</pre>"
                f"<a href='../crops/{col['name']}.jpg'><img src='../crops/{col['name']}.jpg'></a></td>")
        look = Image.new("RGB", (448 * len(LOOK_FRAMES), 270 * len(cols)))
        for i, col in enumerate(cols):
            look.paste(Image.open(CACHE / "strips" / f"{col['name']}.jpg"), (0, 270 * i))
        (OUT / "look").mkdir(exist_ok=True)
        look.save(OUT / "look" / f"{row}.jpg", quality=85)
        body.append(f"<h2 id='{row}'>{html.escape(CASES.get(case, case))}, {'full steps' if steps == 'full' else 'low steps'}</h2>"
                    + (f"<p class=s>{html.escape(seen[row])}</p>" if row in seen else "")
                    + f"<p><button onclick=\"for (const v of this.parentNode.nextElementSibling.querySelectorAll('video')) {{v.currentTime = 0; v.play()}}\">"
                    f"play this row together</button> <a href='../look/{row}.jpg'>stills of every column (frames {', '.join(map(str, LOOK_FRAMES))})</a></p>"
                    f"<table><tr>{''.join(cells)}</tr></table>")
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1))
    ref = OUT / "ref" / "REF.txt"  # refjudge1140.py: the authors'-code reference at 448x256 and its device twins
    reftext = ref.read_text() if ref.exists() else ""
    (OUT / "TABLE.txt").write_text("".join(table) + ("\nref   the authors'-code reference of Sulphur 3 + LightX2V at 448x256, 124 frames "
                                                     "(refjudge1140.py)\n" + (seen.get("ref", "") + "\n" if seen.get("ref") else "")
                                                     + reftext if reftext else ""))
    (OUT / "SWITCHES.txt").write_text(
        "The switches each clip's job really applied, copied by switch1140.py from the job's records (never typed):\n"
        "the load record of the job (the environment the pipeline was built in), the clip record (what the request set and\n"
        "the attention matmul fidelity as built) and the load_switches= line of the broker's job log.\n\n"
        + "".join(f"{n}: {S.short(r)}. {S.line(r)}\n\n" for n, r in S.rows().items()))
    head = seen.get("page", "")
    (OUT / "pages").mkdir(exist_ok=True)
    (OUT / "pages" / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Sulphur 3 on H3: the model accuracy method</title><style>"
        "body{font:14px sans-serif;margin:16px;background:#111;color:#ddd} a{color:#8cf} td{vertical-align:top;padding:0 8px 0 0;min-width:450px;max-width:450px}"
        "video,img{width:448px} pre{white-space:pre-wrap;font-size:11px;color:#bbb} .f{font-size:11px;color:#999} .s{color:#fd8} h3{font-size:14px;margin:6px 0}"
        "</style><h1>Sulphur 3 (SulphurAI) on H3: the model accuracy method</h1>"
        + "".join(f"<p>{html.escape(p)}</p>" for p in head.split("\n") if p)
        + f"<p><a href='../RULE.txt'>RULE.txt</a> (written before any clip was opened) &middot; <a href='../TABLE.txt'>TABLE.txt</a> &middot; "
        "<a href='../SWITCHES.txt'>SWITCHES.txt</a> (each job's switches, copied from its records) &middot; "
        "<a href='../numbers.json'>numbers.json</a></p>" + "".join(body)
        + ("<h2>The reference by the authors' code: Sulphur 3 + LightX2V at 448x256, 124 frames</h2>"
           + (f"<p class=s>{html.escape(seen['ref'])}</p>" if seen.get("ref") else "")
           + "<p>Rows: each source; columns: frames 0, 8, 31, 62, 92, 123.</p><img src='../ref/look.jpg' style='width:1344px'>"
           + f"<pre>{html.escape(reftext)}</pre>" if reftext else ""))
    print("page:", OUT / "pages" / "index.html", "clips:", len(numbers))


if __name__ == "__main__":
    main()
