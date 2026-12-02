#!/usr/bin/env python3
"""t1121: the clips-folder cell of "is the shimmer on tt-metal main?" (tasks 1108, 1119).

Decodes every mp4 in the result folder's clips/ and pairs/ end to end (picture and sound), reads each file's own x264
line, and writes clips/index-1121.jsonl, clips/README.txt and pairs/README.txt (what each file is: tree, model,
attention mode, export, which pair it sits in, what is void). CPU only. Run from the tt-metal checkout:
  tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1121/clips1121.py
"""
import datetime, json, os, re, subprocess, sys, zoneinfo

F = "/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt"
HERE = os.path.dirname(os.path.abspath(__file__))
READINGS = os.path.join(HERE, "..", "t1119", "shimmer1119.jsonl")
MODEL = {"m025": "Mystic 0.25", "v1t": "10Eros-Max Turbo", "hf": "HyperFlow", "lx": "LightX2V"}
FW = {"m025": 8, "v1t": 8, "hf": 8, "lx": 4}
JOB = {"ex4": "start frame only, case ex4", "c4": "text only, case c4"}
OURS = "ours: x264 veryfast crf 17, no sharpen, from lossless frames"


def now():
    return datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M PST")


def run(*cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr.strip()


def probe(path):
    """One file: container facts, a full decode of every stream, the frames counted while decoding, its x264 line."""
    rc, out, err = run("/usr/bin/ffprobe", "-v", "error", "-count_frames", "-show_entries",
                       "format=duration:stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames,"
                       "sample_rate,channels", "-of", "json", path)
    row = {"bytes": os.path.getsize(path), "probe_rc": rc, "probe_err": err[:200]}
    if rc == 0:
        j = json.loads(out)
        row["seconds"] = round(float(j["format"]["duration"]), 3)
        for s in j["streams"]:
            if s["codec_type"] == "video":
                row.update(video=s["codec_name"], size=[s["width"], s["height"]], pix_fmt=s["pix_fmt"],
                           fps=s["r_frame_rate"], frames=int(s["nb_read_frames"]))
            elif s["codec_type"] == "audio":
                row.update(sound=s["codec_name"], sound_rate=int(s["sample_rate"]), channels=s["channels"])
    rc, _, err = run("/usr/bin/ffmpeg", "-hide_banner", "-v", "error", "-xerror", "-i", path, "-f", "null", "-")
    row.update(decode_rc=rc, decode_err=err[:200])
    row["plays"] = row["probe_rc"] == 0 and rc == 0 and not err and row.get("frames", 0) > 0 and "sound" in row
    head = open(path, "rb").read(4 << 20)
    row["fragmented"] = b"moof" in head
    m = re.search(rb"x264 - core (\d+)[^\x00]*?options: ([^\x00]*)", head)
    if m:
        opt = dict(kv.split("=", 1) for kv in m.group(2).decode("latin1").split() if "=" in kv)
        row["x264"] = " ".join(f"{k}={opt[k]}" for k in ("crf", "me", "subme", "cabac", "rc") if k in opt)
    else:
        row["x264"] = "no x264 line in the file"
    return row


def describe(name):
    """What a clip in clips/ is, from its name (the naming of tasks 1108 and 1119; provenance: ../TABLE.txt)."""
    m = re.fullmatch(r"(main|ltxrt-box|ltxrt-served|ltxrt-exact|ltxrt-servedmath)-(m025|v1t|hf|lx)(-dsss)?-(ex4|c4)-s(\d+)\.mp4", name)
    if not m:
        return None
    kind, arm, dsss, case, seed = m.groups()
    d = {"model": MODEL[arm], "forwards": FW[arm], "job": JOB[case], "seed": int(seed), "attention": "all dense",
         "export": OURS, "status": "valid"}
    if kind == "main" and case == "ex4":
        d.update(tree="tt-metal main ef845e9eb28a, our driver on blx04 (task 1108)")
        if arm in ("m025", "v1t"):
            d.update(status="VOID", why="rendered through the driver-side re-pack that failed its Turbo control; not main's own loader")
    elif kind == "main":
        d.update(tree="tt-metal main a98a1131f38f, our driver on blx04 (task 1060)",
                 export="x264 veryfast crf 17, no sharpen: task 1119's export of task 1060's lossless file")
    elif kind == "ltxrt-box":
        d.update(tree="ltx-rt 2c54fa19e0ee, our driver on blx04 (task 1109)")
        if dsss:
            d.update(attention="Sol dsss (dense first forward, Sol on the other three)")
    elif kind == "ltxrt-served":
        d.update(tree="served ltx-rt tree on a serving box, through the served API (the relayer, 15:18-15:22 PST 12-01)",
                 attention="all dense (Sol off) by the request's own field",
                 export="the serving box's own stream export (x264 crf 17 by the file's own line; sharpen not readable from the file), not our export run")
    else:
        d.update(tree="ltx-rt 8f79ff9811f4, %s math, our driver on blx04 (task 1060)" % ("exact" if kind == "ltxrt-exact" else "served"),
                 export="x264 veryfast crf 17, no sharpen: task 1119's export of task 1060's lossless file")
    return d


def pair_note(name):
    """What a pair in pairs/ shows, from its name."""
    if re.search(r"-(m025|v1t)-", name):
        return "VOID right side (main through the failed re-pack): not a main / ltx-rt comparison"
    if "dsss" in name:
        return "not like for like: ltx-rt with Sol on 3 of 4 forwards (left), main all dense (right); not counted"
    return "counted pair: all dense on both sides, same seed, start noise and step grid"


def write(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def main():
    readings = {}
    for line in open(READINGS):
        r = json.loads(line)
        readings.setdefault(r["clip"], {"pair": r["pair"], "counted": r["counted"], "side": r["side"]})[r["region"]] = r["shimmer_p90"]
    rows, bad = [], []
    for folder in ("clips", "pairs"):
        for name in sorted(os.listdir(os.path.join(F, folder))):
            if not name.endswith(".mp4"):
                continue
            row = {"folder": folder, "file": name, **probe(os.path.join(F, folder, name))}
            if folder == "clips":
                d = describe(name)
                if d is None:
                    bad.append(name + ": name not known")
                    d = {}
                row.update(d)
                r = readings.get(name)
                if r:
                    row.update(row=r["pair"], counted=r["counted"], shimmer_p90_whole=r.get("whole"), shimmer_p90_window=r.get("window"))
            else:
                row["note"] = pair_note(name)
            if not row["plays"]:
                bad.append(f"{folder}/{name}: does not decode clean ({row['probe_err'] or row['decode_err'] or 'no frames or no sound'})")
            rows.append(row)
            print(folder, name, "plays" if row["plays"] else "FAILS", row.get("frames"), row["x264"], flush=True)
    stamp = now()
    write(os.path.join(F, "clips", "index-1121.jsonl"), "".join(json.dumps(r) + "\n" for r in rows))
    clips = [r for r in rows if r["folder"] == "clips"]
    pairs = [r for r in rows if r["folder"] == "pairs"]

    def shim(r):
        return "%.3f / %.3f" % (r["shimmer_p90_whole"], r["shimmer_p90_window"]) if r.get("shimmer_p90_whole") is not None else "-"

    def facts(r):
        return "%s frames, %.3f s, %dx%d, %s%s, %s" % (r.get("frames"), r.get("seconds", 0), *r.get("size", [0, 0]),
                                                   r.get("sound", "NO SOUND"), ", fragmented mp4" if r["fragmented"] else "", r["x264"])

    by = {r["file"]: r for r in clips}
    out = [
        'clips/: every clip of "is the shimmer on tt-metal main?" (tasks 1108, 1119, 1121), main beside ltx-rt, same seed.',
        f"written {stamp} by task 1121 (tt-project/t1121/clips1121.py in the tt-metal checkout). Tables: ../SHIMMER.txt, ../TABLE.txt.",
        "",
        "plays: %d of %d clips and %d of %d pairs decoded end to end, picture and sound, without an error (ffmpeg, %s)."
        % (sum(r["plays"] for r in clips), len(clips), sum(r["plays"] for r in pairs), len(pairs), stamp),
        "not done: nobody has watched a clip or a pair playing. An AI read stills of the ex4 clips (../strips/) and, for the",
        "  labels only, one still of two of the four new c4 pairs. No VBench.",
        "",
        "READ FIRST",
        "  1. No valid Mystic 0.25 or 10Eros-Max Turbo clip from main is here. The six main-m025-* and main-v1t-* clips are VOID:",
        "     main's loader cannot read those pruned files, so they went through a driver-side re-pack, and the re-pack failed its",
        "     control (Turbo through it repaints the background on main while the same request keeps it on ltx-rt). Do not read",
        "     them as main. Their 12 pairs in ../pairs/ are void too.",
        "  2. The clips first asked for (Mystic 0.25, start + last frame, hedgehog seed 42 and alley seed 6, at 4 and 8 dense",
        "     forwards on main) were never rendered, for the same reason. Nothing rendered on main is on the alley.",
        "  3. What compares the trees: the 9 counted pairs below, HyperFlow and LightX2V, the two models main loads itself.",
        "     They read the same on both trees, and they hardly shimmer on either, so this is weak evidence.",
        "",
        "export: one for every counted clip: x264 veryfast crf 17, yuv420p, no sharpen, no scaling, 1344x768, 24 fps. The six",
        "  ltxrt-served-* clips are the serving box's own export run and sit in no counted row. Each file's own x264 line is in",
        "  the last section. The pairs in ../pairs/ are half-size re-encodes for a look: never measure on them.",
        "attention: named per clip. 'all dense' = every forward dense (main has no Sol switch; ltx-rt ran with H3_SOL_ATTN=0).",
        "shimmer_p90: whole frame / window x160 y0 512x256, at the export above, from ../SHIMMER.txt; '-' = not measured.",
        "",
        "COUNTED PAIRS (same seed, same start noise and step grid, every forward dense on both trees, one export)",
    ]
    sets = {"A": "A  start frame only, case ex4, 10 s: main ef845e9eb28a (task 1108) beside ltx-rt 2c54fa19e0ee, same driver (task 1109)",
            "B": "B  text only, case c4, 10 s: main a98a1131f38f (task 1060) beside ltx-rt 8f79ff9811f4, exact math (task 1060)"}
    ids = sorted({r["row"] for r in clips if r.get("counted")}, key=lambda s: (s[0], s[2:]))
    pair_of = {}
    for p in pairs:
        m = re.match(r"(ex4|c4)-s(\d+)-(hf|lx)-ltxrt-(samedriver|exact)_left-main_right\.mp4", p["file"])
        if m:
            pair_of[("A" if m.group(1) == "ex4" else "B") + f"-{m.group(3)}-s{m.group(2)}"] = p["file"]
    for s in "AB":
        out.append("  " + sets[s])
        for i in ids:
            if i[0] != s:
                continue
            a = next(r for r in clips if r.get("row") == i and r["file"].startswith("main-"))
            b = next(r for r in clips if r.get("row") == i and r.get("counted") and not r["file"].startswith("main-"))
            out.append(f"    {i}  {a['model']} {a['forwards']} fwd seed {a['seed']}:  {a['file']} {shim(a)}  |  {b['file']} {shim(b)}")
            out.append(f"              pair: ../pairs/{pair_of.get(i, 'NONE')}")
            if i not in pair_of:
                bad.append(f"{i}: no pair file")
    out += ["", "NOT COUNTED (valid clips; each line says why it is not counted)"]
    for r in clips:
        if r.get("status") == "VOID" or r.get("counted"):
            continue
        if r["file"].startswith("ltxrt-box-lx-dsss") or r.get("row") == "A-lx-s43":
            why = "pair A-lx-s43 is not like for like (the ltx-rt clip is Sol dsss); pair: ../pairs/ex4-s43-lx-ltxrt-samedriver-dsss_left-main-dense_right.mp4"
        elif r["file"].startswith("ltxrt-servedmath"):
            why = "ltx-rt at served math, beside the exact-math pair of the same seed"
        elif r["file"].startswith("ltxrt-served"):
            why = "served API clip, the serving box's own export; start noise not on record; shown beside the void main clip"
        else:
            why = "scale row, ltx-rt only: the model main cannot load, on the scene of pairs A"
        out.append(f"    {r['file']}  {r['model']} {r['forwards']} fwd seed {r['seed']}, {r['job']}, {r['attention']}: {shim(r)}  ({why})")
    out += ["", "VOID (do not read as main)"]
    for r in clips:
        if r.get("status") == "VOID":
            out.append(f"    {r['file']}  {r['model']} {r['forwards']} fwd seed {r['seed']}, {r['job']}: {r['why']}")
    out += ["", "EVERY CLIP (tree | attention | export; then what the decode read and the file's own x264 line)"]
    for r in clips:
        out.append(f"  {r['file']}{'  [VOID]' if r.get('status') == 'VOID' else ''}")
        out.append(f"      {r.get('tree')} | {r.get('attention')} | {r.get('export')}")
        out.append(f"      {'plays' if r['plays'] else 'DOES NOT PLAY'}: {facts(r)}")
    write(os.path.join(F, "clips", "README.txt"), "\n".join(out) + "\n")

    out = [
        "pairs/: side-by-side pairs for a look, ltx-rt left, tt-metal main right, same seed, labelled in the picture, 1280 px wide,",
        "  main's sound. Half-size re-encodes (x264 veryfast crf 17): for watching, never for a shimmer measure.",
        f"written {stamp} by task 1121. What each clip is: ../clips/README.txt. Tables: ../SHIMMER.txt, ../TABLE.txt.",
        "plays: %d of %d pairs decoded end to end, picture and sound, without an error (ffmpeg, %s)." % (sum(r["plays"] for r in pairs), len(pairs), stamp),
        "not done: nobody has watched a pair playing.",
        "",
        "WATCH THESE (the 9 counted pairs: HyperFlow and LightX2V, all dense on both trees)",
    ]
    out += [f"  {p['file']}  ({facts(p)})" for p in pairs if p["note"].startswith("counted")]
    out += ["", "NOT LIKE FOR LIKE"]
    out += [f"  {p['file']}: {p['note']}" for p in pairs if p["note"].startswith("not like")]
    out += ["", "VOID: the right side is NOT main's own Mystic or Turbo (the label in the picture says 'tt-metal main'; it went through the",
            "  failed driver-side re-pack). Kept only as the record of that control."]
    out += [f"  {p['file']}" for p in pairs if p["note"].startswith("VOID")]
    write(os.path.join(F, "pairs", "README.txt"), "\n".join(out) + "\n")
    print("clips1121: %d clips, %d pairs, %d problems" % (len(clips), len(pairs), len(bad)))
    for b in bad:
        print("clips1121: PROBLEM", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
