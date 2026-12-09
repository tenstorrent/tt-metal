#!/usr/bin/env python3
"""rows1586.py <label>: task 1586's rows after a split job (CPU only; first.py and ffmpeg go through fasth3-cpu).

Reads the clip records and run.log the driver kept under /home/smarton/fasth3/data/t1586/out/<label>, splits each
timed clip with fasth3_ab.split (stages = runs of one letter of the recorded pattern: L low-res stage, d full
attention, s sparse), measures the flicker clip of each arm with the chat agent's first.py (still windows: sign
text 1150,300,192 and leaves 0,270,192), writes the difference video under the colour video, and writes
<private>/h3-warm-seconds/SPLIT-<model>.txt. Prints the ROWS line of <label> (rows1586.sh posts it).
"""
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/smarton/fasth3/data/t1586")
os.environ["T1526_ROOT"] = str(ROOT)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1573"))
import time1573 as T  # noqa: E402

ab = T.fasth3_ab
PRIV = Path("/home/smarton/fasth3/private/h3-warm-seconds")
CPU = "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu"
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
PIC = "/home/smarton/fasth3/data/t1444/frames/ex4-first.png"
TIP = "https://github.com/tenstorrent/tt-metal/commit/632e733c6260"
PASS = 1.05
X264 = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24").split()
DIFF = ("[0:v]split[a][b];[a]format=yuv420p[c];[b]format=gbrp,tblend=all_mode=difference,"
        "lutrgb=r=min(val*8\\,255):g=min(val*8\\,255):b=min(val*8\\,255),format=yuv420p[d];[c][d]vstack=inputs=2")
MODELS = {
    "hyperflow": dict(
        name="HyperFlow 8-step text", timed="hmos-n243-f8-t", seeds=[42, 43], flick="hex4s-n243-f8-a-s44",
        flick_what="start-picture clip", then=14.7, now="20.0", gap=5.3,
        arms=[("splithf1", "S", "as served"), ("splithf1", "L", "low-res first stage alone (2 forwards at 2/3)"),
              ("splithf2", "A", "Sol-Attn alone"), ("splithf2", "B", "both on (the 12-01 default)")],
        expect={"S": "dddddddd", "L": "LLdddddd", "A": "dddsssss", "B": "LLdddsss"}),
    "lightx2v": dict(
        name="LightX2V first + last", timed="lex4s-n243-f4-e", seeds=[44, 42, 43], flick="lex4s-n243-f4-e-s44",
        flick_what="the seed 44 clip", then=10.0, now="12.5-12.7", gap=2.5,
        arms=[("splitlx", "S", "as served"), ("splitlx", "A", "Sol-Attn with 1 dense forward alone"),
              ("splitlx", "P", "Sol-Attn preset (2 dense forwards) alone"), ("splitlf", "S", "LoFi ring matmuls alone"),
              ("splitlf", "A", "both on (the 12-01 default: LoFi + Sol-Attn 1 dense)"), ("splitlf", "P", "LoFi + Sol-Attn preset")],
        expect={"S": "dddd", "A": "dsss", "P": "ddss"}),
    # the update of 01:50 EST 12-09: low-res alone on LightX2V first + last, as served in the same job. Low-res was no
    # part of the 12-01 LightX2V default, so no "carries" line (gap None) and no second copy of the encode paragraph.
    "lightx2v-lowres": dict(
        name="LightX2V first + last", timed="lex4s-n243-f4-e", seeds=[44, 42, 43], flick="lex4s-n243-f4-e-s44",
        flick_what="the seed 44 clip", then=10.0, now="12.5-12.7", gap=None, why=False,
        arms=[("splitlx2", "S", "as served"), ("splitlx2", "L", "low-res first stage alone (2 forwards at 2/3)")],
        expect={"S": "dddd", "L": "LLdd"}),
}
FIXED = ("set-up", "forwards", "denoise other", "decode device", "decode joining", "decode other", "other")


def runs(pattern):
    out = []
    for ch in pattern:
        if out and out[-1][0] == ch:
            out[-1][1] += 1
        else:
            out.append([ch, 1])
    return out


def clip(label, name, lines):
    r = T.record(label, name, lines)
    if not r:
        return None
    j = json.loads((ROOT / "out" / label / (name + ".json")).read_text())
    pat, se = j.get("pattern") or "", r["step_end_s"]
    if pat and len(pat) == len(se):
        r["stage_steps"] = [n for _, n in runs(pat)]
    p = ab.split(r)
    f = [se[0]] + [se[i] - se[i - 1] for i in range(1, len(se))]
    later, a = {}, 0
    for ch, n in runs(pat if len(pat) == len(se) else "?" * len(se)):
        later.setdefault(ch, []).extend(f[a + 1:a + n] if n > 1 else [])
        a += n
    return dict(name=name, seed=j["seed"], call=r["wall_s"], parts=p, f=f, pattern=pat, job=r["job"], load=r["load1"],
                steady={ch: statistics.median(v) for ch, v in later.items() if v}, noise=j.get("noise_sha256") or {},
                first_kind=j.get("first_of_kind_in_process"), arm_env=j.get("arm_env"), fid=j.get("sdpa_mm_fidelity_load"),
                enc=sum(v for k, v in p.items() if k not in FIXED),
                dec=p["decode device"] + p["decode joining"] + p["decode other"])


def flicker(path):
    """first.py's line for one clip, kept in flicker.json by file name and size."""
    cache = ROOT / "flicker.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    key = "%s:%d" % (path.name, path.stat().st_size)
    if key not in known:
        out = subprocess.run([CPU, PY, "-I", "/home/smarton/chat-run/first.py", PIC, str(path)], cwd=ROOT / "tmp",
                             capture_output=True, text=True, timeout=900)
        m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", out.stdout)
        if not m:
            return None
        known[key] = dict(text=float(m.group(1)), leaves=float(m.group(2)), line=out.stdout.strip().splitlines()[-1])
        cache.write_text(json.dumps(known, indent=1))
    return known[key]


def flicker17(fp):
    """first.py's line for the same clip encoded from its lossless frames as the 12-02 records were (x264 veryfast crf 17)."""
    yuv = fp.parent / "frames" / (fp.stem + ".yuv")
    if not yuv.exists():
        return None
    (ROOT / "crf17").mkdir(exist_ok=True)
    out = ROOT / "crf17" / (fp.stem + "-crf17.mp4")
    if not out.exists():
        tmp = ROOT / "crf17" / (fp.stem + "-crf17.tmp.mp4")
        subprocess.run([CPU, "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1344x768",
                        "-r", "24", "-i", str(yuv), "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                        "-an", str(tmp)], check=True, timeout=600)
        tmp.rename(out)
    return flicker(out)


def look(path):
    """The colour clip and the colour clip over its frame-difference video (x8), under <private>/clips."""
    (PRIV / "clips").mkdir(parents=True, exist_ok=True)
    col, out = PRIV / "clips" / path.name, PRIV / "clips" / (path.stem + "-colour-over-diff.mp4")
    if not col.exists():
        col.write_bytes(path.read_bytes())
    if not out.exists():
        tmp = out.with_suffix(".tmp.mp4")
        rc = subprocess.run([CPU, "ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", str(path), "-filter_complex", DIFF,
                             *X264, "-an", str(tmp)], capture_output=True, text=True, timeout=900)
        if rc.returncode == 0 and tmp.exists():
            tmp.rename(out)
    return out if out.exists() else None


def model_of(label):
    return next(m for m, d in MODELS.items() if any(a[0] == label for a in d["arms"]))


def gather(m):
    d, rows, logs = MODELS[m], {}, {}
    for label, arm, what in d["arms"]:
        if label not in logs:
            logs[label] = T.log_lines(label)[0]
        cs = [clip(label, "%s-%s-s%d-arm%s" % (label, d["timed"], s, arm), logs[label]) for s in d["seeds"]]
        cs = [c for c in cs if c]
        fp = ROOT / "out" / label / ("%s-%s-arm%s.mp4" % (label, d["flick"], arm))
        fl = vid = fj = fl17 = None
        if fp.exists():
            try:
                fl, vid = flicker(fp), look(fp)
            except Exception as e:  # the seconds are posted even when a measure fails
                print("flicker of %s failed: %r" % (fp.name, e), file=sys.stderr)
            try:
                fl17 = flicker17(fp)
            except Exception as e:
                print("crf 17 flicker of %s failed: %r" % (fp.name, e), file=sys.stderr)
            jp = fp.with_suffix(".json")
            fj = json.loads(jp.read_text()) if jp.exists() else None
        if cs or fl:
            rows[(label, arm)] = dict(what=what, clips=cs, flick=fl, flick17=fl17, video=vid, flick_pattern=(fj or {}).get("pattern"),
                                      flick_noise=(fj or {}).get("noise_sha256") or {},
                                      call=statistics.mean(c["call"] for c in cs) if cs else None)
    return rows


def mean(cs, fn):
    return statistics.mean(fn(c) for c in cs)


def arm_text(m, key, row, ref):
    d, (label, arm) = MODELS[m], key
    cs, out = row["clips"], "- %s" % row["what"]
    if cs:
        pat = cs[0]["pattern"]
        st = ", ".join("%s %.2f s" % (ch, statistics.mean(c["steady"][ch] for c in cs if ch in c["steady"]))
                       for ch in dict.fromkeys(pat) if any(ch in c["steady"] for c in cs))
        out += " (forwards %s%s): %.2f s warm, mean of %d clips" % (
            pat, "" if pat == d["expect"].get(arm) else ", expected %s" % d["expect"].get(arm), row["call"], len(cs))
        if ref and ref is not row and ref["call"]:
            out += " (%+.2f s against as served)" % (row["call"] - ref["call"])
        out += " = encodes %.2f + set-up %.2f + forwards %.2f (steady forward: %s) + denoise other %.2f + decode %.2f (device %.2f, joining %.2f) + other %.2f; 1-minute host load %.0f to %.0f." % (
            mean(cs, lambda c: c["enc"]), mean(cs, lambda c: c["parts"]["set-up"]), mean(cs, lambda c: c["parts"]["forwards"]),
            st or "none", mean(cs, lambda c: c["parts"]["denoise other"]), mean(cs, lambda c: c["dec"]),
            mean(cs, lambda c: c["parts"]["decode device"]), mean(cs, lambda c: c["parts"]["decode joining"]),
            mean(cs, lambda c: c["parts"]["other"]), min(c["load"] for c in cs), max(c["load"] for c in cs))
    else:
        out += ": no timed clip kept."
    fl = row["flick"]
    if fl:
        out += " Flicker (hedgehog ex4, seed 44, %s%s): sign text %.2f, leaves %.2f" % (
            d["flick_what"], ", forwards %s" % row["flick_pattern"] if row["flick_pattern"] and (not cs or row["flick_pattern"] != cs[0]["pattern"]) else "",
            fl["text"], fl["leaves"])
        rf = ref["flick"] if ref and ref is not row else None
        if rf and rf["text"] > 0 and rf["leaves"] > 0:
            a, b = fl["text"] / rf["text"], fl["leaves"] / rf["leaves"]
            same = row["flick_noise"] == ref["flick_noise"] and bool(row["flick_noise"])
            out += " = %.2fx and %.2fx as served (%s noise): %s the 1.05x line." % (
                a, b, "same" if same else "not the same", "passes" if max(a, b) <= PASS else "fails")
        else:
            out += "."
        f7, r7 = row.get("flick17"), (ref.get("flick17") if ref and ref is not row else None)
        if f7:
            out += " Same clip from its lossless frames at x264 veryfast crf 17 (the encode of the 12-02 records): %.2f, %.2f" % (f7["text"], f7["leaves"])
            if r7 and r7["text"] > 0 and r7["leaves"] > 0:
                a, b = f7["text"] / r7["text"], f7["leaves"] / r7["leaves"]
                out += " = %.2fx and %.2fx as served: %s." % (a, b, "passes" if max(a, b) <= PASS else "fails")
            else:
                out += "."
    else:
        out += " No flicker clip measured."
    return out


def main(label):
    m = model_of(label)
    d, rows = MODELS[m], gather(m)
    ref = rows.get((d["arms"][0][0], "S"))
    lines = ["task 1586 split: %s, 10 s 1344x768 (243 frames), ltx-rt %s, blx04" % (d["name"], TIP), ""]
    for key, row in rows.items():
        lines.append(arm_text(m, key, row, ref))
        for c in row["clips"]:
            lines.append("    %s job %s load %.1f call %.3f | %s | forwards %s | %s%s" % (
                c["name"], c["job"], c["load"], c["call"], " ".join("%s %.3f" % kv for kv in c["parts"].items()),
                " ".join("%.3f" % x for x in c["f"]), json.dumps(c["arm_env"]), " load fidelity %s" % c["fid"] if c["fid"] else ""))
        if row["flick"]:
            lines.append("    first.py: %s" % row["flick"]["line"])
        if row["video"]:
            lines.append("    colour over difference x8: %s" % row["video"])
    lines += ["", "Beside: sulphur's rows %s s on 12-07 and %.1f s on 12-01; TT Console LightX2V 16-17 s per 10 s start-picture clip; stream target 8.0 s." % (d["now"], d["then"]),
              "Reconcile: encodes + set-up + forwards + denoise other + decode + other = the call's seconds (other is the residue of the call outside every section)."]
    mine = [(k, r) for k, r in rows.items() if k[0] == label]
    job = next((c["job"] for _, r in mine for c in r["clips"]), "?")
    out = ["ROWS task #1586, blx04 job %s (%s): %s, 10 s 1344x768, ltx-rt tip %s." % (job, label, d["name"], TIP)]
    if ref and ref["call"] and not any(r is ref for _, r in mine):
        out.append("As served (earlier job): %.2f s%s." % (ref["call"], ", flicker sign text %.2f, leaves %.2f" % (ref["flick"]["text"], ref["flick"]["leaves"]) if ref["flick"] else ""))
    out += [arm_text(m, k, r, ref) for k, r in mine] or ["No clip of this job was kept."]
    if ref and ref["call"]:
        for k, r in mine:
            if r is not ref and r["call"] and d["gap"]:
                out.append("%s carries %.2f s of the %.1f s between sulphur's 12-07 and 12-01 rows (%s s and %.1f s)." % (
                    r["what"].split(" (")[0].capitalize(), ref["call"] - r["call"], d["gap"], d["now"], d["then"]))
    if ref and ref.get("flick") and ref.get("flick17") and d.get("why", True):
        why = ("Why as served reads %.2f on the sign text against 0.13-0.15 for tt-metal main: the encode, not the model. The same frames read "
               "%.2f / %.2f encoded as those records were (lossless frames, x264 veryfast crf 17) and %.2f / %.2f in the tree's default export "
               "(x264 ultrafast crf 20, tonight's clips); same scene and seed, same decoder default (HiFi2 attention, no decoder fidelity "
               "key), same still-area code in first.py (12-07 added -vsync 0 only). The 0.14-0.18 written first was text clips, not this "
               "start-picture clip." % (ref["flick"]["text"], ref["flick17"]["text"], ref["flick17"]["leaves"], ref["flick"]["text"], ref["flick"]["leaves"]))
        out.append(why)
        lines += ["", why]
    PRIV.mkdir(parents=True, exist_ok=True)
    tmp = PRIV / ("SPLIT-%s.txt.tmp" % m)
    tmp.write_text("\n".join(lines) + "\n")
    tmp.rename(PRIV / ("SPLIT-%s.txt" % m))
    out.append("Table: %s" % (PRIV / ("SPLIT-%s.txt" % m)))
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
