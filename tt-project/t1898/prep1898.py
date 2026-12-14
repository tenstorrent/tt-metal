#!/usr/bin/env python3
"""prep1898.py (task 1898): the serving project's split-off voice rerun vr9 (yyz2-d35u02), made ready for the ECAPA
likeness of tt-project/t1886/rows1886.py (used unchanged: its load_sound, to16k, sound_stats and its `ecapa` step), beside
the split-on clips of its run vr7 that task 1894 scored.
  prep   <vr9 dir> <voices dir> <vr7 clips dir> <out dir>   reads vr9's rows.jsonl and clips, the voices and vr7's four
         clips (all read only) and writes only under <out dir>: jobs.json (per job: leg, model, seed, voice, worker, split,
         the serving project's seconds, sha256), snd/<id>.wav (the clip's sound track, by ffmpeg), rows/snd/*.npy (16 kHz
         mono) and rows/pair-*.json: one per clip x voice (voice clips and plain twins alike), one per used voice x voice,
         one per vr9 clip x the vr7 clip of the same seed and voice; vr7.json (byte-equal or not, sound and picture diff).
  table  <out dir>                                           after `rows1886.py ecapa <out dir>/rows <ecapa model dir>`:
         likeness1898.json and tables.md
Run with the ECAPA venv's python -I (numpy, scipy, soundfile). CPU only, no device."""
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PASS = 0.68
FFMPEG = "/usr/bin/ffmpeg"
# vr7's four split-on clips (task 1894): id, file, seed, voice, likeness own voice span / whole (likeness1894.json)
VR7 = [
    ("video_206", "d35u02-20261214T142905.mp4", 41, "female6", 0.4579, 0.4674),
    ("video_207", "d35u02-20261214T142953.mp4", 42, "male0", 0.6918, 0.6844),
    ("video_208", "d35u02-20261214T143031.mp4", 42, "male0", 0.6918, 0.6844),
    ("video_209", "d35u02-20261214T143119.mp4", 42, "female0", 0.5049, 0.5130),
]
MODEL = {"h3-fast": "LightX2V", "h3-10eros-max": "ErosMax"}


def _measure():
    spec = importlib.util.spec_from_file_location("rows1886", HERE.parent / "t1886" / "rows1886.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _track(src, wav):
    subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(src), "-vn", "-c:a", "pcm_f32le", str(wav)], check=True)


def jobs_of(vr9):
    """The jobs of rows.jsonl that made a clip (the driver's end reload is no job of its plan and is left out)."""
    out = []
    for line in Path(vr9, "rows.jsonl").read_text().splitlines():
        r = json.loads(line) if line.strip() else {}
        if not r.get("mp4") or r.get("name") == "end-reload":
            continue
        gen = fwd = None
        for p in r.get("perf") or []:
            g = re.search(r"PERF\|render\|generate_wall=([0-9.]+)s forwards=(\d+) .*forward_s=([0-9.,]+)", str(p))
            if g:
                gen, fwd = float(g.group(1)), g.group(3)
        wb, wa = r.get("worker_before") or {}, r.get("worker_after") or {}
        out.append({"id": r["id"], "file": Path(r["mp4"]).name, "leg": r["name"], "model": MODEL.get(r["model"], r["model"]),
                    "seed": r["seed"], "voice": r.get("voice"), "new": r.get("new"), "ok": r.get("ok"), "cut": r.get("cut"),
                    "why": r.get("why"), "worker": r.get("worker_job"), "split": r.get("split"),
                    "split_before_after": [wb.get("split"), wa.get("split")], "workers_before_after": [wb.get("job"), wa.get("job")],
                    "generate_s": gen, "forward_s": fwd, "wall_s": r.get("wall_s"), "outer_wall_s": r.get("outer_wall_s"),
                    "sp_audio": r.get("audio"), "at": r.get("at")})
    return out


def prep(vr9, voices, vr7, out):
    import numpy as np
    m = _measure()
    vr9, voices, vr7, out = Path(vr9), Path(voices), Path(vr7), Path(out)
    rows = out / "rows"
    (rows / "snd").mkdir(parents=True, exist_ok=True)
    (out / "snd").mkdir(parents=True, exist_ok=True)
    ref = {}
    for v in sorted(voices.glob("*.wav")):
        x, rate = m.load_sound(v, None)
        ref[v.stem] = {"npy": "snd/ref-%s.npy" % v.stem, "stats": m.sound_stats(x, rate), "path": str(v)}
        np.save(rows / ref[v.stem]["npy"], m.to16k(x, rate))
    jobs = jobs_of(vr9)
    for j in jobs:
        src = vr9 / "clips" / j["file"]
        j["sha256"] = _sha(src)
        wav = out / "snd" / (j["id"] + ".wav")
        _track(src, wav)
        x, rate = m.load_sound(wav, None)
        j["sound"] = dict(m.sound_stats(x, rate), file=j["file"] + " (lossy track)")
        np.save(rows / ("snd/%s.npy" % j["id"]), m.to16k(x, rate))
        for v in ref:
            key = "%s~%s" % (j["id"], v)
            (rows / ("pair-%s.json" % key)).write_text(json.dumps({
                "key": key, "clip": j["id"], "own_voice": j["voice"], "voice": v,
                "after": {"snd16k": "snd/%s.npy" % j["id"], "ref16k": ref[v]["npy"], "sound": j["sound"], "voice_ref": ref[v]["path"]}}))
        print("prep", j["id"], j["leg"], j["voice"], json.dumps(j["sound"]), flush=True)
    for u in sorted({j["voice"] for j in jobs if j["voice"]}):  # the used voices against every voice
        for v in ref:
            key = "voice-%s~%s" % (u, v)
            (rows / ("pair-%s.json" % key)).write_text(json.dumps({
                "key": key, "clip": "voice-" + u, "own_voice": u, "voice": v,
                "after": {"snd16k": ref[u]["npy"], "ref16k": ref[v]["npy"], "sound": ref[u]["stats"], "voice_ref": ref[v]["path"]}}))
    # vr7's split-on clips beside the vr9 clip of the same model (LightX2V), seed and voice
    cmp7 = []
    for cid, name, seed, voice, span7, whole7 in VR7:
        src7 = vr7 / name
        wav7 = out / "snd" / ("vr7-%s.wav" % cid)
        _track(src7, wav7)
        x7, r7 = m.load_sound(wav7, None)
        np.save(rows / ("snd/vr7-%s.npy" % cid), m.to16k(x7, r7))
        sha7 = _sha(src7)
        for j in jobs:
            if j["model"] != "LightX2V" or j["seed"] != seed or j["voice"] != voice:
                continue
            x9, r9 = m.load_sound(out / "snd" / (j["id"] + ".wav"), None)
            n = min(x7.shape[1], x9.shape[1])
            a, b = x7.mean(0)[:n], x9.mean(0)[:n]
            d = a - b
            row = {"vr9": j["id"], "vr7": cid, "seed": seed, "voice": voice, "byte_equal": sha7 == j["sha256"],
                   "sha256_vr7": sha7, "sha256_vr9": j["sha256"], "vr7_span": span7, "vr7_whole": whole7,
                   "sound_samples": [int(x7.shape[1]), int(x9.shape[1])], "sound_pcc": round(float(np.corrcoef(a, b)[0, 1]), 5),
                   "sound_diff_rms_db_below_signal": round(float(20 * np.log10((np.sqrt((a ** 2).mean()) + 1e-12) /
                                                                               (np.sqrt((d ** 2).mean()) + 1e-12))), 2),
                   "sound_max_abs_diff": round(float(np.abs(d).max()), 5)}
            if not row["byte_equal"]:  # the pictures: ffmpeg's psnr filter, all frames
                p = subprocess.run([FFMPEG, "-nostdin", "-v", "info", "-i", str(vr9 / "clips" / j["file"]), "-i", str(src7),
                                    "-lavfi", "[0:v][1:v]psnr", "-an", "-f", "null", "-"], capture_output=True, text=True)
                g = re.search(r"PSNR y:([0-9.inf]+) .*average:([0-9.inf]+) min:([0-9.inf]+)", p.stderr)
                row["picture_psnr_y_avg_min"] = [g.group(1), g.group(2), g.group(3)] if g else None
            key = "x9-%s~vr7-%s" % (j["id"], cid)
            (rows / ("pair-%s.json" % key)).write_text(json.dumps({
                "key": key, "clip": j["id"], "own_voice": voice, "voice": "vr7-" + cid,
                "after": {"snd16k": "snd/%s.npy" % j["id"], "ref16k": "snd/vr7-%s.npy" % cid, "sound": j["sound"],
                          "voice_ref": str(src7)}}))
            cmp7.append(row)
            print("vr7", json.dumps(row), flush=True)
    (out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (out / "vr7.json").write_text(json.dumps(cmp7, indent=1))
    print("prep: %d jobs (%d with a voice), %d voices, %d vr7 comparisons" % (
        len(jobs), sum(1 for j in jobs if j["voice"]), len(ref), len(cmp7)))


def _two(m, np, a_mp4, b_mp4, a_wav, b_wav):
    """Two clips of the same request: byte-equal or not, the two sound tracks, the pictures (ffmpeg psnr, all frames)."""
    xa, _ = m.load_sound(a_wav, None)
    xb, _ = m.load_sound(b_wav, None)
    n = min(xa.shape[1], xb.shape[1])
    a, b = xa.mean(0)[:n], xb.mean(0)[:n]
    d = a - b
    row = {"byte_equal": _sha(a_mp4) == _sha(b_mp4), "sound_pcc": round(float(np.corrcoef(a, b)[0, 1]), 5),
           "sound_diff_rms_db_below_signal": round(float(20 * np.log10((np.sqrt((a ** 2).mean()) + 1e-12) /
                                                                       (np.sqrt((d ** 2).mean()) + 1e-12))), 2)}
    p = subprocess.run([FFMPEG, "-nostdin", "-v", "info", "-i", str(a_mp4), "-i", str(b_mp4), "-lavfi", "[0:v][1:v]psnr",
                        "-an", "-f", "null", "-"], capture_output=True, text=True)
    g = re.search(r"PSNR y:([0-9.inf]+) .*average:([0-9.inf]+) min:([0-9.inf]+)", p.stderr)
    row["picture_psnr_y_avg_min"] = [g.group(1), g.group(2), g.group(3)] if g else None
    return row


# vr6's three served LightX2V voice clips (run 34025; split on, the same ltx-rt tree 33060df8d39f, serving release
# 8497ddc90eac, other worker starts; rows: task 1889): id, file, seed, voice
VR6 = [
    ("video_189", "d35u02-20261214T123704.mp4", 41, "female6"),
    ("video_193", "d35u02-20261214T125718.mp4", 42, "female0"),
    ("video_194", "d35u02-20261214T125854.mp4", 43, "male1"),
]


def control(vr6, vr7, vr9, voices, out):
    """The control for 'not byte-equal to vr7': two split-on runs (vr6, vr7) of the same seed and voice against each other,
    and vr6 against vr9. Adds rows/pair-vr6-*.json (vr6's clips against every voice) and writes ctl.json."""
    import numpy as np
    m = _measure()
    vr6, vr7, vr9, voices, out = Path(vr6), Path(vr7), Path(vr9), Path(voices), Path(out)
    rows = out / "rows"
    jobs = json.loads((out / "jobs.json").read_text())
    ctl = []
    for cid, name, seed, voice in VR6:
        wav = out / "snd" / ("vr6-%s.wav" % cid)
        _track(vr6 / name, wav)
        x, rate = m.load_sound(wav, None)
        st = m.sound_stats(x, rate)
        np.save(rows / ("snd/vr6-%s.npy" % cid), m.to16k(x, rate))
        for v in sorted(voices.glob("*.wav")):
            key = "vr6-%s~%s" % (cid, v.stem)
            (rows / ("pair-%s.json" % key)).write_text(json.dumps({
                "key": key, "clip": "vr6-" + cid, "own_voice": voice, "voice": v.stem,
                "after": {"snd16k": "snd/vr6-%s.npy" % cid, "ref16k": "snd/ref-%s.npy" % v.stem, "sound": st, "voice_ref": str(v)}}))
        for c7, n7, s7, v7, _, _ in VR7:
            if (s7, v7) == (seed, voice):
                ctl.append(dict({"a": "vr6 " + cid, "b": "vr7 " + c7, "seed": seed, "voice": voice, "split": "on / on"},
                                **_two(m, np, vr6 / name, vr7 / n7, wav, out / "snd" / ("vr7-%s.wav" % c7))))
        for j in jobs:
            if j["model"] == "LightX2V" and (j["seed"], j["voice"]) == (seed, voice):
                ctl.append(dict({"a": "vr6 " + cid, "b": "vr9 " + j["id"], "seed": seed, "voice": voice, "split": "on / off"},
                                **_two(m, np, vr6 / name, vr9 / "clips" / j["file"], wav, out / "snd" / (j["id"] + ".wav"))))
    for r in ctl:
        print("ctl", json.dumps(r), flush=True)
    (out / "ctl.json").write_text(json.dumps(ctl, indent=1))


def _rng(vals):
    return "%.2f to %.2f" % (min(vals), max(vals)) if vals else "n/a"


def table(out):
    out = Path(out)
    rows = out / "rows"
    e = json.loads((rows / "ecapa.json").read_text())["cos"]
    jobs = json.loads((out / "jobs.json").read_text())
    cmp7 = json.loads((out / "vr7.json").read_text())
    voices = sorted({p.name.split("~")[1][:-5] for p in rows.glob("pair-voice-*~*.json")})
    grp = lambda v: v.rstrip("0123456789")  # noqa: E731  female / male: one speaker each (the voice x voice rows)
    sc = {j["id"]: {v: e["after/%s~%s" % (j["id"], v)] for v in voices} for j in jobs}
    res = {"pass_line": PASS, "clips": [], "plain": [], "voices": {}, "vr7": cmp7}
    md = []
    md.append("| clip | model | leg | seed | voice | likeness, own voice (span / whole) | the same speaker's other cuts (span) | "
              "the other speaker's 7 cuts (span) | plain twin (no voice) against this voice (span) | follows its voice (0.68) | "
              "split-on row of vr7 (span) | off minus on | mp4 byte-equal to vr7's | worker / split |")
    md.append("| " + " | ".join(["---"] * 14) + " |")
    plain = {(j["model"], j["seed"]): j for j in jobs if not j["voice"]}
    seen = {}
    for j in jobs:
        s = sc[j["id"]]
        if not j["voice"]:
            row = {"clip": j["id"], "model": j["model"], "leg": j["leg"], "seed": j["seed"],
                   "span": {v: s[v]["span"] for v in voices}, "whole": {v: s[v]["whole"] for v in voices},
                   "female_span": _rng([s[v]["span"] for v in voices if grp(v) == "female"]),
                   "male_span": _rng([s[v]["span"] for v in voices if grp(v) == "male"]), "sound": j["sound"]}
            res["plain"].append(row)
            continue
        own = j["voice"]
        same = [s[v]["span"] for v in voices if v != own and grp(v) == grp(own)]
        other = [s[v]["span"] for v in voices if grp(v) != grp(own)]
        tw = plain.get((j["model"], j["seed"]))
        tws = sc[tw["id"]][own]["span"] if tw else None
        c7 = [c for c in cmp7 if c["vr9"] == j["id"]]
        dup = seen.get(j["sha256"])
        seen.setdefault(j["sha256"], j["id"])
        row = {"clip": j["id"], "model": j["model"], "leg": j["leg"], "seed": j["seed"], "voice": own, "new": j["new"],
               "own_span": s[own]["span"], "own_whole": s[own]["whole"], "same_speaker_span": [min(same), max(same)],
               "other_speaker_span": [min(other), max(other)], "plain_twin": tw and tw["id"], "plain_twin_span": tws,
               "follows_voice": bool(s[own]["span"] >= PASS), "byte_equal_to_vr9_clip": dup, "ok": j["ok"], "cut": j["cut"],
               "worker": j["worker"], "split": j["split"], "split_before_after": j["split_before_after"],
               "vr7": [{"clip": c["vr7"], "span": c["vr7_span"], "off_minus_on": round(s[own]["span"] - c["vr7_span"], 4),
                        "whole_off_minus_on": round(s[own]["whole"] - c["vr7_whole"], 4), "byte_equal": c["byte_equal"],
                        "clip_to_clip": e["after/x9-%s~vr7-%s" % (j["id"], c["vr7"])]} for c in c7],
               "sound": j["sound"], "sha256": j["sha256"]}
        res["clips"].append(row)
        note = ("yes" if row["follows_voice"] else "no") + (" (the mp4 is byte-equal to %s's)" % dup if dup else "") + \
               (" (the serving project's picture check failed: hard cut)" if j["cut"] else "")
        md.append("| %s | %s | %s | %d | %s | %.3f / %.3f | %s | %s | %s | %s | %s | %s | %s | %s / %s |" % (
            j["id"], j["model"], j["leg"], j["seed"], own, s[own]["span"], s[own]["whole"], _rng(same), _rng(other),
            "none" if tws is None else "%.2f (%s)" % (tws, tw["id"]), note,
            ", ".join("%.3f (%s)" % (c["span"], c["clip"]) for c in row["vr7"]) or "none",
            ", ".join("%+.3f" % c["off_minus_on"] for c in row["vr7"]) or "n/a",
            ", ".join("yes" if c["byte_equal"] else "no" for c in row["vr7"]) or "n/a", j["worker"], j["split"]))
    for u in sorted({j["voice"] for j in jobs if j["voice"]}):
        vs = {v: e["after/voice-%s~%s" % (u, v)]["span"] for v in voices}
        res["voices"][u] = {"same": _rng([c for v, c in vs.items() if v != u and grp(v) == grp(u)]),
                            "other": _rng([c for v, c in vs.items() if grp(v) != grp(u)]), "span": vs,
                            "sound": json.loads((rows / ("pair-voice-%s~%s.json" % (u, u))).read_text())["after"]["sound"]}
    md.append("")
    md.append("| plain twin | model | seed | against the 7 female cuts (span) | against the 7 male cuts (span) |")
    md.append("| --- | --- | --- | --- | --- |")
    for r in res["plain"]:
        md.append("| %s | %s | %d | %s | %s |" % (r["clip"], r["model"], r["seed"], r["female_span"], r["male_span"]))
    md.append("")
    md.append("| clip | voice | RMS dBFS | peak dBFS | clipped samples | noise floor dB | sound active (share of 20 ms windows) | "
              "active span s | the voice file's floor dB |")
    md.append("| " + " | ".join(["---"] * 9) + " |")
    for j in jobs:
        st = j["sound"]
        sp = st["active_span_s"]
        md.append("| %s | %s | %.2f | %.2f | %d | %.1f | %d%% | %s | %s |" % (
            j["id"], j["voice"] or "none (plain twin, %s)" % j["model"], st["rms_db"], st["peak_db"], st["clipped_samples"],
            st["noise_floor_db"], round(100 * st["speech_share"]), "%.2f to %.2f" % tuple(sp) if sp else "none",
            "%.1f" % res["voices"][j["voice"]]["sound"]["noise_floor_db"] if j["voice"] else "n/a"))
    md.append("")
    md.append("| clip | model | leg | seed | voice | generate s | forwards s | request wall s | worker |")
    md.append("| " + " | ".join(["---"] * 9) + " |")
    for j in jobs:
        md.append("| %s | %s | %s | %d | %s | %s | %s | %s | %s |" % (
            j["id"], j["model"], j["leg"], j["seed"], j["voice"] or "none", j["generate_s"],
            (j["forward_s"] or "").replace(",", " / "), j["wall_s"], j["worker"]))
    md.append("")
    md.append("| vr9 clip | vr7 clip | seed | voice | mp4 byte-equal | sound: correlation of the two tracks | sound: difference below "
              "the signal dB | picture PSNR dB (Y / average / worst frame) | ECAPA clip against clip (span / whole) |")
    md.append("| " + " | ".join(["---"] * 9) + " |")
    for c in cmp7:
        cc = e["after/x9-%s~vr7-%s" % (c["vr9"], c["vr7"])]
        md.append("| %s | %s | %d | %s | %s | %.4f | %.1f | %s | %.3f / %.3f |" % (
            c["vr9"], c["vr7"], c["seed"], c["voice"], "yes" if c["byte_equal"] else "no", c["sound_pcc"],
            c["sound_diff_rms_db_below_signal"], " / ".join(c.get("picture_psnr_y_avg_min") or ["n/a"]), cc["span"], cc["whole"]))
    if (out / "ctl.json").exists():  # the control: two split-on runs against each other, and vr6 against vr9
        res["ctl"] = json.loads((out / "ctl.json").read_text())
        res["vr6"] = {}
        md.append("")
        md.append("| clip a | clip b | seed | voice | split (a / b) | mp4 byte-equal | sound: correlation of the two tracks | "
                  "sound: difference below the signal dB | picture PSNR dB (Y / average / worst frame) |")
        md.append("| " + " | ".join(["---"] * 9) + " |")
        for c in res["ctl"]:
            md.append("| %s | %s | %d | %s | %s | %s | %.4f | %.1f | %s |" % (
                c["a"], c["b"], c["seed"], c["voice"], c["split"], "yes" if c["byte_equal"] else "no", c["sound_pcc"],
                c["sound_diff_rms_db_below_signal"], " / ".join(c.get("picture_psnr_y_avg_min") or ["n/a"])))
        md.append("")
        md.append("| seed | voice | vr6, split on (span / whole) | vr7, split on (span / whole) | vr9, split off (span / whole) |")
        md.append("| --- | --- | --- | --- | --- |")
        for cid, _, seed, voice in VR6:
            s6 = e["after/vr6-%s~%s" % (cid, voice)]
            res["vr6"][cid] = {"seed": seed, "voice": voice, "own_span": s6["span"], "own_whole": s6["whole"],
                               "other_speaker_span": _rng([e["after/vr6-%s~%s" % (cid, v)]["span"] for v in voices
                                                           if grp(v) != grp(voice)])}
            s7 = ["%.3f / %.3f (%s)" % (c[4], c[5], c[0]) for c in VR7 if (c[2], c[3]) == (seed, voice)]
            s9 = ["%.3f / %.3f (%s)" % (r["own_span"], r["own_whole"], r["clip"]) for r in res["clips"]
                  if r["model"] == "LightX2V" and (r["seed"], r["voice"]) == (seed, voice)]
            md.append("| %d | %s | %.3f / %.3f (%s) | %s | %s |" % (seed, voice, s6["span"], s6["whole"], cid,
                                                                  ", ".join(s7) or "none", ", ".join(s9) or "none"))
    (out / "likeness1898.json").write_text(json.dumps(res, indent=1))
    (out / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("voices:", json.dumps({u: {k: v[k] for k in ("same", "other")} for u, v in res["voices"].items()}))
    print("wrote", out / "likeness1898.json", out / "tables.md")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["prep"] and len(a) == 5:
        prep(*a[1:])
    elif a[:1] == ["control"] and len(a) == 6:
        control(*a[1:])
    elif a[:1] == ["table"] and len(a) == 2:
        table(a[1])
    else:
        sys.exit(__doc__)
