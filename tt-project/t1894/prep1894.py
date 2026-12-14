#!/usr/bin/env python3
"""prep1894.py (task 1894): the served LightX2V voice clips of the serving project's driver vr7, made ready for the
ECAPA likeness of tt-project/t1886/rows1886.py (used unchanged: its load_sound, to16k, sound_stats and its `ecapa` step).
  prep   <clips dir> <voices dir> <out dir>    reads the clips and voices (read only), writes only under <out dir>:
         snd/<id>.wav (the clip's sound track, by ffmpeg), rows/snd/*.npy (16 kHz mono) and rows/pair-*.json, one per
         clip x voice (the clip's own voice and every other voice as the control) and one per used voice x voice.
  table  <out dir>                              after `rows1886.py ecapa <out dir>/rows <ecapa model dir>`: the rows
Run with the ECAPA venv's python -I (numpy, scipy, soundfile). CPU only, no device."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PASS = 0.68
# id, file in vr7/clips, the driver's name, seed, voice, the serving project's generate seconds (its PERF line), wall s
CLIPS = [
    ("video_206", "d35u02-20261214T142905.mp4", "lx-warm-voice-s41", 41, "female6", 15.019, 22.8),
    ("video_207", "d35u02-20261214T142953.mp4", "lx-male-new-s42", 42, "male0", 12.452, 13.3),
    ("video_208", "d35u02-20261214T143031.mp4", "lx-male-rep-s42", 42, "male0", 12.517, 13.6),
    ("video_209", "d35u02-20261214T143119.mp4", "lx-female-new-s42", 42, "female0", 12.595, 13.6),
]


def _measure():
    spec = importlib.util.spec_from_file_location("rows1886", HERE.parent / "t1886" / "rows1886.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def prep(clips, voices, out):
    import numpy as np
    m = _measure()
    clips, voices, out = Path(clips), Path(voices), Path(out)
    rows = out / "rows"
    (rows / "snd").mkdir(parents=True, exist_ok=True)
    (out / "snd").mkdir(parents=True, exist_ok=True)
    vs = sorted(voices.glob("*.wav"))
    ref = {}
    for v in vs:
        x, rate = m.load_sound(v, None)
        ref[v.stem] = {"npy": "snd/ref-%s.npy" % v.stem, "stats": m.sound_stats(x, rate), "path": str(v)}
        np.save(rows / ref[v.stem]["npy"], m.to16k(x, rate))
    for cid, name, label, seed, voice, gen_s, wall_s in CLIPS:
        wav = out / "snd" / (cid + ".wav")
        subprocess.run(["/usr/bin/ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(clips / name), "-vn", "-c:a", "pcm_f32le",
                        str(wav)], check=True)
        x, rate = m.load_sound(wav, None)
        st = dict(m.sound_stats(x, rate), file=name + " (lossy track)")
        np.save(rows / ("snd/%s.npy" % cid), m.to16k(x, rate))
        for v in ref:
            key = "%s~%s" % (cid, v)
            (rows / ("pair-%s.json" % key)).write_text(json.dumps({
                "key": key, "clip": cid, "file": name, "label": label, "seed": seed, "own_voice": voice, "voice": v,
                "generate_s": gen_s, "wall_s": wall_s,
                "after": {"snd16k": "snd/%s.npy" % cid, "ref16k": ref[v]["npy"], "sound": st, "voice_ref": ref[v]["path"]}}))
        print("prep", cid, voice, json.dumps(st))
    for u in sorted({c[4] for c in CLIPS}):  # the used voices against every voice: what two speakers score
        for v in ref:
            key = "voice-%s~%s" % (u, v)
            (rows / ("pair-%s.json" % key)).write_text(json.dumps({
                "key": key, "clip": "voice-" + u, "own_voice": u, "voice": v,
                "after": {"snd16k": ref[u]["npy"], "ref16k": ref[v]["npy"], "sound": ref[u]["stats"], "voice_ref": ref[v]["path"]}}))
        print("prep voice", u, json.dumps(ref[u]["stats"]))


def table(out):
    out = Path(out)
    rows = out / "rows"
    e = json.loads((rows / "ecapa.json").read_text())
    res = {"pass_line": PASS, "model": e["model"], "seconds_per_clip": e["seconds_per_clip"], "clips": [], "voices": {}}
    for cid in [c[0] for c in CLIPS] + sorted({"voice-" + c[4] for c in CLIPS}):
        ps = [json.loads(p.read_text()) for p in sorted(rows.glob("pair-%s~*.json" % cid))]
        own = ps[0]["own_voice"]
        sc = {p["voice"]: e["cos"]["after/" + p["key"]] for p in ps}
        others = sorted(((v, c["span"], c["whole"]) for v, c in sc.items() if v != own), key=lambda t: -t[1])
        row = {"clip": cid, "own_voice": own, "own_span": sc[own]["span"], "own_whole": sc[own]["whole"],
               "best_other": others[0][0], "best_other_span": others[0][1],
               "others_span_mean": round(sum(o[1] for o in others) / len(others), 4),
               "others_span": {o[0]: o[1] for o in others}, "others_whole": {o[0]: o[2] for o in others},
               "own_rank_of_%d" % len(sc): 1 + sum(o[1] > sc[own]["span"] for o in others),
               "sound": ps[0]["after"]["sound"]}
        if cid.startswith("voice-"):
            res["voices"][own] = row
        else:
            p = ps[0]
            row.update(seed=p["seed"], label=p["label"], file=p["file"], generate_s=p["generate_s"], wall_s=p["wall_s"],
                       follows_voice=bool(sc[own]["span"] >= PASS), own_minus_best_other=round(sc[own]["span"] - others[0][1], 4))
            res["clips"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("others_span", "others_whole")}))
    (out / "likeness1894.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "likeness1894.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["prep"] and len(a) == 4:
        prep(*a[1:])
    elif a[:1] == ["table"] and len(a) == 2:
        table(a[1])
    else:
        sys.exit(__doc__)
