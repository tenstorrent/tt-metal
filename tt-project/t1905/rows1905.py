# Task 1905 rows: the sound of each clip of the eros voice prompt job, scored with task 1886's functions (unchanged;
# frame: tt-project/t1900/rows1900.py).
#   rows1905.py prep <clips dir> <rows dir>    tracks -> rows/snd/<tag>.npy (16 kHz mono), rows/pair-*.json, stats.json
#   (then: tt-project/t1886/rows1886.py ecapa <rows dir> <ecapa model dir>   -> rows/ecapa.json)
#   rows1905.py table <rows dir>               markdown table -> stdout and rows/table.md
# The reference voice is rows/snd/ref-male3.npy (task 1898's 16 kHz copy of vr9's voice, from task 1900's rows).
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("rows1886", HERE.parent / "t1886" / "rows1886.py")
r86 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r86)

# tag: (arm, seed, voice sent, plain twin)
A = "(a) owl pictures, prompt: a man speaks off screen"
B = "(b) empty-room pictures, the man's prompt"
CLIPS = {
    "a-s42-male3": (A, 42, "male3", "a-s42-plain"),
    "b-s42-male3": (B, 42, "male3", "b-s42-plain"),
    "a-s43-male3": (A, 43, "male3", "a-s43-plain"),
    "b-s43-male3": (B, 43, "male3", "b-s43-plain"),
    "a-s42-plain": (A, 42, None, None),
    "b-s42-plain": (B, 42, None, None),
    "a-s43-plain": (A, 43, None, None),
    "b-s43-plain": (B, 43, None, None),
}
VOICES = ("male3",)


def prep(clips, rows):
    clips, rows = Path(clips), Path(rows)
    (rows / "snd").mkdir(parents=True, exist_ok=True)
    rates = {}
    for rf in clips.glob("results-*.jsonl"):
        for line in rf.read_text().splitlines():
            row = json.loads(line)
            if row.get("tag"):
                rates[row["tag"]] = row.get("audio_rate")
    stats = {}
    for tag in CLIPS:
        mp4 = clips / f"{tag}.mp4"
        if not mp4.exists():
            continue
        # the ECAPA environment has no `av`: the track is decoded to a float wav by ffmpeg, as the file holds it
        wav = rows / "snd" / f"{tag}.track.wav"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vn", "-c:a", "pcm_f32le", str(wav)], check=True
        )
        x, rate = r86.load_sound(wav, None)
        st = r86.sound_stats(x, rate)
        np.save(rows / "snd" / f"{tag}.npy", r86.to16k(x, rate))
        raw = clips / f"{tag}.npy"
        if raw.exists() and rates.get(tag):
            xr, rr = r86.load_sound(raw, rates[tag])
            sr = r86.sound_stats(xr, rr)
            st["raw"] = {k: sr.get(k) for k in ("rate", "channels", "rms_db", "peak", "clipped_samples", "noise_floor_db")}
        stats[tag] = st
        print("sound", tag, {k: st.get(k) for k in ("dur_s", "rate", "channels", "rms_db", "peak", "clipped_samples")})
    for tag, st in stats.items():
        twin = CLIPS[tag][3]
        refs = [(v, f"snd/ref-{v}.npy") for v in VOICES]
        if twin and twin in stats:
            refs.append((twin, f"snd/{twin}.npy"))
        for name, path in refs:
            key = f"{tag}~{name}"
            doc = {"key": key, "after": {"snd16k": f"snd/{tag}.npy", "ref16k": path, "sound": st, "voice_ref": name}}
            (rows / f"pair-{key}.json").write_text(json.dumps(doc))
    (rows / "stats.json").write_text(json.dumps(stats, indent=1))
    print("prep: %d clips, %d pairs" % (len(stats), len(list(rows.glob("pair-*.json")))))


def _c(cos, tag, ref):
    d = cos.get(f"after/{tag}~{ref}")
    if not d:
        return "-"
    f = lambda v: "-" if v is None else "%.2f" % v  # noqa: E731
    return f"{f(d['span'])} / {f(d['whole'])}"


def table(rows):
    rows = Path(rows)
    cos = json.loads((rows / "ecapa.json").read_text())["cos"]
    stats = json.loads((rows / "stats.json").read_text())
    out = [
        "| clip | arm | seed | voice sent | male3 span / whole | plain twin span / whole "
        "| level dB | peak | clipped samples | noise floor dB | speech share |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tag, (arm, seed, voice, twin) in CLIPS.items():
        st = stats.get(tag)
        if not st:
            out.append(f"| {tag} | {arm} | {seed} | {voice or 'none'} | not rendered | | | | | | |")
            continue
        raw = st.get("raw") or {}
        clipped = "%s (samples before the encode: %s)" % (st["clipped_samples"], raw.get("clipped_samples", "-"))
        out.append(
            f"| {tag} | {arm} | {seed} | {voice or 'none'} | {_c(cos, tag, 'male3')} "
            f"| {_c(cos, tag, twin) if twin and twin in stats else '-'} | {st['rms_db']} | {st['peak']} | {clipped} "
            f"| {st['noise_floor_db']} | {st.get('speech_share')} |"
        )
    text = "\n".join(out) + "\n"
    (rows / "table.md").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "table":
        table(sys.argv[2])
    else:
        sys.exit("usage: rows1905.py prep <clips dir> <rows dir> | table <rows dir>")
