"""Task 2001: deliver the mallow clips to /home/smarton/relayer-momo/mallow/. Re-runnable: run it again after a new clip lands.

cd /home/smarton/fasth3/tt-metal && python3 -I tt-project/t2001/deliver2001.py        (options, for a trial: --arms <tsv> --dest <dir>)

For every arm of arms.tsv whose clip exists (out/<dir>/clip-<arm>-s42.mp4; an npy arm also needs its audio .npy and done json):
  reader (stage-read2001.sh, on yyz2-c31u02) and picture (pic2001.py, under fasth3-cpu), unless done for these very files
  (sha256 of clip and sound kept in /home/smarton/fasth3/data/t2001/deliver/<name>/src.json; a changed file is read again),
  then <name>.mp4 (the clip, unchanged), <name>.wav (raw sound, 16-bit PCM; mp4 arm: its sound track decoded), <name>.png.
ROWS.txt and INDEX.txt are rewritten on every run; an arm without a clip is listed as not yet delivered.
Writes only <name>.{mp4,wav,png}, ROWS.txt and INDEX.txt in the destination. Exit 1 if an arm with a clip could not be delivered.
"""
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path("/home/smarton/fasth3/tt-metal")
K = ROOT / "tt-project/t2001"
Q = Path("/home/smarton/fasth3/data/t2001")
CPU = str(ROOT / "tt-project/harness/bin/fasth3-cpu")
PY = str(ROOT / "python_env/bin/python")
SEED, RATE = 42, 32000
LINE = "here is something i've never admitted on stream i can't function without strawberry milk"
COLS = ["name", "arm", "dir", "sound", "box", "job", "commit", "model", "forwards", "note"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, timeout):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout.strip()[-600:], flush=True)
    if r.returncode:
        raise RuntimeError(f"{Path(str(cmd[0])).name} ... exit {r.returncode}")


def first_text(d, names):
    for n in names:
        p = d / n
        if p.is_file() and p.read_text().strip():
            return p.read_text().strip().splitlines()[0].strip()
    return None


def tree_of(d, arm):
    """tree-<arms>.txt, written by run2001.sh as '<commit> <chain label> <broker job id>'."""
    for p in sorted(d.glob("tree-*.txt")):
        if arm in p.name[5:-4].split(","):
            t = p.read_text().split()
            return {"file": p.name, "text": p.read_text().strip(), "commit": t[0] if t else None, "label": t[1] if len(t) > 1 else None,
                    "job": t[2] if len(t) > 2 else None}
    return {"file": None, "text": "", "commit": None, "label": None, "job": None}


def state_job(label):
    """The blx04 chain keeps '<label>.<try> job <id>' and '... end <id> completed 0' lines in <label>.state."""
    p = Q / f"{label}.state"
    job = None
    if label and p.is_file():
        for ln in p.read_text().splitlines():
            t = ln.split()
            if len(t) >= 3 and t[1] == "job":
                job = t[2]
            if len(t) >= 5 and t[1] == "end" and t[3] == "completed" and t[4] == "0":
                return t[2] + f" (from {p.name})"
    return job and job + f" (from {p.name})"


def facts(a, d):
    """Box, broker job and commit of one arm: arms.tsv text if not '-', else the files beside the clip."""
    tr = tree_of(d, a["arm"])
    box = a["box"] if a["box"] != "-" else first_text(d, ["box", "box.txt", f"box-{a['arm']}.txt"])
    if not box:
        m = re.search(r"\b(blx\d+|yyz\d-[a-z0-9]+)\b", tr["text"])
        box = m.group(1) if m else "not recorded (write the box column of arms.tsv)"
    job = a["job"] if a["job"] != "-" else first_text(d, ["job", "job.txt", f"job-{a['arm']}.txt"]) or tr["job"]
    if not job and box == "blx04":
        job = state_job(tr["label"])
    job = job or "not recorded"
    if tr["label"]:
        job += f"; chain label {tr['label']} ({tr['file']})"
    want = a["commit"]
    if tr["commit"]:
        commit = tr["commit"] + f" ({tr['file']})" + ("" if want in ("-", "none") or tr["commit"].startswith(want) or want.startswith(tr["commit"])
                                                     else f"  DIFFERS from arms.tsv: {want}")
    else:
        commit = {"-": "not recorded", "none": "none (not a tree of ours)"}.get(want, want + " (arms.tsv; no tree-*.txt beside the clip)")
    return box, job, commit


def order(d, arm):
    """Place of the clip among the clips of its process, from rows.jsonl (a 'load' row starts a process)."""
    p = d / "rows.jsonl"
    if not p.is_file():
        return None
    runs = [[]]
    for ln in p.read_text().splitlines():
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if r.get("kind") == "load":
            runs.append([])
        elif r.get("kind") == "clip":
            runs[-1].append((r.get("arm"), r.get("seed")))
    for clips in reversed(runs):
        if (arm, SEED) in clips:
            return f"clip {clips.index((arm, SEED)) + 1} of {len(clips)} of its process (one model load)"
    return None


def last_row(name):
    p = Q / "reads" / name / "read.jsonl"
    row = None
    if p.is_file():
        for ln in p.read_text().splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            row = r if r.get("label") == name else row
    return row


def wav_info(p):
    try:
        with wave.open(str(p), "rb") as w:
            ch, fr, bits, n = w.getnchannels(), w.getframerate(), 8 * w.getsampwidth(), w.getnframes()
        return f"{ch} channel(s), {fr} Hz, {bits}-bit PCM, {n} samples ({n / fr:.3f} s)"
    except (wave.Error, EOFError) as e:
        return f"header not read here ({e})"


def probe(clip):
    """Picture and sound track of an mp4-only clip, as ffprobe reads the file its sender returned."""
    r = subprocess.run([CPU, "ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,sample_rate,channels:format=duration", "-of", "json", str(clip)],
                       timeout=120, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        j = json.loads(r.stdout[r.stdout.index("{"):])
        v = next(s for s in j["streams"] if s["codec_type"] == "video")
        s = next(s for s in j["streams"] if s["codec_type"] == "audio")
        n, d = (int(x) for x in v["avg_frame_rate"].split("/"))
        return (f"{v['width']}x{v['height']}, {v['nb_frames']} frames, {n / d:g} fps, {v['codec_name']}, {float(j['format']['duration']):.3f} s; "
                f"sound track {s['codec_name'].upper()}, {s['sample_rate']} Hz, {s['channels']} channel(s)")
    except (ValueError, KeyError, StopIteration, ZeroDivisionError) as e:
        return f"ffprobe not read here ({type(e).__name__})"


def one(a, dest):
    """Reader, picture and the three files of one arm. Returns the facts INDEX.txt and ROWS.txt print."""
    name, arm, d = a["name"], a["arm"], Q / "out" / a["dir"]
    clip = d / f"clip-{arm}-s{SEED}.mp4"
    work = Q / "deliver" / name
    work.mkdir(parents=True, exist_ok=True)
    done = None
    if (d / f"done-{arm}-s{SEED}.json").is_file():
        done = json.loads((d / f"done-{arm}-s{SEED}.json").read_text())
    if a["sound"] == "npy":
        src = d / f"audio-{arm}-s{SEED}.npy"
        if not src.is_file() or done is None:
            raise RuntimeError(f"the clip is there, {src.name} or done-{arm}-s{SEED}.json is not")
        rate = int(done["rate"])
    else:
        src, rate = clip, RATE
    mark = {"clip": sha(clip), "sound": sha(src), "reader": sha(K / "read2001.py"), "picture": sha(K / "pic2001.py")}
    old = json.loads((work / "src.json").read_text()) if (work / "src.json").is_file() else {}
    same = all(old.get(k) == mark[k] for k in ("clip", "sound"))
    if a["sound"] == "npy":
        sound = src
        wav = Q / "reads" / name / "raw" / f"{name}.wav"
    else:
        sound = wav = work / "sound.wav"
        if not same or not wav.is_file():
            run([CPU, "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", clip, "-vn", "-map", "0:a:0", "-c:a", "pcm_s16le", wav], 120)
    row = last_row(name)
    local = os.environ.get("READ2001_LOCAL") == "1"  # yyz2-c31u02 has no route: the rows that need no recogniser, read here
    if not same or old.get("reader") != mark["reader"] or row is None or not wav.is_file() or ("word_err" not in row and not local):
        run(["bash", K / ("local-read2001.sh" if local else "stage-read2001.sh"), name, rate, f"{name}={sound}"], 235)
        log = (Q / "reads" / name / "read.log").read_text().splitlines()
        if not log or log[-1].strip() != "rc=0":
            raise RuntimeError(f"the reader did not end with rc=0: see {Q}/reads/{name}/read.log")
        row = last_row(name)
        if row is None or not wav.is_file():
            raise RuntimeError("the reader left no row or no wav")
    png = work / "pic.png"
    if not same or old.get("picture") != mark["picture"] or not png.is_file():
        run([CPU, PY, K / "pic2001.py", png, f"{name} (arm {arm})", sound, rate], 200)
    if not png.is_file() or png.stat().st_size < 50000 or png.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("the picture is missing or empty")
    (work / "src.json").write_text(json.dumps(mark))
    files = []
    for ext, s in (("mp4", clip), ("wav", wav), ("png", png)):
        t = dest / f"{name}.{ext}"
        h = sha(s)
        if not t.is_file() or sha(t) != h:
            tmp = dest / f".{name}.{ext}.part"
            shutil.copyfile(s, tmp)
            os.replace(tmp, t)
        if sha(t) != h:
            raise RuntimeError(f"{t.name} is not the copy of {s}")
        files.append((t.name, t.stat().st_size, h))
    box, job, commit = facts(a, d)
    return {"a": a, "row": row, "done": done, "files": files, "box": box, "job": job, "commit": commit, "wav": wav_info(dest / f"{name}.wav"),
            "order": order(d, arm), "src": str(clip), "probe": probe(clip) if a["sound"] == "mp4" else None}


def num(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def rows_text(got, missing, failed, stamp):
    L = ["ROWS: the sound of the mallow clips (task 2001), one line per clip. Written " + stamp + " by tt-project/t2001/deliver2001.py.",
         "authors' reference: none for this scene",
         f'spoken line ({len(LINE.split())} words): "{LINE}"',
         "Read by tt-project/t2001/read2001.py (task 1981's reader) on yyz2-c31u02 from the raw vocoder output (float, as rendered);",
         "a clip whose word error says 'not read' was read by the same reader on the project host (blx04), where no speech recogniser runs;",
         "an mp4-only clip (Console) is read from its own sound track decoded to wav. Rows only, no ranking.",
         ""]
    w = max([len(g["a"]["name"]) for g in got] + [4]) + 2
    L.append(f"{'clip':<{w}}{'side against mid, dB (speech frames)':<40}{'loudness':>9}{'peak':>8}{'clipped':>9}{'above 12 kHz':>14}{'word':>9}")
    L.append(f"{'':<{w}}{'whole':>8}{'1-2 kHz':>9}{'2-4 kHz':>9}{'300-3400 Hz':>13} {'LUFS':>9}{'dBFS':>8}{'samples':>9}{'dB to whole':>14}{'error':>9}")
    for g in got:
        r = g["row"]
        b = r.get("side_mid_band_db") or {}
        L.append(f"{g['a']['name']:<{w}}{num(r.get('side_mid_db')):>8}{num(b.get('1000-2000')):>9}{num(b.get('2000-4000')):>9}{num(b.get('300-3400')):>13} "
                 f"{num(r.get('lufs')):>9}{num(r.get('peak_dbfs')):>8}{r.get('clipped', 'n/a'):>9}{num(r.get('above12k_whole_db')):>14}"
                 f"{(num(r.get('word_err'), 3) if 'word_err' in r else 'not read'):>9}")
    L += ["", "per clip, more:"]
    for g in got:
        r = g["row"]
        L.append(f"  {g['a']['name']} (arm {g['a']['arm']}): {r.get('channels')} channel(s), {r.get('native_rate', r.get('rate'))} Hz, {r.get('dur_s')} s; "
                 f"side against mid over every sample {num(r.get('side_mid_all_db'))} dB; left/right correlation {num(r.get('lr_corr'), 4)}; "
                 f"level above 12 kHz against the voice band {num(r.get('above12k_db'))} dB")
        if "word_err" in r:
            L.append(f"    heard ({r.get('words')} words, mean word probability {num(r.get('word_prob'), 3)}): \"{r.get('text')}\"")
        else:
            L.append("    words: not read (recogniser host unreachable); this clip's other rows were read on the project host with the same reader")
    L += ["",
          "how each row is read:",
          "  side against mid: power of side (L-R)/2 over power of mid (L+R)/2, in dB, on the frames with speech (within 25 dB of the loud",
          "    frames, 100 Hz-8 kHz); whole = all frequencies, then the bands 1-2 kHz, 2-4 kHz and the voice band 300-3400 Hz. Lower = closer to mono.",
          "  loudness: gated loudness of the mono mix, LUFS (BS.1770 weighting). peak: the largest sample of any channel, dB re full scale.",
          "  clipped: samples at or above 0.999 of full scale in any channel.",
          "  above 12 kHz: power from 12 kHz up (to 16 kHz) over the power of the whole spectrum, in dB, on the frames with speech.",
          "  word error: word edits between what Whisper (medium.en) hears and the spoken line, over the line's word count; 0 = every word.",
          f"  all rows of a clip (more bands, flatness, roll-off, word probabilities): {Q}/reads/<clip>/read.jsonl"]
    if failed or missing:
        L += ["", "no rows yet:"] + [f"  {a['name']} (arm {a['arm']}): not delivered: {why}" for a, why in failed] + \
             [f"  {a['name']} (arm {a['arm']}): not yet delivered" for a in missing]
    return "\n".join(L) + "\n"


def index_text(got, missing, failed, stamp):
    first, prompt, srcclip = Q / "in/first.png", Q / "in/prompt.txt", Path("/home/smarton/relayer-momo/mallow/src/sand-slack.mp4")
    ext = [a["name"] for a in [g["a"] for g in got] + [a for a, _ in failed] + missing if a["sound"] == "mp4"]
    L = ["INDEX: the mallow clips (task 2001). Written " + stamp + " by tt-project/t2001/deliver2001.py from tt-project/t2001/arms.tsv.",
         "",
         "scene: frame 0 of sand-slack.mp4, cropped and scaled to 1344x768, as first and last picture",
         f"  src/sand-slack.mp4 sha256 {sha(srcclip) if srcclip.is_file() else 'file not found'}",
         f"  first picture ({first}) sha256 {sha(first)}",
         f"  last picture  ({Q / 'in/last.png'}) sha256 {sha(Q / 'in/last.png')}",
         f"  prompt file   ({prompt}) sha256 {sha(prompt)}",
         "  seed 42, 243 frames, 24 fps, 1344x768",
         "the clips keep the raw pipeline sound and picture: serving's post steps (video filter, sound set to -18 dB, frame 0 pinned) are not applied.",
         *([f"not so for {', '.join(ext)}: the file TT Console returned, unchanged (Console's own post steps, AAC sound track)."] if ext else []),
         "per clip: <name>.mp4 = the clip, copied unchanged; <name>.wav = its raw sound (the vocoder output, 16-bit PCM; mp4-only clip: its sound",
         "track decoded); <name>.png = waveform and spectrogram of left, right, mid and side, the same scales in every picture. Rows: ROWS.txt.",
         "authors' reference: none for this scene",
         ""]
    for g in got:
        a, dn = g["a"], g["done"] or {}
        keys = " ".join(f"{k}={v}" for k, v in sorted(dn.get("env", {}).items())) if g["done"] else "none recorded (no done json beside the clip)"
        took = "not recorded"
        if "plan_clip_s" in dn:
            took = f"{dn['plan_clip_s']} s (plan_clip_s: wall seconds of this clip's pipeline call, as the driver logged it" + (f"; {g['order']}" if g["order"] else "") + ")"
        ours = a["sound"] != "mp4"  # an mp4-only clip is one request to TT Console (console2001.py), not a run of our pipeline
        if not ours:
            keys = "none of ours: " + (f"{dn.get('requests')} request (POST /v1/video/jobs: model, prompt, duration {dn.get('duration')}, seed, first and last picture as JPEG; no size, "
                                       "no step count)" if g["done"] else "no done json beside the clip")
            if "post_to_completed_s" in dn:
                took = f"{dn['post_to_completed_s']} s from sending the request to status {dn.get('status')} (Console's whole job, any queue wait included; polled every 5 s)"
        L += [a["name"],
              f"  arm: {a['arm']}",
              f"  model: {a['model']}",
              f"  forwards: {a['forwards']}" + (f" (the driver counted {dn['denoise_steps']} denoise steps)" if "denoise_steps" in dn else ""),
              *([f"  what: {a['note']}"] if a["note"] != "-" else []),
              f"  seed: {dn.get('seed', SEED)}",
              f"  commit: {g['commit']}",
              f"  keys: {keys}",
              f"  box: {g['box']}",
              f"  {'broker job' if ours else 'Console job'}: {g['job']}",
              f"  render time: {took}",
              *([f"  rendered: {dn['at']}"] if "at" in dn else []),
              f"  source: {g['src']}",
              *([] if ours else [f"  clip: as TT Console returned it, copied unchanged (Console's own post steps; its sound is the AAC track, not raw vocoder output): {g['probe']}"]),
              f"  sound file: {g['wav']}",
              "  files:"]
        L += [f"    {n_}  {size} bytes  sha256 {h}" for n_, size, h in g["files"]] + [""]
    if failed:
        L += ["clip is there, not delivered:"] + [f"  {a['name']} (arm {a['arm']}; {a['model']}; {a['forwards']}): {why}" for a, why in failed] + [""]
    if missing:
        L += ["not yet delivered:"] + [f"  {a['name']} (arm {a['arm']}; {a['model']}; {a['forwards']})" for a in missing] + [""]
    return "\n".join(L)


def main():
    args = sys.argv[1:]
    tsv, dest = K / "arms.tsv", Path("/home/smarton/relayer-momo/mallow")
    while args:
        o = args.pop(0)
        if o == "--arms":
            tsv = Path(args.pop(0))
        elif o == "--dest":
            dest = Path(args.pop(0))
        else:
            sys.exit(__doc__)
    arms = []
    for ln in tsv.read_text().splitlines():
        if ln.strip() and not ln.startswith("#"):
            t = [x.strip() for x in ln.split("\t")]
            if len(t) != len(COLS):
                sys.exit(f"deliver2001: {tsv}: {len(t)} columns, {len(COLS)} wanted: {ln[:80]}")
            arms.append(dict(zip(COLS, t)))
    (Q / "deliver").mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    lock = open(Q / "deliver" / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("deliver2001: another run holds the lock")
    got, missing, failed = [], [], []
    for a in arms:
        if not (Q / "out" / a["dir"] / f"clip-{a['arm']}-s{SEED}.mp4").is_file():
            missing.append(a)
            continue
        try:
            got.append(one(a, dest))
            print(f"deliver2001: {a['name']}: delivered", flush=True)
        except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError, KeyError) as e:
            failed.append((a, f"{type(e).__name__}: {str(e)[:200]}"))
            print(f"deliver2001: {a['name']}: NOT delivered: {type(e).__name__}: {e}", flush=True)
    os.environ["TZ"] = "America/Los_Angeles"; time.tzset()
    stamp = time.strftime("%Y-%m-%d %H:%M %Z")
    for n, text in (("ROWS.txt", rows_text(got, missing, failed, stamp)), ("INDEX.txt", index_text(got, missing, failed, stamp))):
        (dest / f".{n}.part").write_text(text)
        os.replace(dest / f".{n}.part", dest / n)
    print(f"deliver2001: {len(got)} delivered, {len(failed)} failed, {len(missing)} not yet there; {dest}/ROWS.txt and INDEX.txt rewritten")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
