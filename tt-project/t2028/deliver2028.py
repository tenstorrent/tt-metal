"""Task 2028: deliver the mallow clips of Harry's clip to /home/smarton/relayer-momo/mallow/harry/. Re-runnable: run it again after a new clip lands.

cd /home/smarton/fasth3/tt-metal && python3 -I tt-project/t2028/deliver2028.py        (options, for a trial: --arms <tsv> --dest <dir>)

Task 2001's deliver2001.py for Harry's clip: 5 s (124 frames at 24 fps), first and last picture are two different pictures, seed 42.
For every arm of arms.tsv whose clip exists (out/<dir>/clip-<arm>-s42.mp4; an npy arm counts once its done json is there too):
  reader (stage-read2028.sh, on yyz2-c31u02) and picture (pic2028.py, under fasth3-cpu), unless done for these very files
  (sha256 of clip and sound kept in /home/smarton/fasth3/data/t2028/deliver/<name>/src.json; a changed file is read again),
  then <name>.mp4 (the clip, unchanged), <name>.wav (raw sound, 16-bit PCM; mp4 arm: its sound track decoded), <name>.png.
The reference (REF_WAV, Harry's Fal H3 render) goes through the same reader and gets a ROWS.txt line and an INDEX.txt block;
no file of it is copied. ROWS.txt and INDEX.txt are rewritten on every run; an arm without a clip is listed as still missing
(not yet rendered), which is no failure. Writes only <name>.{mp4,wav,png}, ROWS.txt and INDEX.txt in the destination.
Exit 1 if an arm with a clip, or the reference, could not be read or delivered.
READ2028_LOCAL=1: yyz2-c31u02 has no route, so the reader runs here (local-read2028.sh): every row but the words; a later
run without it reads those clips again on yyz2-c31u02. No device job, no request to Console: files, CPU reads and copies only.
"""
import calendar
import fcntl
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

ROOT = Path("/home/smarton/fasth3/tt-metal")
K = ROOT / "tt-project/t2028"
Q = Path("/home/smarton/fasth3/data/t2028")
DEST = Path("/home/smarton/relayer-momo/mallow/harry")
CPU = str(ROOT / "tt-project/harness/bin/fasth3-cpu")
PY = str(ROOT / "python_env/bin/python")
SEED, RATE = 42, 32000
FRAMES, FPS, SIZE = 124, 24, "1344x768"  # 5 s as serving snaps it; drive2028.py renders this
SAID = "Here is something I've never admitted on stream. I can't function without strawberry milk."
LINE = "here is something i've never admitted on stream i can't function without strawberry milk"  # as read2028.py compares it
REF = "ref-harry-fal"  # the reference row: Harry's Fal H3 render, through the same reader; not an arm
REF_WAV = Path("/home/smarton/relayer-momo/mallow/src/harry/fal-harry.wav")
REF_MP4 = REF_WAV.with_suffix(".mp4")
COLS = ["name", "arm", "dir", "sound", "box", "job", "commit", "model", "forwards", "note"]
ZONES = {"UTC": 0, "GMT": 0, "Z": 0, "EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6, "PST": -8, "PDT": -7}
PNG = b"\x89PNG\r\n\x1a\n"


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


def pst(text):
    """A time text of a done json ('2026-12-17 01:23:06 UTC', '2026-12-17T01:23:06.5Z') in PST; as written if its zone is not known here."""
    m = re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)[T ](\d\d):(\d\d):(\d\d)(?:\.\d+)?\s*([A-Za-z]+)", str(text).strip())
    if not m or m.group(7).upper() not in ZONES:
        return str(text)
    t = calendar.timegm(tuple(int(x) for x in m.groups()[:6])) - ZONES[m.group(7).upper()] * 3600
    return time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(t))


def png_size(p):
    b = p.read_bytes()[:24]
    return "%dx%d" % struct.unpack(">II", b[16:24]) if b[:8] == PNG and len(b) == 24 else "not a PNG"


def first_text(d, names):
    for n in names:
        p = d / n
        if p.is_file() and p.read_text().strip():
            return p.read_text().strip().splitlines()[0].strip()
    return None


def tree_of(d, arm):
    """tree-<arms>.txt = '<tree commit> <label or tag> <broker job id>': run2028.sh writes it at blx04 (chain label J<n>),
    chainc2028.sh for the lane box yyz2-c21u08 (tag c21-pair-<n>)."""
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


def facts(a, d, dn):
    """Box, job and commit of one arm: arms.tsv text if not '-', else the files beside the clip. A box or commit that the
    files beside the clip contradict is flagged with DIFFERS."""
    tr = tree_of(d, a["arm"])
    label = tr["label"] or ""
    by_label = "blx04" if re.fullmatch(r"J\d+", label) else "yyz2-c21u08" if label.startswith("c21-") else None
    box = a["box"] if a["box"] != "-" else first_text(d, ["box", "box.txt", f"box-{a['arm']}.txt"]) or by_label
    if not box:
        m = re.search(r"\b(blx\d+|yyz\d-[a-z0-9]+)\b", tr["text"])
        box = m.group(1) if m else "not recorded (write the box column of arms.tsv)"
    job = a["job"] if a["job"] != "-" else first_text(d, ["job", "job.txt", f"job-{a['arm']}.txt"]) or tr["job"]
    if not job and (by_label or box) == "blx04":
        job = state_job(label)
    job = job or "not recorded"
    if a["sound"] == "mp4" and (dn or {}).get("job") and dn["job"] != a["job"] and a["job"] != "-":
        job += f"  DIFFERS from the done json: {dn['job']}"
    if label:
        job += f"; {'chain label' if by_label == 'blx04' else 'tag'} {label} ({tr['file']})"
    if by_label and box != by_label:
        box = f"{by_label} (by {label} in {tr['file']})  DIFFERS from arms.tsv: {box}"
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
    """Picture and sound track of an mp4, as ffprobe reads the file its sender returned."""
    r = subprocess.run([CPU, "ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,sample_rate,channels:format=duration", "-of", "json", str(clip)],
                       timeout=120, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        j = json.loads(r.stdout[r.stdout.index("{"):])
        v = next(s for s in j["streams"] if s["codec_type"] == "video")
        s = next(s for s in j["streams"] if s["codec_type"] == "audio")
        n, d = (int(x) for x in v["avg_frame_rate"].split("/"))
        return (f"{v['width']}x{v['height']}, {v['nb_frames']} frames, {n / d:.5g} fps, {v['codec_name']}, {float(j['format']['duration']):.3f} s; "
                f"sound track {s['codec_name'].upper()}, {s['sample_rate']} Hz, {s['channels']} channel(s)")
    except (ValueError, KeyError, StopIteration, ZeroDivisionError) as e:
        return f"ffprobe not read here ({type(e).__name__})"


def read(name, rate, sound, need):
    """The reader for one sound file, unless `need` is False and a row is there. Returns the row."""
    row = last_row(name)
    local = os.environ.get("READ2028_LOCAL") == "1"  # yyz2-c31u02 has no route: the rows that need no recogniser, read here
    if need or row is None or ("word_err" not in row and not local):
        run(["bash", K / ("local-read2028.sh" if local else "stage-read2028.sh"), name, rate, f"{name}={sound}"], 235)
        log = (Q / "reads" / name / "read.log").read_text().splitlines()
        if not log or log[-1].strip() != "rc=0":
            raise RuntimeError(f"the reader did not end with rc=0: see {Q}/reads/{name}/read.log")
        row = last_row(name)
        if row is None:
            raise RuntimeError("the reader left no row")
    return row


def reference():
    """The reference row: REF_WAV through the same reader. Nothing of it goes to the destination."""
    if not REF_WAV.is_file():
        raise RuntimeError(f"{REF_WAV} is not there")
    work = Q / "deliver" / REF
    work.mkdir(parents=True, exist_ok=True)
    mark = {"sound": sha(REF_WAV), "reader": sha(K / "read2028.py")}
    old = json.loads((work / "src.json").read_text()) if (work / "src.json").is_file() else {}
    row = read(REF, RATE, REF_WAV, old != mark)
    (work / "src.json").write_text(json.dumps(mark))
    return {"row": row, "sha": mark["sound"], "wav": wav_info(REF_WAV), "mp4": (sha(REF_MP4), probe(REF_MP4)) if REF_MP4.is_file() else None}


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
    mark = {"clip": sha(clip), "sound": sha(src), "reader": sha(K / "read2028.py"), "picture": sha(K / "pic2028.py")}
    old = json.loads((work / "src.json").read_text()) if (work / "src.json").is_file() else {}
    same = all(old.get(k) == mark[k] for k in ("clip", "sound"))
    if a["sound"] == "npy":
        sound = src
        wav = Q / "reads" / name / "raw" / f"{name}.wav"
    else:
        sound = wav = work / "sound.wav"
        if not same or not wav.is_file():
            run([CPU, "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", clip, "-vn", "-map", "0:a:0", "-c:a", "pcm_s16le", wav], 120)
    row = read(name, rate, sound, not same or old.get("reader") != mark["reader"] or not wav.is_file())
    if not wav.is_file():
        raise RuntimeError("the reader left no wav")
    png = work / "pic.png"
    if not same or old.get("picture") != mark["picture"] or not png.is_file():
        run([CPU, PY, K / "pic2028.py", png, f"{name} (arm {arm})", sound, rate], 200)
    if not png.is_file() or png.stat().st_size < 50000 or png.read_bytes()[:8] != PNG:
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
    box, job, commit = facts(a, d, done)
    return {"a": a, "row": row, "done": done, "files": files, "box": box, "job": job, "commit": commit, "wav": wav_info(dest / f"{name}.wav"),
            "order": order(d, arm), "src": str(clip), "probe": probe(clip) if a["sound"] == "mp4" else None, "sound_sha": mark["sound"],
            "clip_sha": mark["clip"]}


def num(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def table_line(name, r, w, tag=""):
    b = r.get("side_mid_band_db") or {}
    heard, extra = (f"{r.get('line_heard')}/{r.get('ref_words')}", str(len(r.get("extra") or []))) if "word_err" in r else ("not read", "not read")
    return (f"{name:<{w}}{num(r.get('side_mid_db')):>8}{num(b.get('1000-2000')):>9}{num(b.get('2000-4000')):>9}{num(b.get('300-3400')):>13} "
            f"{num(r.get('lufs')):>9}{num(r.get('peak_dbfs')):>8}{r.get('clipped', 'n/a'):>12}"
            f"{num(r.get('noise_floor_dbfs')):>10}{num(r.get('noise_floor_rel_db')):>14}{heard:>11}{extra:>10}{tag}")


def more_lines(name, what, r):
    L = [f"  {name} ({what}): {r.get('channels')} channel(s), {r.get('native_rate', r.get('rate'))} Hz, {r.get('dur_s')} s, read on {r.get('host', 'host not kept')}; "
         f"side against mid over every sample {num(r.get('side_mid_all_db'))} dB; left/right correlation {num(r.get('lr_corr'), 4)}; "
         f"above 12 kHz {num(r.get('above12k_whole_db'))} dB to the whole, {num(r.get('above12k_db'))} dB to the voice band; "
         f"speech frames at {num(r.get('speech_level_dbfs'))} dBFS, quietest 50 ms at {num(r.get('quietest_frame_dbfs'))} dBFS"]
    if "word_err" in r:
        L.append(f"    heard ({r.get('words')} words, mean word probability {num(r.get('word_prob'), 3)}): \"{r.get('text')}\"")
        L.append(f"    of the line's {r.get('ref_words')} words {r.get('line_heard')} heard, not heard: {', '.join(r.get('line_missed') or []) or 'none'}; "
                 f"extra words: {', '.join(r.get('extra') or []) or 'none'}; word error {num(r.get('word_err'), 3)}")
    else:
        L.append("    words: not read (recogniser host unreachable); this clip's other rows were read on the project host with the same reader")
    return L


def pass_lines(arms, got):
    """Which pass's sound each ErosMax arm returns: read from the keys its done json kept, not from the sound."""
    L = ["which pass's sound each ErosMax arm returns (by the keys kept in the arm's done json and its tree; the reader cannot tell the passes apart):"]
    by = {g["a"]["name"]: g for g in got}
    eros = [a for a in arms if a["model"].startswith("ErosMax")]
    for a in eros:
        g = by.get(a["name"])
        if g is None:
            L.append(f"  {a['name']}: not yet rendered. Meant: {a['note']}")
            continue
        env = (g["done"] or {}).get("env", {})
        rs = env.get("MINIMAX_H3_REFINE_SOUND")
        if env.get("MINIMAX_H3_REFINE_STEPS", "0") in ("", "0"):
            t = "ONE pass by its keys (no MINIMAX_H3_REFINE_STEPS): not the two-pass recipe"
        elif rs == "off":
            t = "the FIRST pass's sound (two passes; MINIMAX_H3_REFINE_SOUND=off)"
        elif rs is None:
            t = "the SECOND pass's sound (two passes; no MINIMAX_H3_REFINE_SOUND key = the default of a tree that holds the fix d9b4f57fe8db)"
        else:
            t = f"two passes, MINIMAX_H3_REFINE_SOUND={rs}"
        L.append(f"  {a['name']}: {t}; tree {g['commit']}")
    two = [by[a["name"]] for a in eros if a["name"] in by]
    if len(two) == 2:
        L.append("  the two arms' sound files " + ("differ (sha256)." if two[0]["sound_sha"] != two[1]["sound_sha"]
                                                  else "ARE THE SAME BYTES (sha256): one pass's sound in both, the key did nothing."))
    L.append("  the other arms of ours run one pass and return its sound (../SOUND-PASS-TABLE.txt, read from code); Console's and Fal's pipelines are not ours to read.")
    return L


def rows_text(arms, got, missing, failed, ref, stamp):
    L = ["ROWS: the sound of the mallow clips on Harry's clip (task 2028), one line per clip. Written " + stamp + " by tt-project/t2028/deliver2028.py.",
         f"scene: Harry's clip, 5 s ({FRAMES} frames at {FPS} fps), his first and his last picture (two different pictures), seed {SEED}",
         f"reference: {REF} = Harry's Fal H3 render ({REF_WAV}, a Slack re-encode), through the same reader; a reference, not an arm",
         f'spoken line ({len(LINE.split())} words): "{SAID}"',
         "Read by tt-project/t2028/read2028.py (task 2001's reader, plus noise floor and words heard / extra) on yyz2-c31u02: our arms from",
         "the raw vocoder output (float, as rendered); an mp4-only clip (Console) from its own sound track decoded to wav; the reference from",
         "its wav. A clip whose words say 'not read' was read by the same reader on the project host (blx04), where no speech recogniser runs.",
         f"{len(got)} of {len(arms)} arms have rows. Rows only, no ranking.",
         ""]
    w = max([len(g["a"]["name"]) for g in got] + [len(REF)]) + 2
    L.append(f"{'clip':<{w}}{'side against mid, dB (speech frames)':<40}{'loudness':>9}{'peak':>8}{'full-scale':>12}{'noise floor':>17}{'':>7}{'line words':>11}{'extra':>10}")
    L.append(f"{'':<{w}}{'whole':>8}{'1-2 kHz':>9}{'2-4 kHz':>9}{'300-3400 Hz':>13} {'LUFS':>9}{'dBFS':>8}{'samples':>12}{'dBFS':>10}{'dB to speech':>14}{'heard':>11}{'words':>10}")
    if ref.get("row"):
        L.append(table_line(REF, ref["row"], w, "  reference, not an arm"))
    for g in got:
        L.append(table_line(g["a"]["name"], g["row"], w))
    L += ["", "per clip, more:"]
    if ref.get("row"):
        L += more_lines(REF, "reference, Fal H3", ref["row"])
    for g in got:
        L += more_lines(g["a"]["name"], f"arm {g['a']['arm']}", g["row"])
    L += [""] + pass_lines(arms, got)
    if failed or missing or not ref.get("row"):
        L += ["", "no rows yet:"] + ([] if ref.get("row") else [f"  {REF} (reference): not read: {ref.get('why')}"]) + \
             [f"  {a['name']} (arm {a['arm']}): clip is there, not delivered: {why}" for a, why in failed] + \
             [f"  {a['name']} (arm {a['arm']}): still missing (not yet rendered)" for a in missing]
    L += ["",
          "how each row is read:",
          "  side against mid: power of side (L-R)/2 over power of mid (L+R)/2, in dB, on the frames with speech (within 25 dB of the loud",
          "    frames, 100 Hz-8 kHz); whole = all frequencies, then the bands 1-2 kHz, 2-4 kHz and the voice band 300-3400 Hz. Lower = closer to mono.",
          "  loudness: gated loudness of the mono mix, LUFS (BS.1770 weighting). peak: the largest sample of any channel, dB re full scale.",
          "  full-scale samples: samples at or above 0.999 of full scale in any channel.",
          "  noise floor: the mono mix in 50 ms frames (hop 25 ms); the floor is the 5th percentile of the frames' power, in dB re full scale, and",
          "    'dB to speech' is that floor against the mean power of the speech frames (frames within 25 dB of the loud ones): -40 = 40 dB under",
          "    the speech. -120 dBFS = digital silence. It is the level of the quietest stretches, whatever sounds there (hiss, room tone, a",
          "    background sound under the voice): the reader does not tell these apart. Our arms are raw float output; Console (AAC) and the",
          "    reference (a re-encode, 16-bit) are decoded files, whose coder shapes the quiet frames.",
          "  line words heard: the words of the spoken line that Whisper (medium.en) hears, by the alignment with the fewest word edits.",
          "  extra words: the words it hears that are not the line's word at that place (an added word, or one word heard as another).",
          "  peak and full-scale samples of a wav are read at its own rate; every other row at 32 kHz (the reference, 48 kHz, is resampled).",
          "  read on: the reader's host by its own name; bh-glx-803-c31u02 is yyz2-c31u02 (CPU only).",
          f"  all rows of a clip (more bands, flatness, roll-off, word probabilities): {Q}/reads/<clip>/read.jsonl"]
    return "\n".join(L) + "\n"


def index_text(arms, got, missing, failed, ref, stamp, dest):
    first, last, prompt = Q / "in/first.png", Q / "in/last.png", Q / "in/prompt.txt"
    by = {g["a"]["name"]: g for g in got}
    why = {a["name"]: w for a, w in failed}
    ext = [a["name"] for a in arms if a["sound"] == "mp4" and a["name"] in by]
    h1, h2 = sha(first), sha(last)
    L = ["INDEX: the mallow clips on Harry's clip (task 2028). Written " + stamp + " by tt-project/t2028/deliver2028.py from tt-project/t2028/arms.tsv.",
         "",
         f"state: {len(got)} of {len(arms)} arms delivered" + ("." if not (missing or failed) else
                                                              "; still missing (not yet rendered): " + (", ".join(a["name"] for a in missing) or "none") +
                                                              ("; clip there but not delivered: " + ", ".join(why) if why else "") + "."),
         "scene: Harry's clip, 5 s: his first picture as the first frame and his last picture as the last frame",
         f"  first picture ({first}) {png_size(first)} sha256 {h1}",
         f"  last picture  ({last}) {png_size(last)} sha256 {h2}",
         "  the two pictures are " + ("two different pictures" if h1 != h2 else "THE SAME FILE: not as the task says"),
         f"  prompt file   ({prompt}) sha256 {sha(prompt)}; the spoken line is " + ("in it" if SAID in prompt.read_text() else "NOT in it word for word"),
         f'  spoken line: "{SAID}"',
         f"  seed {SEED}, {FRAMES} frames, {FPS} fps ({FRAMES / FPS:.3f} s), {SIZE}",
         "the clips keep the raw pipeline sound and picture: serving's post steps (video filter, sound set to -18 dB, frame 0 pinned) are not applied.",
         *([f"not so for {', '.join(ext)}: the file TT Console returned, unchanged (Console's own post steps, AAC sound track)."] if ext else []),
         "per clip: <name>.mp4 = the clip, copied unchanged; <name>.wav = its raw sound (the vocoder output, 16-bit PCM; mp4-only clip: its sound",
         "track decoded); <name>.png = waveform and spectrogram of left, right, mid and side, 0 to 5.5 s, the same scales in every picture.",
         "Rows: ROWS.txt. Times are PST.",
         "",
         REF,
         "  state: " + ("reference, read (not an arm; no file of it is copied into this folder)" if ref.get("row") else f"reference, NOT READ: {ref.get('why')}"),
         "  what: Harry's Fal H3 render as it came through Slack (a re-encode); the model of Harry's clip is Fal's H3, not one of ours",
         f"  source: {REF_WAV}" + (f"  sha256 {ref['sha']}" if ref.get("sha") else ""),
         *([f"  sound file: {ref['wav']}"] if ref.get("wav") else []),
         *([f"  clip beside it: {REF_MP4}  sha256 {ref['mp4'][0]}", f"    {ref['mp4'][1]}"] if ref.get("mp4") else []),
         "  read: by the same reader as the arms (read2028.py), its line is in ROWS.txt",
         ""]
    for a in arms:
        g = by.get(a["name"])
        ours = a["sound"] != "mp4"  # an mp4-only clip is one request to TT Console (console2028.py), not a run of our pipeline
        head = [a["name"],
                "  state: " + ("delivered" if g else f"CLIP IS THERE, NOT DELIVERED: {why[a['name']]}" if a["name"] in why else "STILL MISSING (not yet rendered)"),
                f"  arm: {a['arm']}",
                f"  model: {a['model']}"]
        if not g:
            meant = {"-": "not set", "none": "none (not a tree of ours)"}.get(a["commit"], a["commit"])
            L += head + [f"  forwards: {a['forwards']}",
                         *([f"  what: {a['note']}"] if a["note"] != "-" else []),
                         f"  commit: {meant} (meant, arms.tsv)",
                         f"  box: {a['box']} (meant, arms.tsv)",
                         f"  {'broker job' if ours else 'Console job'}: " + ("none yet" if a["job"] == "-" else f"{a['job']} (arms.tsv)"),
                         "  time: " + ("the clip is there, see state" if a["name"] in why else "not yet rendered"),
                         f"  waits for: {Q / 'out' / a['dir']}/clip-{a['arm']}-s{SEED}.mp4" + (f", audio-{a['arm']}-s{SEED}.npy, done-{a['arm']}-s{SEED}.json" if ours else ""),
                         ""]
            continue
        dn = g["done"] or {}
        keys = " ".join(f"{k}={v}" for k, v in sorted(dn.get("env", {}).items())) if g["done"] else "none recorded (no done json beside the clip)"
        took = "not recorded"
        at = pst(dn["at"]) if "at" in dn else None
        if "plan_clip_s" in dn:
            took = (f"{dn['plan_clip_s']} s (plan_clip_s: wall seconds of this clip's pipeline call, as the driver logged it" + (f"; {g['order']}" if g["order"] else "")
                    + "; a log line, not a speed measurement)")
        if not ours:
            ans = dn.get("answer") or {}
            keys = "none of ours: " + (f"{dn.get('requests')} request (POST /v1/video/jobs: model, prompt, duration {dn.get('duration')}, seed, first and last picture as JPEG; no size, "
                                       "no step count)" if g["done"] else "no done json beside the clip")
            t = []
            if ans.get("created_at") and ans.get("completed_at"):
                t.append(f"Console's own stamps: created {pst(ans['created_at'])}, completed {pst(ans['completed_at'])}")
                at = pst(ans["completed_at"]) + " (Console's completed stamp)"
            if "post_to_completed_s" in dn:
                t.append(f"{dn['post_to_completed_s']} s from sending the request to the poll that read status {dn.get('status')} ("
                         + (dn.get("post_to_completed_note") or "Console's whole job, any queue wait included; polled every 5 s") + ")")
            took = "; ".join(t) or took
        L += head + [f"  forwards: {a['forwards']}" + (f" (the driver counted {dn['denoise_steps']} denoise steps)" if "denoise_steps" in dn else ""),
                     *([f"  what: {a['note']}"] if a["note"] != "-" else []),
                     f"  seed: {dn.get('seed', SEED)}",
                     *([f"  frames: {dn['frames']} at {FPS} fps, {'x'.join(str(v) for v in dn.get('size', []))}"] if "frames" in dn else []),
                     f"  commit: {g['commit']}",
                     f"  keys: {keys}",
                     f"  box: {g['box']}",
                     f"  {'broker job' if ours else 'Console job'}: {g['job']}",
                     f"  render time: {took}",
                     *([f"  rendered: {at}"] if at else []),
                     f"  source: {g['src']}",
                     *([] if ours else [f"  clip: as TT Console returned it, copied unchanged (Console's own post steps; its sound is the AAC track, not raw vocoder output): {g['probe']}",
                                        "  clip sha256 against the one kept at the fetch (done json): " +
                                        ("equal" if dn.get("sha256") == g["clip_sha"] else "no sha256 in the done json" if "sha256" not in dn else "DIFFERS")]),
                     f"  sound file: {g['wav']}",
                     "  files:"]
        L += [f"    {n_}  {size} bytes  sha256 {h}" for n_, size, h in g["files"]] + [""]
    return "\n".join(L)


def main():
    args = sys.argv[1:]
    tsv, dest = K / "arms.tsv", DEST
    while args:
        o = args.pop(0)
        if o == "--arms" and args:
            tsv = Path(args.pop(0))
        elif o == "--dest" and args:
            dest = Path(args.pop(0))
        else:
            sys.exit(__doc__)
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    arms = []
    for ln in tsv.read_text().splitlines():
        if ln.strip() and not ln.startswith("#"):
            t = [x.strip() for x in ln.split("\t")]
            if len(t) != len(COLS):
                sys.exit(f"deliver2028: {tsv}: {len(t)} columns, {len(COLS)} wanted: {ln[:80]}")
            arms.append(dict(zip(COLS, t)))
    (Q / "deliver").mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    lock = open(Q / "deliver" / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("deliver2028: another run holds the lock")
    oops = (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError, KeyError)
    try:
        ref = reference()
        print(f"deliver2028: {REF}: read (reference)", flush=True)
    except oops as e:
        ref = {"why": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"deliver2028: {REF}: NOT read: {type(e).__name__}: {e}", flush=True)
    got, missing, failed = [], [], []
    for a in arms:
        d = Q / "out" / a["dir"]
        # an npy arm is there once its done json is: the driver writes it last, and a copy from the lane box brings it last
        if not (d / f"clip-{a['arm']}-s{SEED}.mp4").is_file() or (a["sound"] == "npy" and not (d / f"done-{a['arm']}-s{SEED}.json").is_file()):
            missing.append(a)
            continue
        try:
            got.append(one(a, dest))
            print(f"deliver2028: {a['name']}: delivered", flush=True)
        except oops as e:
            failed.append((a, f"{type(e).__name__}: {str(e)[:200]}"))
            print(f"deliver2028: {a['name']}: NOT delivered: {type(e).__name__}: {e}", flush=True)
    stamp = time.strftime("%Y-%m-%d %H:%M %Z")
    for n, text in (("ROWS.txt", rows_text(arms, got, missing, failed, ref, stamp)), ("INDEX.txt", index_text(arms, got, missing, failed, ref, stamp, dest))):
        (dest / f".{n}.part").write_text(text)
        os.replace(dest / f".{n}.part", dest / n)
    print(f"deliver2028: {len(got)} delivered, {len(failed)} failed, {len(missing)} still missing (not yet rendered), reference "
          f"{'read' if ref.get('row') else 'NOT read'}; {dest}/ROWS.txt and INDEX.txt rewritten")
    if missing:
        print("deliver2028: still missing: " + ", ".join(a["name"] for a in missing))
    sys.exit(1 if failed or not ref.get("row") else 0)


if __name__ == "__main__":
    main()
