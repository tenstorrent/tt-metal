"""Task 2082: writes driveF2082.py from task 2080's drive2080.py (HyperFlow-Flash on job 432's request), with the
request's inputs chosen per clip from driveS2082.py's arm table and the raw sound kept. The arm table and the sound
writer are cut out of driveS2082.py, so both drivers have the same arms and the same wav rule.

  python mkdriveF.py ../../t2080/drive2080.py ../driveS2082.py ../driveF2082.py
"""
import re
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
hf = Path(sys.argv[2]).read_text()
n_total = [0]


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:70], src.count(old))
    src = src.replace(old, new)
    n_total[0] += 1


def cut(start, end, new=""):  # replaces src[start mark : end mark) by new; each mark is there once
    global src
    assert src.count(start) == 1 and src.count(end) == 1, (start[:60], src.count(start), end[:60], src.count(end))
    a, b = src.index(start), src.index(end)
    assert a < b, (start[:60], end[:60])
    src = src[:a] + new + src[b:]
    n_total[0] += 1


def take(text, start, end):  # text[start mark : end mark) of driveS2082.py
    assert text.count(start) == 1 and text.count(end) == 1, (start[:60], text.count(start), end[:60], text.count(end))
    return text[text.index(start) : text.index(end)]


# ---- from driveS2082.py: the arm table, the sound writer, the wav block of its _save -------------------------------
arms = take(hf, "J432 = dict(", "# a clip is (arm, seed)")
assert all(f'    "{a}": (' in arms for a in ("J", "K", "P", "L", "V", "E", "Kp", "Kl", "Ke")), arms
# arm N (no voice) is HyperFlow 8's only: the Flash driver always passes the voice reference
arms = "".join(line + "\n" for line in arms.splitlines() if '"N": (' not in line and "update of 16:56 PST" not in line)
assert arms.count('": (') == 14 and '"N"' not in arms, arms.count('": (')
pcm = take(hf, "def _pcm(audio):", "def _name(seed):")
wav = take(hf, '        (OUT / "sound").mkdir(exist_ok=True)\n', "    else:\n        files[\"sound\"]")
assert all(line.startswith("        ") for line in wav.splitlines()), wav
wav = "".join("    " + line[4:] + "\n" for line in wav.splitlines()).replace("_wav_path(seed)", "_wav_path(clip)")
assert wav.count("_wav_path(clip)") == 1 and "seed" not in wav, wav

# ---- names -------------------------------------------------------------------------------------------------------
src = src.replace("T2080", "T2082").replace("t2080", "t2082")
sub("def test_t2082(", "def test_f2082(")
sub('print(f"T2082 {time.strftime', 'print(f"T2082F {time.strftime')
sub('print("T2082 ROW " + json.dumps(short), flush=True)', 'print("T2082F ROW " + json.dumps(short), flush=True)')

# ---- the docstring -----------------------------------------------------------------------------------------------
cut(
    '"""Task 2080, job B:',
    "import contextlib\n",
    '''"""Task 2082, Flash job: HyperFlow-Flash (ref2va_bf16, 6 forwards, dense) with the request's inputs chosen per clip
from driveS2082.py's arm table (J, K, P, L, V, E, Kp, Kl, Ke; see ARMS).

Clips: T2082_CLIPS=arm:seed,... rendered in that order. Arm J is blx04 job 432's exact request (task 2080's arm `ctl`),
so J at seed 42 says in its row whether its frames_sha256 equals job 432's. The pipeline draws the start noise from the
seed alone; the driver only records the hashes of the draw. Task ref2va, 6 forwards (num_inference_steps 7), 1344x768,
243 frames, one model load. Before the process's first clip one unsaved warm clip of job 432's request (seed
T2082_WARM_SEED), as job 432 had (T2082_WARM=0 drops it). The prompt, the two pictures and the voice are read from the
arm's files for every clip, and the kept prompt, picture and reference encodes are cleared before every clip.

Per clip (name flash-swap-<arm>-s<seed>): $OUT/frames/<name>.yuv (the frames as the pipeline gave them),
$OUT/sound/<name>-raw.wav (the pipeline's samples as int16; -raw.npy has the float samples), $OUT/lat/<name>/
vae-latent.npy and final-video.npy (as drive2080.py keeps them), $OUT/<name>.mp4 (picture only), a row in
$OUT/rows.jsonl, printed as `T2082F ROW {json}`. A clip whose row is in rows.jsonl is skipped, so a job sent again
resumes; $OUT/done is written when every clip has a row.

Kept outside the tree (no file is written into it). Written by scratch/mkdriveF.py from tt-project/t2080/drive2080.py;
the arm table and the sound writer are driveS2082.py's. Settings are read by name (T2082_*).
"""

''',
)
sub("import time\nfrom glob import glob\n", "import time\nimport wave as wavelib\nfrom glob import glob\n")

# ---- settings: clips (arm, seed) from the arm table instead of an arm list and one seed --------------------------------
sub(
    'IN = Path(os.environ.get("T2082_IN", "/home/smarton/fasth3/data/flash-fl-voice-packet/fixture"))\n'
    'ARMS = [a for a in os.environ.get("T2082_ARMS", "nv,vz,ctl").split(",") if a]\n',
    'IN = Path(os.environ.get("T2082_IN", "/home/smarton/fasth3/data/t2082/in"))  # task 1785\'s inputs, the lowered voice\n'
    'FX = Path("/home/smarton/fasth3/data/flash-fl-voice-packet/fixture")  # job 432\'s inputs\n'
    + arms
    + '# a clip is (arm, seed); T2082_CLIPS = "J:42,P:42,..."\n'
    'CLIPS = [(c.split(":")[0], int(c.split(":")[1])) for c in os.environ.get("T2082_CLIPS", "J:42").split(",") if c]\n'
    "assert all(a in ARMS for a, _ in CLIPS), CLIPS\n",
)
sub('SEED = int(os.environ.get("T2082_SEED", "42"))\n', "")
sub(
    'REFS_432 = ("first", "last", "voice")  # job 432\'s request\n',
    'REFS_432 = ("first", "last", "voice")  # job 432\'s reference order, the same for every arm\n',
)
cut("ARM_REFS = {", "# The first render's start-noise hashes")
sub('INPUTS = {"first": "anchor-first.png", "last": "anchor-last.png", "voice": "voice.wav", "prompt": "prompt-served.txt"}\n', "")

# ---- out: fasth3_ab's host state (no copy of it in this kit), the voice zeroing (arm vz) -------------------------------
cut("def _host_state():", "def _append(path, row):")
sub("    host, state, settings = _host(), _host_state(), _settings()\n", "    host, settings = _host(), _settings()\n")
sub('        "host_state": state,\n', "")
cut("@contextlib.contextmanager\ndef _zero_voice(pm, rec, on):", "@contextlib.contextmanager\ndef _no_sound_keys():")

# ---- the request's inputs are read from the arm's files at every call --------------------------------------------------
sub("def _refs(first, last, kinds):\n", "def _refs(first, last, voice, kinds=REFS_432):  # the voice file is decoded at every call\n")
sub('decode_reference_audio(str(IN / INPUTS["voice"]))', "decode_reference_audio(str(voice))")
sub(
    "\n\ndef _forget(pipeline):",
    '''

def _load(paths):
    """A request's prompt and two pictures, read from its files at every call. The prompt rule is driveS2082.py's;
    neither prompt file has a "Generated video:" marker, so the text is drive2080.py's `.read_text().strip()`."""
    prompt = Path(paths["prompt"]).read_text().split("Generated video:", 1)[-1].strip()
    first = Image.open(paths["first"]).convert("RGB")
    last = Image.open(paths["last"]).convert("RGB")
    # the pictures are 1344x768 already, so no fit runs (the pipeline's own fit would not change them)
    assert first.size == (WIDTH, HEIGHT) and last.size == (WIDTH, HEIGHT), (first.size, last.size)
    return prompt, first, last


def _forget(pipeline):''',
)

# ---- the render hands back the pipeline's output too (its sound) -------------------------------------------------------
sub('        "video": np.ascontiguousarray(video),\n', '        "out": out,\n        "video": np.ascontiguousarray(video),\n')

# ---- files: named by arm and seed; the raw sound is kept; a clip is done when its row is in rows.jsonl -----------------
sub("def _save_npy(path, array):", pcm + "def _save_npy(path, array):")
cut(
    "def _raw_path(arm):",
    "def _save(arm, name, video):",
    '''def _name(clip):  # a clip is (arm, seed)
    return f"flash-swap-{clip[0]}-s{clip[1]}"


def _raw_path(clip):
    return OUT / "frames" / f"{_name(clip)}.yuv"


def _wav_path(clip):
    return OUT / "sound" / f"{_name(clip)}-raw.wav"


def _lat_dir(clip):
    return OUT / "lat" / _name(clip)


def _rows():  # rows.jsonl by clip name (a line that is no row is passed over)
    rows = {}
    try:
        lines = (OUT / "rows.jsonl").read_text().splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            row = json.loads(line)
            rows[row["name"]] = row
        except (ValueError, KeyError, TypeError):
            pass
    return rows


def _have(clip):  # the clip's row is in rows.jsonl (it is appended after the clip's files are written)
    return _name(clip) in _rows()


''',
)
sub("def _save(arm, name, video):\n", "def _save(clip, name, video, out):\n")
sub(
    '    """The clip\'s files in OUT: the raw frames, the latents of its decode, the picture as an MP4 (no sound)."""',
    '    """The clip\'s files in OUT: the raw frames, the raw sound, the latents of its decode, the picture as an MP4."""',
)
sub("    d = _lat_dir(arm)\n", "    d = _lat_dir(clip)\n")
sub("        _raw_path(arm).parent.mkdir(exist_ok=True)\n        raw = _raw_path(arm)\n", "        _raw_path(clip).parent.mkdir(exist_ok=True)\n        raw = _raw_path(clip)\n")
sub(
    '        files["raw_bytes"] = raw.stat().st_size\n',
    '        files["raw_bytes"] = raw.stat().st_size\n'
    '        files["raw_layout"] = f"yuv420 planar, {FRAMES} frames of {WIDTH}x{HEIGHT} ({HEIGHT * 3 // 2} rows a frame), uint8"\n'
    "    try:  # the sound as driveS2082.py keeps it; a failure is written into the row and the frames stay\n"
    + wav
    + "    except Exception as e:\n"
    '        files["wav_error"] = f"{type(e).__name__}: {e}"[:300]\n',
)

# ---- the warm clip: job 432's request, read by the warm clip itself ----------------------------------------------------
sub("def _warm(pipeline, prompt, first, last, state):\n", "def _warm(pipeline, state):\n")
sub(
    "    with _no_sound_keys():\n"
    "        w = _render(pipeline, prompt, _refs(first, last, REFS_432), FRAMES, WARM_SEED)\n"
    '    del w["video"]\n',
    "    prompt, first, last = _load(J432)  # job 432's request, whatever the first clip's arm is\n"
    "    with _no_sound_keys():\n"
    '        w = _render(pipeline, prompt, _refs(first, last, J432["voice"]), FRAMES, WARM_SEED)\n'
    '    del w["video"], w["out"]\n',
)

# ---- a clip: the arm's inputs, the clip's seed -------------------------------------------------------------------------
cut(
    "def _arm(pipeline, pm, arm, prompt, first, last, ctx, state):",
    "    _STOP[\"armed\"] = False  # a stop request now waits for the clip's files and row",
    '''def _clip(pipeline, clip, ctx, state):
    arm, seed = clip
    name = _name(clip)
    if _have(clip):
        _say(f"clip {name}: its row is in rows.jsonl, skipped")
        return
    warm = _warm(pipeline, state)
    need = (WARM_NEED_S if not state["calls"] else state.get("last_s", 30.0)) + 40.0
    if _left() < need:
        raise OutOfTime(f"{_left():.0f} s left, clip {name} needs {need:.0f} s")
    t_clip = time.time()
    paths, what = ARMS[arm]
    swapped = [k for k in ("prompt", "voice", "first", "last") if str(paths[k]) != str(J432[k])]
    inputs = {k: _file_pin(v) for k, v in paths.items()}
    prompt, first, last = _load(paths)  # the arm's prompt and pictures, read for this clip
    refs = _refs(first, last, paths["voice"])  # the arm's voice, decoded for this clip
    _say(f"clip {name} starts ({what}), {_left():.0f} s left")
    with _no_sound_keys():
        r = _render(pipeline, prompt, refs, FRAMES, seed)
        state["calls"] += 1
    video, out = r.pop("video"), r.pop("out")
''',
)
sub("        files = _save(arm, name, video)\n", "        files = _save(clip, name, video, out)\n")
sub(
    '''            "arm": arm,
            "kind": ARM_KIND[arm],
            "references": list(kinds),
            "voice_rows_zeroed": patched,
            "voice_patch": patch if patched else None,
            "encode_references_is_the_tree_s_after": encode_is_the_tree_s,
''',
    '''            "arm": arm,
            "seed": seed,
            "request": what,
            "swapped": swapped,  # the inputs that are not job 432's
            "inputs": inputs,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_chars": len(prompt),
            "references": list(REFS_432),
''',
)
sub('            "seed": SEED,\n', "")
sub(
    '            "inputs": ctx["inputs"],\n            "prompt_sha256": ctx["prompt_sha256"],\n',
    '            "load_s": ctx["load_s"],\n',
)
sub(
    '            "aiclk_line": os.environ.get("T2082_AICLK", ""),\n        }\n',
    '            "aiclk_line": os.environ.get("T2082_AICLK", ""),\n'
    '            "clip_s": round(time.time() - t_clip, 3),  # this clip from its input read to its row: the cost of one more clip\n'
    "        }\n",
)
sub(
    '''        _append(OUT / "rows.jsonl", row)
        tmp = str(_row_path(arm)) + ".tmp"
        Path(tmp).write_text(json.dumps(row) + "\\n")
        os.replace(tmp, _row_path(arm))  # the row file last: the arm counts as done from here
''',
    '''        _append(OUT / "rows.jsonl", row)  # the row last: the clip counts as done from here
''',
)
cut(
    '''            "name",
            "arm",
            "references",
''',
    "        )\n    }\n    _append(OUT / \"results.jsonl\", {\"row\": \"clip\", **short})",
    "".join(
        f'            "{k}",\n'
        for k in (
            "name arm seed request swapped job frames_sha256 frames_same_as_job432 noise_same_as_job432 noise call_s "
            "clip_s save_s steps_seen padded logical raw wav wav_sha256 wav_error sound_peak sound_s tree_commit "
            "prompt_sha256 inputs"
        ).split()
    ),
)

# ---- the run: clips, their inputs checked before the model loads -------------------------------------------------------
cut(
    "    for arm in ARMS:\n        assert arm in ARM_REFS",
    "    for k in SOUND_KEYS:  # the model loads with the sound keys out of the environment",
    '''    todo = [c for c in CLIPS if not _have(c)]
    _say(f"clips {CLIPS}, to do {todo}, {_left():.0f} s left, job {JOB}")
    if not todo:
        (OUT / "done").write_text("all on disk\\n")
        return
    # every file the clips' arms and the warm clip (J) name is read once before the model loads
    inputs = {a: {k: _file_pin(v) for k, v in ARMS[a][0].items()} for a in sorted({"J"} | {a for a, _ in todo})}
    for a, pins_ in inputs.items():
        assert all(p["sha256"] for p in pins_.values()), (a, pins_)
        _load(ARMS[a][0])  # the prompt reads and both pictures are 1344x768, before the model loads
''',
)
sub(
    '''        "pins": pins,
        "inputs": inputs,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
''',
    '''        "pins": pins,
        "load_s": load_s,
''',
)
sub(
    '            "arms": ARMS,\n            "todo": todo,\n',
    '            "clips": [list(c) for c in CLIPS],\n            "todo": [list(c) for c in todo],\n',
)
sub('    _say(f"model loaded, tree', '    _say(f"model loaded in {load_s} s, tree')
cut(
    "    for arm in todo:\n",
    "@pytest.mark.parametrize(",
    '''    for clip in todo:
        _clip(pipeline, clip, ctx, state)
    if all(_have(c) for c in CLIPS):
        (OUT / "done").write_text(f"{JOB}\\n")


''',
)

# no name of the removed parts is left (whole words; WARM_SEED, unpatchify and patch_size stay)
for gone in ("SEED", "ARM_REFS", "ARM_KIND", "ARM_ZERO_VOICE", "INPUTS", "_row_path", "_zero_voice", "_host_state", "patched", "first, last, ctx"):
    hit = re.search(r"(?<![A-Za-z0-9_])" + re.escape(gone) + r"(?![A-Za-z0-9_])", src)
    assert not hit, (gone, src[max(0, hit.start() - 60) : hit.end() + 60])
Path(sys.argv[3]).write_text(src)
print("patched", n_total[0], "places,", len(src.splitlines()), "lines")
