#!/usr/bin/env python3
# t1870, project host: writes the packet's README.md, index/files.tsv, index/weights-sha256.txt and SHA256SUMS in
# /home/smarton/fasth3/data/flash-fl-voice-packet from what is there: each arm's dump/meta.json, BOX-SHA256SUMS (the
# box's out/SHA256SUMS), index/tokens-layout.json (tok1870.py's output) and tt-project/t1870/weights1870.out.
# Every pulled file is checked against the box's sum; a file that differs (still in transit) is left out of SHA256SUMS
# and listed. Safe to run again:  python3 -I tt-project/t1870/gen1870.py [--all]
#   --all   SHA256SUMS also covers clips/, reads/ and decode-split/ (the other helpers' folders)
import ast
import hashlib
import json
import os
import struct
import sys
import time

P = "/home/smarton/fasth3/data/flash-fl-voice-packet"
R = "/home/smarton/fasth3/tt-metal/tt-project/t1870"
BOXQ = "/mnt/raid/smarton/fasth3-d30u08/t1870"
ARMS = ["v6", "t6", "v4", "t4", "p6"]
JOBS = {"v6": 109, "t6": 110, "v4": 116, "t4": 122, "p6": 128}
WHAT = {
    "v6": "first + last pictures + reference voice, 6 forwards",
    "t6": "twin without the voice (first + last pictures), 6 forwards",
    "v4": "first + last pictures + reference voice, 4 forwards",
    "t4": "twin without the voice, 4 forwards",
    "p6": "a prompt-form arm of FastH3's own: as v6, prompt in the base guide's tagged form",
}
OTHERS = ("clips", "reads", "decode-split")
os.environ["TZ"] = "America/Los_Angeles"
time.tzset()
NOW = time.strftime("%H:%M PST %m-%d")
ALL = "--all" in sys.argv


def fsha(path, start=0, length=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        left = length
        while True:
            n = 1 << 22 if left is None else min(1 << 22, left)
            if n == 0:
                break
            b = f.read(n)
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def npy_head(path):
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            return None
        ver = f.read(2)
        n = struct.unpack("<H", f.read(2))[0] if ver[0] == 1 else struct.unpack("<I", f.read(4))[0]
        head = ast.literal_eval(f.read(n).decode("latin1"))
        return {"shape": list(head["shape"]), "descr": head["descr"], "offset": f.tell()}


box = {}
for line in open(P + "/BOX-SHA256SUMS"):
    s, _, name = line.rstrip("\n").partition("  ")
    box[name[2:] if name.startswith("./") else name] = s
meta = {a: json.load(open(f"{P}/{a}/dump/meta.json")) for a in ARMS}
tl = json.load(open(P + "/index/tokens-layout.json"))["arms"]

# weights sums as text
w = [ln for ln in open(R + "/weights1870.out").read().splitlines() if not ln.startswith("ttp lock")]
FLREV = "not found in the records"
if len(w) > 3 and len(w[-3]) == 40 and " " not in w[-3]:  # the box command ended with head -3 of one download record
    FLREV = w[-3]
    w.insert(len(w) - 3, "# fl2va_bf16, first download record on the box (models/flash/.cache/huggingface/download/fl2va_bf16/*.metadata, "
             "first file by name): revision, the file's id (etag), download time (epoch seconds)")
open(P + "/index/weights-sha256.txt", "w").write(
    "# t1870: sha256 of the weight files the arms loaded, computed on yyz2-d30u08 (CPU, 02:50-03:00 PST 12-14)\n" + "\n".join(w) + "\n")
wsum = {}
sect = ""
for ln in w:
    if ln.startswith("# /"):
        sect = ln[2:].split(" ")[0]
    elif len(ln) > 66 and ln[64:66] == "  ":
        wsum[(sect, ln[66:])] = ln[:64]

# files of every arm: local state against the box
rows, ok_files, pending = [], [], []
skip = ("vae-rgb-raw.npy", "frames.yuv")
for a in ARMS:
    names = sorted(n for n in box if n.startswith(a + "/") and not n.endswith(skip) and not n.endswith("/done"))
    for n in names:
        p = f"{P}/{n}"
        st = "not pulled yet"
        shape = ""
        size = ""
        if os.path.exists(p):
            size = os.path.getsize(p)
            if fsha(p) == box[n]:
                st = "ok"
                ok_files.append(n)
                if n.endswith(".npy"):
                    h = npy_head(p)
                    shape = f"{h['shape']} {h['descr']}"
            else:
                st = "in transit (differs from the box)"
        if st != "ok":
            pending.append(n)
        rows.append((n, st, size, shape, box[n]))
os.makedirs(P + "/index", exist_ok=True)
with open(P + "/index/files.tsv", "w") as f:
    f.write("file\tstate at %s\tbytes\tshape dtype\tsha256 on the box\n" % NOW)
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")


def have(n):
    return n in ok_files


def part_sha(n, r0, r1, width):
    """sha256 of float32 rows [r0, r1) of a pulled .npy (the bytes numpy's tobytes() gives)."""
    if not have(n):
        return "file not pulled yet"
    h = npy_head(f"{P}/{n}")
    return fsha(f"{P}/{n}", h["offset"] + r0 * width * 4, (r1 - r0) * width * 4)


def bx(n):
    return box.get(n, "no sum on the box")


def same(name, arms):
    return len({box.get(f"{a}/dump/{name}") for a in arms}) == 1


L = []
A = L.append
A("# HyperFlow H3 Flash, first + last pictures + reference voice (hedgehog): FastH3's native run, packet for ltx-rt-mac")
A("")
A(f"Written {NOW} by FastH3 task 1870 (`tt-project/t1870/gen1870.py`). All times are PST. "
  "Head line for any brightness number read from this packet: "
  "**luma lines are read on raw clips; the serving host corrects them for users**.")
A("")
A("## What this is, and whose")
A("")
A("- One native device run by FastH3 of HyperFlow H3 \"Flash\" on yyz2-d30u08 (32 chips), handed to ltx-rt-mac to judge: "
  "first picture + last picture + a reference voice, hedgehog case, seed 42, 243 frames, 1344x768, about 10 s.")
A("- It is **FastH3's native run, not a serving run**. The serving project has no served first + last + voice Flash case "
  "of its own yet (its note 774b0b9a39aede0a, 02:21 PST 12-14). The voice and the two pictures are FastH3's test files. "
  "The prompt in `fixture/prompt-served.txt` is the as-served test prompt of the hedgehog case (task 1870's notes), a test prompt, not a user's.")
A("- First + last + voice is **FastH3's own extension**: the authors' command line (their repo at dc67ea77, cli.py:206-209) "
  "rejects first/last pictures together with references.")
A("- Arm p6 is **a prompt-form arm of FastH3's own** (the prompt in the base guide's tagged form). It is never \"the served case\".")
A("- Seeds 43 and 44 were **not run**. Seed 42 only; each job first rendered one untimed clip of seed 41, which is not kept.")
A("- Seconds anywhere in this packet are **not clean timings** (host 1-minute load 46-63, chip clock as listed below).")
A("- No user prompt or user data is in here: the prompts are test prompts from the project's own test files.")
A("- `clips/`, `reads/` and `decode-split/` are filled by the reads and the decode-split parts of the task (other helpers); "
  "`stage/` is the staging folder `devstage1870.sh` used (kit copy and source tree), not part of the hand-over and not in `SHA256SUMS`.")
A("")
A("## Arms")
A("")
A("| arm | what | task, weights cell | forwards | prompt | broker job (yyz2-d30u08, tt-buddy's broker) | rc | dump DONE |")
A("| --- | --- | --- | --- | --- | --- | --- | --- |")
for a in ARMS:
    m = meta[a]
    d = m["denoise"][0]
    cell = "ref2va, `ref2va_bf16`" if m["mode"] == "ref" else "t2va with image + last_image, `fl2va_bf16`"
    pf = "prompt-tagged.txt" if a == "p6" else "prompt-served.txt"
    done = "yes" if os.path.exists(f"{P}/{a}/dump/DONE") and m.get("final") and not m["errors"] and not m["missing"] else "NO"
    A(f"| {a} | {WHAT[a]} | {cell} | {d['forwards']} | `fixture/{pf}` | {JOBS[a]} | 0 | {done} |")
A("")
A("All five ended rc 0 (`tt-project/t1870/broker/chain.log`: v6 02:15, t6 02:21, v4 02:26, t4 02:32, p6 02:37 PST 12-14; "
  "\"chain ended: done 5 of 5 arms\"). `meta.json` of every arm: `errors` empty, `missing` empty, `final` true.")
A("")
A("## Source, build, keys")
A("")
m6 = meta["v6"]
A(f"- Source commit: ltx-rt tip `{m6['tree']}` (meta `tree`; tree on the box `/mnt/raid/smarton/fasth3-d30u08/tree-bd5ff4ccf50e`, file `COMMIT`).")
A(f"- Build: run on `build-a29b7b89691c`, build key `{m6['build']}` (meta `build`).")
A("- Keys (meta `env`, same in every arm unless said): " + ", ".join(
    f"`{k}={m6['env'][k]}`" for k in ("MINIMAX_H3_LOWRES_STEPS", "H3_SOL_ATTN", "MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED",
                                       "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM")) +
  "; forwards per arm: `T1809_FORWARDS` 6 or 4 (the job's MINIMAX_H3_FLASH_STEPS_JOB); `T1809_MODE` ref (voice arms) or fl (twins); "
  "`T1870_RGB=1` on v6 and t6 only (second float decode).")
A("- Seed 42 (meta `seed`), 243 frames, size [1344, 768]. The call passes `num_inference_steps = forwards + 1` (kit/drive1842.py:297).")
A("- Kit: `kit/drive1870.py` (driver, loads `kit/drive1842.py` as its base), `kit/arm1870.sh` (the job's command, the full env), "
  "`kit/chain1870.sh` (one broker job an arm), `kit/devstage1870.sh` (staging), `kit/tok1870.py` (the CPU rebuild of tokens and layout), "
  "`kit/pull1870.sh` (the copy from the box), `kit/gen1870.py` (writes this file, `index/files.tsv` and `SHA256SUMS`).")
A("")
A("## Fixture")
A("")
A("| file | from | what | sha256 |")
A("| --- | --- | --- | --- |")
fx = [
    ("anchor-first.png", "/home/smarton/fasth3/data/t1543/lxr-rfl/anchor-first.png", "first picture, 1344x768 RGB (the job's `first.png`)"),
    ("anchor-last.png", "/home/smarton/fasth3/data/t1543/lxr-rfl/anchor-last.png", "last picture, 1344x768 RGB (the job's `last.png`)"),
    ("voice.wav", "/home/smarton/fasth3/data/flash-voice-authors/in/voice/voice.wav", "FastH3's test voice: 2 channels, 32000 Hz, 16 bit, 204000 samples = 6.375 s"),
    ("prompt-served.txt", "tt-project/t1870/prompt-served.txt", "the as-served test prompt of the hedgehog case (arms v6 t6 v4 t4)"),
    ("prompt-tagged.txt", "tt-project/t1870/prompt-tagged.txt", "the same case in the base guide's tagged form (arm p6 only)"),
]
for n, src, what in fx:
    A(f"| `fixture/{n}` | `{src}` | {what} | `{fsha(P + '/fixture/' + n)}` |")
A("")
A("The prompts are given by file name only. The text as sent is the file without its last newline: "
  f"served `{meta['v6']['inputs']['prompt_as_sent_sha256']}` ({len(meta['v6']['inputs']['prompt_as_sent'])} characters), "
  f"tagged `{meta['p6']['inputs']['prompt_as_sent_sha256']}` ({len(meta['p6']['inputs']['prompt_as_sent'])} characters) "
  "(meta `inputs.prompt_as_sent_sha256`; the full text is also in meta `inputs.prompt_as_sent`). "
  "Every arm's meta `inputs` has the same sha256 for the pictures and the voice as this table; the twins have `voice_used` false.")
A("")
A("## File index")
A("")
A("| path | what |")
A("| --- | --- |")
A("| `README.md`, `SHA256SUMS` | this file; sha256 of every file of this part of the packet (`sha256sum -c SHA256SUMS` at the root) |")
A("| `BOX-SHA256SUMS` | the box's own `out/SHA256SUMS` (02:38 PST 12-14), also covers the big files left on the box |")
A("| `<arm>/dump/` | per-forward dump (float32 .npy, rows x channels), `meta.json`, `decode-split.json`, `DONE`; all but `vae-rgb-raw.npy` |")
A("| `<arm>/results.jsonl`, `setup.jsonl`, `run-<epoch>.log` | the driver's rows and the job's log |")
A("| `<arm>/s42/audio.wav`, `audio.npy` | the seed 42 clip's sound (2 x 324000 samples at 32000 Hz) |")
A("| `fixture/` | the two pictures, the voice, both prompts |")
A("| `kit/` | the scripts that ran the arms |")
A("| `index/files.tsv` | every dump file: state of the copy, bytes, shape, the box's sha256 |")
A("| `index/tokens-layout.json` | CPU rebuild of token ids and packed layout per arm, checked against meta (see Dump index) |")
A("| `index/weights-sha256.txt` | sha256 of the weight files |")
A("| `clips/`, `reads/`, `decode-split/` | filled by the reads and the decode-split parts; start at `reads/READS.md` (the read rows and the look) and `decode-split/ROWS-decode-split.md` |")
A("")
A("Files in `<arm>/dump/` (N = forward from 00; a 4-forward arm has f00..f03):")
A("")
A("| file | rows x channels | what |")
A("| --- | --- | --- |")
SH = {"start-video.npy": "[74592, 96]", "fNN-x.npy": "[74592, 96]", "final-video.npy": "[74592, 96]", "fNN-v.npy": "[72576, 96]",
      "fNN-va.npy": "[810, 32]", "start-audio.npy": "[1320, 32]; twins [810, 32]", "fNN-xa.npy": "[1320, 32]; twins [810, 32]",
      "final-audio.npy": "[1320, 32]; twins [810, 32]"}
for k, v in m6["order"].items():
    if k.endswith(".npy"):
        A(f"| `{k}` | {SH.get(k, '')} | " + v.replace("|", "\\|") + " |")
A("| `vae-latent.npy` | [1, 24, 72, 48, 84] | the denoised target latents as they enter vae.decode (de-normalized); condition rows dropped |")
A("| `meta.json` | | everything the driver recorded; keys named below |")
NOTE_ORDER = ("The row order text is v6's meta `order`; the twins' files have no voice rows (their meta `order` says so). "
              "No file holds bucket padding rows. Real shapes of the pulled files: `index/files.tsv`.")
A("| `decode-split.json` | | shapes and sha256 of the latent; on v6, t6 also the float RGB's min, max, mean |")
A("")
A(NOTE_ORDER)
A("")
if pending:
    A(f"**Copy state at {NOW}: {len(ok_files)} files pulled and equal to the box's sums, {len(pending)} not here yet** "
      "(the copy lane gives about 0.3-0.5 MB/s; see `index/files.tsv`; `SHA256SUMS` lists only the files that are equal). "
      "Not here yet: " + ", ".join(f"`{n}`" for n in pending[:200]) + ".")
else:
    A(f"Copy state at {NOW}: all {len(ok_files)} dump, log and sound files are pulled and equal to the box's sums.")
A("")
A("## Dump index (the items asked for, per run)")
A("")
A("`meta` = `<arm>/dump/meta.json`, `D` = `meta.denoise[0]`. sha256 of a .npy file is the file's (from `BOX-SHA256SUMS`); "
  "sha256 inside meta or `decode-split.json` is of the array's bytes, so the two differ by design.")
A("")
A("| item | where | value |")
A("| --- | --- | --- |")
A(f"| source commit | meta `tree` | `{m6['tree']}`, same in all five arms: {len({meta[a]['tree'] for a in ARMS}) == 1} |")
A("| sha256 of checkpoint and adapter files | not in meta; computed on the box on CPU, `index/weights-sha256.txt` | "
  "voice arms `ref2va_bf16` (6 shards, checked equal to the box's `SHA256SUMS.ref2va_bf16`: 8 of 8 OK), twins `fl2va_bf16` (6 shards), "
  "base model `minimax-h3` text encoder (14 shards), tokenizer, VAE, audio VAE, scheduler configs. "
  f"Shard 1: ref2va `{wsum.get(('/mnt/raid/smarton/fasth3-t1793/flash', 'ref2va_bf16/diffusion_pytorch_model-00001-of-00006.safetensors'), '?')}`, "
  f"fl2va `{wsum.get(('/mnt/raid/smarton/fasth3-d30u08/models/flash/fl2va_bf16', 'diffusion_pytorch_model-00001-of-00006.safetensors'), '?')}` |")
A(f"| build key | meta `build` | `{m6['build']}` (build-a29b7b89691c) |")
A("| seeds and keys | meta `seed`, `env`, `frames`, `size`, `forwards` | seed 42; keys above; noise hashes meta `noise` |")
nz = meta["v6"]["noise"]
A(f"| start noise | meta `noise`, `D.start_sha20`; files `start-video.npy`, `start-audio.npy` | video `{nz['video']}`, audio `{nz['audio']}`, "
  f"picture rows `{nz['cond_anchor']}` (first 20 hex): equal in all five arms: {len({json.dumps(meta[a]['noise'], sort_keys=True) for a in ARMS}) == 1}. "
  f"`start-video.npy` is the same file in all five arms: {same('start-video.npy', ARMS)}; `start-audio.npy` same within the voice arms: "
  f"{same('start-audio.npy', ['v6', 'v4', 'p6'])}, within the twins: {same('start-audio.npy', ['t6', 't4'])} |")
dv = meta["v6"]["denoise"][0]
dt = meta["t6"]["denoise"][0]
A(f"| ordered anchors | `D.reference_kinds`, `D.condition_spec` (voice arms); `D.denoise_args.keyframe_anchors` (twins) | voice arms, packed order: "
  f"{dv['reference_kinds']} with rows {dv['condition_spec']} = voice, first picture, last picture (kit/drive1842.py:245: first then last). "
  f"Twins: keyframe_anchors {dt['denoise_args']['keyframe_anchors']} |")
pv = tl["v6"]["pictures"]
A("| resized pictures | not dumped by the run; rebuilt on CPU, `index/tokens-layout.json` `pictures` | both PNGs are already 1344x768, and the tree skips "
  "resampling for a picture at canvas size (packing.py:165-166, `prepare_keyframe_image`), so the picture that is encoded is the PNG's RGB: "
  f"[768, 1344, 3] uint8, sha256 of the RGB bytes first `{pv['first.png']['rgb_bytes_sha256']}`, last `{pv['last.png']['rgb_bytes_sha256']}`. "
  f"Encoded picture rows: `start-video.npy` rows 0-1007 (first) [1008, 96] sha256 `{part_sha('v6/dump/start-video.npy', 0, 1008, 96)}`, "
  f"rows 1008-2015 (last) `{part_sha('v6/dump/start-video.npy', 1008, 2016, 96)}` (array bytes, v6) |")
vd = tl["v6"].get("voice_prepared") or {}
A("| voice shape | not dumped by the run; rebuilt on CPU, `index/tokens-layout.json` `voice_decoded`, `voice_prepared` | "
  f"decoded and prepared (tree's `decode_reference_audio`, `prepare_reference_waveform`): {vd.get('shape')} float32 at {vd.get('rate')} Hz, "
  f"{vd.get('seconds')} s, sha256 `{vd.get('sha256')}` (the file is already at 32000 Hz, so nothing is resampled; the rate was taken from the clip's own sound rate). "
  f"Encoded voice rows: `start-audio.npy` rows 0-509 [510, 32] (255 latents x 2 channels) sha256 `{part_sha('v6/dump/start-audio.npy', 0, 510, 32)}` (array bytes, v6) |")
for a in ("v6", "t6", "p6"):
    t = tl[a]
    A(f"| prompt tokens, {('v6, v4' if a == 'v6' else 't6, t4' if a == 't6' else 'p6')} | ids not dumped by the run; rebuilt on CPU with the model's tokenizer and the tree's own code, "
      f"`index/tokens-layout.json` | prompt alone {t['prompt_tokens']['count']} tokens, sha256 of the ids (int64 little-endian) "
      f"`{t['prompt_tokens']['sha256_int64le']}`; whole text side {t['presentation_tokens']['count']} rows = meta `D.prompt_rows` "
      f"{meta[a]['denoise'][0]['prompt_rows']}, ids sha256 `{t['presentation_tokens']['sha256_int64le']}`; "
      f"row runs [start, stop, tag] {t['presentation_tokens']['text_tag_runs_start_stop_tag']} (tag 1 text, 0 picture block) |")
A("| | | Text side of a voice arm: `<Audio 1>: ` (5 tokens), `<Picture 1>: ` (6) + vision start + 1008 picture pads + vision end, "
  "`<Picture 2>: ` (6) + the same block, then the prompt. A twin has no `<Audio 1>: ` label. No chat template, no special tokens. "
  "The rebuild is exact as far as the run recorded it: row count and sha256 of `token_tags`, `position_ids` and the three index lists equal meta in all five arms. |")
A(f"| clean / noisy tokens | `D.cond_video_rows`, `D.cond_audio_rows`, `D.target_*_rows`, `D.levels` | clean: 2016 picture rows (t = r = 0.999) and, voice arms, "
  f"510 voice rows (t = r = 1.0); noisy: 72576 video rows and 810 sound rows, from t = 0. Convention: {m6['convention']} |")
for a in ("v6", "t6", "p6"):
    d = meta[a]["denoise"][0]
    lay = d["layout"]
    A(f"| packed offsets, padded length, {('v6, v4' if a == 'v6' else 't6, t4' if a == 't6' else 'p6')} | `D.layout` (index spans), `D.sequence_length`, `D.pad_to`, `clip.seq` | "
      f"text [0, {d['prompt_rows']}); sound rows {lay['audio_indices']['spans']}; video rows {lay['video_indices']['spans']} "
      f"(the first span of each is the condition rows); length {d['sequence_length']}, padded to {d['pad_to'][0]} "
      f"({d['pad_to'][0] - d['sequence_length']} padding rows; no padding in any file) |")
A("| step values t and r per forward | `D.levels` (per forward, per slot [t, r]), `D.level_calls` (what each forward was called with), "
  "`D.video_sigmas`, `D.audio_sigmas`, `D.*_step_coefficient` | tables below; `D.levels_seen_in_calls` true at every forward in every arm: "
  f"{all(all(meta[a]['denoise'][0]['levels_seen_in_calls']) for a in ARMS)} |")
A("| RoPE spans per segment | meta has only the sha256 of `D.layout.position_ids` [rows, 3] float64; values rebuilt on CPU, "
  "`index/tokens-layout.json` `rope_spans` (sha256 equal to meta) | table below |")
A("| mask spans per segment | `D.layout.token_tags` sha256 in meta (its `runs`/`spans` fields there are not usable: the driver's index summary "
  "was applied to a tag list); runs rebuilt on CPU, `index/tokens-layout.json` `token_tag_runs_start_stop_tag` | "
  f"v6, v4: {tl['v6']['token_tag_runs_start_stop_tag']}; t6, t4: {tl['t6']['token_tag_runs_start_stop_tag']}; "
  f"p6: {tl['p6']['token_tag_runs_start_stop_tag']} (tag 0 video, 1 text, 2 sound). No attention mask over the padding rows was dumped. |")
A("| forward-1 velocity | `f00-v.npy` [72576, 96], `f00-va.npy` [810, 32] (target rows only) | " + "; ".join(
    f"{a} `{bx(a + '/dump/f00-v.npy')[:16]}`" for a in ARMS) + " (file sha256, first 16 hex; full in `index/files.tsv`) |")
A("| final latent | `final-video.npy` [74592, 96] and `final-audio.npy` ([condition \\| target] host rows); `vae-latent.npy` [1, 24, 72, 48, 84] | final-video: " + "; ".join(
    f"{a} `{bx(a + '/dump/final-video.npy')[:16]}`" for a in ARMS) + "; vae-latent: " + "; ".join(
    f"{a} `{bx(a + '/dump/vae-latent.npy')[:16]}`" for a in ARMS) + " |")
A("")
for arms, n in ((("v6", "t6", "p6"), 6), (("v4", "t4"), 4)):
    d = meta[arms[0]]["denoise"][0]
    eq = len({json.dumps([{k: lv[k] for k in ("video", "audio")} for lv in meta[a]["denoise"][0]["levels"]]) for a in arms}) == 1
    A(f"Step values, {n} forwards (arms {', '.join(arms)}; equal across these arms: {eq}). t = 1 - sigma; r is the step's end point:")
    A("")
    A("| forward | file | video t | video r | sound t | sound r | picture rows t = r | voice rows t = r |")
    A("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for i, lv in enumerate(d["levels"]):
        ca = lv.get("condition_audio", ["-", "-"])
        A(f"| {i + 1} | f{i:02d} | {lv['video'][0]:.6f} | {lv['video'][1]:.6f} | {lv['audio'][0]:.6f} | {lv['audio'][1]:.6f} | {lv['condition_video'][0]} | {ca[0]} (voice arms) |")
    A("")
    A(f"Sigmas (meta): video {[round(x, 6) for x in d['video_sigmas']]}, sound {[round(x, 6) for x in d['audio_sigmas']]}.")
    A("")
A("RoPE spans per segment (position ids t, h, w; rebuilt on CPU, sha256 equal to meta `D.layout.position_ids`):")
A("")
A("| arm | segment | rows [start, stop) | t (time axis) | h | w |")
A("| --- | --- | --- | --- | --- | --- |")
for a in ("v6", "t6", "p6"):
    for sp in tl[a]["rope_spans"]:
        t = sp["t"]
        ts = f"{t['min']:.4f}" if t["distinct"] == 1 else f"{t['min']:.4f} .. {t['max']:.4f} ({t['distinct']} values)"
        hs = "0" if sp["h"]["distinct"] == 1 and sp["h"]["max"] == 0 else f"{sp['h']['min']:.4f} .. {sp['h']['max']:.4f} ({sp['h']['distinct']})"
        ws = "0" if sp["w"]["distinct"] == 1 and sp["w"]["max"] == 0 else f"{sp['w']['min']:.4f} .. {sp['w']['max']:.4f} ({sp['w']['distinct']})"
        A(f"| {a} | {sp['segment']} | {sp['rows']} | {ts} | {hs} | {ws} |")
A("")
A("v4 has v6's layout and t4 has t6's (same sha256 in meta). The first picture sits at the target's first frame time, the last picture at "
  "the last target frame's time plus 5 (first-frame time + 403.33), a time no target video row has; "
  "the voice rows sit on the time axis between the text rows and the clip's first frame.")
A("")
A("## Things seen in meta.json that a reader should know")
A("")
crf = {a: meta[a]["denoise"][0]["condition_rows_from"] for a in ARMS}
A("- **Picture rows of `fNN-x.npy` in the voice arms are host rows, not a device read.** meta `D.condition_rows_from.x`: " + "; ".join(
    f"{a} {crf[a]['x']}" for a in ARMS) + ". In v6, v4 and p6 the device's `_tt_cond_video` was not there to read, so the driver wrote the host's picture rows "
  "(as the device keeps them, bfloat16). The text in meta `order` (\"from the device's _tt_cond_video\") is right for the twins only. Voice rows (`xa`) were read from the device.")
A("- meta `D.traced` is false at every forward in every arm, although `LTX_TRACED=1` was set: the dumped forwards were not traced calls.")
A("- meta `D.pipeline` has `guidance_scale`, `shift`, `num_inference_steps` null: the pipeline object carries no such attributes; "
  "the schedule is in `D.denoise_args.scheduler` (`_shift` 12.0) and `audio_scheduler` (`_shift` 3.0).")
A("- meta `D.checks`: device rows at forward 1 against the host rows, max abs " + "; ".join(
    f"{a} {max(meta[a]['denoise'][0]['checks'].values()):.4f}" for a in ARMS) + " (bfloat16 rounding size).")
A("- `decode-split.json` `vae_latent.sha256` is of the array bytes; `BOX-SHA256SUMS` has the file's sha256. For v6: array "
  f"`{json.load(open(P + '/v6/dump/decode-split.json'))['vae_latent']['sha256']}`, "
  f"recomputed here from the pulled file: `{part_sha('v6/dump/vae-latent.npy', 0, 72 * 48 * 84, 24)}`.")
A("- meta `clip.sha` is the first 20 hex of `s42/frames.yuv`'s sha256 (v6: `" + meta["v6"]["clip"]["sha"] + "`).")
A("")
A("## Seconds (NOT clean timings: host 1-minute load 46-63, chip clock as listed)")
A("")
A("| arm | clip wall_s | denoising s | forward_s (first two) | load1 | clip.aiclk as recorded | sound rms dB |")
A("| --- | --- | --- | --- | --- | --- | --- |")
for a in ARMS:
    c = meta[a]["clip"]
    A(f"| {a} | {c['wall_s']} | {c['sections_s']['denoising']} | {meta[a]['denoise'][0]['forward_s'][:2]} | {c['load1']} | {c['aiclk']} | {c['sound']['rms_db']} |")
A("")
A("The clip's wall_s holds the dump's read-backs (meta `seconds_note`). None of these is a timing row.")
A("")
A("## Gaps")
A("")
gaps = [
    "Seeds 43 and 44: not run (seed 42 only).",
    "Token ids, picture and voice shapes, RoPE and tag spans, weight sums: not dumped by the run. Filled on CPU afterwards (Dump index); "
    "the ids themselves are checked only through the row count and the tag and position hashes.",
    "Text encoder output (`prompt_embeds`): not dumped (meta has only `<Tensor>`). Needs a run of the text encoder (14 weight shards), not a cheap CPU fill.",
    "The waveform exactly as the audio VAE got it (after any trim to whole latents) and the picture tensor after normalization: not dumped. "
    "The encoded rows are in `start-audio.npy` and `start-video.npy`.",
    "Device read of the picture rows in the voice arms (v6, v4, p6): missing, host rows were written instead (see above).",
    "Velocity for condition rows: none exists (the device forward returns target rows only).",
    "Attention mask over the padding rows: not dumped; only the padded length is known.",
    "8-forward arm: not run. Other frame counts and sizes: not run.",
    "A reference from the authors' code for this case: not in this packet. The authors' command line refuses first/last pictures with references; "
    "FastH3's constructed CPU reference (forwards 1 and 2) is planned for later (tt-project/t1870/CPU-REF-PLAN.md).",
    "Clean timings: none (see Seconds).",
    "`vae-rgb-raw.npy` (v6, t6) and `s42/frames.yuv` (all arms) stay on the box (below).",
    "Weights revision ids are not in meta. `ref2va_bf16`: revision 6834923e by task 1841's notes. `fl2va_bf16`: " + FLREV +
    " (the box's download record of one file, last lines of `index/weights-sha256.txt`). The sha256 of every file is in that index.",
]
if pending:
    gaps.append(f"{len(pending)} dump files were still being copied at {NOW} (listed under File index); run `python3 -I tt-project/t1870/gen1870.py` again after the copy.")
for g in gaps:
    A(f"- {g}")
A("")
A("## Model card: the authors' settings beside what these arms ran")
A("")
G6 = [1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0]


def shifted(s):
    return [s * g / (1 + (s - 1) * g) for g in G6]


dvid = max(abs(x - y) for x, y in zip(shifted(12.0), dv["video_sigmas"]))
daud = max(abs(x - y) for x, y in zip(shifted(3.0), dv["audio_sigmas"]))
d4 = meta["v4"]["denoise"][0]
b4v = [round(x / (12 - 11 * x), 6) for x in d4["video_sigmas"]]
b4a = [round(x / (3 - 2 * x), 6) for x in d4["audio_sigmas"]]
A("Sources: the authors' repo README (copy on yyz2-d26u08, `/home/smarton/fasth3-t1841/src-flash/repo/README.md`, line numbers given), "
  "and task 1841's notes (`tt-project/t1841/NOTES.md`, \"Sources and model card\": the repo at dc67ea77 and the Hugging Face card "
  "VideoRebirthAI/hyperflow-h3-flash, with the base model card MiniMaxAI/MiniMax-H3). A value that could not be quoted says so.")
A("")
A("| setting | card / authors' repo | these arms | difference: an arm, or the reason |")
A("| --- | --- | --- | --- |")
A("| steps | README:10 \"4, 6 (default), or 8 steps\"; card: \"4 for speed, 6 balanced, 8 for quality\" | 6 forwards (v6, t6, p6), 4 forwards (v4, t4) | "
  "4 against 6 = arms v4, t4. 8 not run: the served count is 6 (task 1841's table) |")
A("| guidance | README:10 \"without classifier-free guidance (CFG)\"; card: \"Do not use a negative prompt (CFG = 1.0)\" | one forward per step, no negative prompt "
  "(meta `D.forwards` = step count) | none |")
A("| shift / schedule | Euler, video shift 12, sound shift 3; 6-step sigmas 1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0 "
  "(schedule.py:24-33, quoted in task 1841's notes). 4-step grid: not found in the records | scheduler shift 12.0 (video), 3.0 (sound) (meta); "
  f"6-forward sigmas = the authors' grid through shift s*g/(1+(s-1)*g): max difference video {dvid:.1e}, sound {daud:.1e}. "
  f"4-forward sigmas in meta; un-shifted they give {b4v} (video) and {b4a} (sound) | none at 6. At 4 the authors' grid could not be quoted, so not compared |")
A("| size | README:9 \"1344x768 by default\"; README:114 multiples of 32, 768 on the short edge | 1344x768 | none |")
A("| frame count | README:113 124-362 (default 124), rounds up to 17n + 5 | 243 (= 17*14 + 5) | inside the range; 243 frames is the case's length (about 10 s) |")
A("| fps | README:9 and :113: 24 fps | 24 (tree packing.py `MINIMAX_H3_FPS`; 243 frames and 324000 sound samples at 32000 Hz = 10.125 s). "
  "`frames.yuv` is raw and carries no rate; the MP4 export sets it | none |")
A("| sound | README:9 \"32 kHz stereo soundtrack\" | [2, 324000] at 32000 Hz (meta `clip.sound`) | none |")
A("| prompt form with references | README:115: references match `<Picture i>`, `<Video i>`, `<Audio i>` in prompt order. Base guide (task 1841's notes): "
  "tagged, structured prompts, `<Audio 1>` bound to `<Subject 1>`, spoken line in `<d>[English] ...</d>`. Flash card's own wording on prompt form: not found in the records | "
  "plain prose test prompt (v6, t6, v4, t4); the tree adds only the labels `<Audio 1>: `, `<Picture 1>: `, `<Picture 2>: ` ahead of it | arm p6 = the tagged form |")
A("| rules for references | README:22 ref2va: \"Prompt + up to 12 references\"; README:115 limits 9 images, 3 videos, 3 audio clips, 12 total; "
  "a sound reference needs a picture or a video (cli.py:102-103, task 1841's notes) | 1 voice + 2 pictures | inside the limits |")
A("| first / last pictures with references | refused by the authors' command line (cli.py:206-209: \"--reference (ref2va) and --image (fl2va) select different workflows\", "
  "task 1841's notes); README:21 fl2va = \"Prompt + first keyframe, or first and last keyframes\" | voice arms: the two pictures go in as anchored references "
  "on the ref2va weights, with the voice | FastH3's own extension, this is the case under test. Twins t6, t4 = the authors' own first + last route (no voice) |")
A("| noise level of condition rows | README:243 \"Conditioning tokens stay at their anchor noise level (r = t)\"; reference sound rows never noised, t == r == 1 "
  "(schedule.py:70, task 1841's notes). Anchor level of picture rows: not found in the records | voice rows t = r = 1.0; picture rows t = r = 0.999 (meta `D.levels`) | "
  "none for the voice rows; picture rows not compared (no card value) |")
A("| picture reference size | Python package 2048 short edge; ComfyUI node `ref_image_size` default `match` (task 1841's notes, README:208). "
  "Size of a first / last keyframe: not found in the records | both pictures at the output size, 1008 rows each | the pictures are the clip's own first and last frame here, not free references |")
A("| attention | dense as shipped; sparsity not stated (task 1841's notes) | `H3_SOL_ATTN=0`, dense | none |")
A("| passes, upscaler | one forward per step, no upscaler stated (task 1841's notes) | `MINIMAX_H3_LOWRES_STEPS=0`: one pass at full size | none |")
A("| weights | a ref2va transformer and an fl2va transformer of their own (README:21-22) | `ref2va_bf16` (voice arms), `fl2va_bf16` (twins), bfloat16 on the device | none known |")
A("")
A("## Big files left on the box (yyz2-d30u08)")
A("")
A("| file | bytes | sha256 (the box's `out/SHA256SUMS`) |")
A("| --- | --- | --- |")
for a in ARMS:
    for n, size in (("dump/vae-rgb-raw.npy", "3009872000"), ("s42/frames.yuv", "376233984")):
        k = f"{a}/{n}"
        if k in box:
            A(f"| `{BOXQ}/out/{k}` | {size} | `{box[k]}` |")
A("")
A("`vae-rgb-raw.npy` [1, 3, 243, 768, 1344] float32: the device VAE's float output as returned, before the clamp (v6, t6 only); it is 2*rgb-1 ([-1, 1] coordinates, the de-normalize is folded into the VAE's last layer), so display RGB = clamp((raw + 1) / 2, 0, 1); `decode-split.json` calls it ImageNet-normalized, which is wrong: see `decode-split/in/LABEL-CORRECTION.md`. "
  "`frames.yuv`: raw yuv420, 243 frames of 1344x768. To bring the two 6-forward clips' frames here: `bash tt-project/t1870/pull1870.sh yuv` (about 750 MB).")
A("")
SEEDS = P + "/reads/rows-seeds.txt"
if os.path.exists(SEEDS):  # rows1870s.py's table of the seeds job (reads1870s.sh, reads44.sh)
    A("## Seeds 43 and 44 (added 12-14): the voice arm and its twin at 6 and 4 forwards")
    A("")
    A("Same case, tree, keys and kit as seed 42; arms `v6s43`, `t6s43`, `v4s43`, `t4s43` and the same four at seed 44 (eight broker jobs on "
      "yyz2-d30u08, 04:39-04:53 PST 12-14, all rc 0; logs under `tt-project/t1870/broker/`). Here: each arm's `results.jsonl`, `setup.jsonl`, "
      "`run-*.log`, `s4x/audio.npy`, `s4x/audio.wav`, `dump/meta.json`, `dump/decode-split.json`; `clips/<arm>-s4x.mp4`; "
      "`reads/rows-video-s4x.json`; `reads/flickfair-f<forwards>-s<seed>.json` and `.txt`; `reads/snd/voice-blx04.jsonl` (ECAPA whole-track cosine "
      "against `fixture/voice.wav`, read on the project host: the five seed-42 clips give the values of `reads/snd/voice.jsonl` to 4 decimals; "
      "`reference-halves` is the voice file's two halves against each other). The dump arrays of these arms stay on the box "
      "(`/mnt/raid/smarton/fasth3-d30u08/t1870/out/<arm>/dump/`).")
    A("")
    A("Rows (`reads/rows-seeds.txt`). f0: frame 0 against the first picture, PSNR RGB. last: the last frame against the last picture, PSNR Y / RGB. "
      "Likeness: line 0.68. Flicker: grey levels of 255 on 16x16 blocks, frames 24-242, x264 ultrafast crf 20 (our export of both clips of a pair); "
      "both = blocks still in both clips, strict = in each clip's own stillest 20 % [count], own = each on its own stillest, turned = on the voice "
      "clip's stillest (`tt-project/t1883/RULE.txt`).")
    A("")
    A("```")
    L.extend(open(SEEDS).read().rstrip("\n").split("\n"))
    A("```")
    A("")
FIND = P + "/findings/FINDING-1886.md"
if os.path.exists(FIND):  # finding1886.py: task 1886's rows before and after ltx-rt 0ef5cfaa8ead (the voice encode at its own length)
    L.extend(open(FIND).read().rstrip("\n").split("\n"))
    A("")
for extra in ("/findings/TREES.md", "/cpu-ref/REF.md", "/cpu-ref/MATCHED-REF.md"):  # the tree of each render; the constructed reference's rows (ref1870.py); the matched forward 0 of job 383
    if os.path.exists(P + extra):
        L.extend(open(P + extra).read().rstrip("\n").split("\n"))
        A("")
open(P + "/README.md", "w").write("\n".join(L) + "\n")

# SHA256SUMS: every file of this part that is whole
out = []
for root, dirs, files in os.walk(P):
    rel = os.path.relpath(root, P)
    top = rel.split(os.sep)[0]
    if top == "stage" or (top in OTHERS and not ALL):
        dirs[:] = []
        continue
    for f in sorted(files):
        n = f if rel == "." else f"{rel}/{f}"
        if f.startswith(".") or n == "SHA256SUMS":
            continue
        if top in ARMS and n in box and n not in ok_files:
            continue
        out.append(n)
out.sort()
with open(P + "/SHA256SUMS", "w") as f:
    for n in out:
        f.write(f"{fsha(P + '/' + n)}  {n}\n")
print(f"{NOW}: README.md written ({len(L)} lines); SHA256SUMS {len(out)} files; arm files equal to the box {len(ok_files)}, not here yet {len(pending)}")
print("schedule check: video", dvid, "sound", daud)
