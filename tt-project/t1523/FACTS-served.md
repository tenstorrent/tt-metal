# Task 1523: facts on the SERVED ErosMax two-pass recipe (read-only research, 2026-12-08)

Host blx04. No device job run, no clip opened or decoded. Every number below is copied from a row file,
a job record or a task record already on disk. This file holds NO head-dip or colour value of the arms
2pLs3 or 2pL3; the files that hold those rows are named in section 4 and were not printed.

Served recipe ("S", arm token `2p`, clip name `v1t-ex4s-10-f8-2p-s<seed>`): ErosMax file v1t
(`/home/sulphur/models/v1/v1t.safetensors`), 8 LCM forwards at 896x512, learned latent upscaler,
3 LCM forwards at 1344x768, 10 s = 243 frames, about 14 s a clip.
Request `ex4s` = hedgehog start picture alone. Request `ex4fl` = first + last picture (a different request).

---------------------------------------------------------------------------------------------------

## 1. tpdip1422.py and the line "reproduces its head dip D"

Script: `/home/smarton/fasth3/tt-metal/tt-project/t1422/tpdip1422.py` (50 lines).

- Usage: `python -I tpdip1422.py PICTURE.png YUV...`
- Input: the start picture (png) and lossless 1344x768 yuv420 frame files. It reads the first 13 frames,
  luma only.
- Window: `HEAD = (240, 328, 224, 208)` (x, y, w, h), line 15. Search radius 24 px, line 18.
- Measure: head window of the reference frame, best whole-pixel match in frames 1..12, dy > 0 = down.
  `D = max(0, largest dy over frames 1..8)`, line 36. `D12` = same over frames 1..12.
  `edge` = the match ran into the 24 px search limit.
- Output: one JSON line a clip: `{"name", "own": {D, D12, dy[12], edge}, "picture": {D, D12, dy[12], edge}}`.
  `own` = against the clip's own frame 0. `picture` = against the start picture.
- Same measure as R1 of `/home/smarton/fasth3/private/head-dip/RULE.txt` lines 25-26 and
  `/home/smarton/fasth3/private/head-dip/RULE-DIP.txt` lines 31-32. 3 px or more is called "a duck".

Calls on record:
- `tt-project/t1422/tp1422.sh` line 77:
  `"$CPU" "$PY" -I $D/tpdip1422.py $FR/ex4-first.png "${HY[@]}" > $TP/hd.jsonl`
  with CPU = `tt-project/harness/bin/fasth3-cpu`, PY = `/home/smarton/fasth3/tt-metal/python_env/bin/python`.
- `tt-project/t1508/post1508.sh` lines 111-112 and `tt-project/t1442/post1442.sh` lines 136-137 (same script).

The NOTES line: `/home/smarton/fasth3/tt-metal/tt-project/t1422/NOTES.md` lines 319-321:
"Hedgehog S is not rendered: task 1431's clips of blx04 job 537 (`/home/smarton/fasth3/data/t1431/out/v1t`,
same tree 74d30a3909cd, same load switches as my `srv`, same upscaler and start picture), exported with my
encode. `tpdip1422.py` reproduces its head dip D: 15 / 0 / 9 px for seeds 44 / 42 / 43."

So the 15 / 0 / 9 px:
- Request: `ex4s` (start picture alone), NOT `ex4fl`.
- Tree: 74d30a3909cd40dedd637b3e458001c13a5e30f0 (dated 2026-12-06 17:31 UTC). It has neither trim commit.
- Render: task 1431, blx04 job 537, label v1t.
- Rows: `/home/smarton/fasth3/private/fast-vs-full/tp/hd.jsonl` (also `hd-S.jsonl`), key `own`:

  | clip | D | D12 | dy frames 1..12 | edge |
  | --- | --- | --- | --- | --- |
  | v1t-ex4s-10-f8-2p-s44 | 15 | 15 | 4 12 14 15 13 3 -5 -14 -20 -24 -24 -24 | true |
  | v1t-ex4s-10-f8-2p-s42 | 0 | 0 | -2 -4 -8 -12 -16 -24 ... | true |
  | v1t-ex4s-10-f8-2p-s43 | 9 | 9 | 2 5 7 9 8 4 -1 -6 -11 -20 -21 -22 | false |

- Same numbers in `/home/smarton/fasth3/private/head-dip/t1431/rows-ErosMax.txt` lines 15-20:
  `S 15 0 9 | 15 0 9 | 15 0 9` (export | lossless | against the start picture; seeds 44 42 43).
- Task 1422's own rule line that used it: `/home/smarton/fasth3/private/fast-vs-full/RULE-addendum-twopass.txt`
  line 8 (T4): head dip D of frames 1-8 on no seed larger than S's by more than 1 px.
  NOTES.md lines 345-349: arm bs missed T4 (9 -> 12 px on seed 43).

Keys of job 537 (from `/home/smarton/fasth3/data/t1431/out/v1t/setup.jsonl` and the per-clip `.json`):

Load-time switches:
```
H3_SOL_ATTN=0
H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors
H3_TRANSFORMER_LAYOUT=comfy_pruned
H3_VAE_TILE_OVERLAP=32
LTX_TRACED=1
MINIMAX_H3_AGMM_MODE=balanced
MINIMAX_H3_DYNAMIC_LENGTH=0
MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
MINIMAX_H3_QKV_MM_FIDELITY=hifi2
MINIMAX_H3_SDPA_MM_FIDELITY=lofi
MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
T1431_COMMIT=74d30a3909cd40dedd637b3e458001c13a5e30f0
```
Per-request keys (`request_env` in each clip's record):
```
MINIMAX_H3_SAMPLER=lcm
MINIMAX_H3_PROMPT_KEYFRAMES=0
MINIMAX_H3_LOWRES_SCALE=2/3
MINIMAX_H3_REFINE_STEPS=3
MINIMAX_H3_LOWRES_UPSCALE=learned
MINIMAX_H3_LOWRES_STEPS=8
```
Record: kind `image`; sampler_log "sampler: lcm, 8 steps" / "sampler: lcm, 3 steps"; start-noise hash
video 3cf73970d8b8d41b (seed 44).

What is left in `/home/smarton/fasth3/data/t1431/out/v1t/` (ls): for each of seeds 44/42/43
`v1t-ex4s-10-f8-2p-s<seed>.json` (4 KB), `.aud.npy` (2592128 bytes), `.small.npy` (12386432 bytes).
The `.yuv` frames are gone. Exported clips of this job: see section 5.

---------------------------------------------------------------------------------------------------

## 2. How much two renders of the same clip differ on D

Same request, same start noise, tree 74d30a3909cd or later, trims off: 0 px on every record.
The exported files are byte-equal.

- `/home/smarton/fasth3/private/head-dip/t1431/rows-ErosMax.txt` lines 17-20 (seeds 44 42 43):
  - `S    15 0 9` (label v1t, job 537)
  - `S'   15 - -` (label v1tb, a second job, seed 44 only)
  - `S''  15 - -` (label v1tc, a third job, seed 44 only)
  - `S''' 15 - 9` (label v1ts, seeds 44 and 43)
  All with the same dy lists. Lines 98-101 give the clip paths.
  RULE.txt lines 123-124 and 152-153 define S' and S'' as repeat checks.
- Export file sizes, equal across jobs:
  - seed 44: 4358174 bytes in `head-dip/t1431/clips/v1t-`, `v1tb-`, `v1tc-`, `v1ts-ex4s-10-f8-2p-s44.mp4`,
    `erosmax-colour/t1449/clips/v1th-ex4s-10-f8-2p-s44.mp4`,
    `erosmax-colour/t1487/device/clips/v1tl-ex4s-10-f8-2o-s44.mp4`
  - seed 43: 4279893 bytes (v1t, v1ts, v1th)
  - seed 42: 4306796 bytes (v1t, v1th)
  - `export_sha256` c29c537e61014464... is equal for v1th s44 (task 1449) and v1tl 2o s44 (task 1487, keys off).
- `/home/smarton/fasth3/private/erosmax-colour/t1487/device/read.txt` line 4 and
  `/home/smarton/fasth3/private/erosmax-colour/t1487/device-p0c/read.txt` line 5: the same request twice in
  one load, and cold against warm, are byte-equal (376233984 bytes); key-off renders equal the earlier tree's
  render byte for byte.
- Head dip with the ramp trim on: 15 -> 15 (`t1487/device/read.txt` line 25; row json `C5` 15 / 15).
- Count: seed 44 six renders all 15; seed 43 three renders all 9 (v1t, v1ts, v1th), plus task 1480's and
  1485's controls at 9; seed 42 two renders both 0, plus task 1485's control at 0.

Across older trees (not the same code):
- `/home/smarton/fasth3/private/head-dip/TABLE-DIP.txt` line 14 (task 1317, job 723, tree f08d45a1ebf1) and
  line 19 (task 1280, tree 51a4e808fa4c): seed 44 as served read 13 px (dy 3 10 13 12 8 -9 -18 -24), same
  noise hash, same window. So 13 against 15 = 2 px between trees.
- RULE.txt lines 459-460: "the spread of one unchanged request over repeated runs inside one job (earlier jobs
  read 15, 15 and 13 at seed 44)"; line 445: base check "within 3 px".

What a small change does (not a repeat render):
- Load key change, arm bs (SDPA hifi2; same request and noise), `fast-vs-full/tp/hd.jsonl`:
  16 / 0 / 12 on seeds 44 / 42 / 43, i.e. +1 / 0 / +3 px against S.
- Task 1480 (blx04 job 990; `ttp task FastH3 show 1480`): unchanged clips 15 (seed 44) and 9 (seed 43);
  start noise changed 1 %: 16, 15 (seed 44) and 10, 9 (seed 43); changed 3 %: 17, 12 and 12, 12.
- Task 1485 (broker job 001, tree 1159a1ab1349, rows `/home/smarton/fasth3/private/head-dip/t1485/job/rows1485.json`):
  controls 15 / 9 / 0 on seeds 44 / 43 / 42; LCM step noise redrawn twice with the start noise kept:
  seed 44 0, 0; seed 43 15, 7; seed 42 12, 21.

Plainly: no run-to-run spread other than 0 px is on record for the served recipe on one tree. The measure is
whole pixels. The only non-zero spreads are between trees (2 px) and under changed keys or noise.

No repeat-render rows are on record for the `ex4fl` arms of tasks 1442 / 1508 (not looked for inside the
2pLs3 / 2pL3 row files, which were not opened).

---------------------------------------------------------------------------------------------------

## 3. Colour measure

### 3a. Scripts

Two scripts, two slightly different numbers. No every-frame 0-120 series is on record for either. Rows keep
listed frames only.

(a) `/home/smarton/fasth3/tt-metal/tt-project/t1449/sat1449.py` (task 1449; lines C0/C1 of the colour rule).
- Usage: `sat1449.py PICTURE CLIP...` on the raw-export mp4 or raw yuv.
- Call: `tt-project/t1449/post1449.sh` line 14:
  `SAT_JSONL=$R/rows/dev-$LABEL.jsonl $PY -I $D/sat1449.py $pic $y`
- Measure: frame minus a 16 px border; mean HSV saturation (`sat`) and mean chroma size |(U,V)-128|
  (`chroma`). Keys: `C1` = ratio to the start picture's TV-range copy; `C1_f0` = ratio to the clip's own
  frame 0 (line C0); `C1_direct`; `C5` = head dip; `export_sha256`.
- Frames kept: 0 2 4 8 24 48 120.

(b) `mag` of `/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1487/tt-project/t1487/ramp1487.py`
(lines 39-42; `curve` lines 45-50).
- Measure: mean hypot(U-128, V-128) over the chroma plane less an 8 px border, divided by the picture's.
- Modes: `guard NAME MP4 REC DST OUT.json`, `info NAME MP4 OUT.json`.
- Used by `readp1487.py D X` (device read of the second trim commit) and by
  `/home/smarton/fasth3/tt-metal/tt-project/t1494/p0c1494.py` (`rows LABEL...` / `pair LABEL` / `table`).
- Frames kept: 0 1 2 4 8 24 48 120.

(c) The eros-adapters rounds (tasks 1442, 1508) use a third script, `tt-project/t1442/colour1442.py`
(section 4): 16 px border, frames 0 2 4 8 24 48 120, on `-raw.mp4` exports. Same kind of measure as (a).

### 3b. Bands in the colour rule

`/home/smarton/fasth3/private/erosmax-colour/RULE.txt`:
- line 11-12, C1: saturation inside 0.99-1.01 of the picture at frames 0 2 4 8 24 48 120.
- lines 31-34, C0: colour against the clip's own frame 0 inside 0.99-1.01 at frames 2 4 8 24 48 and
  0.98-1.02 at frame 120.
- line 351, P-1: colour within 0.99-1.01 of the picture at frames 0, 2, 4, 8.
- line 352, P-2: colour within 0.98-1.02 of the picture at frames 24, 48, 120.
- P-3 flicker not up more than 3 %; P-4 luma within 0.05 grey level; P-5 no new near-copy frame;
  P-6 no new artifact by eye.

### 3c. Rows of the served recipe, trims OFF (as served on tree 74d30a3909cd)

Measure (a), files `/home/smarton/fasth3/private/erosmax-colour/t1449/rows/v1th-ex4s-10-f8-2p-s{44,42,43}.json`,
frames 0 2 4 8 24 48 120:

| seed | key | f0 | f2 | f4 | f8 | f24 | f48 | f120 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 44 | C1 chroma (vs picture) | 1.0508 | 1.0840 | 1.0879 | 1.0929 | 1.0952 | 1.0974 | 1.1147 |
| 44 | C1_f0 chroma (vs own f0) | 1.0000 | 1.0316 | 1.0353 | 1.0401 | 1.0422 | 1.0443 | 1.0608 |
| 44 | C1 sat | 1.0957 | 1.1275 | 1.1346 | 1.1392 | 1.1452 | 1.1459 | 1.1601 |
| 42 | C1 chroma | 1.0500 | 1.0807 | 1.0881 | 1.1009 | 1.1007 | 1.1078 | 1.1115 |
| 42 | C1_f0 chroma | 1.0000 | 1.0293 | 1.0364 | 1.0485 | 1.0483 | 1.0551 | 1.0586 |
| 42 | C1 sat | 1.0960 | 1.1287 | 1.1413 | 1.1565 | 1.1688 | 1.1773 | 1.1828 |
| 43 | C1 chroma | 1.0477 | 1.0859 | 1.0910 | 1.1010 | 1.1038 | 1.1055 | 1.1051 |
| 43 | C1_f0 chroma | 1.0000 | 1.0364 | 1.0413 | 1.0508 | 1.0535 | 1.0551 | 1.0548 |
| 43 | C1 sat | 1.0933 | 1.1352 | 1.1440 | 1.1522 | 1.1617 | 1.1647 | 1.1703 |

C5 (head dip, export / picture): s44 15 / 15, s42 0 / 0, s43 9 / 9.

Range of chroma gain against the picture over these frames, trims off: min 1.048 (frame 0), max 1.115
(frame 120, seed 44). Frame 0 about 1.05, frame 8 about 1.09-1.10, frame 24 about 1.10, frame 120 1.105-1.115.

Frames 1..8 against own frame 0, `/home/smarton/fasth3/private/erosmax-colour/t1482/ramp/v1th-ex4s-10-f8-2p-s{44,42,43}.json`,
key `r`:
- s44 1.0169 1.0316 1.0333 1.0353 1.0370 1.0380 1.0381 1.0401
- s42 1.0165 1.0293 1.0317 1.0364 1.0404 1.0450 1.0455 1.0485
- s43 1.0242 1.0364 1.0387 1.0413 1.0450 1.0476 1.0484 1.0508

Measure (b), `/home/smarton/fasth3/private/erosmax-colour/t1494/rows-p0c.txt` (measure at lines 7-8), row
"as served", frames 0 1 2 4 8 24 48 120:
- H44 (lines 57-69): 1.048 1.063 1.078 1.084 1.089 1.091 1.093 1.110
- H42 (lines 70-82): 1.047 1.062 1.074 1.082 1.096 1.097 1.103 1.107
- H43 (lines 83-95): 1.045 1.068 1.080 1.087 1.097 1.100 1.101 1.101

### 3d. Rows of the served recipe, trims ON

Device renders with trims on exist for seed 44 ONLY. Seeds 42 and 43 have CPU-applied rows only.

Seed 44, ramp trim only (first commit), measure (a),
`/home/smarton/fasth3/private/erosmax-colour/t1487/device/rows/v1tl-ex4s-10-f8-2p-s44.json`, frames 0 2 4 8 24 48 120:
- C1 chroma 1.0508 1.0482 1.0476 1.0472 1.0463 1.0486 1.0646
- C1_f0 chroma 1.0000 0.9975 0.9970 0.9966 0.9957 0.9979 1.0132
- C1 sat 1.0957 1.0956 1.0986 1.0992 1.1042 1.1039 1.1174
- C5 15 / 15; render_s 14.077 (keys off, `...-2o-s44.json`: 13.643, rows identical to v1th s44 above).

Seed 44, device job with both trims, measure (b),
`/home/smarton/fasth3/private/erosmax-colour/t1487/device-p0c/read.txt`:
- line 15: gain against the picture at frame 0, as served: 0.9519.
- lines 16-18, device frames, colour / picture at frames 0 1 2 4 8 24 48 120:
  - as served  1.050 1.080 1.092 1.097 1.098 1.097 1.098 1.116
  - ramp only  1.050 1.048 1.052 1.050 1.050 1.049 1.050 1.068
  - both trims 0.997 0.994 0.998 0.996 0.996 0.995 0.996 1.013
- lines 20-24, raw export:
  - as served  1.049 1.066 1.082 1.086 1.091 1.093 1.095 1.112
  - both trims 0.994 0.988 0.993 0.993 0.993 0.992 0.994 1.009
- line 28, against own frame 0 at frames 24 48 120: as served 1.042 1.044 1.061 | both trims 0.998 1.000 1.015.
- seconds: 2p 14.381 / 13.889; po (both off) 14.085 / 13.896.
- line 37: the device clip equals the tree's trim applied on CPU (max difference 0), seed 44.

Seeds 44/42/43, trims applied on CPU to the as-served exports `t1449/clips/v1th-ex4s-10-f8-2p-s{44,42,43}.mp4`
(task 1494), measure (b), `/home/smarton/fasth3/private/erosmax-colour/t1494/rows-p0c.txt`,
frames 0 1 2 4 8 24 48 120:

| clip | row | f0 | f1 | f2 | f4 | f8 | f24 | f48 | f120 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H44 | as served | 1.048 | 1.063 | 1.078 | 1.084 | 1.089 | 1.091 | 1.093 | 1.110 |
| H44 | ramp alone | 1.049 | 1.045 | 1.052 | 1.049 | 1.049 | 1.052 | 1.054 | 1.070 |
| H44 | both | 0.998 | 1.000 | 1.006 | 1.004 | 1.003 | 1.002 | 1.004 | 1.019 |
| H42 | as served | 1.047 | 1.062 | 1.074 | 1.082 | 1.096 | 1.097 | 1.103 | 1.107 |
| H42 | ramp alone | 1.048 | 1.045 | 1.051 | 1.048 | 1.049 | 1.049 | 1.055 | 1.059 |
| H42 | both | 0.998 | 1.000 | 1.005 | 1.002 | 1.002 | 1.000 | 1.005 | 1.008 |
| H43 | as served | 1.045 | 1.068 | 1.080 | 1.087 | 1.097 | 1.100 | 1.101 | 1.101 |
| H43 | ramp alone | 1.046 | 1.043 | 1.048 | 1.046 | 1.046 | 1.049 | 1.051 | 1.050 |
| H43 | both | 0.998 | 1.001 | 1.006 | 1.004 | 1.003 | 1.002 | 1.004 | 1.002 |

Gains: H44 g_0 0.954, g_8 0.962; H42 g_0 0.954, g_8 0.954; H43 g_0 0.956, g_8 0.952.
Row json per clip: `/home/smarton/fasth3/data/t1494/rows/H{44,42,43}.json` (keys g0, g8, a0.colour, p0c.colour,
prc_colour, pinned, lines P-1..P-5).

Range with both trims on (CPU rows, three seeds): min 0.998 (frame 0), max 1.019 (frame 120, seed 44).
Frame 0 0.998, frame 8 1.002-1.003, frame 24 1.000-1.002, frame 120 1.002-1.019.
Device clip, seed 44, both trims: 0.994-1.013 (device frames 0.997 ... 1.013; raw export 0.994 ... 1.009).

### 3e. The two trim keys

| key | commit | default | off value |
| --- | --- | --- | --- |
| `MINIMAX_H3_CHROMA_RAMP_TRIM` | 15bb9b9ec960 (2026-12-08 09:38 UTC) | on (unset = on) | `0` turns the whole trim off |
| `MINIMAX_H3_CHROMA_PICTURE_REF` | e1004b93bcb6 (2026-12-08 12:02 UTC) | on (unset = on) | `0` drops only the picture gain |

- "On" has no special value: unset, or anything other than `0`.
- Both are read from `os.environ` at each job's decode, so they are per-request. The device jobs of task 1487
  switched them per clip inside one load.
- Gain limits in code: ramp `CHROMA_RAMP_TRIM_GAINS = (0.93, 0.990)`; picture `CHROMA_PICTURE_REF_GAINS = (0.90, 0.990)`.
- Both commits are in origin/ltx-rt (head 5bcd3f6c3bd6c6900f01f2f748486dab0e124db5).
- Neither is in tree 74d30a3909cd, the tree of task 1431's and task 1508's renders.

### 3f. Where the trims apply (origin/ltx-rt)

`models/tt_dit/pipelines/minimax_h3/policy.py`:
```
120: # 10Eros-Max v1 Turbo without the LoRA, the file `v1t`.
121: EROS_MAX_V1_TURBO = "3b00e4c4ffc1176d81f07b8ff9e317ed82676bf7adbc36359b99a064c6ea0386"

485: #: `MINIMAX_H3_CHROMA_RAMP_TRIM=0` leaves every clip's colour as decoded (the off switch of `CHROMA_RAMP_TRIM`). Any
486: #: other value, or unset, lets `chroma_ramp_trim` pick per job.
487: CHROMA_RAMP_TRIM_ENV = "MINIMAX_H3_CHROMA_RAMP_TRIM"
489-492: (comment) the start-picture jobs whose decoded clip `chroma_ramp.ChromaRampTrim` holds, per transformer
         file (header digest), each `(seconds, width, height, low-res forwards, low-res width, low-res height,
         refine forwards)`, a two-pass job through the learned upscaler. No other length, size or recipe is measured.
493: CHROMA_RAMP_TRIM: Mapping[str, tuple[tuple[int, int, int, int, int, int, int], ...]] = {
494:     EROS_MAX_V1_TURBO: ((10, 1344, 768, 8, 896, 512, 3),),
495: }
499: CHROMA_RAMP_TRIM_GAINS = (0.93, 0.990)
503: CHROMA_PICTURE_REF_ENV = "MINIMAX_H3_CHROMA_PICTURE_REF"
509: CHROMA_PICTURE_REF_GAINS = (0.90, 0.990)

512: def chroma_ramp_trim(env, weights, job_kind, num_latent_frames, width, height, passes) -> bool:
525:     if env.get(CHROMA_RAMP_TRIM_ENV) == "0" or job_kind != "image" or passes is None:
526:         return False
527:     if env.get(LOWRES_UPSCALE_ENV) != "learned":
528:         return False
529:     job = (num_latent_frames, width, height, *passes)
530:     cells = CHROMA_RAMP_TRIM.get(weights, ())
531:     return any((video_latent_num_frames(get_num_frames(s)), *cell) == job for s, *cell in cells)

534: def chroma_picture_ref(env: Mapping[str, str]) -> bool:
537:     return env.get(CHROMA_PICTURE_REF_ENV) != "0"
```
Also policy.py lines 322-332, `sol_ref_job_kind`:
`return "image" if policy_anchors(keyframe_anchors) == ("first",) else "last-frame"` (a first + last picture job
is "last-frame", a text job is "text"). Lines 562-567: `refine_steps(env)` reads `MINIMAX_H3_REFINE_STEPS`.

`models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`:
```
767: def safetensors_header_digest(path: Path) -> str:
768:     with open(path, "rb") as handle:
769:         return hashlib.sha256(handle.read(int.from_bytes(handle.read(8), "little"))).hexdigest()

4225: def _lowres_weights(self) -> str | None:
4227:     return safetensors_header_digest(self.transformer_file) if self.transformer_file is not None else None

4487: def _tile_overlap_weights(self) -> str | None:
4488-4489: """What `VAE_TILE_OVERLAP_32` names this pipeline's weights by. Only a t2va pipeline's own transformer
           file can be listed: an adapter pipeline and the reference weights have no name there."""
4490:     listed = type(self) is MiniMaxH3Pipeline and self.task == "t2va"
4491:     return self._lowres_weights() if listed else None

4536: def _decode_on_frames(self, on_video_frames, reference_kinds, keyframe_anchors, num_latent_frames,
                           latent_height, latent_width, first_pass, start_picture)
4554:     passes = None
4555:     if isinstance(first_pass, tuple):
4556:         forwards, low_height, low_width = first_pass
4557:         passes = (forwards, low_width * ratio, low_height * ratio, refine_steps(os.environ))
4558:     listed = self.vae_output_type == "yuv420" and chroma_ramp_trim(
4559:         os.environ,
4560:         self._tile_overlap_weights(),
4561:         sol_ref_job_kind(reference_kinds, keyframe_anchors),
4562-4565:     num_latent_frames, width, height, passes,
4566:     )
4567:     if not listed:
4568:         return on_video_frames
4569:     with_picture = start_picture is not None and chroma_picture_ref(os.environ)
4570:     picture = np.asarray(start_picture) if with_picture else None
4571:     return ChromaRampTrim(height, on_video_frames, self._log, picture)
```
Call site lines 3331-3340 passes `first_pass if refine is not None else None` (trim only when both passes ran).

`models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_turbo.py`:
- line 95: `class MiniMaxH3TurboPipeline(MiniMaxH3Pipeline):` (the LightX2V adapter pipeline; adapter given by
  `MINIMAX_H3_LORA_PATH`).
- lines 192-194: `_lowres_weights` returns
  `self._lora_digest if self.lora_strength == 1.0 and self.transformer_file is None else None`.

What identifies v1t: the sha256 of the transformer file's safetensors header, `EROS_MAX_V1_TURBO`, and only for
the plain `MiniMaxH3Pipeline` class with task `t2va`.

The trim applies only when ALL hold:
1. output type yuv420;
2. `MINIMAX_H3_CHROMA_RAMP_TRIM` is not `0`;
3. job kind "image" (start picture alone);
4. both passes ran and `MINIMAX_H3_LOWRES_UPSCALE=learned`;
5. the file is v1t by header digest, loaded as the plain pipeline;
6. the job is exactly 10 s, 1344x768, 8 small forwards at 896x512, 3 refine forwards.

Does a v1n + LightX2V load with two-pass keys get the trims? NO. Each of these alone rules it out:
1. line 4490: `type(self) is MiniMaxH3Pipeline` is false for the adapter class, so `weights` is None and
   `CHROMA_RAMP_TRIM.get(None, ())` is empty;
2. v1n's header digest is not the listed `EROS_MAX_V1_TURBO`;
3. the one listed cell is 8 small forwards + 3, not 4 + 3;
4. a first + last picture request (`ex4fl`) is job kind "last-frame", not "image".
Also: task 1508's renders ran on tree 74d30a3909cd, which has no trim code at all.

---------------------------------------------------------------------------------------------------

## 4. eros-adapters files: STRUCTURE only

Folder `/home/smarton/fasth3/private/eros-adapters/` (round 1, task 1442) and `round2/` (task 1508).
All arms in both rounds are on request `ex4fl` (first + last picture), seeds 44/42/43.
The served two-pass (v1t 8+3, request `ex4s`) is NOT among the arms. The arm called `srv` / `S` there is the
served 4-forward `ex4fl` file, not the two-pass.

| file | arms | script | keys |
| --- | --- | --- | --- |
| `headdrop.json` | 9 entries: Lo, L (f4), H (f8); seeds 42/43/44 | `tt-project/t1380/headdrop1380.py rows` | name, export_file, size, frames, read_frames, export{r24,r48}, lossless_file, lossless{r24,r48}, D, D16, sink, ducks, D_lossless, undecided, after8, edge, D48 |
| `round2/headdrop.json` | 13 entries: ML, ML3, 2pL3, 2pLs3 on seeds 44/42/43; L4s seed 43 | same | same |
| `series/hd-s{44,42,43}.jsonl` | srv-ex4fl-10-f4-eu, v1n-ex4fl-10-f49-eu, Lo, L, H | `tt-project/t1422/tpdip1422.py` | name, own{D, D12, dy, edge}, picture{...} |
| `round2/series/hd-s{44,42,43}.jsonl` | ML-ex4fl-10-f4-eu, ML3-ex4fl-10-f3-eu, 2pL3-ex4fl-10-f4r3-2e, 2pLs3-ex4fl-10-f4r3-2e; L4s seed 43 only | same | same |
| `colour.jsonl` (15 lines) | S, 50, Lo, L, H | `tt-project/t1442/colour1442.py PICTURE OUT.jsonl ARM:SEED:CLIP...` on `-raw.mp4` exports | arm, seed, clip, pic_sat, pic_chroma, sat{}, chroma{} at frames 0 2 4 8 24 48 120, fine, step, jump, pic_fine |
| `colour3.jsonl` | L3, Ls3 | same | same |
| `round2/colour.jsonl` (15 lines) | ML, ML3, 2pL3, 2pLs3, L4s | same | same |
| `COLOUR.txt`, `round2/COLOUR.txt` | table of the above | `colourtable1442.py` | text table |

- Head-dip measure in `headdrop.json`: `D` = same head window, frames 1..8 (also D16, D48, sink, ducks).
- Colour measure in `colour.jsonl`: `sat` and `chroma` ratio to the picture (16 px border) at the listed frames.
  So rows for 2pLs3 and 2pL3 exist under keys `D` / `own.D` / `picture.D` and `chroma` / `sat`, request
  `ex4fl`, seeds 44/42/43. Values not printed here.
- Round-2 lossless frames were deleted after the rows were written.
- Not opened: `round2/ROWS-2pLs3.txt`, `round2/ROWS-2pL3.txt`, `round2/TABLE.txt`, `round2/PROPOSAL.txt`.

Task 1508 recipe (structure, from its scripts):
- `tt-project/t1508/run1508.sh` lines 18-22, 67-81: label 2pLs3 = task 1442's label L switches plus
  `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2` and `MINIMAX_H3_LOWRES_UPSCALER` at load; loads the v1n folder + adapter
  via `MINIMAX_H3_LORA_PATH` / `MINIMAX_H3_LORA_STRENGTH`.
- `tt-project/t1508/drive_t1508.py` lines 14-16, 66, 86-93: two-pass request arm `2e`:
  `MINIMAX_H3_LOWRES_STEPS=4`, `MINIMAX_H3_LOWRES_SCALE=2/3`, `MINIMAX_H3_LOWRES_UPSCALE=learned`,
  `MINIMAX_H3_REFINE_STEPS=3`, `MINIMAX_H3_SAMPLER=euler`, `MINIMAX_H3_PROMPT_KEYFRAMES=1`,
  `MINIMAX_H3_PROMPT_REUSE=0`.
- `tt-project/t1508/spec-round2-4.txt` line 7: cells `ex4fl-10-f4r3-2e-s44-w, -s44, -s42, -s43, ex4fl-10-f4-eu-s43`.
- `tt-project/t1508/post1508.sh` line 49.

Caution for the pass rule: the served rows of sections 1-3 are on request `ex4s`; the new arms' rows are on
`ex4fl`. They are not the same request. The same-request baseline in the eros-adapters files is the arm
`srv` / `S` (served 4-forward file on `ex4fl`), in `series/hd-s*.jsonl` and `colour.jsonl`.

---------------------------------------------------------------------------------------------------

## 5. Served two-pass v1t hedgehog clips on disk now (seeds 44/42/43)

All: request `ex4s`, 10 s, 1344x768. No clip was opened; sizes from `ls`.

### Trims OFF

| path | format | bytes (s44 / s42 / s43) | note |
| --- | --- | --- | --- |
| `/home/smarton/fasth3/private/head-dip/t1431/clips/v1t-ex4s-10-f8-2p-s{44,42,43}.mp4` | x264 raw export | 4358174 / 4306796 / 4279893 | job 537, tree 74d30a3909cd; `-over-diff.mp4` beside each (31.6-32.0 MB) |
| `/home/smarton/fasth3/private/erosmax-colour/t1449/clips/v1th-ex4s-10-f8-2p-s{44,42,43}.mp4` | x264 raw export | same sizes | task 1449 re-render, byte-equal |
| `/home/smarton/fasth3/private/fast-vs-full/clips/v1t-ex4s-10-f8-2p-s{44,42,43}-raw.mp4` | task 1422's encode | 5411957 / 5335600 / 5288335 | `-diff.mp4` beside each |
| `/home/smarton/fasth3/private/head-dip/t1431/clips/v1tb-`, `v1tc-` (s44), `v1ts-` (s44, s43) `ex4s-10-f8-2p-s*.mp4` | x264 raw export | 4358174 (s44), 4279893 (s43) | repeat renders |
| `/home/smarton/fasth3/private/erosmax-colour/t1487/device/clips/v1tl-ex4s-10-f8-2o-s44.mp4` | x264 raw export | 4358174 | keys off, newer tree, seed 44 |
| `/home/smarton/fasth3/private/erosmax-colour/t1487/device-p0c/clips/v1tp-as-served.mp4` | mp4 | 4107585 | seed 44 |
| `/home/smarton/fasth3/data/t1494/clips/H{44,42,43}-a0.mp4` | mp4 | 4920533 / 4802442 / 4876070 | as-served side of the CPU pairs |

### Trims ON

| path | format | bytes | note |
| --- | --- | --- | --- |
| `/home/smarton/fasth3/private/erosmax-colour/t1487/device/clips/v1tl-ex4s-10-f8-2p-s44.mp4` | x264 raw export | 4407390 | device render, ramp trim only, seed 44 |
| `/home/smarton/fasth3/private/erosmax-colour/t1487/device-p0c/clips/v1tp-p0c.mp4` | mp4 | 4126798 | device render, both trims, seed 44; also `v1tp-p0c-pinned.mp4`, `v1tp-as-served-pinned.mp4`, `v1tp-p0c-played-pair.mp4` |
| `/home/smarton/fasth3/data/t1494/clips/H{44,42,43}-p0c.mp4` | mp4 | 5065231 / 4961063 / 5036676 | both trims applied on CPU to the as-served export, all three seeds |

A device render with trims on exists for seed 44 only. Seeds 42 and 43 with trims on exist only as CPU-trimmed
clips.

### Lossless yuv420 frames (376233984 bytes each)

Seed 44 only, three files of `v1tl-ex4s-10-f8-2p-s44.yuv`, each with a `.json` record and `setup.jsonl`.
The request keys in all three records are the six of section 1 (no trim key set, so the tree's default applies):

| path | written | tree (`T1482_COMMIT`) | trim code in that tree | record crc32 |
| --- | --- | --- | --- | --- |
| `/home/smarton/fasth3/data/t1482/out/v1tl-fa1194d1e2ca/` | Dec 8 08:42 | fa1194d1e2ca | neither commit: as served | ba839d36 |
| `/home/smarton/fasth3/data/t1482/out/v1tl-7e2d14559ea1/` | Dec 8 14:04 | 7e2d14559ea1 | ramp trim only (has 15bb9b9ec960, lacks e1004b93bcb6) | 9cdd405f |
| `/home/smarton/fasth3/data/t1482/out/v1tl/` | Dec 8 15:42 | 3d4f3384d7bf | both trims (has both commits) | 834fa7c8 |

The three crc32 differ, which fits off / ramp only / both. The trim state is inferred from the tree and the
unset keys; the frames were not read.

Not left:
- `/home/smarton/fasth3/data/t1431/out/v1t/`: only `.json`, `.aud.npy`, `.small.npy`.
- `/home/smarton/fasth3/data/t1449/out/v1th/`: `.json`, `.aud.npy`, `.lat.npy` (28256384), `.small.npy`,
  `.up.npy` (27869312) for seeds 44/42/43; no yuv.
- `/home/smarton/fasth3/data/t1487`: gone.
- `/home/smarton/fasth3/data/t1519/out/v1tp`: only `setup.jsonl`.
- Lossless frames of the served arm on seeds 42 and 43: none.
- `/home/smarton/fasth3/data/t1422/out/bs/bs-ex4s-10-f8-2p-s{44,42,43}.yuv` exist, but that is arm bs (a
  different load key, SDPA hifi2), not the served recipe.
