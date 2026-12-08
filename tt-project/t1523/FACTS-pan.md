# FACTS-pan: what is on disk for a moving-camera job of arms S and L (task 1523)

Read-only research on blx04, 2026-12-08. Nothing was rendered, scored or changed. Paths are absolute.
`TT` = /home/smarton/fasth3/tt-metal/tt-project.

## 0. Short answers

- The tool is `TT/t990/bgstab.py`. It prints `swim_mean`, `ratio_mean`, `ratio_own`, `cam_px`, `static_frac`.
  It does NOT print `kept_min` or `movement`. `kept_min` comes from /home/smarton/chat-run/bgkept.py;
  "movement" is PROPOSAL.txt's word for bgstab's `swim_mean`.
- The sheet's own slow pan is case **cam1**: a text request, seeds 0, 2, 4, 6 s (158 frames) on the sheet.
- A second pan already measured with this tool is task 1460's **ex2** (beach bar, first+last pictures,
  seeds 44, 42, 43, 10 s). S's clips of it are on disk; no 4-forward L clip of it exists.
- No 49/50-forward ErosMax clip of any pan scene exists on the current tree (74d30a3909cd). Old-tree
  v1n 50-step clips of cam1 exist (Nov 29). v1t has only 4-forward clips.
- The pair video, the difference video, the raw export, bgstab, the pulse and VBench are scene-free.
  The flicker windows, crops, crisp bands, head dip, rule1508.py and the S / 49-forward reference clips
  are tied to the hedgehog (ex4).
- The four render drivers of tasks 1442, 1460 and 1508 do not accept `cam1`. t1508's accepts
  ex4, ex1, ex6, mo; t1460's adds ex2 and fa.

## 1. The background-stability tool, its sheet, and the pan scene

### 1.1 The TOOL file (one line)

/home/smarton/fasth3/private/background-stability/TOOL:

```
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python /home/smarton/fasth3/tt-metal/tt-project/t990/bgstab.py <dense clip folder> <arm clip folder> --out <rows.jsonl> --viz <picture folder> [--dense-glob 'dense_s*.mp4' --arm-glob 'sol_s*.mp4' --cell <name>]
```

It adds: clips pair by the seed in their names (`s<N>`); or `--pairs <file of lines: label dense.mp4 arm.mp4>`;
or `--one <clip.mp4>`. About 20 s for a 6 s pair, 40 s for a 10 s pair.

### 1.2 TT/t990/bgstab.py (298 lines; task 990, user msg 1532)

- Docstring lines 1-45: usage (lines 5-7), the measure, and "Run on blx04 only as `fasth3-cpu python bgstab.py ...`".
- Input: two mp4 clips of the same seed, read with cv2, scaled to 1344 wide. Different frame sizes give an invalid row.
- Constants: W=1344, STRIDES=(12, 4), SMOOTH 32 (env BGSTAB_SMOOTH), RANSAC 3 px.
- Measure: the camera move between frames is fitted and removed; what is left on the still background is "swim".
- `stats()` (about lines 149-166), per side: `swim_mean`, `swim_p95`, `warp_err`, `cam_px`, `mask_frac`,
  `scored_frac`, `pairs`, `frames`, `no_fit`, `stride`, `series`, `static_frac`. The arm also gets
  `own` {swim_mean, swim_p95, cam_px} and `mask_iou`.
- Row level: `label`, `cell`, `dense_clip`, `arm_clip`, `valid`, `crop`,
  `ratio_mean` = arm swim in dense's mask / dense swim, `ratio_own` = arm swim in its own mask / dense swim.
- `seed_of()` (about line 206): regex `(?<![a-z0-9])s(\d+)(?![0-9])`.
- `main()` (about lines 219-298): args `dense_dir`, `arm_dir`, `--dense-glob`, `--arm-glob`, `--pairs`, `--one`,
  `--out`, `--viz`, `--cell`. Each row is printed as one JSON line and appended to `--out`. Labels already in
  `--out` are skipped.

### 1.3 Which number means "swims"

Sheet rule (index.html, section "5. The measure", line 615):

- A pair counts only when both cameras move at least 0.5 px a frame and are within 3x of each other.
- A pair is outside when `ratio_own - 1` is over twice dense's seed-to-seed SD/mean (about 0.3 to 0.5),
  or the arm keeps under 0.7 of dense's `static_frac` (when dense has 0.15 or more).
- A cell that is outside swims and does not land.

Stricter lines of task 1460, /home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt lines 172-188
("MOVING-CAMERA BACKGROUND"): BG-S (`ratio_mean`) <= 1.10 and BG-own (`ratio_own`) <= 1.10 at each seed,
narrow miss up to 1.20, with S's clip on the dense side, on raw exports.

### 1.4 `kept_min` and `movement`

- `kept_min`: /home/smarton/chat-run/bgkept.py (`bgkept.py CLIP...`), rule R5. The top 45 % band of frame 0 is
  fitted (zoom 1.0-2.2 plus shift) to the frames at 25, 50, 75 and 100 % of the clip.
  Output e.g. `{'clip': ..., 'frames': 243, 'kept_25': 0.982, 'kept_50': 0.773, 'kept_75': 0.784, 'kept_100': 0.754, 'kept_min': 0.754}`.
  R5 in rule1508.py: arm `kept_min` >= S's - 0.05.
- "movement": /home/smarton/fasth3/private/eros-adapters/round2/PROPOSAL.txt line 70
  ("movement against the 49-forward dense clip 0.059") = bgstab `swim_mean`. BGSTAB.txt columns are swim50 / swimArm.

### 1.5 The sheet

/home/smarton/fasth3/private/background-stability/index.html, title "Background stability: each low-res and Sol
default against dense on the same seeds".

| line | section |
| --- | --- |
| 9 | 1. The clip you named: case 4, start frame |
| 38 | 2. Pass or fail |
| 53 | 3. Every cell |
| 70 | 4. The pairs of each cell |
| 590 | base-h3-reference: full-quality H3 (50 steps) |
| 594 | Added row: ErosMax stream chains (task 1280; ex4 hedgehog and ex2) |
| 615 | 5. The measure (holds the Tool line and the rule) |
| 616 | 6. What the code does |

Scenes held: sulphur fixtures ex1 to ex6 (ex4 = hedgehog), fox text clips, camera cases cam1 (pan) and
cam2 (tracking shot), base-H3 clips, task 1280's stream chains (ex4, ex2).

cam1 rows: group `t990-cam-t2v-6s` at lines 285-287 and 296-298 (s0cam1, s2cam1, s4cam1), also 408/410, 422/424,
537 on; base clips at line 592 (full_cam1_s0, full_cam1_s2).

15 cells: sol-mystic-i2v-8, sol-mystic-r2v-8, sol-eros-10s, sol-hf-text, sol-hf-image-6s, sol-lx-text,
sol-lx-image-d1, sol-lx-ref, lowres-v1t-10s-4, stepcache-h3-6s-text, sol-eros-6s, lowres-b7-6s-4, lowres-hf-6s-8,
lowres-hf-10s-8, lowres-v1t-10s-4-first3.

### 1.6 Candidate A: cam1, the sheet's slow pan (text request)

- Defined in TT/t990/cases-cam.json (32 lines, list of {ex, seed, video_prompt}); cam1 at seeds 0, 2, 4
  (lines 3-5, 13-15, 23-25); cam2 at seeds 1, 3, 5.
- Prompt, exact:

  > A slow, steady camera pan from left to right along a quiet old-town street at midday. Stone facades, painted shop signs with clear lettering, a red postbox, wrought-iron balconies and parked bicycles slide across the frame as the camera keeps panning at an even speed. A young woman in a yellow raincoat stands still by a doorway, reading a paper map. Nothing else moves. Soft street ambience and a distant church bell.

- On the sheet: text request, 6 s = 158 frames, 1344x768 (TT/t990/drive_t990.py line 148;
  FRAMES = {4: 107, 6: 158, 10: 243, 15: 362}).
- Origin: TT/t940/drive_t940.py lines 56-63. Same prompt in TT/t1006/cases-cam.json, TT/t1018/cases-cam.json
  (seeds 0, 2, 4) and TT/t1020/cases.json, TT/t1022/cases.json, TT/t1029/cases.json (20 camera prompts, seed N =
  prompt N; index 0 = cam1; other pans at seeds 4, 8, 12, 16).
- Start-picture variants: /home/smarton/fasth3/data/t932/cases-cam/cases.json (cam1_s{0,2,4}.png),
  /home/smarton/fasth3/data/t1013/cases/ (cam1_s0, s2, s4, s15, s17 .png), /home/smarton/fasth3/data/t979/fixtures-cam/.
- Not accepted by any t1442 / t1460 / t1508 driver: a `cam1` case would need a cases.json entry and a change to
  the token regex (see 3.7).

### 1.7 Candidate B: ex2 beach-bar pan of task 1460 (first+last pictures)

- TT/t1460/NOTES.md lines 4-11: "Moving-camera background row (pan scene ex2, first+last, 10 s 1344x768, seeds 44 42 43;
  blx04 jobs 709 and 715)".
- Case file /home/smarton/fasth3/data/t1460/cases.json, key `ex2` (prompt sha256 9add9ef7..., 1352 chars, "from task
  1431 cases.json (beach-bar pan)"). Prompt begins: "A vibrant, high-quality 3D animated cinematic shot set inside a
  sun-drenched, open-air tropical beach bar. The camera frames a steady medium shot of the young, athletic man ...".
- Pictures: /home/smarton/fasth3/data/t1460/frames/ex2-first.png (885371 bytes) and ex2-last.png (1793205 bytes;
  frame 242 of task 1431's dense start-picture clip v1td-ex2s-10-f8-lc-s44.mp4).
- Arms already rendered: S (label srv, token `ex2fl-10-f4-eu`), R (`ex2fl-10-f3-eu`), L3 (label L, `ex2fl-10-f3-eu`).
  **No L 4-forward clip and no v1n 49-forward clip of ex2.**
- Kept clips (h264, 1344x768, 243 frames):
  /home/smarton/fasth3/private/fast-vs-full/headturn/pan/clips/{srv-ex2fl-10-f4-eu,srv-ex2fl-10-f3-eu,L-ex2fl-10-f3-eu}-s{44,42,43}-raw.mp4
- Records (lossless frames deleted): /home/smarton/fasth3/data/t1460/out/srv/srv-ex2fl-10-f4-eu-s<seed>.json and
  /home/smarton/fasth3/data/t1460/out/L/L-ex2fl-10-f3-eu-s<seed>.json. Kind first+last, 243 frames. They carry
  `noise_sha256` (S and L3 share the same video noise at seed 44: 66c38c4a...), `prompt_sha256`, `request_env`
  (MINIMAX_H3_PROMPT_KEYFRAMES=1, MINIMAX_H3_LOWRES_STEPS=0, MINIMAX_H3_SAMPLER=euler, MINIMAX_H3_PROMPT_REUSE=0).
- Rows: /home/smarton/fasth3/private/fast-vs-full/headturn/pan/ROWS-pan.txt. R holds. L3 misses at all three seeds
  (BG-S 1.226 / 1.566 / 2.115). S camera 1.29 / 0.85 / 1.14 px a frame, S static share 0.345 / 0.337 / 0.313,
  S warm clip 10.08 s.
- Job files: TT/t1460/spec-panL.txt (TIMEOUT=600, CONFIG=t1460-L,
  `CMD=bash .../t1460/runL1460.sh L 570 ex2fl-10-f3-eu-s44 ex2fl-10-f3-eu-s42,ex2fl-10-f3-eu-s43`), spec-panS.txt,
  plan-panL.txt, plan-panS.txt, opt-panL.txt, opt-panS.txt, seqP1460.sh, postP1460.sh, panrows1460.py.
- TT/t1460/drive_t1460L.py line 204 accepts `ex2fl-10-f4-eu-s<seed>` as it is (forwards 2, 3, 4, 5, 6, 8, 12, 49).

### 1.8 Candidate C: "mo", the tracking shot (text request)

- In /home/smarton/fasth3/data/t1442/cases.json and /home/smarton/fasth3/data/t1460/cases.json (from task 1427;
  TT/t1022 prompt "track3", seed 9). Prompt:

  > A smooth sideways tracking shot: the camera travels alongside a man in a brown leather jacket as he walks at an even pace along a row of shopfronts on a quiet high street. Window displays with mannequins, a bakery with a painted sign, a red telephone box, a barber's pole and stone doorways glide past behind him while the camera keeps moving with him. Morning light, footsteps on pavement, a shop bell ringing.

- TT/t1508/drive_t1508.py line 163 accepts token `mot-10-f4-eu-s<seed>`; line 177: shape `t` = a text job, no picture.
- This is the "motion scene (job 3)" of task 1442's rule: /home/smarton/fasth3/private/eros-adapters/RULE.txt line 30
  ("The motion scene (job 3) runs only for an arm that holds R1-R7 on this still scene"). TT/t1442/NOTES.md
  line 113 (job 3) and line 404 ("`motion` unrunnable by the spec's own condition ... L misses R3"). Never rendered for L.
- Motion text clips of other arms: /home/smarton/fasth3/private/fast-vs-full/clips/{srv,bs}-mot-10-f8-2p-s{42,43,44}-{raw,diff}.mp4
  (8 forwards two-pass, not the 4-forward S).

### 1.9 What the coordinator asked for

TT/harness/memory/decision-decisions-of-the-coordinator-at-07-58-pst-12-08-.md: "L (4 forwards, one pass) goes to
sulphur as the candidate to replace S, served only after sulphur's own proof and a look at three seeds of a
moving-camera scene." It names no scene.

## 2. Dense reference clips of a pan scene (listing only)

ErosMax 50-step file v1n, 50 steps, step cache off, cam1:

| path | request | frames | seeds | note |
| --- | --- | --- | --- | --- |
| /home/smarton/fasth3/data/t932/e2e/df9398148_f243/t2v_cam1_s{0,2,4}_off.mp4 | text | 243 | 0, 2, 4 | arm.json: H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1n.safetensors, 50 blocks; Nov 29; old tree df9398148; serving-style export about 8.4 Mb/s |
| /home/smarton/fasth3/data/t1013/e2e/t/t2v_cam1_s{0,15,17}_off.mp4 | text | 243 | 0, 15, 17 | tree b8512e320 |
| /home/smarton/fasth3/data/t1013/e2e/b/i2v_cam1_s{0,2,4,15,17}_off.mp4 | start picture | 243 | 0, 2, 4, 15, 17 | |
| /home/smarton/fasth3/data/t932/e2e/d67148c10_f158/ | text | 158 | | 6 s |
| /home/smarton/fasth3/data/t932/e2e/4625c3e96_f158/ | start picture | 158 | | 6 s |

ErosMax low-step file v1t:

- /home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s{0..19}.mp4: 4 forwards with DENSE attention,
  1344x768, 243 frames, text. Seed 0 = cam1; seeds 4, 8, 12, 16 = other pans. "dense" here means the attention
  setting, not a 49/50-forward clip.
- /home/smarton/fasth3/data/t1022/T-as-dense/dense_s*.mp4 are links to arm T of task 1020, not dense clips.

Other files:

- Base H3: /home/smarton/fasth3/data/t990/out/base-t2v-6s-49/full_cam1_s{0,2}.mp4 (6 s);
  /home/smarton/fasth3/data/t927/out_cam10_f243/t2v_cam1_s{0,2,...,18}_off.mp4 (243 frames).
- HyperFlow: /home/smarton/fasth3/data/t990/out/hf-t2v-6s-8/.
- Mystic Full v1nm: /home/smarton/fasth3/data/t940/out/f243cam/t2v_cam1_s{0,2,4}_off.mp4.

49-forward v1n raw exports on the current tree exist only for the still scenes:
/home/smarton/fasth3/private/fast-vs-full/clips/v1n-ex4fl-10-f49-eu-s{42,43,44}-raw.mp4 and v1n-ex6fl-10-f49-eu-s44-raw.mp4.
None for ex2, mo or cam1.

ex2 start-picture clips of other files: /home/smarton/fasth3/private/head-dip/t1431/clips/{v1td,mys}-ex2s-10-f8-{2p,2k,lc,eu}-s{42,43,44}.mp4.

Consequence: with no current-tree dense clip, the precedent is task 1460's: S's clip on the dense side.

## 3. How task 1508 made pairs, difference videos and the table

Script: TT/t1508/post1508.sh (181 lines). `post1508.sh <arm> [<arm> ...]`. Run by TT/t1508/postall1508.sh
(`ttp detach postall1508`; `bash post1508.sh ML3 2pL3`, waits for round2.done, then `post1508.sh 2pLs3 L4s`).

### 3.1 Constants (lines 20-36)

```
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1442; H=$T/t1508
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$T/harness/bin/fasth3-cpu
DD=/home/smarton/fasth3/data/t1508
R1=/home/smarton/fasth3/private/eros-adapters
R=/home/smarton/fasth3/private/eros-adapters/round2
R22=/home/smarton/fasth3/private/fast-vs-full
FR=/home/smarton/fasth3/data/t1442/frames
M5=$T/t1345/measure1345.py; M4=$T/t1334/measure1334.py; LOOK=$T/t1422/look1422.py
HD=$T/t1380/headdrop1380.py; TPD=$T/t1422/tpdip1422.py; BGS=$T/t990/bgstab.py
PULSE=/home/smarton/fasth3/private/pulse/adapters/pulse1432.py.used
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg
SC=/home/smarton/fasth3/private/sharp-chili
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
BOX=100,330,320,240
YUVSIZE=$((243 * 1344 * 768 * 3 / 2))
DIFF='format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\,255):g=min(val*8\,255):b=min(val*8\,255),format=yuv420p'
X264="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
```

Line 39: `exec 9>> "$R/log/post.lock"; flock 9` (one post run at a time). Line 42: `first=$FR/ex4-first.png; last=$FR/ex4-last.png`.

### 3.2 Raw export of a rendered clip (lines 92-104)

- The render driver writes, in /home/smarton/fasth3/data/t1508/out/<label>/: `<name>.yuv` (lossless, 243 frames of
  1344x768 yuv420p, 376,233,984 bytes), `<name>.aud.npy`, `<name>.json` (start-noise sha256, sigmas, time per step,
  sections), plus renders.jsonl, setup.jsonl, progress.jsonl. TT/t1508/drive_t1508.py line 251
  (`vae_output_type="yuv420"`), line 475 (`frames.tofile(ROOT / f"{name}.yuv")`), lines 484-486; TT/t1508/NOTES.md line 83.
- Name = `<label>-<token>`; token = `<case><shape>-10-f<forwards>[r<full>]-<eu|2e>-s<seed>[-w]`.
- TT/t1508/run1508.sh line 90 passes `T1508_ROOT=$O T1508_LABEL=$LABEL T1508_CASES=$R/cases.json T1508_FRAMES=$R/frames T1508_PLAN=$PLAN T1508_OPT=$OPT`,
  with R = /home/smarton/fasth3/data/t1442. Tree: SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0 (line 27).
- Checks: the .json has no `"error"`, the .yuv size equals YUVSIZE.
- Export, line 101:

  ```
  "$CPU" "$PY" -I "$M5" export "$ln" "$first" "$R/clips" --arms raw
  ```

  gives `$R/clips/<name>-raw.mp4`. Inside TT/t1345/measure1345.py (W, H, FPS = 1344, 768, 24; X264 at line 23;
  `encode()` lines 108-115):

  ```
  ffmpeg -y -loglevel error -threads 4 -f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i - <X264> -an <out>
  ```

  `cmd_export` (line 118): `export YUV PICTURE OUTDIR [--arms raw,as8,as16] [--sharp] [--no-tone]`. PICTURE must be a
  1344x768 picture and is opened even with `--arms raw`, so a text scene still needs some 1344x768 picture as the argument.
- Line 119: the lossless .yuv is deleted once all rows are written.

### 3.3 (b) Difference video (line 106)

```
"$CPU" ffmpeg -v error -y -threads 4 -i "$CL" -vf "$DIFF" $X264 -an "$DD/tmp/$N-diff.mp4"
```

then moved to `$R/clips/<name>-diff.mp4`. It is frame minus the previous frame, absolute per channel, x8.

### 3.4 (a) Labelled pair video (pairvid, lines 74-83; call at line 157)

A 2x2 sheet, 1280x732: colour clips on top, their difference videos below; left = S, right = the arm.

```
tile="scale=640:366,format=yuv420p"
box="fontfile=$FONT:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4:x=8:y=8"
"$CPU" ffmpeg -v error -y -threads 4 -i "$3" -i "$4" -i "$6" -i "$7" -filter_complex \
  "[0:v]$tile,drawtext=$box:text='$2'[lt];[1:v]tpad=start=1:start_mode=clone,$tile,drawtext=$box:text='frame difference x8 of $2'[ld];[2:v]$tile,drawtext=$box:text='$5'[rt];[3:v]tpad=start=1:start_mode=clone,$tile,drawtext=$box:text='frame difference x8 of $5'[rd];[lt][rt]hstack=inputs=2[top];[ld][rd]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]" \
  -map "[v]" -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params mbtree=0 -r 24 -movflags +faststart "$tmp"
```

Arguments: `<out> <left title> <left raw> <left diff> <right title> <right raw> <right diff>`. Call:

```
pairvid "$R/pairs/$A-s$s.mp4" "S served low-step file (4 forwards)" "$R22/clips/$S-raw.mp4" "$R22/clips/$S-diff.mp4" "$A $FW" "$CL" "$DF"
```

Task 1460's plainer side video (TT/t1460/postP1460.sh line 47, no labels, 2688 px wide):

```
"$CPU" ffmpeg -v error -y -i "$dense" -i "$armc" -filter_complex "[0:v][1:v]hstack=inputs=2[v]" -map "[v]" -c:v libx264 -preset veryfast -crf 17 -x264-params mbtree=0 -pix_fmt yuv420p "$o"
```

### 3.5 (c) Table rows

Per clip (lines 109-136):

| measure | line | command | output |
| --- | --- | --- | --- |
| t1334 rows | 109 | `"$CPU" "$PY" -I "$M4" rows "$R" "$first" "$last" "$CL"` | `$R/rows.jsonl` |
| head dip | 111-113 | `tpdip1422.py "$first" "$ln"`; `headdrop1380.py rows "$R/headdrop.json" "$N=$CL,$ln"` | `series/hd-s<seed>.jsonl`, `headdrop.json` |
| colour | 115 | `"$CPU" "$PY" -I -B "$D/colour1442.py" "$first" "$R/colour.jsonl" "$A:$s:$CL"` | `colour.jsonl` |
| flicker | 130 | `env T1442=1 "$CPU" "$PY" -I /home/smarton/chat-run/first.py "$CL"` | `first/<name>-raw.txt` |
| luma, detail | 131 | `env BOX=100,330,320,240 MARGIN=16 "$CPU" "$PY" -I /home/smarton/chat-run/perframe.py "$PIC" "$CL"` | `pf-fur/<name>-raw.txt` |
| bg kept | 132 | `"$CPU" "$PY" -I /home/smarton/chat-run/bgkept.py "$CL"` (last line kept) | `bgkept/<name>-raw.json` |
| crisp band c | 136 | `env OMP_NUM_THREADS=4 "$CPU" "$PY" -I /home/smarton/fasth3/private/sharp-chili/crisp.py "$PIC" "$R/crisp.jsonl" <name>=<clip> ...` | `crisp.jsonl` |

Per seed, same noise (lines 139-162):

- Pulse (lines 143-148): list file lines `name|title|forwards|clip`, then

  ```
  "$CPU" "$PY" -I -B "$PULSE" group "$P-rows.jsonl.tmp" "$P-list.txt"
  "$PY" -I -B "$PULSE" table "$P-rows.jsonl" > "$P-table.txt"
  ```

  The group holds S, the 49-forward clip, the sibling arm and the arm; one still mask over the group.
- Crops (lines 150-153): windows `sign:1150,300,192,192:8,24,120 leaves:0,270,192,192:8,24,120 fur:100,330,320,240:8,24,120 eyes:310,395,140,70:8,24,120`,

  ```
  env CROP_FRAMES=8,24,120 BOX=<window> ZOOM=2 "$CPU" "$PY" -I "$M5" crops "$first" <out.jpg> "<title>=<clip>" ...
  ```

- Mean of the difference videos (line 154): `"$CPU" "$PY" -I "$LOOK" mean <out.jpg> 25 240 <diff clips>`.
- Background row (lines 156, 161-162): pairs line `"$A-s$s $R22/clips/$F-raw.mp4 $CL"` (dense = v1n 49-forward clip), then

  ```
  "$CPU" "$PY" -I "$BGS" --pairs "$R/bgstab/pairs.txt" --out "$R/bgstab/rows.jsonl"
  ```

Tables (lines 163-172):

- `"$PY" -I -B "$H/rule1508.py" rows "$A"` gives ROWS-<arm>.txt.
- `"$PY" -I -B "$D/bgtable1442.py" <all bgstab rows>` gives BGSTAB.txt (a pair with either `cam_px` under 0.5 is
  marked "still camera").
- `"$PY" -I -B "$H/times1508.py"` gives TIMES.txt.
- `"$PY" -I -B "$H/rule1508.py" table` gives TABLE.txt.
- Lines 177-179: FILES.txt, sha256 and size of every file through `"$CPU" sha256sum`.

TT/t1508/rule1508.py:

- Env R1508 (results folder), OUT1508. SEEDS = (44, 42, 43); ARMS dict with tokens `ex4fl-10-...` (about lines 25-30).
- Inputs per clip (about lines 123-160): `pf-fur/<n>-raw.txt` (luma at frames 0/8/24/120, detail at 8/24/120),
  `first/<n>-raw.txt` (regex `static text ([\d.]+) leaves ([\d.]+)`), `bgkept/<n>-raw.json` (`kept_min`),
  crisp rows, pulse rows, head-dip rows. Looked up in R, then R1, then R22.
- Rule lines (about 164-182): R1 flicker arm <= 0.70 x S; R2 pulse arm <= 0.60 x S; R3 eyes/quills/fur arm >= 0.97 x S
  at frames 8/24/120; R4 luma |arm| <= |S| + 1.0; R5 `kept_min` arm >= S - 0.05; R6 head dip not deeper than S.
- Table header (line 309): sign fl, leaves fl, pulse/S, eyes f120, fur f120, luma f120, kept_min, lines missed.

Task 1460's pan table: TT/t1460/panrows1460.py `<results folder>` gives ROWS-pan.txt and rows-pan.json.
Hard-wired: ARM = {"S": ("srv","f4-eu"), "R": ("srv","f3-eu"), "L3": ("L","f3-eu")}, SEEDS (44, 42, 43),
LINE 1.10, NARROW 1.20, OUT=/home/smarton/fasth3/data/t1460/out.

### 3.6 Hedgehog-wired and scene-free

Tied to the hedgehog (ex4):

- `first=ex4-first.png`, `last=ex4-last.png`, `PIC=chili/ex4-first.jpg`.
- BOX fur window; crop windows sign, leaves, fur, eyes.
- first.py's windows (text 1150,300,192; leaves 0,270,192).
- crisp.py eyes and quills bands; head-dip tools tpdip1422.py and headdrop1380.py; colour1442.py against `$first`.
- The reference clips `srv-ex4fl-10-f4-eu-s<seed>` and `v1n-ex4fl-10-f49-eu-s<seed>` in fast-vs-full/clips.
- cfg() tokens `ex4fl-10-...`; rule1508.py's ARMS tokens and SEEDS.

Scene-free:

- The raw export (needs any 1344x768 picture as its second argument).
- DIFF filter and the difference video.
- pairvid (titles and clip paths are arguments).
- Pulse group (builds its own still mask; on a pan the still mask may be small).
- bgstab `--pairs`.
- bgkept.py (assumes the background is the top 45 % band).
- look1422.py mean of difference videos.
- VBench through fasth3-score.

Needs a start picture: perframe.py (luma, detail), dark.py, method.py, colour1442.py. ex2 has one; the text scenes
cam1 and mo do not.

### 3.7 Driver token regexes

| file | line | cases accepted |
| --- | --- | --- |
| TT/t1442/drive_t1442.py | 153 | ex4, ex1, ex6, mo |
| TT/t1508/drive_t1508.py | 163 | ex4, ex1, ex6, mo |
| TT/t1460/drive_t1460.py | 210 | ex4, ex1, ex6, ex2, mo, fa (forwards 1 to 49) |
| TT/t1460/drive_t1460L.py | 204 | ex4, ex1, ex6, ex2, mo, fa (forwards 2 to 49) |

All four: shapes `s|fl|t`, lengths `4|6|10`, shape `t` = text job with no picture. Case files:
/home/smarton/fasth3/data/t1442/cases.json has ex4, ex6, mo; /home/smarton/fasth3/data/t1460/cases.json has ex4, ex6,
mo, fa, ex2. All run scripts use tree 74d30a3909cd (run1460.sh line 23, runL1460.sh line 16, run1508.sh line 27).
TT/t1460/runL1460.sh: T1460_CASES=$RO/cases.json, T1460_FRAMES=$RO/frames, adapter
/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors.

### 3.8 Hedgehog results on disk (for comparison)

- /home/smarton/fasth3/private/eros-adapters/round2/BGSTAB.txt: every pair "still camera (outside the sheet's rule)".
  Means of swimArm: S 0.0914, L 0.0741, 2pLs3 0.0476, dense 0.0588. ratio_own: S 1.611, L 1.297, 2pLs3 0.847.
- /home/smarton/fasth3/private/eros-adapters/round2/bgstab/pairs.txt; round2/bgkept/<clip>-raw.json.
- /home/smarton/fasth3/private/eros-adapters/VERDICT.txt lines 1-22: L's rule rows; L misses R3 eyes f120 only (1.30 against 1.34).

## 4. The "model accuracy method" (user msg 2382)

File: TT/harness/memory/preference-model-accuracy-method-standing-user-msg-2382-01--2.md (TT/harness/MEMORY.md line 71).

1. Flicker by frame differences: a still-camera clip first (hedgehog ex4, seed 44, 10 s, 1344x768), then a
   slow-camera clip. Difference video = frame minus previous, absolute per channel, x8. Static regions (sign
   1150,300,192; leaves 0,270,192): mean change in grey levels (first.py).
2. Each difference video directly below its colour video, one encode for every clip, with render date, box and
   release on each.
3. First frames against the start picture: sharpness of frames 0-24 as a share of the picture's; luma fit at frames
   0, 8, 24, 120 on still pixels; gain and offset; highlights and shadows; mean luma curve (dark.py).
4. One request four ways from one start noise: tt-metal main, our branch with all optimizations off, our branch as
   served, the authors' code on CPU. Name every speed default.
5. Files and setup against the published ones: sha256, step grid, shifts, adapter strength, sampler.
6. A number is quoted only after difference videos and crops show the same. No clip from before a known fix on a page.

What tasks 1442 and 1508 say they covered for L and 2pLs3:

- /home/smarton/fasth3/private/eros-adapters/round2/PROPOSAL.txt lines 104-107: "'Model accuracy method' parts 1-3, 5
  and 6. Part 4's tt-metal main and CPU arms are out of this task's scope." Same in TT/t1508/NOTES.md line 32.
- PROPOSAL.txt: table lines 30-43, BACKGROUND line 70, MODEL CARDS lines 84-102 (part 5), VBENCH lines 109-121,
  FILES lines 134-145.
- /home/smarton/fasth3/private/eros-adapters/VERDICT.txt (task 1442) has rule rows for L, Lo, H and no METHOD section;
  /home/smarton/fasth3/private/eros-adapters/method/ holds method.py outputs for H, L, Lo (figures for parts 1 and 3).

Gaps for both arms:

- Part 1's slow-camera clip was never rendered (hedgehog only; task 1442's job 3 did not run).
- Part 4 was not done.
- Part 2's "render date, box and release" label is not in pairvid's titles.

## 5. CPU and scoring rules on blx04

### 5.1 fasth3-cpu

TT/harness/bin/fasth3-cpu: "Rule (coordinator, 06:20 PST 11-27, after user msg 1108): one process at a time per task,
at most 4 threads, nice 19, CPUs 16-23. Scoring (VBench) goes through fasth3-score instead."

- Usage: `fasth3-cpu <command> [args...]`.
- Env: FASTH3_CPU_THREADS, FASTH3_CPU_THREAD_CAP (5 to 12), FASTH3_CPU_LIST (inside 16-31,48-63).
- Sets OMP / MKL / OPENBLAS / NUMEXPR thread counts, then
  `exec 8>> state/fasth3-score/cpu.t${TTP_TASK_ID:-none}; flock 8; exec nice -n 19 taskset -c "$L" "$@"`.

How post1508.sh obeys it: every ffmpeg, python measure and sha256sum is prefixed with `"$CPU"` (lines 66, 71, 79,
101, 106, 109, 111, 113, 115, 136, 146, 152, 154, 162, 178), ffmpeg runs with `-threads 4`, the script holds its own
lock (line 39), and steps run one after another. Header line 17: "Every CPU step runs through fasth3-cpu, one at a
time. No scoring, no device." The small table scripts (rule1508.py, bgtable1442.py, times1508.py, pulse table) run
without the wrapper.

### 5.2 fasth3-score

TT/t1508/score1508.sh (27 lines):

- List file `$R/vb/list.txt`, one line per job: `<clip.mp4> <tag> <dims> <log file>`.
  - Line 17: `$c $n subject_consistency,background_consistency,imaging_quality $R/vb/$n.fast.log`
  - Line 21 (two-pass arms only): `$c $n motion_smoothness $R/vb/$n.ms.log`
- Line 13: `exec 9> $R/vb/lock; flock 9`.
- Line 25: `$P/harness/bin/fasth3-score --bean --list $R/vb/list.txt`
- Started as (line 7): `ttp detach score1508 --idle-ok "waits on the scoring host" -- bash tt-project/t1508/score1508.sh`
- Each log gets one `VB {json}` line. A rerun scores only what is new. S's and the 49-forward clips' rows are task
  1422's, in /home/smarton/fasth3/private/fast-vs-full/vb.

TT/t1442/score1442.sh is the same with `fasth3-score --list`. TT/harness/bin/fasth3-score: Beanfield host first
(user msg 3897), else exabox Slurm, else exit 75 with a JSON line; nothing runs on blx04 without
`--blx04 "<reason>"` named by a coordinator spec; `-` or no dims = the five dims of vb444.py. score1508.sh line 3
says exabox's lane is withdrawn, so `--bean` only.

## 6. Open points for the job plan

- Which scene: cam1 (the sheet's slow pan, text, seeds 0/2/4) needs a new case entry and a driver regex change;
  ex2 (seeds 44/42/43) runs on TT/t1460/drive_t1460L.py as it is and S's clips are already exported.
- For ex2, only L at 4 forwards is missing (`ex2fl-10-f4-eu-s{44,42,43}` under label L). S need not be rendered
  again unless the tree or keys changed.
- No current-tree dense clip: use S on the dense side (task 1460's way), or render a 49-forward v1n clip
  (about 49/4 of L's render time a seed; the 600 s job limit applies).
- Text scenes have no start picture: the luma and sharpness rows against the start picture cannot be made;
  measure1345.py export still needs a 1344x768 picture argument.
- bgkept.py and first.py's windows assume a still camera and the hedgehog's layout; on a pan only bgstab, the pulse,
  the difference videos and VBench carry over unchanged.
