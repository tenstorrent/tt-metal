# t1124 notes (HyperFlow at 8 forwards against the authors' code)

Read first: the task spec's updates (00:25, 00:50 PST 12-02 and urgent message id 2375). Times PST.

## Where things are
- Scripts (tracked, on fasth3-opt through tp-commit): `tt-project/t1124/` (ref1124.py, refrun.sh, twins1124.sh,
  chain1124.sh, run1124.sh, drive_t1124.py, sheet1124.py, crops1124.py, look1124.py).
- Data: `/home/smarton/fasth3/data/t1124/` (ref-r3, ref-r1, ref-ex4-lx, ref-ex4-hf, out/<label>/ for device twins,
  look2/ for the readings and their exports, ex4-first-448x256.png the start picture, c4-prompt.txt, ex4-prompt.txt).
- Output folder the user reads: `/home/smarton/fasth3/private/hyperflow-8fwd/` (DIFF.txt, RULE.txt, crops/, strips/,
  clips/; TABLE.txt and pairs/ still to write).
- Ledger: blx04 changes #6919 (data folder), #6920 (result folder).

## Live jobs (detached by run 4100; logs and rc files in tt-project/state/runs/4100/)
- ref-r3d: ended rc 0 at 01:06 PST. LightX2V, c4 text, seed 42. Clip copied to clips/ref-authors-lx-c4-s42-448x256-124f.mp4.
- ref-ex4-lx: ended rc 0 at 01:30 PST. LightX2V, ex4 start frame, seed 44. Clip in clips/ref-authors-lx-ex4-s44-448x256-124f.mp4.
- ref-r1d: HyperFlow, c4 text, seed 42. About 22 min a forward, 8 forwards, ends about 02:40 PST.
- ref-ex4-hf: HyperFlow, ex4 start frame, seed 44. Started 01:07 PST, ends about 04:30 PST.
- twins1124 (chain1124.sh): job 114 (tw-hfs) queued on the blx04 broker since 00:16 PST; labels tw-hfd, tw-lxe,
  tw-lxs, tw-lxd, tw-hfe follow one at a time. Never jump the line.

## Readings: one command per clip
    cd /home/smarton/fasth3/data/t1124/look2 && /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu \
      /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/fasth3/tt-metal/tt-project/t1124/look1124.py \
      [--picture /home/smarton/fasth3/data/t1124/ex4-first-448x256.png] --out /home/smarton/fasth3/data/t1124/look2 \
      NAME=<frames folder of a reference | a twin's out/<label>/<label>-<clip>.json>
Rows are appended to look2/look1124.jsonl. Each reading goes to the user by `ttp notify` the minute it exists
(message id 2375), before crops or sheets; a notify is sent when the run ends, so end the run after each.

## Done
- DIFF.txt (step 1), RULE.txt, crops and strips of the earlier 1344x768 clips.
- R3 reading (authors' LightX2V, c4 text): sharpness frames 0-12 / frame 24, lossless:
  1.07 0.94 0.94 0.97 1.01 0.86 0.85 0.87 0.94 0.83 0.81 0.79 0.83; plain f0 1298, f24 1212, f120 1278.
- ltx-rt tip 81d383b479ef (task 1129) already makes HyperFlow run full attention at full resolution.

- ex4-lx reading (authors' LightX2V, start frame, 448x256), sent by notify 01:32-01:35 PST:
  lossless shares f0-12 / f24: 1.06 1.02 1.08 1.12 1.15 1.15 1.15 1.15 1.14 1.07 1.06 1.07 1.07; plain f0 1398, f24 1323,
  f120 1245; start picture 1056. dark.py frame 0: 0.869 x pic + 12.8 (601), same on served and lossless; PNG full range
  1.004 x pic - 2.5. Frames 8/24/120 against frame 0 on still pixels: 0.989-0.991 x + 0.7..1.3.
- What the stills show: at 448x256 the authors' LightX2V clips are NOT clean. Start frame: solid colour blobs (red,
  green, blue, black) fly in from frame 1 on; text-only: red and green patches come and go. Frame 0 is clean. So the
  sharpness curve after frame 0 and frame-120 values measure the blobs. Only the frame-0 fit is a clean reading. The
  references stay same-noise math twins (latents per forward), not a look standard. Device twins tell whether the
  device draws the same blobs (the model at this size) or not (reference set-up suspect).
- Staged sheets: /home/smarton/fasth3/data/t1124/sheet-stage (sheet1124.py rows r3-lightx2v-c4, r3b-lightx2v-ex4).
- Wake check: tt-project/t1124/wait1124.sh reads /home/smarton/fasth3/data/t1124/wait.list (rewrite it each hand-off
  with the end markers of jobs alive then).

## Next
1. ex4-lx reading the minute its clip exists, then ex4-hf, then the one-line answers (same curves? same gap? frame 0
   faithful?), each by notify. Say 448x256, 124 frames against the user's 1344x768, 10 s.
2. The same measures on the device twins once out/<label>/*.json exist.
3. Crops, strips, pairs (sheet1124.py), per-forward latent compare, TABLE.txt.
4. Fix cell: only if the twins differ from the references beyond what task 1129 landed. A new task owns the port
   bisect and the darkening fix; task 1135 owns the bf16 adapter-merge CPU check.
