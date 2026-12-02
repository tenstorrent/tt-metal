# t1124 notes (HyperFlow at 8 forwards against the authors' code)

Read first: the task spec's updates (00:25, 00:50 PST 12-02, urgent message id 2375, and the accuracy method of
message id 2382: memory file preference-model-accuracy-method-standing-user-msg-2382-01-.md). Times PST.

## Where things are
- Scripts (tracked, on fasth3-opt through tp-commit): `tt-project/t1124/` (ref1124.py, refrun.sh, twins1124.sh,
  chain1124.sh, run1124.sh, drive_t1124.py, sheet1124.py, crops1124.py, look1124.py, method1124.py: the accuracy
  method's numbers and the difference video, used by look1124.py and sheet1124.py; root commit 5adfa1950ce2).
- Data: `/home/smarton/fasth3/data/t1124/` (ref-r3, ref-r1, ref-ex4-lx, ref-ex4-hf, out/<label>/ for device twins,
  look2/ for the readings and their exports, ex4-first-448x256.png the start picture, c4-prompt.txt, ex4-prompt.txt).
- Output folder the user reads: `/home/smarton/fasth3/private/hyperflow-8fwd/` (DIFF.txt, RULE.txt, crops/, strips/,
  clips/; TABLE.txt and pairs/ still to write).
- Ledger: blx04 changes #6919 (data folder), #6920 (result folder).

## Live jobs (03:20 PST 12-02)
- 02:32 PST: a box-wide out-of-memory kill (kernel log: global_oom, called by a python of another tenant's device job
  126) took R1 in its decode and ex4-hf in its 4th forward, plus a sibling's reference. blx04 has 566 GB, no swap; a
  reference holds 136 GB. All finished forwards are on disk. Since then refrun.sh (root commit f11bcff0f410) starts a
  run only with NEED + 100 GB free (WAIT_MEM=1 waits up to 8 h, else exit 75), gives it oom_score_adj 1000 and ends
  it (exit 75, forwards kept) once the box has under 40 GB free; ref1124.py --replay-only (REPLAY_ONLY=1) loads the
  transformer as stored and only decodes (the process stayed at 14 GB).
- R1 is done (ref-r1/DONE 03:05 PST; ref-r1e.rc 0): frames/, r1.mp4, authors-export.mp4. Read by run 4141 (see Done).
- ref-ex4-hf2 (run 4136's launch; .../runs/4136/ref-ex4-hf2.log, .rc): started 03:03 PST with 260 GB available,
  replayed forwards 1-3 from disk, forward 4 since 03:04:46 PST. 5 forwards x 23 min + decode: about 05:15 PST (at the
  latest 05:40 PST). MemAvailable 136 GB with it running (read MemAvailable, not the free column).
  Relaunch the same way if it exits 75: `ttp detach <name> --cores 8 --mem-gb 140 -- env WAIT_MEM=1 bash
  tt-project/t1124/refrun.sh r1 ref-ex4-hf 24-27,52-55 <data>/ex4-prompt.txt <data>/ex4-first-448x256.png 44`.
- twins1124b (run 4128's launch; tt-project/state/runs/4128/twins1124b.log): chain1124.sh per label: tw-lxe done
  (blx04 job 127), tw-hfd is blx04 job 136 (queued 02:50 PST; 2nd in the queue at 03:13 PST), then tw-hfe (needs 150 GB of host memory), tw-lxs,
  tw-lxd. Never jump the line.
- tw-hfs is done: blx04 job 114, clips hf.s-c4-s42, hf.s-c4-s42-sol0, hf.s-ex4-s44 in out/hf.s/. Its tw-hfs.done says 1
  because run1124.sh's pass check matched a loader log line ("0 failed"); the test passed (fixed, 6c309df7b174).
  hf.s-c4-s42-sol0's record says pattern_ran "ssssssss": a driver label fault (fixed); it ran the dense ring on every
  forward (sol_schedule None). sheet1124.py reports it right; never hand-edit a record.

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

- hf.s twins read and sent by notify (01:56 PST; blx04 job 114, ltx-rt tree 3159993419c8, 448x256, 124 frames):
  c4 seed 42 Sol-Attn dddsssss: plain f0 472, f24 387, f120 381; shares f0-12 1.22 1.10 1.11 1.11 1.15 1.06 1.06 0.98
  0.95 0.95 0.99 0.97 1.02. Same seed, full attention: f0 830, f24 804, f120 791; shares 1.03 0.83 0.87 0.86 0.92 0.77
  0.80 0.78 0.86 0.85 0.90 0.89 0.93. ex4 seed 44 Sol-Attn: f0 1017, f24 980, f120 864; shares 1.04 1.01 1.02 1.05 1.07
  1.05 1.06 1.08 1.08 1.06 1.06 1.06 1.07; dark.py frame 0 = 0.865 x pic + 11.4 (601; 709: 0.854 x + 10.5), same on raw
  and served recipe; f8/f24/f120 against f0 on still pixels 0.997 x + 0.7, 0.995 x + 0.7, 0.985 x + 1.2.
  Stills: all three clean, no colour blobs; the sparse clip is visibly softer than the full-attention one.
- The authors' logged timesteps of forwards 1-6 (ref-r1) equal 1 - our sigmas on the video and audio grid (in DIFF.txt).
- sheet1124.py ran into the output folder (TABLE.txt, numbers.json, index.html, look/, strips/, crops/, clips/): rerun
  it after each new clip; it only adds what exists.

- Accuracy method forms (message id 2382), run 4130: look1124.py prints them per clip (lossless and served recipe) and
  stores them under "method" in look1124.jsonl; sheet1124.py puts a difference video (diff/<row>.<column>.mp4) under each
  clip, a label (render date PST, box, release), the method lines and a mean-luma curve on index.html, and the method
  lines in TABLE.txt. All rows that exist were rerun (c4 and ex4). Sent by notify 02:17 PST (runs/4130/notify1.txt):
  hf.s-ex4-s44 (served recipe): sharpness / the picture's own (1019) 0.95 at f0, 0.93-1.00 f1-17, 0.89-0.93 f19-24; luma
  on still pixels (66%) f0 0.874 x + 10.1 (shadows -5.9, highlights -3.5), f8 0.872 x + 10.8 (-5.0, -3.2), f24 0.871 x
  + 10.7 (-5.0, -3.4), f120 0.861 x + 11.3 (-5.1, -4.9); mean luma f0 121.0, f8 +1.1, f24 0.0, f48 -1.6, f120 -2.4;
  static windows text 1.43, leaves 0.76 (64 px windows; main's 0.13-0.15 is at 1344x768: compare with hf.e/lx.e only).
  ref-lx-ex4-s44: f0 0.873 x + 12.3 (shadows -3.9, highlights -1.3), still pixels 29%; the rest measures its blobs.
  The method's fit is on still pixels; dark.py's own frame-0 line (0.865 x + 11.4) is over all pixels: say which.
  Difference stills (static/windows-ex4.hf-twin-over-lx-reference.png): the twin's letter edges change in bursts
  (frames 30, 70, 90 lit; 50, 110 near black); the reference's windows are crossed by colour blobs.

- lx.e twins read (run 4136; blx04 job 127, tt-metal main's tree of task 1108, LightX2V, 448x256, 124 frames), sent
  by notify 03:00 PST. Stills (output folder look/twin-main-over-authors.lightx2v-{ex4,c4}.frames.png): the device
  twin shows the authors' picture frame by frame, with the same colour blobs at the same places (ex4: blue top right
  f4, black top left f12, blue and red f120; c4: the same small red and green patches). So the blobs are the LightX2V
  adapter at 448x256, not the reference set-up and not the device.
  lx.e-ex4-s44 lossless shares f0-12 / f24: 0.97 0.96 1.03 1.07 1.08 1.09 1.09 1.09 1.08 1.02 1.01 1.01 1.01; plain f0
  1332, f24 1376, f120 1235 (authors: 1398, 1323, 1245). dark.py frame 0: 0.863 x pic + 12.8 (601; authors 0.869 x +
  12.8); f8/f24/f120 against f0 on still pixels 0.992 x + 1.0, 0.991 x + 1.1, 0.989 x + 1.3 (authors 0.989-0.991 x +
  0.7..1.3). Method fit on still pixels (27%): f0 0.874 x + 11.3, f120 0.865 x + 12.5. Static windows 6.8 and 7.8:
  blobs cross them.
  lx.e-c4-s42 lossless shares: 1.10 1.00 1.00 1.03 1.08 0.94 0.95 0.95 0.98 0.90 0.90 0.86 0.88; plain f0 1199, f24 1091,
  f120 1187 (R3: 1298, 1212, 1278: the twin is 8-10% lower; not visible on the stills at this size).

- R1 read (run 4141, 03:10 PST; look2/look1124.jsonl row ref-hf-c4-s42; sheet1124.py rerun for all four rows):
  lossless shares f0-12 / f24: 1.07 0.84 0.88 0.88 0.95 0.80 0.81 0.80 0.92 0.88 0.92 0.89 0.94; plain f0 870, f24 814,
  f120 764 (served recipe 832, 764, 717). Mean luma f0 114.5, f120 +2.3. Beside it the full-attention twin
  hf.s-c4-s42-sol0 (job 114): 830, 804, 791; shares 1.03 0.83 0.87 0.86 0.92 0.77 0.80 0.78 0.86 0.85 0.90 0.89 0.93;
  luma f0 113.1, f120 +2.6. Sol-Attn twin hf.s-c4-s42: 472, 387, 381. PSNR against R1 (served recipe): sol0 16.75 dB
  (min 15.98), Sol-Attn 13.7 dB; main's LightX2V against R3 16.13 dB. Crops L and R, look start/mid/change read: R1
  and the sol0 twin are the same scene, equally sharp, details differ (pots blue and red against dark, crate face,
  mouth, a bunny ear at f58-64); the Sol-Attn clip is a softer, different picture. The authors' LightX2V (R3) reads
  1298, 1212, 1278 on the same prompt: sharper than their HyperFlow by this measure, weak (red and green patches).
  DIFF.txt has the R1 paragraph (added 03:20 PST). Notify queued (runs/4141/notify1.txt). So far nothing more to land:
  the soft HyperFlow was Sol-Attn, off by default since 81d383b479ef (task 1129).

## Next
0. Every reading from here on in the method's forms (look1124.py prints them; give --picture for ex4), each number
   quoted only after its difference stills or crops were read.
1. ex4-hf (about 05:15 PST): look1124.py on ref-ex4-hf/frames with --picture, stills, notify at once (clip path,
   minutes), then sheet1124.py r1b-hyperflow-ex4 and the one-line answers of message id 2375 (same two curves? same
   LightX2V-over-HyperFlow gap? frame 0 faithful or the same contrast loss?). Say 448x256, 124 frames against the
   user's 1344x768, 10 s.
2. Each twin label as its <name>.done appears (tw-hfd, tw-hfe, tw-lxs, tw-lxd): look1124.py, stills, notify.
   tw-hfd and tw-hfe keep the latents after each forward: sheet1124.py compares them with the references' forwardNN.pt
   (sizes d3 and d4 of DIFF.txt). LightX2V twins answer whether the device draws the colour blobs of the authors'
   LightX2V clips at this size.
3. Fix cell: only if the twins differ from the references beyond what task 1129 landed (81d383b479ef). Task 1136 owns
   the port bisect and the darkening fix; task 1135 owns the bf16 adapter-merge CPU check. If nothing differs: hand
   off done, no_push (notes and drivers only), conclusion line "our loop equals the authors'; Sol-Attn made it soft".
4. Each hand-off: rewrite wait.list with the live end markers; a notify is sent only when the run ends; a notify over
   2000 characters is cut after a sentence (the rest is in the run's notify file): put the finding first.
