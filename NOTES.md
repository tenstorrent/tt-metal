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

## Live jobs (10:02 PST 12-02, run 4222)
- The host rebooted 09:55 PST (broker power cycle 218, chip 18 off the bus). blx04 job 209 (tw-lxd) expired in the
  line and never ran; run 4209's chain and post1124 died with the reboot. Relaunched in run 4222:
  `twins1124c` = chain1124.sh tw-lxd lx.d c4-s42,ex4-s44 - (it took job 209 up as expired, no try; tw-lxd.2 was
  refused once at 09:58 PST behind task 1150 by FastH3's own order, then submitted 10:00 PST as blx04 job 225, queued) and
  `post1124` = after.sh state/runs/4222/twins1124c.rc post1124.sh (readings and sheet rows r3-lightx2v-c4,
  r3b-lightx2v-ex4). Wake check: `ttp detach --check tt-project/state/runs/4222/post1124.rc`. wait.list is not used.
  Expected end 10:45-11:30 PST, 12:30 PST at the latest. Progress recorded on o410, o413, o440, o408, o379 at about 10:00 PST.
- Budget: about $11 of the task's $110 was left at 10:02 PST. The last wake must stay lean: read post1124.log, the
  lx.d rows (grep them from TABLE.txt, do not print the file), two stills (look/twin-*lightx2v-ex4*, lx.d frames),
  one DIFF.txt paragraph, then result.json from FINAL-DRAFT.md (worktree root; fill the LXD: lines and the job id).
  Task 1129's spec had the note to sulphur for 81d383b479ef as its step 8: no second note from here.
- The 158 against 97 gap (coordinator 09:45 PST: "stays yours"): reported open in FINAL-DRAFT.md with what is known
  (authors' text clips 1278 against 764 at 448x256, not clean because of LightX2V's colour patches).
- All four CPU references are done (ref-r1, ref-r3, ref-ex4-lx, ref-ex4-hf): nothing of ours runs on the CPU.
  The 02:32 PST out-of-memory kill and refrun.sh's guards are in git history (f11bcff0f410). tt-buddy note
  6872a2f759f01f58: blx04's broker may power-cycle the host even while CPU-only jobs run, so a CPU reference keeps
  its saved forwards (refrun.sh replays them from disk).
- twins1124b (run 4128's launch; tt-project/state/runs/4128/twins1124b.log; alive at 07:42 PST): chain1124.sh per
  label. tw-lxe done (blx04 job 127), tw-hfd done (job 136). tw-hfe try 1 was blx04 job 148 (03:50-05:04 PST): it kept
  hf.e-c4-s42 and stopped itself before hf.e-ex4-s44 ("OutOfTime: hf.e-ex4-s44: 32 s left, the clip needs about
  60 s"; main's HyperFlow weights were not cached: weight_load 370 s). Try 2 was blx04 job 173 (06:18 PST submit,
  07:29-07:37 PST run, completed, exit 0, 474 s): it rendered hf.e-ex4-s44 only. Main writes no HyperFlow weights
  to disk ("converted in memory, no leaf written": load 414 s again), so a main job fits one clip, never two.
  tw-lxs is done: blx04 job 191 (07:38 PST submit, ended 08:59 PST, completed, exit 0): lx.s-c4-s42 and
  lx.s-ex4-s44 in out/lx.s/. The chain (twins1124.sh pid 4104209, chain1124.sh tw-lxd pid 4146659 at 09:06 PST) is
  submitting tw-lxd (lx.d, c4-s42 and ex4-s44): refused five times 09:00-09:06 PST because FastH3's line on blx04
  held 8 jobs (the cap); it retries by itself every 90 s, t1143 goes first. tw-lxd.state has no job id until the
  submit is taken. Never jump the line. This broker has no `ttp devq` runner: read the job's row
  (`tt-device-mcp status -j <id>`; `tt-device-mcp status` alone prints the line), tw-*.state and the chain log;
  a job's log is /var/log/tt-device-broker/<date>_<id>.log.
- The wake check reads the broker live (run 4184): a wait.list line `job:<chain state file> <what>` takes the last
  job id in that state file and is over once its row says neither queued nor running (wait1124.sh, 0326fdb2d336).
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

- hf.d read (run 4150, 04:10 PST; blx04 job 136; look2/look1124.jsonl rows hf.d-c4-s42, hf.d-ex4-s44; crops and look
  stills read). Text clip: lossless f0 821, f24 779, f120 763; shares f0-12 / f24 1.05 0.83 0.85 0.83 0.91 0.78 0.79
  0.77 0.89 0.82 0.87 0.84 0.89; luma f0 113.8, f120 +3.3; PSNR against R1 14.45 dB; crops clean and sharp like R1's,
  same scene, other details. Start frame: f0 1133, f24 1163, f120 1187 (picture's own 1057); shares 0.974 0.951 0.977
  1.015 1.036 1.026 1.033 1.032 1.029 1.001 1.01 1.015 1.013 (no soft start); frame 0 = 0.853 x + 13.6; still pixels
  f0 0.860 x + 12.6 ... f120 0.853 x + 13.3; luma f0 121.7, f8 +0.5, f24 -0.2, f48 -1.7, f120 -1.1; static windows
  (served recipe) sign text 1.18, leaves 0.54 (hf.s 1.43, 0.76).
- sheet1124.py's latents() rewritten (run 4150): our .fwd.pt is the device's state buffer (111712 rows, the first 4144
  are the video rows, no condition rows); the reference's x has its condition rows first (112 on ex4). It now prints
  per forward: state and update pcc / relative rms, what bf16 state alone would give, and a size bias. All four rows
  rebuilt (TABLE.txt lines 13, 39, 50, 79). Results and their reading: DIFF.txt, "d4 sized, d3 bounded". Short form:
  bf16 state alone 0.2-0.6% (ruled out, no fp32-state arm queued); forward-1 velocity 8-11% rms off the authors'
  beyond that (d3 and block numerics, not separated; task 1135); the text clip drifts to 35% by forward 7 and main's
  LightX2V drifts likewise against its authors' run; no shrinking update. `sigmas_ours` prints null (the record has
  no key of that name): harmless, the grid was checked from the logs before.
- Notify queued by run 4150 (04:12 PST): the hf.d reading, the per-forward compare, ref-ex4-hf's new end.

- ex4-hf read (run 4169, 06:00 PST; look2/look1124.jsonl row ref-hf-ex4-s44; TABLE.txt row r1b-hyperflow-ex4; look
  stills, L/R crops f58-61, static and difference stills read). The authors' clip and our full-attention twin hf.d
  are the same pictures frame by frame (PSNR 27.2 dB mean, 31.0 frames 0-8; latents state 0.24% to 5.2% over
  forwards 1-7, update pcc 0.959 then 0.989-0.998). Authors: lossless f0 1192, f24 1233, f120 1229; shares f0-12
  0.97 0.94 0.96 1.01 1.03 1.02 1.02 1.03 1.02 1.00 1.00 1.01 1.00; frame 0 = 0.859 x + 13.7 (served recipe 0.858
  x + 13.7; PNG full range 0.992 x - 1.5); still pixels f0 0.866 x + 12.8 ... f120 0.857 x + 13.3; luma f0 122.5,
  f8 +0.4, f24 -0.5, f48 -1.9, f120 -1.2; static windows (served recipe) 1.163, 0.601. Reading: the slightly soft
  frames 0-2, the 2 grey levels under the picture at frame 0 and the 1-2 grey levels lost by frames 48-120 are in
  the authors' clip by the same amounts as in ours: adapter and base model, not the port. The 0.82-0.83 gain of
  the user's 1344x768 clips is in neither: not reproduced at 448x256 (task 1136 has full size). LightX2V's curve
  and the LightX2V-over-HyperFlow gap cannot be judged at this size (colour blobs in the authors' LightX2V clip
  and in main's twin). DIFF.txt has the paragraph. Notify queued 06:10 PST (runs/4169/notify-draft1.txt is its text).
- hf.e text clip read (run 4169; blx04 job 148; look2 row hf.e-c4-s42; TABLE.txt row r1-hyperflow-c4, column main):
  against the authors' text clip, state after forwards 1-7 0.28% 0.52% 1.2% 3.2% 7.3% 15% 30% (ltx-rt full
  attention 0.28% ... 35%), PSNR 16.2 dB (ltx-rt 14.5; ltx-rt Sol-Attn off 16.8): main drifts as ltx-rt does.
  Lossless f0/f24/f120 1012/912/888 (authors 870/814/764, ltx-rt full attention 821/779/763): different pictures
  of the same scene, so no ranking. Crops read (reference, main, ltx-rt full attention stacked, f58-65, left
  window): all three clean and sharp, the same hedgehog beside a green hose reel on a bench in a plant shop, each
  with its own background and reel (main's shows the coiled hose: more fine detail, hence the higher value).

- Task 1136's open question answered (run 4184, 07:25 PST; DIFF.txt has the paragraph; notify queued 07:30 PST,
  runs/4184/notify-draft1.txt): the authors' HyperFlow keeps frame 0's highlight loss for the whole clip. Still
  pixels above luma 160, mean Y minus a faithful copy, frames 0/8/24/120: authors -2.6 -3.0 -3.1 -3.6, ours full
  attention (hf.d, job 136, before the float32 VAE encoder 07d96d4d2f21) -3.6 -3.8 -3.9 -4.2, authors' LightX2V
  -1.3 -1.9 -2.0 -2.2. Stills of frames 0 and 120 of both read beside the start picture. Not done: hf.d on the
  landed head (a re-render would show whether the 0.6-1.0 gap closes; task 1136 owns that fix).
- Progress recorded on o410, o413, o408, o379 (run 4184, 07:30 and 07:45 PST).
- hf.e start-frame clip read (run 4184, 07:45 PST; blx04 job 173; look2 row hf.e-ex4-s44; look2/run4184.log; TABLE.txt
  row r1b-hyperflow-ex4 now has all four columns, sheet built 07:39 PST, before the 08:15 PST told to the chat;
  DIFF.txt has the paragraph; notify 2 queued 07:45 PST, runs/4184/notify-draft2.txt, 2015 characters so its last
  sentence is cut): against the authors' clip main 25.2 dB (frames 0-8 28.8, min 22.9), state after forwards 1-7
  0.24% 0.31% 0.44% 0.69% 1.5% 3.3% 7.5%; ltx-rt full attention 27.2 dB, 0.24% ... 5.2%; ltx-rt full attention
  against main 25.7 dB; Sol-Attn 20.3 dB. Highlights (lossless, f0/8/24/120) main -3.4 -3.5 -3.6 -4.2, shadows
  -4.1 -3.8 -3.9 -3.7: main has the gap under the authors' highlights that ltx-rt 3159993419c8 had (main lacks
  07d96d4d2f21). Shares of frame 24, f0-2: main 0.93 0.91 0.94 (authors 0.97 0.94 0.96, ours 0.97 0.95 0.98).
  Stills (start, mid, change) and crops (main.L, reference.L, main.R) read: same picture at frames 0-24 in the
  authors', main's and ours; main's hedgehog differs more than ours by frame 60; no background shimmer.
- lx.s read (run 4198, 09:04 PST; blx04 job 191; look2 rows lx.s-c4-s42 and lx.s-ex4-s44; TABLE.txt rows
  r3-lightx2v-c4 and r3b-lightx2v-ex4 now have three columns, sheet rebuilt 09:01 PST; DIFF.txt has the paragraph;
  notify queued 09:04 PST, runs/4198/notify-draft1.txt, 1822 characters). Job record: pattern "ddss", video shift 6,
  audio shift 3, start noise equal to the reference's, tree 3159993419c8 (older than e1d48ddcc360, which made
  LightX2V full attention by default: this column is the LightX2V served before that landing). Against the authors'
  LightX2V clip: start frame 19.3 dB mean / 23.6 frames 0-8 / 14.8 min (main 21.0 / 25.1 / 17.1), text 15.0 dB
  (main 16.1); lx.s against main 19.8 and 15.8 dB. Served-recipe method numbers, authors / main / lx.s: sharpness
  share of the start picture's own 1.22-1.47 / 1.12-1.46 / 1.08-1.20; static windows sign text 6.6 / 5.8 / 2.6,
  leaves 7.4 / 7.2 / 3.1; text-clip shimmer_p90 0.015 / 0.018 / 0.051. Stills and crops read: the authors' and
  main's clips draw saturated colour blobs at the same places from mid clip on; lx.s draws none, but has a dark
  smear over the sign and pale smears at the bottom edge late, and a softer hedgehog; text clip clean, another
  background. Not isolated yet: lx.s differs from main's twin by the tree and by Sol-Attn on forwards 3-4; lx.d is
  the control (DIFF.txt says so; the 09:04 PST notify called Sol-Attn the finding, corrected in DIFF.txt and in
  run 4198's chat message). No per-forward latents for lx.s (the .s variant saves none; the reference saved no final latent:
  forward03.pt is the input of its 4th forward, so a "final latent" compare against it is wrong, pcc 0.49).
- Progress recorded on o413, o410, o440, o408, o379 (run 4198, 09:06 PST).
## Next
0. Every reading from here on in the method's forms (look1124.py prints them; give --picture for ex4), each number
   quoted only after its difference stills or crops were read.
1. Done (run 4184): main's HyperFlow start-frame twin and the four-version sheet row r1b-hyperflow-ex4.
2. Done (run 4198): tw-lxs read (above). Now post1124's rc file wakes the run (wait.list): read
   state/runs/4209/post1124.log first (rc 3: no lx.d clip; rc 1: a reading failed, rerun that one command by hand). If it failed: quote its last 20 log lines and first
   error line before naming a cause. tw-lxd (LightX2V on ltx-rt 3159993419c8, everything switched back; clips under
   out/lx.d/, with .fwd.pt per forward): look1124.py (--picture for ex4), sheet1124.py r3-lightx2v-c4
   r3b-lightx2v-ex4, stills, state per forward against ref-r3 and ref-ex4-lx as for lx.e, a DIFF.txt paragraph,
   notify: is it as close to the authors' as main is, and does it draw the same colour blobs? Then the final
   hand-off (step 3), with receipts on o408, o410, o413 where the deliverable is whole; o440's landed-head read is
   task 1151's.
3. Fix cell: only if the twins differ from the references beyond what task 1129 landed (81d383b479ef). Task 1136 owns
   the port bisect and the darkening fix; task 1135 owns the bf16 adapter-merge CPU check. If nothing differs: hand
   off done, no_push (notes and drivers only), conclusion line "our loop equals the authors'; Sol-Attn made it soft".
4. Each hand-off: rewrite wait.list (now state/runs/4209/post1124.rc only);
   a notify is sent only when the run ends; a notify over 2000 characters is cut after a sentence (the rest is in
   the run's notify file): put the finding first and count the characters before sending, not in the same command.
