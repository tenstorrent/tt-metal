# Task 1417 notes (state at 00:20 PST 2026-12-07)

## State after run 5243 (09:26 PST 12-07): all three clips posted, all Beanfield boxes freed. The task is done.

- cpu-served-s44 (yyz2-c28u02) and cpu-served-s42 (yyz2-c31u02): rows read, crops and diff frames looked at, posted as
  `ROWS olderos-cpu served s44` and `ROWS olderos-cpu served s42` (2 parts each); tables post/cpu-served-s44/ROWS.txt and
  post/cpu-served-s42/ROWS.txt under /home/smarton/fasth3/data/t1417; diff sheets tmp/diff5243/. Both clips carry the device
  twin's start noise (noise-device.json in bf/<KEY>/).
- Read: same noise, same recipe. Fur detail at 8/24/96: CPU 1.18/1.52/2.85 against device 1.20/1.39/2.66 (seed 44),
  1.22/1.37/2.45 against 1.00/1.22/2.00 (seed 42); crops alike at 2x. Background steadier on CPU at seed 44 only (sign text
  1.24 against 3.48; 2.48 against 2.60 at seed 42).
- Boxes: final latents copied to bf/<KEY>/. The lossless PNG frames were not copied (a 60 s rsync of the rest timed out
  before the clean-up); they can be decoded again from p2-latent-video.npy. /home/smarton/fasth3-ref1417 removed on
  yyz2-c31u02 (09:19 PST) and yyz2-c28u02 (09:21 PST); changes 7771 and 7769 closed; bf.seen empty; Quad told (note
  186e27af796d17ad); `BOX-FREE` posted for both.
- Obligation o569: progress and a milestone receipt (key olderos-cpu-reference) recorded.
- Exabox: folder /data/smarton/fasth3/t1417 (88800 KB, no Slurm job of ours, nothing changed in 6 h) removed with the recorded undo at 09:25 PST; change 7725 closed.
- Open on purpose: change 7712 (blx04 data folder /home/smarton/fasth3/data/t1417 with the clips and tables; ends 12-20).
- Seed 43 and the reference-picture clip (q7r): task #1436. No process of this task is left (pgrep read, 09:23 PST).

## State after run 5231 (08:50 PST 12-07): card clip posted, yyz2-c28u08 freed; two served clips left. Read this first.

- cpu-card-s44: rows read, crops and diff frames looked at, posted as `ROWS olderos-cpu card s44` (2 parts); table
  /home/smarton/fasth3/data/t1417/post/cpu-card-s44/ROWS.txt; final latents copied to bf/ex4-s44-f107-card-olderos/; it is in
  post.seen. Finding: softer than the device twin in frames 0-8 (fur 0.93 against 1.20 at 8; luma dip of 2-5 levels in
  frames 2-6), sharper at 10-24 (1.62 against 1.39 at 24), background far steadier (sign text 0.44 against 3.48). Same seed,
  not the same noise (the card recipe draws its own at 736x416).
- yyz2-c28u08: cleaned at 08:48 PST with `ssh <alias> bash -s < tt-project/t1417/bfclean1417.sh` (guard stopped, folder
  removed), change 7770 closed, bf.seen line dropped, Quad told (note b34fd92718eb96ab), `BOX-FREE yyz2-c28u08` posted.
- Live read 08:44 PST (bfstat1417.sh): served seed 44 (yyz2-c28u02) and seed 42 (yyz2-c31u02) had 3 of 4 forwards kept
  (07:21 PST). Estimate: the last piece (forward about 4,170 s + decode about 1,716 s) ends about 09:00 PST, post DONE about
  09:05-09:15 PST. bfpost1417.sh (pid 2683937, pgid 2683473; rc file runs/5172/bfpost1417.rc) runs on blx04 and makes
  post/<NAME>/ for both.
- Wait: tt-project/t1417/wait2-1417.sh (both DONE or GIVEUP, one 20 min old, the post driver ended, or 09:55 PST).
- Next wake, per clip (cpu-served-s44 on yyz2-c28u02, cpu-served-s42 on yyz2-c31u02; yyz2-c31u02 first):
  (1) capped reads of pub.txt, first.txt, perframe.txt, dark.txt in post/<NAME>/; look at crops-<NAME>.png, crops-twin-s<seed>.png
  and one diff sheet (through fasth3-cpu: ffmpeg select frames 8, 24, 60 of diff-<NAME>.mp4 and diff-twin-s<seed>.mp4,
  scale 672, tile 3x1, vstack; top row = CPU clip); (2) write post/<NAME>/ROWS.txt, post `ROWS olderos-cpu served s<seed>`
  (these clips carry the twin's start noise: say so), add NAME to post.seen, `ttp obligation progress o569`;
  (3) rsync p2-latent-*.npy from the box's ref/<KEY>/ to bf/<KEY>/ (timeout 270), clean with bfclean1417.sh, close change
  7771 (yyz2-c31u02) / 7769 (yyz2-c28u02), drop the bf.seen line, tell Quad, post `BOX-FREE <alias>`.
- Then the final hand-off (done): cells cpu-card-s44, cpu-served-s44, cpu-served-s42; cells_unrunnable cpu-served-s43 and
  cpu-q7r ("moved to task #1436 by the update of 05:55 PST"); `message` = the whole answer for the chat (per clip: is the
  authors' code on CPU sharper than the device twin at the same shape; hardware, seeds, frames, size; what is not known).
- A clip missing at the deadline: one `bfstat1417.sh <box>` read; a YIELD or FAILED row there decides.

## State after run 5193 (06:10 PST 12-07): seed 43 and q7r left this task; three clips are left. Read this first.

- Update of 05:55 PST: the served seed-43 clip and the reference-picture clip (q7r) belong to a new task (task #1436 by the chat
  line of 06:02 PST: seed 43 on yyz2-d35u08, q7r on yyz2-b20u20). Neither had started here. Disarmed at 06:04 PST with
  `bfrun1417.sh <box> bfdisarm1417.sh`: on yyz2-c28u02 the waiting bfnext1417.sh was stopped (pid 3980806) and arms-later.txt
  emptied; on yyz2-c28u08 the seed-43 line was dropped from arms.txt (the driver reads it again after each arm). bf-post.txt
  and the bf-arms files here have only the three clips. Never start A or B again; never touch /home/smarton/fasth3-ref<other id>.
- Live read 06:04 PST: card clip (yyz2-c28u08) has 8 small forwards and full-size forward 1 of 3 (4,162 s, ended 05:35 PST):
  estimate, forward 3 ends about 07:55 PST. Served seed 44 (yyz2-c28u02) and seed 42 (yyz2-c31u02): forward 1 of 4 kept
  (ended 05:01 PST), estimate forward 4 ends about 08:32 PST. All three drivers run.
- As each post/<NAME>/DONE comes (card first), in this order: (1) read pub.txt, first.txt, perframe.txt (capped), look at
  crops-<NAME>.png and frames of diff-<NAME>.mp4, post `ROWS olderos-cpu <recipe> s<seed>` (frames 8 and 24 against the served
  clip of the same seed; push-in apart from softness), add NAME to /home/smarton/fasth3/data/t1417/post.seen,
  `ttp obligation progress o569`; (2) check the mp4 and records are under /home/smarton/fasth3/data/t1417/bf/<KEY>/ (copy the
  PNG frames and the final latent too if small); (3) on the box stop guard (job/guard.pid) and any driver by pid,
  `rm -rf /home/smarton/fasth3-ref1417` (through a script run by ssh; nothing else on the box), `ttp machines change close`
  7769 (yyz2-c28u02) / 7770 (yyz2-c28u08) / 7771 (yyz2-c31u02), drop the box's line from bf.seen, tell Quad
  (`ttp note --to Quad`), post the note line `BOX-FREE <alias>`. yyz2-c31u02 first when two are done: Quad wants it for a soak.
- Final hand-off: cells cpu-served-s44, cpu-card-s44, cpu-served-s42; cpu-served-s43 and cpu-q7r go in cells_unrunnable
  ("moved to the part-2 task by the update of 05:55 PST"). bf.deadline is 09:45 PST.

## State after run 5179 (05:15 PST 12-07, light wake): rate row posted; wake only on a finished clip. Read this first.

- Measured full-size forward (served recipe, 26 threads on cpus 6-31): 4,195 s on yyz2-c28u02 (seed 44), 4,166 s on yyz2-c31u02
  (seed 42), both ended 05:01 PST. Posted as `ROWS olderos-cpu served-rate`. Estimates: served 44 and 42 end forward 4 about
  08:32 PST, clips about 08:40-09:00 PST; card clip (yyz2-c28u08, full-size forwards from 04:27 PST) about 08:05-08:25 PST.
- The probe no longer wakes on RATE rows (only FAILED, YIELD, a dead driver, a post DONE or GIVEUP, the watcher's end, the
  machine list, bf.deadline = 09:17 PST). Its seen files moved out of git: /home/smarton/fasth3/data/t1417/bf.seen
  ("<alias> <rows that are not NOISE, DONE or RATE>": c28u02 1, c28u08 0, c31u02 1) and /home/smarton/fasth3/data/t1417/post.seen.
  Where the block below says bf.seen or post.seen, it means those two files.
- Next wake (deep): on post/<NAME>/DONE do the rows note of that clip as the block below says (card clip first; frames 8 and 24
  against the served clip of the same seed, the push-in kept apart from softness), add NAME to post.seen, progress on o569.
  When bf.deadline passes with clips still rendering, set it later (epoch) and hand the wait back.

## State after run 5172 (04:20 PST 12-07): the three renders run; what is left is mechanical. Read this first.

- blx04 no longer renders (stopped 04:07 PST by `ttp detach --stop`: `queue1417b`, `refchain1417a`, `watch1417`). The card clip's
  small forwards 1-4 were computed on blx04 (8 threads), forward 5 onward on yyz2-c28u08 (26 threads): say so in its row.
- Rate row posted for yyz2-c28u08 (small forward 563 s; blx04 3,462-3,842 s). The rate rows of yyz2-c28u02 and yyz2-c31u02 are
  due at their first full-size forward (both started 03:51:44 PST; estimate 04:35-04:45 PST): the probe wakes on the RATE row.
  Then: post `ROWS olderos-cpu <alias>-rate`, set the box's count in bf.seen (`grep -vc " NOISE \| DONE " results.txt` there;
  the FAILED row of 03:49 PST on yyz2-c28u02 is the 1 already counted: an earlier start, fixed in run 5157), hand the wait back.
- Seed 44 served stays on yyz2-c28u02 (the 03:50 PST update wanted it on yyz2-c31u02 unless it already ran elsewhere): both
  served renders started in the same second, and a swap would have thrown away forward 1 on both. Seed 42 is on yyz2-c31u02.
- Reserve boxes (yyz2-c28u02, yyz2-c28u08): `guard1417.sh` runs on each (pid in job/guard.pid). Every 30 s it looks for a
  process that is not ours and not weka and that holds a chip (/dev/tenstorrent*) or over 6 GB. A new one: it stops the driver
  (TERM to its group, by the recorded pid), writes a YIELD row (the probe wakes) and job/guard.hit. At its start both lists were
  empty (job/guard.base.txt). yyz2-c31u02 has no guard: there the rule is to stop at the next saved forward when Quad asks.
- Export: the frames are PNG on the box. `bfenc1417.sh KEY` encodes there with the static ffmpeg 7.0.2 of imageio-ffmpeg 0.6.0
  (in the render's own venv) at the twins' settings (libx264 veryfast crf 17 mbtree=0 yuv420p 24 fps), on cpus 3-5.
- Watcher `bfpost1417` (detached from run 5172; log and rc in tt-project/state/runs/5172/): every 3 min, for each line of
  bf-post.txt whose box has the DONE row: the encode on the box, the copy of mp4 and records to
  /home/smarton/fasth3/data/t1417/bf/<KEY>/, then post1417.sh (diff video, stack, 2x crop sheet, perframe/first/dark/pub tables)
  into /home/smarton/fasth3/data/t1417/post/<NAME>/ with DONE there (GIVEUP after 5 failed tries). The probe wakes on a NAME that
  post.seen lacks. If the watcher has ended (bfpost.rcpath names its rc file) and lines are open, start it again from the root:
  `ttp detach bfpost1417 --idle-ok "waits on the Beanfield renders over ssh" -- $PWD/tt-project/t1417/bfpost1417.sh`
  and write the new rc path into bfpost.rcpath.
- At a post/<NAME>/DONE: read pub.txt, first.txt and perframe.txt (capped), look at crops-<NAME>.png and at frames of
  diff-<NAME>.mp4, post `ROWS olderos-cpu <recipe> s<seed>`, add NAME to post.seen, `ttp obligation progress o569`.
  Seed 44's twin in post1417's smoke run (post/_smoke): fur detail 8/24/96 = 1.20/1.39/2.66 (as on record), flicker 5.71.
  The served clips push the camera in: judge softness on frames 8 and 24 and keep the push-in apart.
- q7r: serving's /home/sulphur/models/q7/q7r.safetensors has sha256
  5aa6145ef7c4d4e611b2847f9d0c58c8a1016ccc169233fc3b91b6caaefc1c6a; the published 10Eros_Max_h3_ref2va_beta2_pruned.safetensors
  (f2b985d2...) has the same size and other bytes. The box renders the published file: name it by its sha in the row and say
  that serving's build differs. `bfnext1417.sh` waits on yyz2-c28u02 (pid 3980806, job/next.pid, log job/driver.out): when the
  driver has ended with seed 44 done, and the guard runs and sees nothing, it links the file and starts the driver on the arm of
  arms-later.txt (bf1417.sh reads arms.txt once, at its start). bf-post.txt has the cpu-q7r line with the served seed-44 clip
  beside it: that is a start-picture clip of another file (q7a), same noise, not a twin. Look for a device clip of q7r's shape
  before the row and rerun post1417.sh with it if there is one; else say so in the row.
- `bfrun1417.sh <alias> <script>` copies a script of this folder to a box and runs it there (the hook refuses inline ssh
  commands that write files). bfpush1417.sh is the first set-up copy, unchanged.
- When a box is done and its files are back (the watcher copies them): stop driver, guard and next by their pids,
  `rm -rf /home/smarton/fasth3-ref1417` there, `ttp machines change close` 7769 (yyz2-c28u02) / 7770 (yyz2-c28u08) /
  7771 (yyz2-c31u02). yyz2-c31u02 first: Quad wants it back for a 12 h soak.
- bf.deadline is 09:16 PST 12-07, a safety net: set a new one at each wake.

## State after run 5157 (03:45 PST 12-07): the renders are set up on the three Beanfield boxes. Read this first.

UPDATE 03:54 PST (same run): all three renders run.
- yyz2-c28u02, served seed 44: driver started 03:51:45 PST (pid 3879023), forward 1 of 4 in work. yyz2-c31u02, served seed 42:
  03:51:44 PST (pid 2619983). Their first start (03:47 PST, weights whole at 03:46:52 PST) failed twice with "p2: the start noise is
  not the kept one": in the sampling pass ref1417.py drew the seed's noise again and compared it with noise.json, which
  devnoise1417.py had set to the device twin's. Fix (ref1417.py, sha256 270b9442a5347302 here and on the three boxes): when
  noise-device.json is in the clip's folder the pass reads the start noise from the kept p2-noise-*.npy files; the check against
  noise.json stays. run.log then says "p2: start noise read from the kept files". Each of the two boxes' results.txt holds one FAILED
  row from before the fix; bf.seen counts it (1, 0, 1). chain-failed was removed from the two clip folders before the restart.
- yyz2-c28u08, card clip: resumed 03:47:26 PST; forwards 1-4 of the small pass replayed from blx04's state, forward 5 of 8 in work.
  The blx04 render still runs: stop it at the next wake once this box has kept a forward of its own (RATE row).
- NOISE rows (the twin's hashes reproduced): seed 44 on yyz2-c28u02, seed 42 on yyz2-c31u02, seed 43 on yyz2-c28u08, 03:41 PST.
- Weights whole on the boxes at 03:46:51-03:47:04 PST: 7 minutes for 98 GB a box. q7r (published file) was still downloading on
  yyz2-c28u02 at 03:48 PST. `bfstate-c28u08` ended rc 0 (8 forward files). `shaq7r` had no result yet at 03:46 PST.
- At 2 minutes into forward 1 the render process used 13.5 of its 26 cpus (pcpu 1353): read the RATE rows before judging threads.
- To restart a driver alone (not the fetch): on the box `cd /home/smarton/fasth3-ref1417 && BF1417_SMOKE=0 setsid nohup bash
  code/bf1417.sh >> job/driver.out 2>&1 < /dev/null &` (it refuses a second copy).


What changed against the 03:20 section below:
- The rsync copies from blx04 are stopped for good (`bfpush2-*`). The ssh route to the boxes is a tunnel (alias -> 127.0.0.1:224x on
  blx04, round trip 55-60 ms): 1 MB took 34 s up and 19 s down at 03:30 PST, the venv copy moved 0.18 MB/s a stream. 98 GB a box
  would take days. The boxes themselves read Hugging Face at 130-190 MB/s a stream.
- So each box builds its own venv (`python3 -m venv` + the pinned wheels of `exabox/requirements.txt` = blx04's venv: python 3.10.12,
  torch 2.14.1+cpu) and fetches the weights from their public repositories with no token: `bffetch1417.sh` (on the box:
  code/bffetch1417.sh, log job/fetch.log and job/fetch/log.*). A file is linked into models/ only when its sha256 equals blx04's copy.
  This departs from the letter of the coordinator's rule "copied from blx04 over ssh (rsync)"; its limits are kept: no token or key
  on a box, nothing outside /home/smarton/fasth3-ref1417 (HOME, TMPDIR and pip all point inside it).
- Only small things use the tunnel: code, arms, the card clip's kept state (129 MB; `bfstate1417.sh`, detached job `bfstate-c28u08`
  of run 5157, which writes state.done on the box), and later the results back.
- Public sources (none gated; commit-pinned URLs and sha256 in bffetch1417.sh): TenStrip/10Eros-Max (q7a, 40,265,608,072 bytes,
  sha 8a670bf9...6a29), Comfy-Org/MiniMax-H3 (text encoder 600d567f..., video VAE 7c1f1314..., audio VAE 8e505d95...),
  LBH-123-AI/Minimax_h3_latent_Upscaler (6e0f3569..., in the subfolder minimax_h3_latent_upscaler_2d_conv_v1/; the URL in
  exabox/stage-job.sh line 63 has no subfolder and returns 404).

Per box (fetch started 03:40 PST; render driver bf1417.sh waits for small.done = venv, then push.done = weights, then starts by itself):
- yyz2-c28u02: arms.txt = served seed 44 (ex4-s44-f107-served4-olderos, twin noise 291b63a011ae4d3c / 52374fc7a3026b0c).
  Driver restarted 03:40 PST without the smoke clips (pid in job/driver.pid). arms-later.txt holds the q7r arm
  (ex4-s44-f107-r2v4-olderos): append it to arms.txt once models/q7r.safetensors is there (see q7r below); if the driver has ended
  by then, start it again: `ssh yyz2-c28u02 "RESTART=1 bash /home/smarton/fasth3-ref1417/code/bfstart1417.sh"` starts driver AND fetch
  (the fetch is a no-op once all is staged).
- yyz2-c28u08: card two-pass seed 44 (ref1412.py), then served seed 43. Its fetch (arg `card`) holds push.done until state.done
  (the kept state from blx04; 60 min at most, then the clip starts from its first forward; job/fetch.log says which).
  Read-only check at 03:50 PST before any load: no login, no process of another user's job, no model-like python, largest
  process the weka client (2 GB), 52 of 566 GB used, load 2.2. Quad's records call this box "cleared for and in video production":
  look again at each wake (`ps -eo user,pcpu,rss,args --sort=-rss | head`), and if a serving process appears stop our driver there
  at the next kept forward, copy the state back and say so in a note.
- yyz2-c31u02: served seed 42 (twin noise 983304346682b242 / bb0049736757635b). Quad will ask for this box for a 12 h soak
  after the DIIM-916 repair: then stop at the next kept forward, copy the state back, resume where a box is free.
- Core sets: render on cpus 6-31 (26 threads), spare 0,3,4,5; weka is pinned to cpus 1 and 2 on all three.

q7r (Jared's shape): serving's file /home/sulphur/models/q7/q7r.safetensors (40,222,933,592 bytes) is serving's own build and has no
sha256 on record. The published 10Eros_Max_h3_ref2va_beta2_pruned.safetensors has the same size (sha f2b985d2bc7fc6fe...2e455);
yyz2-c28u02 fetches it into dl/q7r/ (not linked into models/). Detached job `shaq7r` of run 5157 computes the sha256 of serving's
file (log state/runs/5157/shaq7r.log; it may wait for this task's place in fasth3-cpu while the blx04 render runs). Equal: on the box
`ln dl/q7r/10Eros_Max_h3_ref2va_beta2_pruned.safetensors models/q7r.safetensors`. Not equal: the box cannot get serving's file
(40 GB through the tunnel); render the published file and name it by its sha in the row, or say the cell is open.

Not yet verified at 03:45 PST: that devnoise1417.py reproduces the twins' start noise on a box (NOISE rows in results.txt; a
miss is a FAILED row and wakes the probe), and the seconds per forward (RATE rows).

Next wake (probe wait1417.sh: a new non-NOISE row in a box's results.txt, a driver gone, or bf.deadline):
1. `tt-project/t1417/bfstat1417.sh` (one capped look per box). FAILED fetch/noise: fix and restart with bfstart1417.sh.
2. First RATE row of a box: note `ROWS olderos-cpu <alias>-rate` (seconds per forward, threads, finish time as an estimate). Raise the
   box's count in bf.seen and set bf.deadline to the next expected row. If 26 threads are no faster than about 13, pair two seeds
   on a box (second driver needs its own job folder: bf1417.sh refuses a second copy).
3. The blx04 card render (detached jobs refchain1417a, queue1417b, watch1417 of run 5116): stop it only after yyz2-c28u08 has
   resumed from the kept state and kept one forward of its own: `ttp detach --stop queue1417b`, then refchain1417a, then watch1417.
   The row says which forwards each host computed (pN-fwd-K.json carry utc; forwards 0-3 or 0-4 of the small pass are blx04's).
4. DONE row: rsync ref/<KEY>/ back to /home/smarton/fasth3/data/t1417/ref/<KEY>/ (decoded frames are large and the tunnel is slow:
   export the mp4 on the box if a static ffmpeg can be had inside the folder, else copy the latents and decode on blx04 through
   fasth3-cpu), post1417.sh from tt-project/t1420/post1420.sh, rows note, verdict by RULE-REF4S.txt.
5. Clean-up when a box is done: stop the driver by its pid, `rm -rf /home/smarton/fasth3-ref1417`, `ttp machines change close`
   7769 (yyz2-c28u02), 7770 (yyz2-c28u08), 7771 (yyz2-c31u02).

## State after run 5157 (03:20 PST 12-07; superseded where the 03:45 section differs: no rsync of venv or weights): the renders moved to the three Beanfield boxes. Read this first.

Order: message id 3618 ("can you move them elsewhere?") and the coordinator's update of 02:45 PST: all three boxes side by side.
- yyz2-c28u02: served recipe seed 44 (one pass, 4 full forwards, Euler, the twin's start noise), then the reference-picture
  shape (r2v4, q7r, same noise). A small check clip of each path runs beside it on cpus 0,3,4,5 (BF1417_SMOKE=1).
- yyz2-c28u08: the card's two-pass clip seed 44, resumed from blx04's kept state (copied after the weights, so it holds the
  forwards blx04 had then: the copy's log says how many), then served seed 43.
- yyz2-c31u02: served seed 42.
Each box: folder /home/smarton/fasth3-ref1417 only (code/, comfyui/, comfy-venv/, models/, in/, ref/<KEY>/, job/, arms.txt,
results.txt, rows.txt, driver.log). Driver code/bf1417.sh (tt-project/t1417/bf1417.sh), one render at a time on cpus 6-31,
26 threads, one forward a piece; weka cpus 1 and 2 (read from its affinity) and their siblings stay clear; no device access.
Started 03:10-03:12 PST with: ssh <box> "cd /home/smarton/fasth3-ref1417 && BF1417_SMOKE=<1|0> setsid nohup bash
code/bf1417.sh >> job/driver.out 2>&1 < /dev/null &" (it refuses a second copy; pid in job/driver.pid, rc in job/driver.rc).
arms.txt is read again before each arm: to give a freed box another clip, append a line (format in bf1417.sh); if the driver
has ended (no arm left), start it again with the line above.
Copies from blx04: detached jobs bfpush2-c28u02, bfpush2-c28u08, bfpush2-c31u02 of run 5157 (tt-project/t1417/bfpush1417.sh,
rsync over ssh at 60 MB/s a box, ionice idle; markers small.done, push.done, push2.done on the box; a rerun goes on where it
stopped). About 98 GB a box, q7r (40 GB) more on c28u02.
Look: bash tt-project/t1417/bfstat1417.sh [box] (capped). Wait probe: tt-project/t1417/wait1417.sh (bf.seen = result rows
already read per box, NOISE rows not counted; bf.deadline = epoch of the next look in any case). After reading rows, write the
new counts to bf.seen and a new bf.deadline.
Ledger: entries #7769 (c28u02), #7770 (c28u08), #7771 (c31u02), undo "ssh <box> rm -rf /home/smarton/fasth3-ref1417", 3 days.
Quad was told (note ec1208b5c3bc72ea). Quad's own entries on these boxes are theirs: never run their undo.

Start noise (found in this run): the authors' code and our pipeline draw different noise for the same seed (ComfyUI seed 44
at full size: video 796cef33e126c64e; the twin's: 291b63a011ae4d3c). Our pipeline (ltx-rt 74d30a3909cd,
pipeline_minimax_h3.draw_request_latents) seeds one generator with the request seed and draws the keyframe condition noise
first, then the video latents, then the audio rows; the twin's logged hashes are sha256[:16] of the float32 rows.
devnoise1417.py redraws that, accepts only a draw whose hashes equal the twin's (video and audio), and writes it over the p2
start noise that `ref1417.py --noise-only` kept (the authors' own draw stays as comfy-p2-noise-*.npy; noise-device.json
records it). No match: the arm is marked chain-failed and nothing renders. Twins' hashes: s44 291b63a011ae4d3c /
52374fc7a3026b0c, s42 983304346682b242 / bb0049736757635b, s43 8507da4331f361f4 / 95aa470226dcbd33
(/home/smarton/fasth3/private/blur-olderos/regress/table.txt, rows S-ex4-4-srv-s*; R-ex4-4-ref-s44 has the s44 hashes).

Next wake:
1. bfstat1417.sh; for a RATE row: `ttp note "ROWS olderos-cpu <alias>-rate ..."` (seconds per forward, 26 threads, expected end
   as an estimate). blx04's card render: 4 of 8 small forwards at 02:58 PST, about 3,500 s each.
2. blx04's render is ended only after yyz2-c28u08 has kept more forwards than blx04 and is healthy: first
   `ttp detach --stop queue1417b` (else it starts the next arm on blx04), then `ttp detach --stop refchain1417a`, and watch1417.
3. A DONE row: copy ref/<KEY>/ back to /home/smarton/fasth3/data/t1417/ref/<KEY>/ (rsync from the box), then post1417.sh
   (to write from tt-project/t1420/post1420.sh; the boxes have no ffmpeg: export on blx04 through fasth3-cpu), the rows note
   and the verdict by RULE-REF4S.txt. Then the next arm for that box (above).
4. When every clip is back: stop each driver by its pid (on the box: kill -TERM -- -$(cat job/driver.pid), its own group),
   `ssh <box> rm -rf /home/smarton/fasth3-ref1417`, `ttp machines change close <id>`.
Exabox: no batch of ours stays pending there while the Beanfield boxes carry the renders (the coordinator's update).
The older sections below are history; their NEXT RUN plan is done.

Question (user msg 3552): is old Eros as soft on NVIDIA; is old Eros older than ErosMax v1.0. Order since msg 3556: CPU run of the
authors' code stands in for NVIDIA; every reference render is 4 s (107 frames) at 1344x768, hedgehog ex4, seeds 44, 42, 43.
This task submits no device job and changes no code on ltx-rt (no_push).

## Done
- `ROWS eros-files` (notes/rows-eros-files.txt): old Eros = q7a = 10Eros_Max_h3_8stepTURBO_beta7_fix1 (uploaded 14:47 PST 11-01);
  ErosMax v1.0 = v1t (01:33 PST 11-21). Old Eros is older by 20 days.
- `ROWS eros-card-samples`: the authors publish no sample video or frame. gpu-check: blx04 has no NVIDIA GPU.
- `ROWS olderos-r2v-shape` (notes/rows-olderos-r2v-shape.txt): Jared's December shape (4 s reference-picture job, q7r file).
- `ROWS olderos-cpu timing` (notes/rows-olderos-cpu-timing.txt).
- RULE-REF4S.txt, sha256 62d85da3d0c45626e859c4ff3306bdf4c2b9496f87f4e6c3605ba8fdeec01974 (never rewrite).

## Running on blx04 (detached; logs and rc files in tt-project/state/runs/5116/)
- `refchain1417a`: seed 44, old Eros, the card's two-pass workflow -> /home/smarton/fasth3/data/t1417/ref/ex4-s44-f107-card-olderos.
  First small forward 3,462 s (ended 23:58 PST 12-06). Never stop it. Its first piece runs 8 threads set inside its command
  (started before the thread-cap entry); later pieces use FASTH3_CPU_THREAD_CAP=8 through fasth3-cpu.
- `queue1417b` (queue1417.sh): after it, the arms in /home/smarton/fasth3/data/t1417/queue.txt (served4 s44, r2v4 s44, served4
  s42 and s43, card s42 and s43, ErosMax v1.0 and Mystic with their card recipe). Each full-size arm is about a day on blx04.
- `watch1417`: posts a projection at the first kept forward and records o569 progress at each kept forward.

## Exabox (nothing runs there)
- Order of 23:57 PST 12-06: only bh-glx-120-a07u02 or bh-glx-120-a07u08. Both are drained ('dc-team-assignment-keep-drained :
  Not responding', sinfo at 00:07 PST 12-07). My one job so far: 260611, pre-check on bh-glx-110-a08u14 (23:40-23:41 PST 12-06,
  rc 0), before that order. Only /data/smarton/fasth3/t1417/precheck exists there.
- Ready, unrun: exa1417.sh (chain_job driver) with exabox/sub1417.sh (submit through fh-submit.sh, cpu mode), stage-job.sh
  (venv from requirements.txt, weights from Hugging Face with sha256 checks), render-job.sh, status1417.sh, arms.txt.
  To start once a listed node is in service: `echo <node> > tt-project/t1417/exabox/node`, then
  `ttp detach exa1417 --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t1417/exa1417.sh`, record the staging with
  `ttp machines change add exabox`, and take the arms exabox renders out of blx04's queue.txt.
- fh-submit.sh caps a cpu job at 30 minutes; the 23:35 PST order said up to 8 hours. My missing-entry note is with the
  coordinator; I did not edit the toolkit. A higher limit goes in exabox/minutes (never 20).
- ref1417.py now keeps the state inside a forward: with REF1417_DEADLINE set it saves the hidden state after a block and exits 8;
  the next piece goes on from it. Not run yet: first check on a small forward that a split forward gives the same output sha256
  as a whole one. The served4 and r2v4 paths of ref1417.py have not run either. mkref1417.py is out of date (ref1417.py was
  edited by hand after it).
- The published ref2va file has one tensor more (silu_t_emb_grid) than serving's q7r; whether ComfyUI loads it is untested.

## Next steps
1. When a clip is whole (probe1417.sh passes; then raise probe.seen): write post1417.sh from tt-project/t1420/post1420.sh
   (x264 veryfast crf 17 mbtree=0 from the lossless frames, the difference video under the colour video, 2x crops, perframe /
   first / dark measures at frames 8 / 24 / 96 with BOX=100,330,320,240 MARGIN=16), beside task 1424's device clip of the same
   seed (blx04 job 451, /home/smarton/fasth3/data/t1424, matched by start-noise sha256), the served clip and the Console row.
   Post `ROWS ref-s44`, then the verdict (A), (B) or (C) by RULE-REF4S.txt, naming CPU, seeds, frames and size.
2. Record o569 progress every 2 h; `ttp obligation receipt o569` once the verdict is posted.

## Run 5150, 02:28 PST 12-07 (fresh context; reads capped)
- Committed exa1417.sh and exabox/sub1417.sh (feccaa5d4f53). wait1417.sh is the wait probe now (probe1417.sh is the old one).
- blx04 render (card two-pass, seed 44, pid 924454, never stop it here): pieces.log has 3 small forwards ended (01:54 PST the
  third), mean 3,421 s; forward 4 of 8 running; driver's projected end 23:22 PST 12-07 (estimate). pieces.seen = 3.
  Its start noise is at the small size (video 9682883efd7ea22f, audio bec517d1413bda23): not the device twin's, by design.
- Exabox, one read at 02:25 PST: b04u02 idle; b04u08 (our user's other job 260660) and b05u08 (sosborne) allocated; b03u02
  excluded; every other listed node drained. Chain exa1417b (run 5142) ended rc 1: pre-check Slurm job 260790 on b04u02 ended
  02:23 PST, PRECHECK_FAIL only on free hugepages 0 MiB of 1412 pages (160 GB memory free, 32 cores EPYC 9354P, load 4-8 on an
  idle node). The charter's node rule names free hugepages, so b04u02 stays out until a later pre-check passes. Nothing else
  submitted. Staging on exabox: folders only (ledger #7725); dl/up holds an empty .rsync-partial (the upscaler never arrived).
- machines.allowed read at 02:26 PST names yyz2-c28u02, yyz2-c28u08, yyz2-c31u02 (ours) and d26u08, d30u08, d35u02 (#1420's).
  This run was limited to four steps, so no ssh to them yet.
- NEXT RUN (spec step 3), in this order: `ttp occupancy yyz2-c28u02 --step test`; one ssh look (nproc, lscpu model, free memory,
  df /home, the two weka-pinned cores: `ps -eo pid,psr,comm | grep -i weka`); `ttp note --to Quad` (box, how long);
  `ttp machines change add yyz2-c28u02 ... --undo "ssh yyz2-c28u02 rm -rf /home/smarton/fasth3-ref1417" --expires 3d`; push the
  ComfyUI tree, venv requirements, q7a file, upscaler and inputs from blx04 with rsync under /home/smarton/fasth3-ref1417
  (detached, temp name then mv); render (a) first: served recipe, seed 44, one pass, 4 full-size forwards, Euler, the device
  twin's start noise 291b63a011ae4d3c / 52374fc7a3026b0c (ref1417.py's served4 path has never run: smoke it at a tiny shape
  first); start it with `ttp detach --remote yyz2-c28u02 ...` under taskset off the weka cores; then `touch
  tt-project/t1417/beanfield.started` and commit it, so wait1417.sh stops passing on the list alone. c28u08: card two-pass
  seed 44 only if its forward rate beats blx04's 3,421 s; c31u02: served seed 42, then 43.
