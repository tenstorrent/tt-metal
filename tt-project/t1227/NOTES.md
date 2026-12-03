# Task #1227 notes (state at 08:55 PST 12-03, run 4545)

Head 51a4e808fa4c = origin/ltx-rt, no code change. Device use so far: jobs 426, 434, 443 (about 8.5 of 30 box-minutes);
the 4th job is chain `lxz` (in line at 08:46 PST); one job is left for a fix check or a per-forward capture.

## Settled
- J = no. Serving's `H3_ANCHORED_REFS = False` at ltx_server/config.py:443 in all four 12-02 commits (b0f2ea6bd,
  3d56a2087, aa952f0d1, 53b0d6c93), no env override; sulphur's reply 80d64cc6aa0c0edf agrees. S = note b42aff75227fa67e.
- Job 411 (kept): y0 121.99, lowest 64.74 at frame 69, 124 frames under 0.85x. Task 1115's ten clips: 0 frames.
- Job 426, frames under 0.85x / lowest ratio: a-d 124 / 0.531, a-s (ddss) 124 / 0.538, pa-d (plain + anchors) 126 / 0.564,
  pa-s 126 / 0.565, fa-d (first also plain) 120 / 0.545: all dark. x2a-d (ex2 anchors) 0 / 0.978.
- Job 434 (serving's 12-02 packing, sheet only): p-d 0 frames (78.1-79.9), p-s 0 frames.
- Job 443: da-d (ex4 anchors dimmed to 76) 0 / 0.983; bx2a-d (ex2 anchors raised to 121) 0 / 0.975.
- CPU reference `anchored` (authors' Diffusers pipeline, our anchored position ids, ex4 full brightness, 448x256, 124
  frames, fp32): 121.1 / lowest 119.01 / 0 frames, ratio 0.983. Not dark.
- Our noise draw at 448x256 x 124 equals the CPU reference's noise values (noisecpu1227.py).
- Ruled out: serving, Sol, the missing plain picture, the first picture as plain, the VAE-encoder dtype, the last
  anchor's time position, brightness alone, the authors' model with our layout at 448x256.

## Open: device path or size
Chain `lxz` (run folder 4545: lxz.rc, postz.rc): plan `sa-d` (448x256, 124 frames, the CPU reference's pictures
`frames/ex4s-*.png`, seed 44), optional `f22a-d` (1344x768 x 22), `ha-d` (896x512 x 124), `sl-d` (448x256 x 158).
`postz` then runs postsz1227.sh: clips/lxd-<tok>-s44.mp4, meas/lxz.jsonl, meas/lxz-first.jsonl, look/strip-<tok>.png
under /home/smarton/fasth3/private/lx-ref-dark.

Next step when it ends:
1. `cat tt-project/t1227/lxz.results; tail -20 tt-project/t1227/lxz.log`; job failed: quote its last 20 log lines and
   first error line (a small size may be refused on the device path: then say so, the twin is not possible there).
2. Read `luma_first_look` in /home/smarton/fasth3/data/t1227/out/lxd/lxd-<tok>-s44.json and meas/lxz.jsonl; look at
   look/strip-<tok>.png.
3. sa-d dark: a port difference at every size. Compare the device's final rows (lxd-sa-d-s44.rows.npy; row order from
   lxd-sa-d-s44.noise-video.npy against ref/noise-video.pt) with the CPU's final latent
   (ref/ex4-anchored-s44/forward03.pt: x - (timestep/1000) * v); the 5th job can capture what differs.
   sa-d holds: the port matches the authors' code at that size; the ladder clips say whether length (sl-d), area (ha-d)
   or full area at 22 frames (f22a-d) brings the darkening. A CPU reference at 1344x768 x 22 frames (about 4.3 h) or
   672x384 x 124 (about 5 h) would then be the follow-up that says model or port at size.
4. CPU reference `plain` (authors' code unedited): done when /home/smarton/fasth3/data/t1227/ref/cpuq.after-plain
   exists (about 10:20 PST); rows in meas/ref-plain.jsonl after its post step.
5. page1227.py reads meas/lxd.jsonl only: add lxz.jsonl (line 39) if the sized clips go on the page. Rewrite
   TEXT.html, rerun `page1227.py /home/smarton/fasth3/private/lx-ref-dark`.
6. Hand-off: W, J, A, F, S, X first in `message`; cells serving-read, kept-records, ddss, plain-plus-anchors,
   ex2-anchors, fix; list the paths written outside the worktree, task folder and data folder
   (/home/smarton/fasth3/private/lx-ref-dark/*, run folders 4500, 4513, 4545) and say none is under
   /home/smarton/sulphur, a served tree, chat-run or chat-int. tp-commit the task folder; `tp-commit --check`.
   Fix candidate if not ours or not found: keep anchored pictures off for LightX2V reference mode (serving's switch
   is already off); first+last pictures with no subject reference go to first+last-frame mode (holds ex4 at 121).
