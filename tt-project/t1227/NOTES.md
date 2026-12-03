# Task #1227 notes (final state at 11:30 PST 12-03, run 4580)

Head 51a4e808fa4c = origin/ltx-rt, no code change. Device use: jobs 426, 434, 443, 456 (about 11.3 of 30
box-minutes) and the 5th and last, job 477 (chain `lxy`, ended 11:20 PST, completed, 16 clips kept under lxd). No job is left.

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

- CPU reference `plain` (authors' code unedited, both ex4 pictures as plain references, 448x256, 124 frames): y0
  115.75, lowest 112.64 at frame 101, last 121.68, ratio 0.973, 0 frames. Not dark.
- Job 456 (chain lxz) failed exit 6 on my own script: the pipeline snaps every canvas to 768 on the short edge
  (`_resolve_explicit_canvas`: "canvas 256x448 resolved to 768x1344"), the driver's frame-shape assert failed
  (`AssertionError: ((124, 1152, 1344), dtype('uint8'))`), no clip kept. Fixed in the driver: for the sized clips it
  replaces `pipeline._resolve_explicit_canvas` for the call; a failed clip is recorded and the next one runs.
- No arm at main's dynamic-length value: it turns `dit_fsdp` on for ref2va on a 4x8 and needs an FSDP weight leaf that
  does not exist for the LightX2V reference adapter (cold conversion 280-450 s, 63 G): not possible in a 600 s job.
- The pictures' own luma (full range): ex4 first 127.0, last 125.8, ex4 sheet 109.7; ex2 first 71.6, last 71.5, ex2
  sheet 127.9. The sheet-only clips (job 434) render at 78-80 from frame 0: a sheet is no frame of the clip, so no lead.
- Coordinator's 10:31 PST gate (user msg 2848's jobs first): met, /home/smarton/fasth3/private/urgent-2848-submitted
  exists since 10:24 PST; job 456 ended failed after running, not pulled: no resubmit.

## Job 477 (chain lxy): the size and length ladder, ex4 at full brightness, dddd
y0 / lowest / frames under 0.85 x frame 0 (lossless yuv; meas/lxz.jsonl):
- sa-d (448x256 x 124 anchored): 120.57 / 118.76 at 101 / 0 (0.985 x). CPU twin `anchored`: 121.10 / 119.01 / 0.
  cmp1227.py: final latent PCC 0.9881 (per latent frame 0.974-0.999), start noise equal, picture rows PCC 0.9999.
- sp-d (448x256 x 124, both pictures plain): 114.55 / 112.27 at 101 / 0. CPU twin `plain`: 115.75 / 112.64 at 101 / 0.
- sl-d (448x256 x 158 anchored): 120.43 / 118.98 / 0 (0.988 x).
- ha-d (896x512 x 124 anchored): 121.83 / 120.13 / 0 (0.986 x).
- f124a-d (1344x768 x 124 anchored, sequence 42014, rung 46848): 121.61 / 119.60 / 0 (0.983 x).
- fp-d (1344x768 x 158, both ex4 pictures plain, sequence 52206, rung 55296): 75.64 at frame 0, last 78.94, 0 frames
  by RULE, but the whole clip sits about 49 grey levels under the pictures (125.05).
- f22a-d: not runnable, `ValueError: num_frames 22 aligns to 22 (0.92 s); served lengths are 107 to 362 frames`.

## Reading (W)
- The port matches the authors' code at 448x256 x 124 in both layouts.
- Dark needs all three: 1344x768, 158 frames (47 video latent frames, sequence 52206), ex4's pictures at full
  brightness. 1344x768 x 124, 896x512 x 124 and 448x256 x 158 hold; bright ex2 anchors hold at 1344x768 x 158.
- It is not the anchored layout: both pictures plain at 1344x768 x 158 renders the whole clip at 76-79, the sheet-only
  clips at 78-80. With anchors the two ends are pinned to 121 and the middle falls to that level (65-69).
- The bucket rung is no lead: the jobs ran bucketed (`dynamic_length` False, as serving must for this adapter: no FSDP
  leaf); the dark clip's rung 55296 is the rung of every 1344x768 x 158 clip that holds (x2a-d, bx2a-d, da-d, 1115's).
- Not settled: model's own at that size (the adapter past 124 frames) or our device path at 52k rows. A CPU reference
  there takes days; the five device jobs are used. Follow-up in result.json (run 4580).
- F: no code change (cause not shown to be ours). Text only: serving keeps H3_ANCHORED_REFS off for LightX2V reference
  mode; first+last pictures with no subject reference go to first+last-frame mode (holds ex4 at 121).

Page: /home/smarton/fasth3/private/lx-ref-dark/index.html (TEXT.html rewritten 11:26 PST).
Paths written outside the worktree, task folder and data folder: /home/smarton/fasth3/private/lx-ref-dark/* and run
folders 4500, 4513, 4545, 4565, 4580. None under /home/smarton/sulphur, a served tree, chat-run or chat-int.
