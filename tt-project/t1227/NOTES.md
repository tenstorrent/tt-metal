# Task #1227 notes (state at 10:45 PST 12-03, run 4565)

Head 51a4e808fa4c = origin/ltx-rt, no code change. Device use: jobs 426, 434, 443, 456 (about 11.3 of 30
box-minutes) and the 5th and last, job 477 (chain `lxy`, submitted 10:41 PST). No job is left after it.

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

## Open: port or model at size (job 477, chain lxy)
Run folder 4565: lxy.rc, posty.rc. Plan `sa-d` (448x256 x 124 anchored, the CPU reference's pictures and noise),
optional in this order: `sp-d` (448x256 x 124, both pictures plain: twin of CPU `plain`), `fp-d` (1344x768 x 158, both
pictures plain), `f22a-d` (1344x768 x 22 anchored), `ha-d` (896x512 x 124 anchored), `f124a-d` (1344x768 x 124
anchored), `sl-d` (448x256 x 158 anchored). `posty` then runs postsz1227.sh: clips/lxd-<tok>-s44.mp4, meas/lxz.jsonl,
meas/lxz-first.jsonl, look/strip-<tok>.png under /home/smarton/fasth3/private/lx-ref-dark.

Next step when it ends (`test -e tt-project/t1227/lxy.done`, then posty.rc):
1. `cat tt-project/t1227/lxy.results`; a failed job: quote its last 20 log lines and first error line. A failed clip:
   `grep "clip failed" /home/smarton/fasth3/data/t1227/out/lxd/setup.jsonl`.
2. Read `luma_first_look` and `warnings` in /home/smarton/fasth3/data/t1227/out/lxd/lxd-<tok>-s44.json and
   meas/lxz.jsonl; look at look/strip-<tok>.png.
3. Reading:
   - sa-d or sp-d dark while the CPU twins hold: a port difference at every size. Compare the device's final rows
     (lxd-sa-d-s44.rows.npy; row order from lxd-sa-d-s44.noise-video.npy against ref/noise-video.pt) with the CPU's
     final latent (ref/ex4-anchored-s44/forward03.pt: x - (timestep/1000) * v). No device job is left: the capture
     that says where is a follow-up.
   - sa-d and sp-d hold: the port matches the authors' code at 448x256. fp-d says whether the anchored layout (ours,
     task 1115's) or the size brings the darkening: fp-d holds -> the anchored position ids at full size (fix: pack
     first+last pictures as plain references or refuse anchors in LightX2V reference mode); fp-d dark -> the size
     with ex4's pictures whatever the layout (model at size, or port at size: a CPU reference at the smallest dark
     size says which; 1344x768 x 22 about 4.3 h, through fasth3-cpu). The ladder says area or length.
4. page1227.py reads meas/lxd.jsonl only: add lxz.jsonl (line 39) and the ref-plain rows if they go on the page.
   Rewrite TEXT.html, rerun `page1227.py /home/smarton/fasth3/private/lx-ref-dark`.
5. Hand-off: W, J, A, F, S, X first in `message`; cells serving-read, kept-records, ddss, plain-plus-anchors,
   ex2-anchors, fix; list the paths written outside the worktree, task folder and data folder
   (/home/smarton/fasth3/private/lx-ref-dark/*, run folders 4500, 4513, 4545, 4565) and say none is under
   /home/smarton/sulphur, a served tree, chat-run or chat-int. tp-commit the task folder; `tp-commit --check`.
   Fix candidate if not ours or not found: keep anchored pictures off for LightX2V reference mode (serving's switch
   is already off); first+last pictures with no subject reference go to first+last-frame mode (holds ex4 at 121).
