# Task 2083: off-by-default key that evens out the 17-frame anchor step (notes)

## State (16:43 PST 12-17)
- Code: `models/tt_dit/pipelines/minimax_h3/anchor_fade.py` written (class `AnchorFade(height, on_frames)`).
  Still to do: `ANCHOR_FADE_ENV = "MINIMAX_H3_ANCHOR_FADE"` in policy.py, the hook at the end of
  `_decode_on_frames` in pipeline_minimax_h3.py (yuv420 only, key unset = today's return value), one CPU test.
- Drivers in scratch/: `run2083.sh <args>` (runs scratch/$PY through fasth3-cpu with build eead2da1685c),
  `proto2083.py <in.yuv> <out prefix>` (rows as one JSON line + `<out>.yuv`), `look2083.py <off> <on> <tag> <dir>`.
- Inputs: /home/smarton/fasth3/data/t2080/out/{b/frames/ctl-s42.yuv, hf/frames/hf8-s4[234].yuv, lx/frames/lx4-s42.yuv}
- Outputs: /home/smarton/fasth3/data/t2083/out/<clip>-on.yuv, rows-<clip>.json; pictures in
  /home/smarton/fasth3/private/anchor-step/.

## Item 1 rows (peaks on 17k of 14, lag-17, 2nd diff at 17k / elsewhere; rail | reel)
- flash-j432 off: 14, 0.949, 1.945/1.034 (1.88x) | 12, 0.853, 3.766/1.701 (2.21x)
             on : 0, 0.913, 0.494/0.959 (0.52x) | 1, 0.778, 0.707/1.548 (0.46x); Y-PSNR min 47.21 mean 55.05
- hf8-s42 off: 14, 0.941, 2.246/0.972 (2.31x) | 13, 0.872, 3.369/1.465 (2.30x)
          on : 0, 0.878, 0.569/0.898 (0.63x) | 1, 0.784, 0.667/1.33 (0.50x); PSNR min 47.4 mean 55.6
- hf8-s43 off: 14, 0.94, 2.271/0.97 (2.34x) | 13, 0.886, 3.584/1.496 (2.40x)
          on : 0, 0.861, 0.594/0.892 (0.67x) | 3, 0.651, 1.134/1.375 (0.83x); PSNR min 47.24 mean 55.56
- hf8-s44 off: 14, 0.957, 2.317/0.978 (2.37x) | 12, 0.883, 3.367/1.477 (2.28x)
          on : 3, 0.728, 0.671/0.905 (0.74x) | 1, 0.763, 0.747/1.346 (0.56x); PSNR min 46.91 mean 55.53
- lx4-s42 off: 13, 0.951, 1.318/0.779 (1.69x) | 12, 0.917, 2.9/1.378 (2.10x)
          on : 0, 0.939, 0.44/0.733 (0.60x) | 0, 0.923, 0.499/1.259 (0.40x); PSNR min 47.56 mean 56.45
- All five: 42 frames changed (14 marks x 3), every other frame byte-equal; about 41-43% of a mark frame's
  pixels edited. lag-17 stays high because the marks are now dips (less change than elsewhere).
- Look (Flash f17, f119): edits on the still background and the hedgehog's still belly; no ghosting or
  double edges on the moving head, arms, rabbit.

- Look (hf8-s43 rabbit f119, lx4-s42 hedgehog f119, flash rail x16 crops with key on): edits only on still
  background blocks; characters as decoded; no ghosting or double edges.

## State 16:50 PST
- Code commit a7dc0e917d14 (anchor_fade.py, policy ANCHOR_FADE_ENV, hook in `_decode_on_frames`, CPU test; test passes).
  Committed with `SKIP=check-models-do-not-import-tests` (hook flags pre-existing models/tt_dit/tools/diffvae_bench.py:756,
  an LTX file, not ours to fix).
- Pairs done: 65 files in /home/smarton/fasth3/private/anchor-step/ (per clip -pair.mp4, -rail-x4.mp4, -reel-x4.mp4,
  edit maps, character sheets, x16 off/on rail and reel crops).
- Detached `proof2083` (ttp checks --tests <test> --base origin/ltx-rt): log/rc in the run dir of run 8495.

## Next
1. `ttp note "FIRST: ..."` + `ttp obligation progress o1133` + `ttp obligation receipt o1133 "<evidence>" --milestone anchor-step-rows`.
2. blx04 job (kit in tt-project/t2083/, from tt-project/t2080/drive2080.py ctl arm: key unset, then set; frames sha of
   the unset arm starts 3531904d5342147f; sound byte-equal; set arm rows as item 1).
3. slop, ponytail lane, `ttp checks`, land branch off origin/ltx-rt with a7dc0e917d14 only, `ttp push --detach`,
   landed note, result.json.

## State 16:56 PST (5th compaction)
- FIRST note posted 16:52 PST; `ttp obligation progress o1133` and the receipt for milestone anchor-step-rows recorded.
- Test proof: detached `proof2083` rc 0, "base fail, head pass" (run 8495 compare/tmpl63xf8qd/checks-compare.json).
- Land branch `ttp/t2083-off-by-default-key-that-evens-out-the-17-land` = origin/ltx-rt 5a288021fcf4 + one commit
  L = af5c0ae0ab62079bbbcfb46cfb02e239dcf5a1d7 (cherry-pick of a7dc0e917d14; 143 added lines, models/ only).
- Build for L: /home/smarton/fasth3/data/builds/91b739f8f40b (key of 5a288021fcf4, the same build as job 432).

## Next (exact)
1. Tree: `git archive af5c0ae0ab62 | tar -x -C /home/smarton/fasth3/data/t2083/tree-af5c0ae0ab62`, TREE_COMMIT file.
2. Kit in tt-project/t2083/ (copies of tt-project/t2080/: drive2083.py with arms off,on, key set only around arm on,
   `out.audio` kept as sound/<arm>-s42.npy, no seconds in the rows; job2083.sh phase k; env2083.yaml; job-k-N.spec;
   blx04-submit.sh; chain2083.sh), copied to /home/smarton/fasth3/data/t2083/kit/, `ttp killscan`, then
   `ttp detach chain2083 --idle-ok "waits on the blx04 broker" --results '<out>/k/*-s42.json' -- bash <kit>/chain2083.sh k k k`.
3. After the job: off arm frames sha starts 3531904d5342147f; on arm = item 1's rows, other frames byte-equal to off;
   sound npy byte-equal; `ttp note "ROWS ..."`.
4. `ttp slop`, ponytail lane, `ttp checks` on the land head, `ttp push --detach` from the land branch, landed note,
   result.json (name the skipped pre-commit hook and its pre-existing cause).

## State 17:01 PST (6th compaction)
- Kit committed a49054f316d0 (tt-project/t2083/), copy in /home/smarton/fasth3/data/t2083/kit/; tree for the job
  /home/smarton/fasth3/data/t2083/tree-af5c0ae0ab62 (git archive of L).
- Chain detached as `chain2083` (pid 1507638): blx04 broker job 487 submitted 16:58 PST (spec job-k-1, arms off,on,
  one job). Log $TTP_RUN_DIR/chain2083.log, rc $TTP_RUN_DIR/chain2083.rc, results /home/smarton/fasth3/data/t2083/out/k/
  (off-s42.json, on-s42.json, frames/, sound/, complete-k or failed-k).
  retry_when: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/8495/chain2083.rc
- Coordinator update 16:56 PST: go ahead with the job, review and landing; landing announced likely 18:10 PST, 20:10
  at the latest. Route: if blx04 had not taken the job by 17:30 PST, yyz2-c21u08's broker only if it has the build and
  Flash weights (not needed: blx04 took it). ROWS note gets two more lines: (a) the key hides the step after the decode
  and does not remove its cause in the latents; (b) Console's seed 42 file
  /home/smarton/chat-run/master-1217/console/hh/s42.mp4 (read only) beside the key-on clip through the default export,
  file against file, labelled not like for like against raw frames.
- Milestone anchor-key-landed (o1133, due 20:10 PST): L an ancestor of origin/ltx-rt and posted with its device rows
  (key unset frames equal today's, sound byte-equal with the key on); then
  `ttp obligation receipt o1133 "<evidence>" --milestone anchor-key-landed`.
- `ttp slop --diff 5a288021fcf4..af5c0ae0ab62`: one line, "models: magic +11" (the fade's constants; no block).

## Next (exact)
1. Ponytail lane on L (fresh subagent, verdict to $TTP_RUN_DIR/ponytail.json); plain `ttp checks` on the land head.
2. Console line: key-on clip through the default export against Console's s42.mp4, rail | reel rows on both files.
3. Job 487 rows: off-s42.json frames_sha256 starts 3531904d5342147f; on-s42.yuv against off (42 frames changed, rest
   byte-equal, item 1 rows); sound_sha256 equal; look; `ttp note "ROWS ..."`; `ttp obligation progress o1133`.
4. `ttp push --detach` from the land branch; `ttp note "landed: <sha> ..."`; milestone receipt; result.json.

## State at 17:12 PST 2026-12-17 (run 8495, after the 7th compaction)

Done:
- Item 1 (CPU, five kept clips): all pass, ratios 0.40-0.83x (limit 1.2x), 42 of 243 frames changed, the rest byte-equal.
- Item 2 (blx04 broker job 487, 16:58-17:01 PST, exit 0, tree af5c0ae0ab62): key unset frames sha
  3531904d5342147f... = job 432's; key on frames sha 05ca38aa6409..., byte-equal to the CPU output
  `/home/smarton/fasth3/data/t2083/out/flash-j432-on.yuv`; sound sha 5cab28dfa3a7... in both arms (npy files byte-equal).
  Outputs: `/home/smarton/fasth3/data/t2083/out/k/`.
- Console line (file against file, not like for like against raw frames), driver `scratch/console2083.py`,
  output `/home/smarton/fasth3/data/t2083/out/console/`:
  key unset file rail 2.61x | reel 2.52x; key on file 0.76x | 0.79x; Console s42 file 1.53x | 2.26x (lag-17 0.01-0.02).
- ROWS note posted about 17:08 PST. Obligation o1133 progress recorded.
- Review: ponytail verdict pass on af5c0ae0ab62 (`state/runs/8495/ponytail.json`), two notes for a follow-up:
  `anchor_fade.py:29` converts `luma[2]`, never read; the `_STILL` comment (lines 18-20) should say the sum of both
  sides against `2 * _STILL` and the 8 blocks around.
- Plain `ttp checks` on af5c0ae0ab62: 4 checks passed (17:09 PST, on yyz2-c31u02).
- `ttp push --detach` started 17:11 PST from the land branch (the worktree stays on the land branch while it runs):
  marker `/home/smarton/fasth3/tt-metal/tt-project/state/pushes/t2083-20261218-011115-2522100.json`.

Next step, exactly:
1. `tt-project/harness/bin/ttp push --result <marker> --pushed` (0 landed, 1 running, 3 finished without pushing).
2. Landed: `git fetch origin ltx-rt`; `git merge-base --is-ancestor af5c0ae0ab62 origin/ltx-rt` (or the rebased sha in
   the push log); `ttp note "landed: <full sha> ..."`;
   `ttp obligation receipt o1133 "<evidence>" --milestone anchor-key-landed`; `tp-commit --check`; result.json.
3. Not pushed: read the last lines of the push log, fix, and push again (a changed head needs the ponytail verdict
   on the new head).

## Landed, 17:15 PST 2026-12-17

- `ttp push` landed af5c0ae0ab62079bbbcfb46cfb02e239dcf5a1d7 on origin/ltx-rt (5a288021fcf4..af5c0ae0ab62, its 4 checks
  passed on yyz2-c31u02).
- `landed:` note posted 17:15 PST; obligation o1133 receipt for milestone anchor-key-landed recorded.
- Nothing is left to run. Follow-ups are in result.json: the default-on change after ltx-rt-mac's look, the two
  review notes on anchor_fade.py, and the cause in the latents (not part of the key).
