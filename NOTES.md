# t916 state at 17:20 PST 11-28 (run 3561) - FINISHED; this section replaces everything below

## Outcome: measured, default kept OFF, nothing pushed
- Code commit 54ca1fdc397 (LoFi default for the LightX2V fl2v adapter, per request) stays on this branch only
  (on old tip 1422dcc51df; origin/ltx-rt is now 82a371afa76, so a landing needs a cherry-pick, tests, ponytail, checks).
- Jobs, all clean: 134 (text arms, tree ec0764d3526), 185 (image arms, 1 dense + 3 sparse, tree f511320c66b),
  188 (dense reference, Sol off).
- Whole clip HiFi2 -> LoFi (means of seeds 0,1): 10 s text 9.36 -> 8.24 s; 6 s text 5.28 -> 4.81; 10 s image
  10.21 -> 8.98; 6 s image 6.03 -> 5.63.
- Verdict: image cells pass (VBench level or higher, background rows level against HiFi2, look clean).
  Text cells fail: VBench background_consistency lower with LoFi on all 4 seeds (10 s: 0.9785 -> 0.9737,
  0.9552 -> 0.9242; 6 s: 0.9699 -> 0.9661, 0.9656 -> 0.9568); their background-stability rows are level
  (ratio_own 1.11, 0.98, 0.74, 1.16) and the look is clean, so it is "not shown level", not a seen swim.
- Why not narrowed: text fails at both lengths (num_frames does not split it); an image-only default flips the
  fidelity at each text/image change and each flip releases the traces (unmeasured cost, no budget for the device test).
- Sheet: /home/smarton/fasth3/private/lofi-lightx2v-sheet/index.html (verdict and background sections on top).
- Background rows: /home/smarton/fasth3/data/t916/bg/rows.jsonl, table.txt (tt-project/t916/bg916.py), viz/.
- Follow-ups handed off: (1) image-only default with traces that survive a fidelity change + swap device test;
  (2) text cells on 5 seeds to settle VBench background.

# t916 state at 11:56 PST 11-28 (run 3529) - this section replaces everything below

## Where it stands
- Code: ONE commit 54ca1fdc397 on origin/ltx-rt 1422dcc51df (rebased in run 3529; old head tag t916-rebased-6-pre).
  The tip replaced `LIGHTX2V_LORA_STEM` by `LIGHTX2V_SOL_PRESETS`; `_ring_matmul_lofi` now reads it and is True only
  for the fl2v adapter ("lightx2v"), not the reference adapter ("lightx2v-ref", not measured). 88 added lines.
  CPU: `TTP_NO_DEVICE=1 ttp clip -- bash tmp/cpu916.sh <mm_fidelity, sol_schedule, trace_release, adaln_precompute,
  policy, step_cache test files>` 276 passed. `ttp checks --target origin/ltx-rt`: 4 checks passed on 126029ead615
  (the 5x rerun of added tests was skipped by the harness: its unit script collects none of them).
  `ttp slop --diff`: nothing. Ponytail lane (opus): verdict pass on 54ca1fdc3976c7f90800e63144c0f967649fac6d
  (state/runs/3529/ponytail.json; first verdict on f511320c66b failed on 3 findings, all fixed: trace-release test
  fakes, two stale comments).
- NOTHING IS PUSHED. Msg #1532 (11:48 PST): no speed default lands before its row on the background-stability
  sheet (tool: /home/smarton/fasth3/private/background-stability/TOOL, sheet index.html beside it; the folder
  exists since 11:42 PST but was empty at 11:55 PST). Row wanted per cell: LoFi against the default, and against
  dense full-resolution steps, same seeds; static background under camera motion; start-frame jobs.
- Job 134 (tree ec0764d3526; image jobs still 2 dense + 2 sparse), means over seeds 0,1, HiFi2 -> LoFi wall (saved):
  10 s text 9.36 -> 8.24 (1.12), 10 s image 10.85 -> 9.60 (1.25), 6 s text 5.28 -> 4.81 (0.47),
  6 s image 6.27 -> 5.71 (0.56). Forwards: 7.70 -> 6.67, 8.92 -> 7.65, 4.19 -> 3.74, 4.83 -> 4.29.
  Records out/tip/results.jsonl; first pass data/t916/sheet/summary.json; sheet private/lofi-lightx2v-sheet.
- Since #974 image jobs run 1 dense + 3 sparse by default, so the image cells are rerun: detached `chain916d`
  (state/runs/3529/chain916d.*; `chain916.sh f511320c66b7... chain916d tip1 fl2v 1,3`), snapshot
  data/t916/tree-f511320c66b7 (differs from 54ca1fdc397 only by two comments and a test file), one preemptable 600 s
  job, 13 gens, clips out/{hifi,lofi}/f{243,158}/tip1/fl2v_s{0,1}.mp4, records out/tip1/results.jsonl. It waited on
  sulphur's blx04 hold (announced until 12:15 PST; submit wrapper exits 75 meanwhile).
- Detached `post916d` (state/runs/3529/post916d.*): after chain916d.done -> sheet916.py measure, vb916.py list tip1,
  fasth3-score --list vb/list.tip1, vb916.py sum, sheet page.
- Scoring of the 16 job-134 clips: `post916c` (run 3484) and `score916x` (run 3529) both walk vb/list.tip on blx04's
  4 shared places (exabox route not usable). At 11:55 PST 2 of 16 had VB lines (10 s text s0, both arms); slow
  (1919 s and 5582 s a clip in the queue).
- Looks done on stills (mid and lowest-PSNR frame + 2x crop, montages in data/t916/tmp/look/): 10 s text and 6 s
  text, seeds 0 and 1: both arms clean, no tile seams, no block artifacts, no visible softness; the arms are
  different samples of the same scene. Image cells: look at the tip1 pairs.
- Served sound, HiFi2/LoFi: 10 s text -21.8/-20.9 LUFS, 6 s text -17.2/-18.1, no clipping, sound-picture offset 0.
- Dense reference for the background rows: detached `chain916e` (state/runs/3529/chain916e.*; starts when
  tt-project/t916/chain916d.done exists: `wait916.sh ... chain916.sh f511320c66b7... chain916e ref t2v,fl2v 1,3
  dense`): Sol off (`H3_SOL_ATTN=0`) at HiFi2, 4 cells x seeds 0,1, 13 gens, clips
  out/dense/f{243,158}/ref/{t2v,fl2v}_s{0,1}.mp4, records out/ref/results.jsonl. Not scored on VBench (the
  VBench reference is the HiFi2 arm). Text LoFi/HiFi2 clips are from job 134's tree (ec0764d3526), the dense
  ones from f511320c66b: say so beside the text rows.
- Optional ref2va 10 s cell: skipped (needs the reference adapter = a second model load).

## Next
1. `ttp detach --check` on post916d.rc and score916x.rc (run 3529). chain916d failed: quote the last 20 log lines
   and the first error line; else read tt-project/t916/chain916d.results and out/tip1/results.jsonl.
2. Table for the image cells on 1 dense + 3 sparse (forwards and whole clip apart, set-up apart, reconcile line).
3. First pass + look at the tip1 pairs (montage.py), VBench per cell (vb/vbench.txt), served sound.
4. Background-stability row per cell with the TOOL; a cell that swims does not land.
5. Land only if every cell passes (a mixed default thrashes traces; else narrow by num_frames or keep off):
   rebase if ltx-rt moved (tests, ponytail on the exact head), push the code commit alone with `ttp push --detach`
   from a branch without the notes commits; `ttp note "landed: ..."`; gap row; note to sulphur (off switch
   `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`; a LightX2V <-> HyperFlow swap pays one eager clip and a recapture per
   bucket); `ttp obligation receipt o93`.

# (older) t916 state at 08:47 PST 11-28 (run 3484)

## Where it stands
- Code: ONE commit ec0764d3526 on origin/ltx-rt c4776d4f357 (rebased clean in this run; old head tag
  t916-rebased-5-pre): LightX2V runs the ring attention matmuls at LoFi by default, set per request from the LoRA
  (`_ring_matmul_lofi`); a fidelity change between requests releases the denoise traces. Off switch
  `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`. CPU: `ttp clip -- bash tmp/cpu916.sh
  models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py
  models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py` 70 passed.
- Job 090 (chain916b, old head) failed on the DRIVER: `RuntimeError: audio CCL is not prepared for this
  decoder/shape; warm before capture` (vocoder_ltx.py:497) at the first 10 s clip after 6 s clips: the 6 s audio
  decode trace was still live. Fixed in drive_t916.py (`_audio_trace` at the length change, from #941's driver) and
  the 10 s blocks now run first. Its 4 LoFi 6 s clips are kept: copy in out/lofi/f158/tip090, records in
  out/tip/results.job090.jsonl (wall 4.82/4.79 s text, 5.73/5.68 s image).
- Kernel cache: data/t772/jit was deleted by #975's clean-up; run916.sh now uses data/t916/jit (seeded by
  tt-project/t916/jitseed916.sh from t974, t977, t960, t962, t946: 167 kernel dirs). Weights links all resolve.
- Device job now: blx04 broker job 134 (submitted 08:44 PST; one model load, preemptable, 600 s) by the detached
  chain `chain916c` (log and rc in tt-project/state/runs/3484/chain916c.*; state in tt-project/t916/chain916c.*).
  Snapshot /home/smarton/fasth3/data/t916/tree-ec0764d3526c, build of worktrees/t941. Blocks in order: 243 image
  lofi, 243 text lofi, 243 text hifi, 243 image hifi, (audio trace swap) 158 image hifi, 158 text hifi, 158 text
  lofi, 158 image lofi. Seeds 0 and 1, each block behind one untimed clip. If time runs out the last blocks
  (lofi 158) are lost: job 090's lofi 158 clips are still in out/lofi/f158/tip and stand in (say so).
  Records: out/tip/results.jsonl; `out/tip/done` only if every block ran.
- Post-processing: detached `post916c` (state/runs/3484/post916c.*): waits for chain916c.done, then first pass +
  served-export sound + sheet, VBench of the tip clips through fasth3-score --list, vb916.py sum, page again.
- 10 s text look (old-tree pairs, done 08:45 PST): no tile seams or block artifacts in the LoFi frames or 2x crops
  (seeds 0 and 1); the arms are different samples of the same scene; at seed 0's lowest-PSNR frame the HiFi2 fox
  has a ghost third ear and the LoFi fox does not. Passes the look.
- Old-tree numbers (10 s text): forwards 7.66 -> 6.65 s; whole clip 10.77 -> 8.36 s of which 1.38 s is host decode
  joining; VBench not significantly worse; served loudness -21.8 / -20.9 LUFS, no clipping.
- `ttp slop --diff origin/ltx-rt..ec0764d3526` ran in run 3484: nothing flagged. Still to run at the wake: the
  opus lean-code review (verdict to $TTP_RUN_DIR/ponytail.json) and `ttp checks --target origin/ltx-rt`; they
  were not started beside job 134 (host load moves the decode timing; the coordinator wanted the slot back).

## Next step (the wake after post916c ends)
1. `ttp steer`; `cat tt-project/t916/chain916c.results; tail -30 tt-project/state/runs/3484/post916c.log`.
   Job failed: quote the last 20 lines and the first error line of /var/log/tt-device-broker/2026-11-28_164449_134.log
   and /home/smarton/fasth3/data/t916/out/tip/batch/run.last.log before naming a cause.
2. Timings: `python -I tt-project/t916/fasth3_ab.py table /home/smarton/fasth3/data/t916/out/tip/results.jsonl
   --reconcile <frames>.<task>.hifi <frames>.<task>.lofi forwards | tt-project/harness/bin/fasth3-reconcile` per
   cell; forwards and whole clip apart; check `fidelity_in_force` and that the arms' clips differ (md5).
3. Quality per cell (lofi-10s-text, lofi-10s-image, lofi-6s-text, lofi-6s-image): first pass in
   /home/smarton/fasth3/data/t916/sheet/summary.json; look at the pairs and 2x crops of
   /home/smarton/fasth3/private/lofi-lightx2v-sheet/index.html (png/ beside it; Read them); VBench in
   /home/smarton/fasth3/data/t916/vb/vbench.txt; served loudness, clipping, noise per arm.
4. Verdict: VBench not worse than HiFi2 plus the look; audio by its own quality. The default covers every LightX2V
   length: keep it only if every cell passes, else narrow `_ring_matmul_lofi` by num_frames or keep it off
   (`no_push`).
5. Passing: opus lean-code review, `ttp checks --target origin/ltx-rt`, `ttp note --to sulphur` (setting, numbers, off switch; a LightX2V <-> HyperFlow swap pays one eager clip
   and a recapture per bucket; `[Authored by AI]`), fasth3-gap-row if a row is ours, `ttp obligation receipt o93`,
   result.json with `message` (the chat answer) for the daemon's review.

# t916 state at 06:45 PST 11-28 (run 3453) - this section replaces everything below

## Where it stands
- Code: ONE commit 305a351a65e on origin/ltx-rt 2ce21e3fcac: LightX2V runs the ring attention matmuls at LoFi by
  default, set per request from the LoRA (`_ring_matmul_lofi`); a fidelity change between requests releases the
  denoise traces. Off switch `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`. CPU: `tmp/cpu916.sh
  models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py` 16 passed. Old heads: tags t916-prebase, t916-rebased-4.
- Not judged yet: no cell has passed. Nothing is landed and no note went to sulphur.
- Device job: blx04 broker job 090 (queued 06:40 PST; one model load, preemptable, 600 s), submitted by the detached
  chain `chain916b` (tt-project/t916/chain916.sh <sha>; log and rc in tt-project/state/runs/3453/chain916b.log/.rc,
  state in tt-project/t916/chain916b.state/.results/.done). It runs the snapshot
  /home/smarton/fasth3/data/t916/tree-305a351a65e5 on the build of worktrees/t941 (same ttnn and tt_metal).
  Both arms in one process as blocks (drive_t916.py ORDER): lofi 6 s text, 6 s image, 10 s image; hifi2 the same
  three, then 10 s text; lofi 10 s text last. Seeds 0 and 1, each block behind one untimed clip.
  Records: /home/smarton/fasth3/data/t916/out/tip/results.jsonl (`fidelity_in_force` per clip); clips under
  out/<hifi|lofi>/f<frames>/tip/. `out/tip/done` exists only if every block ran. A preempted job is resubmitted by
  the chain (up to 3 tries) and resumes; a job that ran to its own end is not.
- Post-processing: detached `post916b` (tt-project/t916/post916.sh; log and rc in state/runs/3453/post916b.*): waits
  for chain916b.done, then first pass + served-export sound + sheet (sheet916.py), VBench of the tip clips through
  fasth3-score --list, vb916.py sum, page again. Exit 5 = no tip clips from both arms.
- Old-tree data (10 s text only, 2 steady clips an arm): forwards 7.66 -> 6.65 s; whole clip 10.77 -> 8.36 s of which
  1.38 s is host decode joining (host load, not LoFi); VBench not significantly worse; served loudness -21.8 / -20.9
  LUFS, no clipping; first pass PSNR 23.86 / 20.52 dB, PCC 0.961 / 0.943, audio cosine 0.957 / 0.866.

## Next step (the wake after post916b ends)
1. `ttp steer`; `cat tt-project/t916/chain916b.results; tail -30 tt-project/state/runs/3453/post916b.log`.
   Job failed: quote the last 20 lines and the first error line of /var/log/tt-device-broker/2026-11-28_144027_090.log
   and /home/smarton/fasth3/data/t916/out/tip/batch/run.last.log before naming a cause. Out of time with blocks
   left (no `done`): one more job resumes (`bash tt-project/t916/chain916.sh <sha>` again after removing
   chain916b.done; never more than 600 s).
2. Timings: `python -I tt-project/t916/fasth3_ab.py table /home/smarton/fasth3/data/t916/out/tip/results.jsonl
   --reconcile <frames>.<task>.hifi <frames>.<task>.lofi forwards | tt-project/harness/bin/fasth3-reconcile` per
   cell; forwards and whole clip apart; check `fidelity_in_force` and that the arms' clips differ.
3. Quality per cell (lofi-10s-text, lofi-10s-image, lofi-6s-text, lofi-6s-image): first pass in
   /home/smarton/fasth3/data/t916/sheet/summary.json; look at the pairs and 2x crops of
   /home/smarton/fasth3/private/lofi-lightx2v-sheet/index.html (the frames are files beside it; Read them);
   VBench in /home/smarton/fasth3/data/t916/vb/vbench.txt (tip pools); served loudness, clipping, noise per arm.
4. Verdict: VBench not worse than HiFi2 plus the look; audio by its own quality. The default covers every LightX2V
   length: keep it only if every cell passes, else narrow `_ring_matmul_lofi` by num_frames or keep it off
   (`no_push`, an `open condition:` line).
5. Passing: amend the code commit's message with the measured caveats (SKIP=check-models-do-not-import-tests), note
   to sulphur (setting, numbers, off switch, a LightX2V <-> HyperFlow swap pays one eager clip and a recapture per
   bucket), `ttp slop --diff origin/ltx-rt..HEAD`, the opus ponytail lane, `ttp checks --target origin/ltx-rt`,
   `bin/fasth3-gap-row` if a row is ours, tp-commit the chain916b.* files, `ttp obligation receipt o93`, hand off
   for the daemon's review with the conclusion in `message` (clip time against 3.7 s, gap left).

# t916 notes (LightX2V, LoFi ring attention matmuls) - written 2026-11-27 20:18 PST

## State
- Code branch `ttp/t916-lightx2v-full-h3-at-10-s-lofi-ring-atten`: ef5371b7d66 on origin/ltx-rt 006e48b30d3.
  The LightX2V LoFi default, set per request from `lora_path` (Turbo pipeline `_ring_matmul_lofi`), the attention's
  `set_ring_matmul_lofi`, CPU tests in `models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py`.
  NOT judged yet: it covers every LightX2V length. If a cell fails, narrow it (pass num_frames to the hook) or
  revert it before the hand-off. Off switch: `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`.
  Commit needed `SKIP=check-models-do-not-import-tests` (the hook fails on base, models/tt_dit/tools/diffvae_bench.py:756, an LTX file not touched).
  Base check: with the 4 source files at 006e48b30d3 the test file errors at collection (ImportError LIGHTX2V_LORA_STEM).
- Measurement tree: 3d02500fd168 (`ttp/t916-measure-tree`, not for landing) = ltx-rt + #821's Sol schedule,
  snapshot /home/smarton/fasth3/data/t916/tree, binaries of worktrees/t772. Arms differ only by
  `MINIMAX_H3_SDPA_MM_FIDELITY=LoFi` in the job's environment.
- Drivers in tt-project/t916/ (fasth3-opt 43ffd4e2ee4, 69cb48ddbaa).
- Detached, run dir state/runs/3315:
  - chain916 (pid 1581672): device jobs hifi then lofi, at most 3 jobs. State tt-project/t916/chain916.state,
    .log, .results, .done (fail count). Clips /home/smarton/fasth3/data/t916/out/<hifi|lofi>/.
  - post916 (pid 2452342): waits for chain916.done, then sheet916.py measure, VBench lists through fasth3-score
    (d2 then dense), vb916.py sum, sheet916.py page. Log state/runs/3315/post916.log, rc post916.rc.
    A rerun resumes (same command).
- Outputs: sheet /home/smarton/fasth3/private/lofi-lightx2v-sheet/index.html; times
  /home/smarton/fasth3/data/t916/sheet/summary.json; VBench /home/smarton/fasth3/data/t916/vb/vbench.txt.
- Machine change ledger: blx04 #6504 (data and sheet folders).

## Findings so far
- Premise holds: transformer_block_minimax_h3.py sets ring LoFi only for pruned (adaln_curve) checkpoints.
- Sulphur swaps LightX2V and HyperFlow in place on a live transformer (ltx_server/hotswap.py h3_swap), so a
  construction-time default would leak or miss: the default follows lora_path per request. A change of fidelity
  releases the denoise traces and marks the buckets cold: a LightX2V <-> HyperFlow swap pays one eager clip
  and a recapture per bucket (say this in the note to sulphur). Sulphur's stem: h3.py TURBO_LORA, same as ours.
- Both SDPA ops hash `args.program_config` whole, so a fidelity change compiles a new program.
- The live switch (HiFi2 -> LoFi on a warm transformer) has no device run: only the CPU test and the first-request
  path (config changed before any compile, the same configs the lofi arm ran with). Say so.

## Next step (after post916 ends)
1. `cat state/runs/3315/post916.log | tail -40`; `cat tt-project/t916/chain916.results`. A failed job: quote the
   last 20 lines and first error line of /home/smarton/fasth3/data/t916/out/<arm>/batch/run.last.log first.
2. Check `fidelity_in_force` in each results.jsonl record; times from summary.json; reconcile with
   `fasth3_ab.py table <results.jsonl> --reconcile ...| fasth3-reconcile`.
3. Judge each cell (lofi-10s-text, lofi-10s-image, lofi-6s-text, lofi-6s-image): VBench not worse than HiFi2
   plus a look at the sheet's pairs and 2x crops; audio by its own quality after the served export.
4. Passing cells: keep (or narrow) ef5371b7d66; note to sulphur (`ttp note --reply f47e6425cc89b203` or
   `--to sulphur`), `[Authored by AI]`. Failing cells: stay off, numbers reported.
5. `ttp slop --diff 006e48b30d3..HEAD`, the opus ponytail lane, `ttp checks --target origin/ltx-rt`,
   `tp-commit --check`, `fasth3-gap-row` if it lands, result.json with `message`.
6. Nothing changed for orders o172 (#1332) and o174 (#1346): neither touches this task.

## 2026-11-28 02:47 PST (run 3414, after the 23:15 PST reboot)
- post916 relaunched with the same command: state/runs/3414/post916.{log,rc}. It resumes VBench of list.d2 (4 clips: 10 s text, both arms, seeds 0 and 1).
- The device chain is over: its 3 jobs (970, 974, 982) each ended exit 1 after 4 clips. First error line (run.last.log, hifi 472, lofi 467): `TT_THROW: Statically allocated circular buffers in program 9154 clash with L1 buffers on core range [0-0 - 10-3]`, thrown when the process starts its 2nd Sol shape (the L1 clash of #933/#941). Until #933's fix is on the tree: one Sol shape per job.
- Have: HiFi2 10 s text and 10 s image (seeds 0, 1); LoFi 10 s text only. No LoFi 10 s image, nothing at 6 s.
- 10 s text, steady clips (n=2): forwards 7.66 -> 6.65 s (-1.02 s; ms per forward 2238/1594 -> 1885/1438, dense/sparse). Clip 10.77 -> 8.36 s, but 1.38 s of that is host decode joining in the HiFi arm (0.03-2.79 s), not LoFi's. Parts sum to the clip, residue "other" 0.04 s. fidelity_in_force: hifi None, lofi MathFidelity.LoFi.
- post916.log's "a / b" sound figures are hifi / lofi (summary.json served_lufs hifi -21.8, lofi -20.9).
- Design: a default per length or per job type flips the fidelity between requests, and each flip releases the traces (one eager clip + recapture). So ef5371b7d66 (all LightX2V lengths) should land only when every cell passes; with 3 cells unmeasured it stays off (no_push) and a follow-up measures them.
- Next: tail state/runs/3414/post916.log; /home/smarton/fasth3/data/t916/vb/vbench.txt; look at the sheet pairs and crops; verdict for lofi-10s-text; result.json with message; follow-up for the 3 cells without LoFi data.
