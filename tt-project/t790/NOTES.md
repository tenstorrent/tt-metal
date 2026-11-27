# t790 notes (FastH3 Preview v1 on TT, plan #775 task D, order o93)

## State (code and weights as of 00:35 PST 2026-11-27; device part rewritten 02:01 PST)
- Code: worktrees/t790, branch ttp/t790-nvidia-s-sparse-trained-4-step-h3-checkp, commits 53f09ef0e83c and 349d4a3f814b (review fixes:
  a test the base already passed is dropped, one docstring) on f5a3c0431f34 (ltx-rt tip). Loader takes FastVideo `.diff`/`.diff_b` keys; the Turbo pipeline reads the bundle's
  rungs [999, 749, 500, 250] from adapter_manifest.json (4 forwards, video shift 12, audio shift 3).
  CPU: `bash tt-project/t790/cpu790.sh` 54 passed, 1 skipped at 349d4a3f814b; on the base the new tests fail.
  `ttp checks` on 53f09ef0e83c stopped at ltx-unit-tests.sh: 7 failures, all in test_ltx_dit_trace_reload.py
  (AttributeError), a file this change does not touch; run 3004's checks show the same file failing.
  Ponytail review (opus): no block finding; its fix (the redundant test) and nit (docstring) are in 349d4a3f814b.
- Weights: /home/smarton/models/fasth3-preview-v1-lora (revision f509e629374c; dense-datafree and vsa-datafree, sha256
  checked by dl790.sh). Licence: both repos carry MiniMax's H3 licence terms (see hf-meta in data/t790).
- Real adapters on CPU (check790.py): dense-datafree merges 447 targets, none missing, none of a wrong shape.
  vsa-datafree is refused: 50 `to_gate_compress.set_weight` keys belong to the VSA-H3 attention we do not have.
- FastVideo source read: data/t790/src/FastVideo (a04639f), fastvideo/attention/backends/video_sparse_attn_h3.py.

## What the tip lacks for VSA-H3 at 90% (the vsa90-step cell cannot be measured yet)
1. video tokens regrouped into (4,4,4) cubes of 64 (ours: 64 consecutive tokens, frame-major; #768 regroups for Sol)
2. top-k per head and query tile (k = ceil(0.1 * video tiles)) in place of Sol's mean + tau * std threshold
3. the gate branch: per block `to_gate_compress` (Linear 5376 -> 7168, no bias) times softmax(coarse scores) @ pooled V
4. fine softmax over the kept tiles only (Sol adds a pooled K/V term for the dropped ones)
5. partial edge tiles (variable block sizes)

## Device runs (rewritten 02:01 PST 2026-11-27, run 3028)
- First blx04 chain (main.plan, one unit per clip length) FAILED: jobs 745 and 755, exit 8. Cause from the log
  (data/t790/out/fasth3_f158/run.log, UTC): 08:24:40 "Cache does not exist. Loading PyTorch state dict.", 08:30:10
  "merged 447 targets", 08:32:15 "convert ... done in 125s", 08:32:24 "Writing cache to ...", then
  "[t790] fasth3 f158 rc=124 done=0 gens=0 run_s=575". No error line: base load plus merge took 330 s, so the
  64 G cache write got about 70 s before the job's 575 s budget ended. The cold fill does not fit one 600 s job.
- Fix: merge on CPU ahead of the job. `merge790.sh` / `merge790.py` (the pipeline's own `_read_safetensors`, same
  rounding seed) wrote /home/smarton/fasth3/cache-t790/merged/fasth3_dense_datafree_merged.safetensors, 61.7 G,
  sha256 539237c5fe87e916fa5535646781d765587f666dc8cf130f7ae8f1e6137a80e2 (merge 494 s on 8 threads, save 38 s).
  `run790.sh` passes it as T790_MERGED until the device cache entry exists, then deletes the file.
- Batching (msgs 1042, 1050, 1064): one job loads the model once and runs every clip length and seed that fits.
  `test_t790_drive.py` takes T790_FRAMES as a list; `run790.sh <model> <frames,frames> <reps>`; `batch.plan`
  has one unit, `fasth3 158,243 5`. Job count: blx04 2-3 jobs of at most 10 min (was 4 units of up to 4 jobs);
  exabox 1 run of up to 4 jobs of 10 min.
- blx04 (FastH3 only), started 01:59 PST: `ttp detach --idle-ok "waits on the blx04 broker" chain790c -- bash
  tt-project/t790/chain790.sh tt-project/t790/batch.plan`. Preemptable, behind users: the submit is refused while
  sulphur's blx04.test-hold exists (p1 task #7153); the chain retries every 45 s for up to 4 h. State and results:
  data/t790/chain/batch.{state,log,results,done}. (chain790b died at once: a missing results file ended the
  script under `set -e`; fixed in chain790.sh.) After the unit: post790.sh.
- exabox (10Eros-Max at 4 forwards, 158 and 243 frames, 5 seeds, one load), started 01:58 PST detached as x790sub:
  `tt-project/exabox/submit.sh tt-project/worktrees/t764tip tt-project/t790/x790.sh --with
  tt-project/t790/test_t790_drive.py --env T790_MODEL=eros4 --env T790_FRAMES=158,243 --env T790_REPS=5 --node auto
  --time 10 --repeat 4 --name t790-eros4`. Tree t764tip is built there and equals this task's base, so no build.
  The first submit (x790sub) was refused by the device lint, which read an echo text as a cache write; reworded.
  Second submit (x790sub2), 02:03 PST: run t790-eros4-1127T100319, Slurm job 240189 (node: see `submit.sh status`).
- Why this split: the FastH3 weight fill needs a device and about 64 G of cache write; on exabox (NFS about
  130 MB/s, convert about 340 s) it cannot fit a 600 s job, and the merged file cannot go through the tunnel.
  The "prepare job" recipe note the coordinator promised had not arrived by 02:01 PST. So FastH3 runs on blx04.
- 10Eros-Max on blx04 at 4 forwards, 10 s: already measured by #793 job 736
  (data/t793/out/eros4_f243_t2v/dense/results.jsonl, seeds 0-2): whole clip 10.205 / 10.427 / 9.681 s, denoise
  7.624 / 7.686 / 7.686 s, encoder 0.268 / 0.405 / 0.257 s, VAE 2.190 / 2.249 / 1.649 s, steps 1860-1893 ms.
  Not re-run. No 6 s 4-forward row exists on blx04 (step 1043-1049 ms from the 8-forward runs).
  Never compare an exabox number with a blx04 number as an A/B: the exabox run gives the 10Eros-Max clips for
  the quality compare and its own rows.
- Converted weights on blx04: /home/smarton/fasth3/cache-t790 (ledger #6379, expires 2026-11-29 00:13 PST).
  Remove when the device work is judged: `rm -rf /home/smarton/fasth3/cache-t790`, `ttp machines change close 6379`.

## Next step
1. `bash tt-project/t790/wait790.sh` exits 0 when the blx04 chain ended, or the exabox run ended and is not
   fetched, or its submit ended without a run.
2. exabox run ended: `tt-project/exabox/submit.sh fetch <run>`; copy `out/eros4_f158` and `out/eros4_f243` from
   /home/smarton/fasth3/data/exabox/<run>/ into /home/smarton/fasth3/data/t790/out/. If only 158 finished (a second
   clip length in one process may fail under LTX_TRACED=1), submit again with T790_FRAMES=243.
3. blx04 chain ended: read data/t790/chain/batch.results. A failed job: quote the last 20 lines and first error
   line of data/t790/out/fasth3_log/run.last.log before naming a cause. Exit 8 again = the fill still did not fit.
4. Both there: `bash tt-project/t790/post790.sh` (VBench, sheets, audio levels, data/t790/summary.txt), look at
   data/t790/sheets/*.jpg, verdict over 5 seeds, rows with stage lines, the reconciliation (step saving times
   steps plus stages outside the steps against the whole-clip change), distance to 3.7 s and to 1.55x.
5. Rows and clip paths to sulphur (`ttp note --to sulphur`), remove the cache, o93 receipt, final hand-off.
6. The VSA-H3 follow-up (gap list above) was filed in run 3028's hand-off: do not file it again.

## Run 3038 (02:27-02:40 PST 11-27)

- blx04 job 774 (FastH3 unit `fasth3 158,243 5`, chain790c) started 02:28 PST after 33 refused submits (sulphur's
  test hold). By 02:33 PST it had written the weight cache from the merged file:
  `/home/smarton/fasth3/cache-t790/dit/minimax-h3/transformer_resident_adaln_adapter_model_4ce198c83132_x1.0/TP4_0_SP8_1_mesh4x8_bf16` (63 G).
  The fill is done: later jobs load from it; run790.sh deletes the 61.7 G merged file once it sees the entry.
- Exabox run t790-eros4-1127T100319, Slurm job 240189 on bh-glx-120-a07u08, exit 3. Its whole log is one line, which
  is also its first error line: `[x790] no converted 10Eros-Max weights under the eros cache folder (this job
  converts none)`. Cause: exabox has no converted 10Eros-Max weights yet (the prepare-job recipe has not arrived).
  Fetched to /home/smarton/fasth3/data/exabox/t790-eros4-1127T100319. No device time was used. Not resubmitted.
- 10Eros-Max at 4 forwards now runs on blx04 instead, behind the FastH3 unit, so both models are on one node:
  `eros.plan` (`eros4 158,243 5`), started by `after790.sh` (detached as `after790` in run 3038; it waits for
  `chain/batch.done`, then runs `chain790.sh eros.plan`, whose post790.sh covers both models). Marker
  `chain/eros.done`. #793 job 736 stays the first 243-frame timing (3 seeds); this unit adds the 158-frame row and
  the 5-seed clips for the quality compare.
- Probe: `bash tt-project/t790/wait790.sh` (passes on eros.done, or when a driver ended without its marker).

Next step (replaces points 1-3 above): when the probe passes, read `chain/batch.results`, `chain/eros.results` and
`/home/smarton/fasth3/data/t790/summary.txt`; a failed job: last 20 lines and first error line of
`out/<model>_log/run.last.log`. Look at `data/t790/sheets/*.jpg`. Then points 4-6 above (verdict, rows,
reconciliation, note to sulphur, remove cache-t790 and close ledger #6379, receipt o93).

## Run 3046 (02:57 PST 11-27 on)

- Job 774 (exit 7): spent its 401 s on the cold fill (weight cache written, merged file since deleted), no gens: as planned.
- **Job 782 (blx04, g15blx04, 02:47-02:51 PST): the checkpoint loads and renders.** FastH3 Preview v1 dense-datafree,
  4 forwards (rungs 999/749/500/250), 158 frames, 1344x768, dense attention, 5 seeds, traced, no cache misses:

  | seed | whole clip s | text encode s | denoise s | steps 2-4 ms | audio s | VAE s | other s |
  |---|---|---|---|---|---|---|---|
  | 0 | 6.70 | 0.19 | 4.90 | 1185 1184 1185 | 0.05 | 1.51 | 0.04 |
  | 1 | 6.14 | 0.20 | 4.85 | 1186 1189 1188 | 0.05 | 1.01 | 0.03 |
  | 2 | 6.86 | 0.20 | 4.89 | 1193 1194 1194 | 0.04 | 1.69 | 0.03 |
  | 3 | 6.74 | 0.20 | 4.89 | 1195 1200 1192 | 0.05 | 1.58 | 0.02 |
  | 4 | 6.91 | 0.19 | 4.88 | 1195 1193 1191 | 0.05 | 1.76 | 0.03 |

  Mean whole clip 6.67 s, denoise 4.88 s, VAE 1.51 s. Step 1 with its setup is denoise minus steps 2-4: about
  1.30-1.33 s. `step_own_ms` is empty (the step-start hook matched nothing in this tree): step 1 alone is not split.
  Cold gen 32.7 s. Clips `/home/smarton/fasth3/data/t790/out/fasth3_f158/seed{0..4}.mp4`, rows `results.jsonl` there.
- Job 782 then failed (exit 1) at the in-process switch to 243 frames. First error line of its own code path, and
  the pytest summary: `RuntimeError: audio CCL is not prepared for this decoder/shape; warm before capture`
  (`models/tt_dit/models/audio_vae/vocoder_ltx.py:497`, from `_decode_audio` of the 243-frame cold gen). Cause: the
  vocoder refuses a traced decode at a new shape while the 158-frame audio trace is live. Not a checkpoint fault.
  Fix (driver only, CPU-checked by py_compile): `pipeline.release_traces()` between clip lengths, the pipeline's own
  release, after which the cold gen re-warms. Worst case of the fix: the old behaviour (the chain's next job runs
  the second length in a fresh process).
- Job 789 (submitted 02:57 PST, queued behind users): 243 frames alone in a fresh process (158 is done.r5).
- Then after790 runs eros.plan (`eros4 158,243 5`, one job with the fix). Probe `wait790.sh` now also passes when a
  chain driver is gone (`ttp detach --check`), so a reboot wakes the task.

### Run 3046, 03:05 PST: Sol arm added (root commit fbda77ca8cd2)
- New unit `fasth3sol 158,243 5` at the end of `eros.plan`: the FastH3 checkpoint with this tree's training-free Sol
  (H3_SOL_ATTN=1, tau 1.0, every forward; run790.sh sets it). It is not the trained VSA mask (backend missing on TT);
  it gives the sparse step of the same tree and checkpoint for the 1.55x line, and Sol clips of the same seeds.
  Output `out/fasth3sol_f158|f243`; sheets `sheets/sol_f<frames>_s<seed>.jpg` (dense over Sol); device-lint passes.
- sum790.py now reads `step_ms` (steps 2-4) and prints step 1 with its setup; the step-start hook finds nothing on this
  tree (`set_sol_dense_step` is not on ltx-rt), so `step_own_ms`, `step1_s` and `preamble_s` stay None.
- Order of blx04 jobs left: 789 (fasth3 243 frames), then eros4 158,243, then fasth3sol 158,243, then post790.sh.
  Marker: chain/eros.done. Probe: `bash tt-project/t790/wait790.sh`.
- At the wake: read chain/batch.results, chain/eros.results, data/t790/summary.txt, sheets; then the old "Next step"
  points 4-6 (verdict, rows, reconciliation, note to sulphur, remove cache-t790, close ledger #6379, receipt o93).

## Run 3111, 07:05 PST 11-27: device chain split from scoring; FastH3 10 s rows in

Found at wake: chain790c had finished job 789 at 03:09 PST but sat 4 h inside post790.sh (its VBench was paused by the
blx04 scoring cap, user msg 1108), so batch.done was never written and after790 never started the 10Eros-Max / Sol jobs.
Fixed: both old drivers stopped with `ttp detach --stop` (after790, chain790c; the one paused scorer of chain790c,
fasth3_f243 seed4, went with its group and is rescored through fasth3-score). New drivers, both detached in run 3111:
- `chain790r` = `T790_NOPOST=1 chain790.sh rest.plan`: device jobs only, one clip length per traced model load
  (coordinator 04:00 PST): eros4 158, eros4 243, fasth3sol 158, fasth3sol 243, 5 seeds each. State data/t790/chain/rest.*
- `score790` = `score790.sh rest`: runs post790.sh each time a unit is done and once after the chain ends: VBench one
  clip after another through harness/bin/fasth3-score (10Eros-Max and Sol clips: 4 dimensions, no dynamic_degree, it
  was 1.0 on all FastH3 clips and doubles a clip's time; Sol at 243 frames not scored: #794, 'pre-fix: speed only'),
  sheets, audio levels, data/t790/summary.txt. Ends with chain/score.done.
- Wake probe: `bash tt-project/t790/wait790.sh` (= `ttp detach --check state/runs/3111/score790.rc`).
- run790.sh lost its own df/du check (device-lint checks before the submit).
At 07:01 PST the submit was refused: sulphur's test hold on blx04 (stream proof, its task 7245; expires 08:31 PST at the
latest). The chain retries every 45 s for 4 h. Exabox not used: no converted FastH3/10Eros-Max weights there and both
arms must be on one node (FastH3 dense rows are blx04's).

Rows so far (blx04 g15blx04, 1344x768, 4 forwards, dense, traced, 5 seeds, median (range), seconds):
| model | clip | whole clip | text encode | forward 1 with setup | later forwards each | VAE decode | audio | other | job |
| FastH3 Preview v1 | 6 s (158f) | 6.74 (6.14-6.91) | 0.20 | 1.29 | 1192 ms (1184-1200) | 1.58 (1.01-1.76) | 0.05 | 0.03 | 782 |
| FastH3 Preview v1 | 10 s (243f) | 11.27 (10.90-12.02) | 0.20 | 2.33 | 2245 ms (2233-2252) | 1.94 (1.49-2.63) | 0.06 | 0.04 | 789 |
Same step cost as LightX2V on the same node (#793: 1197 ms at 6 s, 2233 ms at 10 s): both are full H3 with an adapter
merged. 10Eros-Max (pruned) is 1053 ms at 6 s, 1886 ms at 10 s (#793 jobs 811, 730).
VBench, FastH3 dense: 6 s (5 seeds) subject 0.959, background 0.951, motion 0.979, imaging 0.668, dynamic 1.0;
10 s (4 of 5 seeds) subject 0.953, background 0.948, motion 0.979, imaging 0.675, dynamic 1.0.
Distance to NVIDIA's 3.7 s at 10 s: 11.27 s dense, 3.0x away. VSA at 90%: not measurable (no VSA-H3 backend on TT).

Job count so far: blx04 774 (cache fill), 782 (6 s), 789 (10 s); exabox 240189 (ended in seconds, no weights there).

Next wake (probe passed): 1. `cat /home/smarton/fasth3/data/t790/summary.txt`, chain/rest.results; a failed job: last 20
log lines of data/t790/out/<model>_log/run.last.log first. 2. Look at sheets/f158_s*.jpg, f243_s*.jpg (FastH3 over
10Eros-Max), sol_f158_s*.jpg. 3. Write the message (rows above + eros4 + Sol rows, Sol 243 'pre-fix: speed only',
reconcile per-step x 3 + stages against whole clip, distance to 3.7 s and 1.55x), `ttp note --to sulphur`, remove
/home/smarton/fasth3/cache-t790 and close change 6379, `ttp obligation receipt o93`.

## Run 3156, 08:35 PST 11-27 on: 10Eros-Max and Sol rows in, scoring moved to exabox, the look done

- Jobs since run 3111 (blx04, all exit 0): 817 (10Eros-Max dense 6 s), 826 (10Eros-Max dense 10 s), 831 (FastH3+Sol
  6 s); 840 (FastH3+Sol 10 s) submitted 08:42 PST after 20 refused tries (one FastH3 job at a time on blx04).
- Scoring: `score790x` (run 3156, detached) = `fasth3-score --exabox --list data/t790/vb/.list.exa` (15 clips: eros4
  6 s and 10 s, fasth3sol 6 s; 4 dimensions). Exabox Slurm job 241567 on bh-glx-120-a07u02, 24 min, CPU only. The old
  blx04 list (`score790`, run 3111) was left alone, as the 08:06 update orders.
- post790.sh: `T790_NOSCORE=1` builds sheets, audio.txt and summary.txt without scoring. look790.sh: 5-seed montages
  `sheets/look_*.jpg` (strips, middle frames, dense | Sol | 4x difference, centre crops). Both run through fasth3-cpu.
- Sol on this tree (base f5a3c0431f34) has no dense-first-forward schedule: H3_SOL_ATTN=1 H3_SOL_TAU=1.0 makes all
  four forwards sparse. #793's rows used the later default (first forward dense).
- Why FastH3's dense step is slower than 10Eros-Max's: transformer_block_minimax_h3.py:147-150 runs the ring attention
  matmuls at LoFi only for pruned (10Eros) checkpoints; FastH3 (full H3 + adapter) runs them at the default, like
  LightX2V. `MINIMAX_H3_SDPA_MM_FIDELITY` on FastH3 was not measured.
- VAE decode on blx04 depends on host load: jobs 782/789 ran while about 20 scoring processes loaded the box (msg
  #1108), so their VAE decode is about 0.6 s above the same decoder in jobs 817/826/831.

Rows (blx04 g15blx04, 1344x768, 4 forwards, traced, 5 seeds, medians; seconds unless ms):
| arm | clip | whole clip | text encode | denoise | forward 1 with setup | later forwards each | VAE decode | audio | other | job |
| FastH3 dense | 6 s | 6.739 | 0.199 | 4.886 | 1290.8 ms | 1191.6 ms | 1.584 | 0.046 | 0.028 | 782 |
| FastH3 + Sol (4 sparse) | 6 s | 4.663 | 0.212 | 3.420 | 937.9 ms | 822.2 ms | 0.974 | 0.046 | 0.026 | 831 |
| 10Eros-Max dense | 6 s | 5.599 | 0.235 | 4.307 | 1152.3 ms | 1049.0 ms | 0.976 | 0.046 | 0.024 | 817 |
| FastH3 dense | 10 s | 11.268 | 0.201 | 9.069 | 2329.0 ms | 2245.3 ms | 1.943 | 0.057 | 0.036 | 789 |
| 10Eros-Max dense | 10 s | 9.289 | 0.201 | 7.640 | 1981.9 ms | 1883.1 ms | 1.363 | 0.056 | 0.038 | 826 |
| FastH3 + Sol | 10 s | job 840, 'pre-fix: speed only' (#794) |

Reconciled:
- FastH3 dense -> Sol, 6 s: whole -2.076 s = forward 1 -0.353 + later forwards -0.369 x 3 (-1.108) = -1.461 (denoise
  measured -1.466) + VAE decode -0.610 (host load in job 782, not Sol) + text encode +0.013, residue -0.013.
  Per-step 1191.6 / 822.2 = 1.449x (line: 1.55x).
- FastH3 dense vs 10Eros-Max dense, 10 s: +1.979 s = forward 1 +0.347 + later +0.362 x 3 (+1.087) = +1.434 (denoise
  measured +1.429) + VAE decode +0.580 (host load in job 789), residue -0.03.
- 6 s: +1.140 s = denoise +0.579 (forward 1 +0.139, later +0.143 x 3) + VAE decode +0.608 + text encode -0.036.

The look (run 3156, 8 frames per clip and the middle frame at full size, 5 seeds; not watched in motion):
- FastH3 against 10Eros-Max, 6 s and 10 s: no tile seams, no broken frames, the fox keeps its shape through the clip.
  FastH3 is sharper and more saturated and reads as a rendered illustration; 10Eros-Max reads as footage, softer, the
  fox's face blurred in some seeds. The two models draw different scenes from the same prompt and seed.
- FastH3 dense against FastH3 + Sol, 6 s: Sol changes the composition (all four forwards sparse) but keeps the style
  and sharpness; no seams or block edges in the full-size middle frames or the centre crops.
Audio levels (not listened to): 10Eros-Max 6 s mean -34.5 to -36.5 dB, max -16.6 to -21.7; FastH3 6 s mean -24.1 to
-32.0, max -3.7 to -18.3; FastH3 10 s mean -25.4 to -33.0, max -3.1 to -14.9.

### Run 3156, 08:50 PST: last device job in, cache removed, waiting only on exabox VBench

| FastH3 + Sol (4 sparse; 'pre-fix: speed only', #794) | 10 s | 8.874 (8.968, 9.886, 8.875, 8.377, 8.367) | text encode 0.362 | denoise 6.490 | forward 1 1706.4 ms | later 1585.5 ms (1558.4-1619.3) | VAE decode 1.930 (1.37-2.94) | audio 0.057 | other 0.058 | job 840 |
- FastH3 dense -> Sol, 10 s: whole -2.394 s = forward 1 -0.623 + later -0.660 x 3 (-1.979) = -2.602 (denoise measured
  -2.579) + text encode +0.161 (0.22-0.41 s in job 840 against 0.20 s in job 789: host, same code) + VAE decode -0.013
  + other +0.022, residue +0.015. Per-step 2245.3 / 1585.5 = 1.416x (line: 1.55x).
- 10Eros-Max + Sol at 10 s for comparison (#793, blx04 job 811): later forwards 1426 ms, whole clip 8.09 s with all
  four sparse, 8.66 s with the first forward dense.
- Distance to 3.7 s at 10 s: FastH3 + Sol 8.87 s (2.4x), dense 11.27 s (3.0x); the four forwards alone 6.49 s.
- Done at 08:47 PST: /home/smarton/fasth3/cache-t790 removed (63 G), change 6379 closed; `ttp checks` passed on
  349d4a3f814b (state/runs/3156/checks.log; the 7 trace-reload failures pre-exist on the base); look sheets copied to
  /home/smarton/fasth3/private/fasth3-preview-sheet/ (README.txt there).
- Scoring: exabox Slurm 241567 (bh-glx-120-a07u02, 14 clips, started 08:41 PST, 24 min limit) = detached `score790x`;
  241626 (bh-glx-120-a06u08, eros4_f158_s0 alone, 21 min limit) = detached `score790y`, its VB line lands in
  data/t790/vb/eros4_f158_s0.exa.out (sum790.py reads it). That clip had stood 39 min behind other tasks for a blx04
  place; the blx04 list (run 3111's `score790`) was left alone and only repeats clips.
- Wake probe: `bash tt-project/t790/wait790.sh` (0 once score790x and score790y ended).

Next wake: 1. `tt-project/harness/bin/fasth3-cpu env T790_NOSCORE=1 bash tt-project/t790/post790.sh`, then
`grep -n 'VB ' /home/smarton/fasth3/data/t790/summary.txt` (a clip without a score: tail of
state/runs/3156/score790x.log; rerun `fasth3-score --exabox --list data/t790/vb/.list.exa`, it resumes). 2. Verdict:
VBench of FastH3 dense against 10Eros-Max dense (6 s, 10 s) and of FastH3 + Sol against FastH3 dense (6 s), plus the
look above. 3. Message to the chat (rows above, reconciliations, verdict, distances), `ttp note --to sulphur` (rows and
clip paths), `ttp obligation receipt o93`, result.json done.

## Run 3175 (09:36-10:00 PST 11-27): scores read, verdicts, sheet, hand-off (no device job, no new measurement)

- Scoring complete: 25 of 25 clips (exabox CPU Slurm 241567 on bh-glx-120-a07u02 and 241626 on bh-glx-120-a06u08, both rc 0).
  `fasth3-cpu env T790_NOSCORE=1 bash tt-project/t790/post790.sh` rebuilt data/t790/summary.txt.
- VBench means (subject / background / motion / imaging): FastH3 dense 6 s 0.9593 / 0.9509 / 0.9792 / 0.6676;
  FastH3 + Sol 6 s 0.9521 / 0.9501 / 0.9772 / 0.6656; 10Eros-Max dense 6 s 0.9603 / 0.9668 / 0.9923 / 0.6825;
  FastH3 dense 10 s 0.9496 / 0.9455 / 0.9787 / 0.6781; 10Eros-Max dense 10 s 0.9516 / 0.9620 / 0.9916 / 0.6827.
- Verdicts (text: verdict790.html): FastH3 + Sol against dense at 6 s is a narrow VBench miss (subject -0.007 and motion
  -0.002, lower on all 5 seeds; background and imaging level) and clean in the stills; reported, not dropped.
  FastH3 dense is clean but below 10Eros-Max dense on motion, background and imaging at both lengths.
  FastH3 + Sol at 10 s stays 'pre-fix: speed only' (fix aedc35557784 landed on ltx-rt 08:46 PST, not in this tree).
- Audio by its own quality (sheet790.py: ffmpeg ebur128 + decoded samples; per clip in the sheet's audio.txt): no clipping
  in any clip (highest true peak -3.1 dBTP), floor -41 to -61 dBFS in every arm, FastH3 louder than 10Eros-Max.
- Sheet: /home/smarton/fasth3/private/fasth3-preview-sheet/index.html (built by
  `fasth3-cpu python_env/bin/python tt-project/t790/sheet790.py tt-project/t790/verdict790.html`; system python3 has no numpy).
- Row reconciliation (whole clip minus text + forward 1 + 3 x later + tail + VAE + audio + other): fasth3_f243 -0.047,
  fasth3sol_f243 -0.011, eros4_f243 -0.014, fasth3_f158 +0.002, fasth3sol_f158 -0.013, eros4_f158 +0.005 s
  (each column is its own median).
- New tests on the base f5a3c0431f34 (the two code files checked out from the base, tests from HEAD, then restored):
  `bash tt-project/t790/cpu790.sh --continue-on-collection-errors -k 'fastvideo_exact_deltas or
  reads_its_rungs_from_the_manifest or runs_its_trained_rungs or omitted_step_count_takes'` gives 1 failed
  (test_host_deltas_add_fastvideo_exact_deltas: RuntimeError 3 key(s) match no LoRA convention) and 1 collection error
  (test_minimax_h3_hyperflow.py: ImportError bundle_base_timesteps, so its 3 new tests cannot run); at 349d4a3f814b: 4 passed.
- The chat message is message-draft.md (final). Nothing is left for this task; the open ends are the VSA-H3 backend
  follow-up (filed in run 3028) and the follow-up in run 3175's result.json.
