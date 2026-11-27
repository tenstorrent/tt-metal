# t772 notes (Sol on H3 as served: schedule, quality gate, per-model default)

Times PST. Base f5a3c0431f34 (t764-sol-10eros-tip). Code head 60a701ca0a6f (build + COMMIT.t772 pinned to it).

## Code so far
- 88b055a0d294 schedule: H3_SOL_DENSE_STEPS (1), H3_SOL_DENSE_LAYERS (2), H3_SOL_TAU (1.0); H3_SOL_ATTN=1 turns Sol on (default off).
- 60a701ca0a6f H3_SOL_SINKS=0: no sinks (HyperFlow's recipe). Block 0 of each shard stays forced (ring op needs it).
- Not added: per-step tau (no arm needs it). Per-model default-on: not yet (needs the gate).
- Both commits used SKIP=check-models-do-not-import-tests (pre-existing failure in an LTX file I must not touch).
- CPU tests: tt-project/t772/cpu772.sh (BUILD_TREE=worktrees/t764): 204 passed, 1 skipped.

## Device matrix (blx04 broker, one arm per job, <= 600 s, preemptable, resumable)
- Files: tt-project/t772/{run772.sh, test_t772_drive.py, blx04-submit.sh, chain772.sh, s1.plan, s2.plan, eval772.py, probe772.sh}.
- Arms: dense | hf (2 dense steps, 2 dense layers, tau 1, no sinks = HyperFlow's published recipe) | hf1 (1 dense step)
  | d1 (1/2, sinks: hookup default) | d2 (2/2, sinks) | all (0/0, sinks) | tau05 (d1 at tau 0.5) | nv10 (10/2, no sinks; 50-step H3).
- Models: eros8, eros4 (10Eros-Max 8/4 forwards), hyperflow (8), lightx2v (4), base (50 steps). Tasks t2v and fl2v, seeds 0,1.
- Chain: `ttp detach chain772` (run 2958), plan s1 (38 units: A 6 s dense/hf/d1 x 4 models; B same at 10 s; C other arms at 6 s, base, tau05).
  State: tt-project/t772/s1.{log,state,results,done}; a unit line `... done=1` is a finished arm. Two failed units in a row or a device fault stop it.
  Relaunch unchanged to resume (finished arms are skipped, chainlib adopts a running job).
- Output: /home/smarton/fasth3/data/t772/out/<model>_f<frames>/<arm>/ (results.jsonl, <task>_s<seed>.mp4/.npy, run.log).
- Caches: /home/smarton/fasth3/data/t772/dit_cache/all/minimax-h3/<model dir>/<leaf> are symlinks to t648's caches (10Eros, LightX2V,
  text encoder, VAEs) and to sulphur's (standard H3, HyperFlow, vision tower; read-only for us). Reflink copies were dropped: `du` counted
  them in full (311 G) and pushed ~/fasth3/data over the 700 G cap other tasks' run scripts check.
- Read-out: `python3 tt-project/t772/eval772.py [--stills] [--only <model>_f<frames>]` (python_env) -> table + out/eval.json.

## Gate (fixed before any data; do not loosen)
Against the dense clip of the same seed and task: mean video PSNR >= 23 dB and mean audio waveform cosine >= 0.88 (HyperFlow's published
level), and stills show no visible loss; 5 seeds for the chosen arm. Fastest passing arm wins; no passing arm -> the model stays dense.
Target: >= 1.55x per sparse step (today 1.33-1.37x on 10Eros-Max, #764).

## Part A so far (23:35 PST 11-26; 9 of 38 s1 units; 6 s, 2 seeds; jobs 703, 707, 713, 715, 716, 717, 720, 723)
Per sparse step against dense of the same tree (t2v / fl2v), whole clip dense -> arm, PSNR and audio cosine against dense:
- eros8 hf: 766 vs 1048 ms (1.37x) / 889 vs 1135 (1.28x); 10.32 -> 9.01 s / 11.22 -> 9.80 s; 19.3 / 17.7 dB; 0.62 / 0.64.
- eros8 d1: 771 (1.36x) / 940 (1.21x); 8.77 s / 10.17 s; 16.4 / 16.4 dB; 0.74 / 0.48.
- hyperflow hf: 833 vs 1193 (1.43x) / 949 vs 1305 (1.38x); 10.97 -> 9.35 s / 12.07 -> 10.75 s; 19.3 / 21.3 dB; 0.60 / 0.55.
- hyperflow d1: 842 (1.42x) / 1053 (1.24x); 8.37 s / 10.32 s; 17.7 / 18.5 dB; 0.65 / 0.84.
- eros4 hf1: 765 vs 1045 (1.37x) / 891 vs 1136 (1.28x); 5.91 -> 5.67 s / 6.34 -> 5.62 s; 19.7 / 18.5 dB; 0.83 / 0.82.
Reading: no arm reaches 23 dB / 0.88 (HyperFlow's published level) or 1.55x. More dense steps track dense better. Stills (HyperFlow,
mid clip, hf and d1): a different take of the same scene, equally sharp, no artifacts seen, so the low PSNR is a changed sample, not
blur. VBench and the frame-by-frame look on 5 seeds decide; nothing is default-on. fl2v sparse steps are 120-210 ms slower than t2v
sparse steps (dense: 90-110 ms): not explained yet. eros4 t2v saves 0.24 s per clip where its 3 sparse steps save 0.83 s (n=2, noisy):
check the first step and host time in run.log's `denoise breakdown`.

## 243-frame noise floor (spec update from #773)
Sol at 243 frames is not repeatable (two gens of one seed differ by 18-25 dB; 158 frames repeat bit for bit), so at 10 s PSNR and
audio cosine decide nothing: judge by VBench and the look over 5 seeds. Stage 2 (s2.plan, `ttp detach chain772s2`, run 3000) runs
eros8 and hyperflow `hf.r2` at 243 frames: run772.sh takes `<arm>.rN` as a repeat of `<arm>` in its own folder, and eval772.py reads
that row against `<arm>` (the noise floor), not against dense. Mask reuse and fixed per-model masks are rejected (#773): not proposed.

## State at 01:15 PST 11-27 (run 3016)
- Done on blx04: 9 of 38 s1 units (6 s: eros8 dense/hf/d1, hyperflow dense/hf/d1, eros4 dense/hf1/d1; job 752 = eros4 d1: 770 vs
  1045 ms 1.36x / 942 vs 1136 1.21x; 5.13 / 6.28 s; 20.2 / 18.8 dB; 0.90 / 0.82) and stage 2 (hf.r2 at 243: jobs 731, 737).
  Table: tt-project/t772/RESULTS.md (tracked; add rows at each wake, with the box per row). No arm passes the gate yet.
- blx04 is held for users' H3 until about 03:00 PST (tt-project/state/hold-blx04-users-first; blx04-submit.sh exits 75 while it is
  fresh; never touch the file). The old one-arm chain (chain772) was stopped at 00:50 PST; no job of ours is on blx04. 29 units left.
- Orders 00:59 PST (user #1042, #1050; coordinator turn 3013.10): device work on exabox meanwhile; batched jobs (one model load, all
  arms and seeds that fit, both arms of a pair in one job on one node); no tau 0 / tau -100 arm (none was planned); tau05 stays (spec
  cell tau05_6s, nearest to dense); no switch gen in batched mode (blx04 measured it); every result reconciles per-step saving x steps
  + stages outside the steps against the whole-clip change (rows hold to_step1_s, step_ms, after_denoise_s); the 10 s 4-forward
  reconciliation the user asked for (#1050: 458 ms/step saved but only 0.37 s per clip) reads from the eros4 243 cells of run b243.

## Exabox plan (10Eros-Max only: its weights are staged there; the 300 G cap leaves no room for the two LoRA models)
- Job script tt-project/t772/exa772.sh (batched, T772_CELLS=<model>:<frames>:<arm>+...), driver test_t772_drive.py (T772_CELLS
  mode: arms switch in one process by H3_SOL_* since the schedule is read per request), chain exachain772.sh,
  `ttp detach exa772` (state exa.state, rows exa.results, log exa.log, end exa.done; relaunch unchanged to adopt).
- The chain waits for #778's "First clip in at" line at the top of tt-project/exabox/EXABOX.md, then two runs side by side:
  c158 = eros8:158:dense+d2+tau05+all, eros4:158:dense+hf+tau05+all on bh-glx-120-a07u08 from tree t772 (this worktree);
  b243 = eros8:243:dense+hf+hf.r2+d1, eros4:243:dense+hf1+d1 on bh-glx-120-a07u02 from tree t772b
  (/home/smarton/fasth3/data/t772/t772b, a detached worktree at this HEAD: a tree with a queued job takes no second run).
  Each tree needs one CPU build job first (shared ccache) and its own kernel cache.
- Output on exabox /data/smarton/fasth3/t772/out, fetched and merged into /home/smarton/fasth3/data/t772/out_exa/<cell>/<arm>/
  (`eval772.py --root .../out_exa`; <arm>/box names node and job). Slurm job rows: tt-project/exabox/JOBS.md.
- Job count: 15 one-arm units become 2 runs; estimate c158 3-4 device jobs, b243 5-6, each up to 10 min, plus 2 build jobs: about
  100 box-minutes of device time. Replace with the measured count from exa.results at the next wake.
- blx04 after the hold: tt-project/t772/{runb772.sh (batched job script), chainb772.sh, bl.plan}, `ttp detach bl772` (run 3016;
  state bl.state, rows bl.results, end bl.done). The chain only reads until the hold file is gone or over 130 min old and
  fasth3-box-health passes, then runs 3 lines: lx = lightx2v 158 dense+hf1+d1+hf+tau05+all and 243 dense+hf1+d1; hyp = hyperflow
  158 d2+tau05+all and 243 dense+hf+d1; base = base 158 dense+nv10 (t2v, seed 0). 14 one-arm units in about 8-10 jobs.
  Output in out/<cell>/<arm>/ as before (hyperflow 158 dense/hf/d1 = jobs 715-717, same box and tree).

## Where the clip time goes (order #1050), 6 s 4 forwards, blx04 jobs 720/723/752 (n=2 per row)
wall = to_step1 (prompt, setup and the dense first step) + the 3 later steps + after_denoise (decode and export); residue 0.00 s.
- t2v dense 5.91 = 1.39 + 3.13 + 1.39; hf1 5.67 = 1.42 + 2.30 + 1.95; d1 5.13 = 1.42 + 2.31 + 1.40.
- fl2v dense 6.34 = 1.84 + 3.41 + 1.09; hf1 5.62 = 1.94 + 2.67 + 1.00; d1 6.28 = 2.09 + 2.83 + 1.36.
- Only 3 of the 4 forwards are sparse (the first is dense and sits in to_step1): 3 x 278 ms = 0.83 s (t2v), all of it in the
  step time. The first step costs 0.03 s more with Sol on t2v and 0.10-0.24 s more on fl2v (mask pass). The rest of the gap is
  after_denoise, which moves between 0.96 and 2.12 s from gen to gen for the same work (dense alone: 1.03-1.50): +0.57 s on
  hf1 t2v, +0.27 s on d1 fl2v, 0 on the other two rows. Same picture on eros8 (after_denoise 1.53 -> 1.90 t2v with Sol).
- Open: is the slower after_denoise with Sol real or jitter (n=2)? Run b243/c158 answer it (dense and Sol in one process on one
  node). Lever either way: a steady after_denoise at its best (about 1.0 s) is worth 0.3-1.0 s per clip, with or without Sol.
  For the user's 10 s row: expected saving is 3 x 458 = 1.37 s, not 1.8 s; seen 0.37 s; about 1.0 s to split from b243's rows.

## Next steps
0. Wake on exa.done: read exa.results, note each Slurm job (JOBS.md), `eval772.py --root /home/smarton/fasth3/data/t772/out_exa
   --stills`, add rows to RESULTS.md with the box, do the #1050 reconciliation on eros4 243 (dense first step, mask pass, warm-up,
   stages outside the steps). Then the blx04 batched runs for hyperflow, lightx2v, base.
1. When probe772.sh s1 24 passes (A and B done) and s2 ended: eval772.py --stills; table per model and length with dense steps +
   sparse steps, per-sparse-step ratio, clip time, PSNR/audio (6 s) and the hf.r2 noise-floor row (10 s). A failed unit: quote its log.
2. VBench (`ttp find vbench`, the existing driver) on dense and hf (hf1 on 4 forwards) clips; stage 3 plan: seeds 2,3,4 for dense and
   the chosen arm at 158 and 243 frames (the chain adds only missing seeds). Listen proxy: audio cosine plus loudness/spectrum rows.
3. Amendment arms still open: tau rising by step 1.0/1.25/1.5 (needs H3_SOL_TAU as a per-step list in the hookup; only worth it if a
   tau 1.0 arm passes quality). Sinks against no sinks and 1 of 4 / 2 of 8 dense steps are covered by d1, d2, hf, hf1.
4. Serving: `_set_sol_attention` keeps one Sol key for the whole pipeline, so every change of length, task or prompt class goes cold
   with Sol. Fix (Sol state per bucket) or report as the blocker for default-on under mixed traffic.
5. Per-model default-on only for a model that passes; else it stays dense with its numbers. Send the per-model verdict to sulphur:
   `ttp note --reply eca8283075ff3ae2 "<verdict>"`. Then CPU tests, ttp checks, base-commit run of the new test, slop, ponytail
   review, hand-off (no_push: lands on ltx-rt by its own step).

## State at 02:35 PST 11-27 (run 3036)
- blx04 is shared with users (message id 1064): no hold; our jobs are preemptable and users take the box at once. Jobs 761 (lx)
  and 765 (hyp) were ended by the broker 2 s after submit ("CANCELLED before it started", users' jobs 762 and 766 took the box);
  the old chain read that as "no progress" and stopped both lines. Fixed in chainb772.sh (root commit 46e8298cb156): a job killed
  before its first clip waits 120 s and takes the next try; bl.plan tries 16 (lx) and 12 (hyp).
- Base H3 done (job 768): nv10 1.44x per sparse step, clip 61.34 -> 45.88 s (1.34x), PSNR 21.7 dB, audio cosine 0.51, seed 0
  only. Rows and the reconciliation are in tt-project/t772/RESULTS.md. No pass yet.
- The exabox chain waited on a line task #778 never wrote ("First clip in at"), although its clip rendered (Slurm job 240095).
  It now also accepts that job's finished row in exabox/JOBS.md. No Slurm job of ours existed before 02:25 PST.
- Running, detached from run 3036: bl772 (`ttp detach --check .../state/runs/3036/bl772.rc`, rows bl.results) and exa772
  (`.../exa772.rc`, rows exa.results, log exa.log). Relaunch either unchanged to adopt its jobs.
- Budget: about $80 of $85 spent. The next wake (eval of all cells, VBench on the 5 seeds, verdict to sulphur, defaults, CPU
  tests, checks, ponytail review) needs about $30 more: ask for it in the hand-off.
- Eval runs with the root's python: `/home/smarton/fasth3/tt-metal/python_env/bin/python3 tt-project/t772/eval772.py
  [--root ...] [--only <cell dir name, e.g. base_f158>] [--stills]`.

## State at 05:20 PST 11-27 (run 3074)
- Verdict sent to sulphur: notes 18bc81e5b8459c41 and e07e5a6ca634c8e6 (reply to f47e6425cc89b203); o130 receipt
  recorded. Sol stays off by default on every model. Rows and the verdict: tt-project/t772/RESULTS.md (root commit
  0fb3b646f305).
- LightX2V `hf` (2 dense steps, 2 dense layers, no sinks), 5 seeds: video 30-32 dB at 6 s and 10 s; audio passes only
  on t2v at 6 s (0.935); fl2v 6 s 0.873, t2v 10 s 0.879, fl2v 10 s 0.857 (mark 0.88). 10 s rows ran with the #794 fix
  (job 810). At 10 s the stage after denoise is 1.45 s or 2.1-3.4 s per clip in every arm: count Sol's gain on the
  steps only (1.13-1.15x on the clip).
- Code to review and land: branch `ttp/t772-sol-land` in /home/smarton/fasth3/data/t772/basetree, on origin/ltx-rt
  89c4371ab162: 8eddef365078 (schedule), 3cdf2bac6f91 (no-sinks switch), 38fe2e4b91fb (review fixes: warm-up runs one
  step past the dense steps; schedule in its own field; CPU tests of the hookup). Sol default off. This worktree's
  `models/` stays at 60a701ca0a6f because jobs of #790, #793 and #807 run from it with a diff guard on that commit.
- CPU tests on 38fe2e4b91fb: `SRC_TREE=/home/smarton/fasth3/data/t772/basetree BUILD_TREE=<root>/tt-project/worktrees/t764
  tt-project/t772/cpu772.sh` -> 212 passed, 1 skipped. `ttp checks --worktree <basetree>` started detached
  (`ttp checks --result tt-project/state/runs/3074`).
- Running: blx04 job 813 = chain line lx5d2 (LightX2V `d2`, 2 dense steps with sinks, 5 seeds, 158 frames);
  VBench `vb158c` (dense + hf, 20 clips, 8 wide, 40-65 min a clip) -> /home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f158.hf.txt.
- Next: `eval772.py --stills --only lightx2v_f158` for the d2 rows; if d2 passes both marks on both tasks, VBench
  (`tt-project/t772/vb772.sh lightx2v_f158 d2`), d2 at 243 frames with the #794 fix, then the default-on (per-adapter
  table keyed by the LoRA file stem; `H3_SOL_ATTN=0` stays the off switch). A default-on also needs Sol state per
  bucket with a run-time packed length, or every new prompt length pays a compile and an untraced gen.
- Exabox: both runs ended without Sol rows (kernel cache not kept between jobs; a cold Sol arm does not fit 10 min).

## State at 05:45 PST 11-27 (run 3074, hand-off)

- blx04 job 813 ended: LightX2V `d2` (2 dense + 2 sparse steps, 2 dense blocks, sinks, tau 1), 5 seeds, 6 s, passes
  both first marks on both tasks: t2v 30.02 dB / audio 0.964, 1.417x per sparse step, clip 6.185 -> 5.358 s;
  fl2v 32.57 dB / 0.966, 1.232x, clip 6.925 -> 6.374 s. Lowest frame 27.99 dB (t2v), 27.15 dB (fl2v); sheets at
  quarter size show no loss. Table and breakdown: `tt-project/t772/RESULTS.md` (root commit 15b826a93e40),
  logs `tt-project/state/runs/3074/evald2.log`, `frd2.log`.
- Verdict: Sol stays off by default on every model. LightX2V `d2` is the one candidate; open before a default-on:
  VBench at 6 s, d2 at 10 s (with the #794/#811 fix), and the cost of a new prompt length (compile, untraced gen,
  recapture). Sulphur has it as notes 18bc81e5b8459c41, e07e5a6ca634c8e6, 26e6502297408d19 (texts in
  `tt-project/state/runs/3074/verdict*.txt`).
- Landing branch `ttp/t772-sol-land` head 2de4abecc017 (default 2 dense steps, so `H3_SOL_ATTN=1` alone is `d2`;
  Sol still off by default), on origin/ltx-rt 89c4371ab162. CPU: 212 passed, 1 skipped
  (`tt-project/state/runs/3074/out/clip-2.log`). This commit came after the ponytail review. `ttp checks` runs
  detached on it (`ttp checks --result tt-project/state/runs/3074`); at 05:40 it was waiting for test slots.
- Detached, still running at hand-off (run folder `tt-project/state/runs/3074`):
  - `c6x772`: chain `chainb772.sh c6` = LightX2V d2 at 243 frames, 5 seeds, with the #794 fix swapped in by
    `runb772.sh`. Not submitted yet at 05:40 (sulphur holds blx04); it gives up after 160 refused tries (about 2 h).
    Rows land in `tt-project/t772/c6.results`, log `c6.log`. If it gave up: relaunch
    `ttp detach c6x772 --idle-ok "waits on the blx04 broker" -- tt-project/t772/chainb772.sh c6`.
  - `vb158c` (VBench dense + hf) and `vb158d` (VBench d2) at 6 s ->
    `/home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f158.{hf,d2}.txt`.
- Next (the `continue:` follow-up): `eval772.py --stills --only lightx2v_f243` and
  `frames772.py lightx2v_f243 d2` once c6 has rows; read the two VBench verdict files; look at d2 frames full size.
  Only if marks, VBench and the look pass at 6 s and 10 s: LightX2V-only default-on keyed by the LoRA file stem
  (`H3_SOL_ATTN=0` stays the off switch) on `ttp/t772-sol-land`, CPU tests, review, landing; tell sulphur.

## State at 06:30 PST (run 3097, hand-off waiting, mechanical finish)

- Orders: scoring on blx04 is capped at 4 FastH3 processes (user msg #1108, governor `harness/bin/fasth3-vbcap`): start
  no further scoring in parallel; a paused clip is not hung; never kill or continue one by hand.
- Done in this run: 5 not-yet-started hf clips skipped with lock dirs in `/home/smarton/fasth3/data/t772/vb`
  (`lightx2v_f158.hf_{t2v_s3,t2v_s4,fl2v_s2,fl2v_s3,fl2v_s4}.lock`; hf already fails the audio mark; undo: rmdir).
  Verdict unchanged and already sent to sulphur (notes 18bc81e5b8459c41, e07e5a6ca634c8e6, 26e6502297408d19).
- Still running, detached under run 3074: `vb158c` (hf), `vb158d` (d2) VBench drivers and chain `c6x772` (10 s d2, behind
  sulphur's blx04 hold; gives up after 160 refused submits, about 07:40 PST).
- The wait: `tt-project/t772/wait772.sh` (exit 0 once the three ended). Then, model-free, `tt-project/t772/finish772.sh`
  (the hand-off's on_pass_cmd): reruns `vbsum769.py` for d2 and hf against dense, runs `eval772.py --stills --only
  lightx2v_f243` if c6 made clips, appends a section to RESULTS.md, commits it, and writes the final `done` hand-off
  (from run 3074's prepared one) with the four follow-ups. Dry run: `FINISH772_DRY=1 TTP_RESULT=<file> bash finish772.sh`.
- Left for the `continue:` follow-up: frames at full size, the LightX2V-only default-on if VBench and the 10 s marks pass.
- 06:40 PST, coordinator update 06:25: no wait after all. Run 3097 hands off `done` on ttp/t772-sol-land 2de4abecc017
  (review only, no push). The detached jobs keep running; the `continue:` follow-up reads them with
  `wait772.sh` and `FINISH772_DRY=1 TTP_RESULT=<file> bash finish772.sh` (prints the VBench and 10 s lines, no scoring).
