# Task 1442: ErosMax 50-step file under the LightX2V and HyperFlow step adapters, stream request

Read this first on a wake. Times are PST.

## State at 12:45 PST 12-07 (run 5296)
- Arm L (v1n + LightX2V, 4 forwards, four speed defaults on) is rendered (job 630), read, looked at on three seeds
  and posted (`ROWS eros-adapters L`, three notes at 12:37 PST; `log/judged-cL` touched; `TIMES-L.txt` written by
  hand from `ab.jsonl`). By RULE.txt it holds R1, R2, R4, R5, R6 and R7 by eye and misses R3 on one cell of nine
  (eyes band c at frame 120: 1.30 against S 1.34, 3.2 % under; per seed 1.05 / 1.46 / 1.38: on seed 44 the eyes are
  half closed at that frame, not blurred). The coordinator decides whether that miss counts; no job 3 for L before.
  Three-seed means S / 50 / L / Lo: sign flicker 0.55 / 0.15 / 0.29 / 0.14, leaves 0.40 / 0.11 / 0.19 / 0.10, pulse
  amp 0.32 / 0.11 / 0.15 / 0.11, luma against the start picture about -6.5 / -1.6 / -3.7 / -3.6. So the speed
  defaults give back about half of the shimmer gain. Clean warm clip 9.74 s (4 x 1.89 s, as S), +1.74 s to 8.0 s,
  -0.44 s against S (10.18 s); two of three timed clips had stalled forwards under host load (12.42 s, 16.17 s).
- Arm H: one more conversion try only (update of 12:10 PST). It is job 637 (`cH.2`, queued 12:19 PST, third in line
  at 12:37 PST). `cH.ran` carries the line `cap-after-637 ...` so the chain's own job cap (3) stops it after job 637
  with end code 16 instead of submitting `cH.3`. On the wake: `tail -c 3000` of the job's log
  (`tt-device-mcp status -j 637` names it), whether the leaf folder under
  `/home/smarton/fasth3/data/t1442/dit_cache-v1n/minimax-h3` got its HyperFlow leaf, the clips under
  `/home/smarton/fasth3/data/t1442/out/H`. Clips: looks, rows, `ROWS eros-adapters H`, `touch log/judged-cH`.
  Conversion missed again: H stays unrendered, say so in a rows note, H cells unrunnable, `touch log/seen-fail-cH`
  and `log/judged-cH`. Leaf written but clips missing: that is not a conversion miss; one render job (4 clips,
  about 8 x 2.6 s each) fits a job, submit it by hand with `blx04-submit.sh` only if the coordinator has not said
  otherwise.
- VBench (Lo holds R1-R7; L scored beside it because its one miss is a pose): `score1442.sh`, detached at 12:39 PST
  as `score1442` of run 5296 (log and rc in that run folder), 12 rows (fast dimensions and motion_smoothness for
  L and Lo, three seeds) under `/home/smarton/fasth3/private/eros-adapters/vb/`. S and 50 rows are task 1422's:
  `/home/smarton/fasth3/private/fast-vs-full/vb/{srv-ex4fl-10-f4-eu,v1n-ex4fl-10-f49-eu}-s<seed>.{fast,ms}.log`.
  A rerun scores only what is new (H's clips once exported).
  Table of all arms: `python3 -I -B tt-project/t1442/vbtable1442.py` (clips with no VB line print 'not scored yet').
- Background-stability line of the acceptance (tool of task 990, `tt-project/t990/bgstab.py`): run at 12:41 PST as
  the detached job `bgstab1442` of run 5296 on S, L and Lo against the 49-forward clip, three seeds; rows in
  `/home/smarton/fasth3/private/eros-adapters/bgstab/rows.jsonl`, table `BGSTAB.txt` there (made by
  `bgtable1442.py`), maps in `bgstab/viz/`. Three-seed ratio_own: S 1.61, L 1.30, Lo 1.29 (per seed 44/42/43:
  S 1.56/1.22/2.06, L 1.16/1.08/1.65, Lo 1.07/0.81/1.98). The camera is still (0.004-0.010 px a frame), so by the
  sheet's rule no pair counts on this scene: the rows order the arms, they are no verdict. The maps put the swim at
  the animals' outline, not in the wall or the sign. H is added by a line in `bgstab/pairs.txt` and a rerun.
- Disk at 12:35 PST: `/home/smarton/fasth3/data/t1442` 135G (L's and Lo's lossless frames deleted); /home 1.9T free.
- Load keys of the arms (run1442.sh): both `MINIMAX_H3_MODEL_PATH=<hybrid folder v1n>`, the LightX2V file
  `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors` x1.0 folded in, `H3_SOL_ATTN=0`,
  `MINIMAX_H3_DYNAMIC_LENGTH=0`, `MINIMAX_H3_QKV_MM_FIDELITY=hifi2`, Euler, 4 forwards, no small pass.
  L: `MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi
  H3_VAE_TILE_OVERLAP=32`. Lo: `MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2
  MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 H3_VAE_TILE_OVERLAP=64 MINIMAX_H3_STEP_CACHE=0 H3_VAE_ASSEMBLE_BESIDE_DECODE=0`.

## State at 11:45 PST 12-07 (run 5277)
- Arm Lo (v1n + LightX2V, 4 forwards, four speed defaults off) is rendered (job 608), read and posted
  (`ROWS eros-adapters Lo`, three notes at 11:40 PST; `log/judged-cLo` touched). It holds R1-R7 and fails the time
  target. Three-seed means S / 50 / Lo: sign flicker 0.55 / 0.15 / 0.14, leaves 0.40 / 0.11 / 0.10, pulse amp
  0.33 / 0.11 / 0.11, luma against the start picture about -6.5 / -1.6 / -3.6 grey levels, detail at or above S.
  Looks made and viewed: 2x crops of all five windows (s44 all, s42 leaves, s43 eyes), diff means, look2 sheets
  (motion and last frame, s44 and s42).
- Times (addendum A7, `TIMES-Lo.txt`): clean warm clip 12.65 s = 4 x 2.55 s + decode 1.31 + other stages 1.15;
  +4.65 s to 8.0 s, +2.47 s over one pass of 4 as served (10.18 s). Steady mean 13.48 s (s43 had a 1.68 s stall
  after its last forward; s44, the first timed clip, is left out by A5: forward 2 stalled 4.07 s). Task 1422's arm O
  (S with the four off) cost 12.63 s, so L (defaults on) is expected near S's 10.2 s: not measured.
- New rows of the 11:05 PST update (message id 3815; addendum A6): `colour1442.py` writes `colour.jsonl`,
  `colourtable1442.py` writes `COLOUR.txt` (saturation and chroma against frame 0 and the start picture at frames
  2, 4, 8, 24, 48, 120; fur-window grain on moving, matched and still frames). `post1442.sh` runs both for each new
  arm. Lo: no saturation ramp over frames 2-48 (0.995-0.999 of frame 0); fur grain at matched motion 0.94x S.
- `table1442.py` now gives the warm clip by A5 and A7 (steady clips, stalls named) with the gap to 8.0 s and to S.
- Lossless frames (message id 3804): Lo's three `.yuv` files are deleted. `post1442.sh` and `postwatch1442.sh` keep
  a clip whose raw export exists; head-dip rows on lossless frames are appended once and kept in
  `series/hd-s<seed>.jsonl`. Delete an arm's `.yuv` files only after its `ROWS-<arm>.txt` shows the lossless dip row.
  The running watcher (pid 1322841, started by run 5240) still runs the older text of `postwatch1442.sh`; it works
  with the new post step. Task 1422's lossless S and 49-forward clips may be deleted by that task: the rows of S and
  50 are already in `series/` and `colour.jsonl`; a new measure on them reads their raw exports under
  `/home/smarton/fasth3/private/fast-vs-full/clips/`.
- Arms L and H: not rendered at 11:50 PST. Chains cL (pid 2442906, at `cL.2`) and cH (pid 2747176, at `cH.2`) retry
  their submit every minute; the gate refuses while a `flash` job waits in line (job 623 of task 1445, queued since
  11:15 PST behind job 622) or a job of this task waits. Since 11:50 PST `blx04-submit.sh` also refuses a cH submit
  while chain cL is alive: L is read and posted first (update of 11:05 PST). The broker held the device 11:25-11:30
  PST (eth-core heartbeat, hold 625, glx reset 626, recovered 628).
- 11:56 PST: chain cL submitted `cL.2` as broker job 630 at 11:51 PST (next in line behind job 629, cap 12 min);
  chain cH waits for it (one job of ours in line, L first). Run 5277 handed off `waiting` with the Lo answer as its
  message; the wake reads L (probe: `log/post-cL.done` without `log/judged-cL`).
- Leaves: the LightX2V leaf is complete (535 entries): job 605 read the state and merged the adapter in 219 s,
  converted in 148 s and wrote the leaf in 136 s (about 510 s of its clock). The HyperFlow leaf folder is EMPTY:
  job 607 read and merged in 230 s, converted in 137 s, began the write at 10:36:27 PST and was ended by the run
  script's clock about 158 s into it (host load over 200). `cH.2` converts again and may again end with exit 7 and no
  clip; the chain then submits `cH.3`, its last. The weight prep runs on the device (`models/tt_dit/utils/cache.py`),
  so the leaf cannot be built on the host without a tree change, and the cache write has no switch to shorten it
  (verify is already off). If cH ends without clips: say so; the fix is a calmer host (the same job fitted for
  LightX2V) or a tree change that saves the leaf across two jobs, never a longer timeout. H at 8 dense forwards is a
  quality arm only: about 8 x 2.55 s of forwards cannot meet 8.0 s.
- Disk at 11:45 PST (`du -xs`, MB): dit_cache-v1n 63,814, h3-layout 63,211, jit 10,893, tree copy 254, out 26,
  frames 5: 138,204 MB (135 G). The HyperFlow leaf adds about 63 G when it is written. The two 63 G folders are
  needed until L and H have run; remove the whole data folder when the task ends (change ledger entries 7831 and
  7832 on blx04, ending 12-10).
- Wait probe: `probe1442.sh` reads the watcher's end code only in run folders 5240 and 5277 (the glob over every run
  folder took minutes under host load). `log/wake-by` holds the next check-in time (a progress line every 2 h).
- Rule: `/home/smarton/fasth3/private/eros-adapters/RULE.txt` (written 09:02 PST before any render, never rewritten),
  dated addenda A1-A8 in `ADDENDA.txt`.
- Builds: `hybrid1442.sh` wrote `/home/smarton/fasth3/data/t1442/h3-layout/v1n` (task 1123's recipe) and the cache
  folder `dit_cache-v1n`. Files (sha256, size): `/home/smarton/fasth3/private/eros-adapters/FILES.txt`.
- Tree and export: tree 74d30a3909cd, build worktree t1140-land at e73131f2687c, raw export x264 veryfast crf 17
  mbtree=0, the same as task 1422, whose S clips (`srv-ex4fl-10-f4-eu-s{44,42,43}`) and 49-forward clips
  (`v1n-ex4fl-10-f49-eu-s{44,42,43}`) are reused.
- Chains: each `chain1442.sh <name> <label> <plan> - 3`; state in `<name>.state`, end code in `<name>.done`. A job
  that exits 7 hit its planned clock end: the chain submits one more job for the rest.
- Submit gate (message id 3774): `blx04-submit.sh` calls `gate1442.sh` under a flock before each submit.
- Post step: `postwatch1442.sh` (detached) runs `post1442.sh` when a new complete clip or a chain end shows.
- Wait probe: `probe1442.sh`. Cards: `CARD.md`.

## Next step on a wake
1. `tail -c 1500 cL.log cH.log`, the chains' `.results` files, `head -c 3000 /home/smarton/fasth3/private/eros-adapters/log/post.log` (FAILED lines).
2. L first (the 11:05 PST update: post L's rows as soon as it is read, do not wait for H). Looks first:
   `crops/s<seed>-{sign,leaves,fur,eyes,head}.jpg`, `look/s<seed>-diffmean.jpg`, then the look2 sheets:
   `fasth3-cpu python_env/bin/python -I -B look2_1442.py <R>/look2 <first> <last> <seed> S:<clip> 50:<clip> L:<clip> Lo:<clip>`.
   Then `ROWS-L.txt`, `COLOUR.txt`, the times line of `VERDICT.txt` (clean warm clip, stalls named).
3. `ttp note "ROWS eros-adapters L ..."` (at most 3 parts under 1,100 characters), `touch log/judged-cL`; the same for H.
4. Delete the arm's `.yuv` files once its rows are written; post the data folder size.
5. Job 3 (motion scene, background-stability row, largest frame step against the median with the served stream clip
   as baseline) only for an arm that holds R1-R7; VBench through `fasth3-score` only for a holding arm.
6. `ttp obligation progress o569` every 2 h; `ttp obligation receipt o569` once the answer with L and H is checked.
7. At the end: remove `/home/smarton/fasth3/data/t1442` (after the rows are safe), close ledger entry 7831, stop the
   watcher by its pid, `touch log/judged-all`.

## What a holding arm would need in serving (read only, github/main e2d0acf24)
- LightX2V arm: serving's hidden twin `h3-10eros-max-nt-lx` (test key 'ntlx'; 'accmm' for the accurate twin) already
  loads the single v1n file + LightX2V x1.0, shifts 6/3, 4 forwards. It is "never for a stream clip" today. Our base is
  the hybrid folder; whether the single-file route gives the same rows is not known (a follow-up arm).
- HyperFlow arm: needs the hybrid folder (the tree refuses HyperFlow on a single transformer file).

## State at 13:20 PST 12-07 (run 5296): the 12:52 PST order, steps a-d

Order of 12:52 PST (wins over the spec): (a) arm H's one more try; (b) seed 44, L with each of the four
speed defaults off one at a time; (c) L on the head-turn rule of task 1448; (d) hand-over to sulphur.
Each of b, c, d gets its own ROWS note. One job of ours in line at a time, about 420 s of device work each.

- (a) DONE. Job 637 converted the HyperFlow weights for v1n but rendered no clip inside its 570 s. By the
  12:10 PST update arm H stays unrendered (about 20 s a clip: no stream candidate). Note posted. `cH.done`.
- (b) IN LINE. Labels in `run1442.sh`/`drive_t1442.py`: Ls (SDPA matmul hifi2), Lf (feed-forward matmul
  hifi2), La (all-gather matmul accurate), Lv (decode overlap 64); every other key as L. `seqb1442.sh`
  (detached, rc `state/runs/5296/seqb1442.rc`) runs chain cB1 = Ls+Lf, then cB2 = La+Lv, each one job
  (`run1442b.sh`, plan warm clip + s44 + s42). Job 645 (cB1) was submitted 13:01 PST and was still queued at
  13:12 PST (broker log /var/log/tt-device-broker/2026-12-07_210146_645.log).
  `watchb1442.sh` (detached as watchb1442b) runs `postb1442.sh` when cB1 ends and again when the sequencer
  ends: raw export, diff video, flicker rows, seed-44 pulse, 2x crops `R/crops/b-s44-<sig>-{sign,leaves}.jpg`,
  `R/look/b-s44-<sig>-diffmean.jpg`, table `R/ROWS-b.txt` (`tableb1442.py`), `.yuv` deleted.
  Wake probe: `bash tt-project/t1442/probeb1442.sh` (exit 0 when a post step is done and not judged).
  A wake: look at the crops and the diff mean first, read `R/ROWS-b.txt`, post `ROWS eros-adapters one-switch ...`
  (each arm beside L and Lo: sign text, leaves, pulse, seconds per clip, reconcile, gap to 8.0 s and 10.0 s),
  post `du -sh` of the data folder, then `touch R/log/judged-cB1` (after cB1) or `R/log/judged-b` (after both).
  A failed job: quote its last 20 log lines and first error line. `postb1442.sh` has not run yet: check
  `R/log/postb.log` for a traceback before trusting the table.
  `tableb1442.py` takes the lowest of forwards 2-4 as the steady forward (a median is a stalled value when
  two of them stall, as in L-s44).
- (c) DONE, posted 13:14 PST. `headturn1442.sh` -> `R/headturn/series.txt`, `R/headturn/dip.txt`, crops
  `R/crops/eyes-move-s{44,42,43}.jpg`. Head-move dip (rule line H of task 1448, limit -14.4 %): S -11.4 %,
  F -21.0 %, 49-forward -9.7 %, L -13.8 % (s44 -16.8, s42 -16.0, s43 -8.7), Lo -16.9 %. L passes on the mean.
  Look (seeds 44, 43): the seed-44 gap to S is pose (head lifted at frames 48-56), not blur. Seed 42's sheet
  was not opened. Task 1448's own arm named L (3+1, refine denoise 0.2) is another arm.
- (d) DONE, sent 13:15 PST: note 81ebcd2436b2b142 to sulphur (text in `state/runs/5296/nd.txt`), ROWS note
  posted. No ltx-rt code change. Open in it: serving's single-file twin h3-10eros-max-nt-lx against our
  folder load; `DD/h3-layout/v1n` is named in the note, so it stays until the task ends.
- VBench of L and Lo: `score1442` (detached) had no rc file at 13:12 PST; rows with `vbtable1442.py`.
- The hand-off message draft is `state/runs/5296/message.md` (copy it into the next run's folder).

## State at 14:00 PST 12-07 (run 5315)

- Job 645 (chain cB1, Ls+Lf) ended in 0.3 s, exit 3: `T1442_INPUT build worktree sources differ ...` /
  `fatal: cannot change to '.../worktrees/t1140-land'`. The daemon's stray-worktree sweep removed
  `worktrees/t1140-land` at 13:23:11 PST (daemon.log line 7555) though this task's job scripts used its build.
  The markers `R/log/post-cB1.done` and `post-b.done` of 13:26 PST were written with no clips: ignore them and
  the cB1/cB2 state files.
- Own build: `build1442.sh` (detached as build1442, log and rc in `state/runs/5315/`) builds 74d30a3909cd in
  `worktrees/t1442-build` (ledger entry 7947) and writes `build1442.done` (rc) and `COMMIT.build`.
  `run1442.sh` runs on it and refuses until `build1442.done` holds 0.
- Kernel cache: `DD/jit` was built under the old path. Each kernel's build hash holds the compiler and `-I`
  paths under the root, and each `.dephash` the absolute source paths. It stays warm only when the old path
  exists with the same contents and the run passes it as `TT_METAL_RUNTIME_ROOT`. So `seqc1442.sh` links
  `worktrees/t1140-land -> t1442-build` (ledger entry, 3 days) and `run1442.sh` exports the old path when the
  link is there. If the first job's load takes far over 97 s, the cache was cold after all.
- Chains (one job in line at a time; `seqc1442.sh`, detached as seqc1442, rc `state/runs/5315/seqc1442.rc`):
  cC3 = L3 (label L at 3 forwards; plan warm + s44, s42, s43), cC1 = Ls+Lf, cC2 = La+Lv (plan warm + s44 +
  s42), cH2 = one arm H job (8 forwards, warm + s44, s42, s43). Task job cap 17.
- Post steps (`watchc1442.sh`, detached as watchc1442): `postc1442.sh` after cC3 (marker
  `R/log/post-cC3.done`): rows, pulse `R/pulse/c3-s<seed>`, crops `R/crops/c3-s<seed>-{sign,leaves,fur,eyes}.jpg`
  and `c3-eyes-move-s<seed>.jpg`, `R/look/c3-s<seed>-diffmean.jpg`, colour `R/colour3.jsonl`, head turn
  `R/headturn/series3.txt` and `dip3.txt`, table `R/ROWS-L3.txt` (`table3_1442.py`). `postb1442.sh` after cC1 and
  at the end (`R/ROWS-b.txt`), `post1442.sh` at the end when arm H left a clip. End marker `R/log/post-c.done`.
- Wake probe: `bash tt-project/t1442/probec1442.sh`. A wake: looks first (crops, diff mean), then
  `ROWS eros-adapters L3` (seconds with the reconcile line and the gap to 8.0 s, sign, leaves, pulse, eyes, fur,
  colour, head dip), `touch R/log/judged-cC3`; at the end `ROWS eros-adapters one-switch` and
  `ROWS eros-adapters H`, `du -sh` of the data folder, `touch R/log/judged-c`.
- Still open beside the jobs: sulphur's serving twin (its note 900f156d4c5691ea: it renders the 50-step +
  LightX2V twin on its own box and sends clip paths; read them by RULE.txt against arm L, say whether the noise
  is the same, post `ROWS eros-adapters serving twin`); VBench rows of `score1442` (`vbtable1442.py`).
- The hand-off message draft is `state/runs/5296/message.md`; `mk_result.py` beside it.
- 14:08 PST: the build ended rc 0 (`COMMIT.build` 74d30a3909cd); the sequencer made the link (ledger entry
  7963, ends 12-10 14:08 PST) and chain cC3 submitted broker job 673 (arm L3). The hand-off of run 5315 is
  `state/runs/5315/result.json`, built by `mk_result.py` there from `message.md` (copy both forward).

## State at 14:30 PST 12-07 (run 5326)

- Rule of message 3897 applied (note `update: 3897 applied`, 14:27 PST): `build1442.sh` builds with
  `CMAKE_BUILD_PARALLEL_LEVEL=8` on CPUs 24-31 under `nice -n 19` and `ionice -c 3`, launched with
  `ttp detach --cores 8` (the build itself had ended rc 0 at 14:08 PST; `precompile_fw` is a step inside the
  CMake build with no jobs option of its own). Every later build of this task starts that way.
- Scoring: `score1442` was stopped at 14:25 PST (`ttp detach --stop score1442`). No VBench scoring of this task
  starts on blx04 again. Left: motion smoothness of L seed 44 (`vb/L-s44.ms.log` holds a cut-off clip, no `VB`
  line) and of Lo seeds 44/42/43. The list driver scores on blx04 while its Slurm job is PENDING
  (`fasth3-score-exabox` line 405) and has no switch against it, so start the list again
  (`ttp detach score1442 --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t1442/score1442.sh`) only
  when exabox job 262538 is no longer PENDING (one call:
  `tt-project/harness/bin/fasth3-exabox-conn ssh 'squeue -j 262538 -h -o %T; sacct -j 262538 -n -X -o State'`;
  PENDING at 14:29 PST), or when the coordinator posts the Beanfield route. The driver then takes the job up
  and scores nothing here. Table: `fasth3-cpu python3 -I -B tt-project/t1442/vbtable1442.py`.
  Read so far, motion smoothness: L 0.9948 / 0.9944 (seeds 42, 43), served 0.9955 / 0.9952 / 0.9953,
  50-step 0.9947 / 0.9950 / 0.9934. Lo fast rows: subject 0.9775, background 0.9871, imaging 0.7826 (means).
- `chain1442.sh` has `flash_wait`: before a submit it reads the broker's QUEUED rows and waits while a job of
  task #1456 (`flash` / `t1456`) is in the line; a key whose job is in the state file already passes.
- The sequencer and the watcher were stopped (`ttp detach --stop`, the watcher first) and started again in run
  5326 at 14:24 PST: rc files `state/runs/5326/seqc1442.rc` and `watchc1442.rc`; `probec1442.sh` reads those.
  Chain cC3 took job 673 up again (place kept: first in the line at 14:28 PST behind sulphur's job 672).
  The rc files of run 5315 hold 137 from the stop: ignore them. `obl1442` (run 5315) still runs.
- Sulphur's serving twin: no clip paths by 14:30 PST (its last note to us is 900f156d4c5691ea of 13:17 PST;
  read `~/.tt-project/upstream.jsonl` rows from sulphur to FastH3 for `twin` / `nt-lx`). It renders the twin on
  f302 in its task 9465 after f302's rollout.
- Worktree `tt-project/worktrees/t1434`: clean (0 changed paths at 14:28 PST). `tp-commit --check`: none.
- The hand-off of run 5326 is `state/runs/5326/result.json`, built by `mk_result.py` there from `message.md`
  (copy both forward). Next wake: unchanged from the 14:00 PST section (looks, `ROWS eros-adapters L3`,
  `touch R/log/judged-cC3`; at the end the one-switch and H rows, `du -sh`, `touch R/log/judged-c`, the final
  verdict and `ttp obligation receipt o569`), plus the one squeue call above.

## State at 14:45 PST 12-07 (run 5332): the flash gate is out, sequencer restarted with its place kept

- Update of 14:40 PST (message id 3833: device work goes on as soon as it is ready): `flash_wait` is removed
  from `chain1442.sh` (commit 626da3318cc1). Left: one job of this task in blx04's line at a time
  (`gate1442.sh`), the next submitted the moment the one before ends; the broker orders the line.
- `seqc1442.sh` `run()` now skips a chain whose state file ends `end completed 0` and whose `.done` holds 0, so
  a restart does not render a finished arm again (chain cC3's max is 2 jobs; without the skip a restart
  would have submitted a second L3 job).
- Stopped (watcher first, then the sequencer) and started again at 14:42 PST in run 5332: rc files
  `state/runs/5332/seqc1442.rc` and `watchc1442.rc`; `probec1442.sh` reads those (commit aa07bf33045d). The rc
  files of runs 5315 and 5326 hold the stop code: ignore them. `obl1442` (run 5315) still runs.
- Arm L3: job 673 ended exit 0 at 14:39 PST, clips of seeds 44, 42, 43 exported. Warm clip seconds from the
  records (`DD/out/L3/*.json`, `render_s`): 7.854 / 7.931 / 7.959 s (seeds 44 / 42 / 43), forwards about
  1.88-1.97 s each, decode 1.11-1.13 s. Sigmas 1.0, 0.92308, 0.75, 0.0.
  Seed 44 looks done in run 5332 (crops `c3-s44-*`, `c3-eyes-move-s44.jpg`): sign text, leaves, fur and eyes
  of L3 read like L at 4 forwards; no blur or new artifact seen at frames 8, 24, 120 or at the head move
  (frames 48-64). Seed-44 pulse (`R/pulse/c3-s44-table.txt`): still-area flicker L3 0.176 against L 0.173 and
  S 0.272; sign 0.211 against L 0.248 and S 0.465; pulse amplitude +0.173 against L +0.134 and S +0.320.
- Chain cC1 (Ls+Lf) adopted job 682: place 6 in blx04's line at 14:42 PST (behind jobs 676, 678-681).
- Exabox job 262538 (4 motion-smoothness rows): PENDING at 14:41 PST; `score1442` not started.
- Sulphur's twin: no clip paths by 14:41 PST.

### 14:50 PST 12-07 (run 5332): L3 part 1 posted, table still being made

- Note `ROWS eros-adapters L3 part 1` posted at 14:49 PST: seconds 7.854 / 7.931 / 7.959 s, split of seed 44
  (3 forwards 5.71 s + decode 1.11 + text encoder 0.40 + pictures 0.16 + audio 0.36 + other 0.11), pulse against
  served 0.54 (seed 44) and 0.61 (seed 42) at 3 forwards against 0.42 and 0.50 at 4, sign flicker of the pulse
  tool 0.21 / 0.22 against 0.25 / 0.25 (served 0.47 / 0.47).
- Looked at: all seed-44 crops, the seed-44 diff mean (L3's panel reads like L's; the served panel's sign is
  brighter), seed-42 sign, leaves, fur, eyes and eyes-move crops. 3 forwards read like 4 forwards. One thing
  to check on seed 43 and in the clip: a faint colour fringe on one eye rim at frame 120 of seed 42.
- Seed-42 pulse row (pulse/c3-s42-table.txt): still F S 0.276 / 50 0.131 / L 0.149 / L3 0.165; amp +0.315 /
  +0.128 / +0.156 / +0.191; fur amp +0.194 / +0.114 / +0.564 / +0.826 (L3's fur pulse is the highest: look at
  the fur in the clip before the verdict).
- Still to do for L3 once `log/post-cC3.done` is there: seed-43 crops, diff means of seeds 42 and 43,
  ROWS-L3.txt (three-seed rows, colour, head-move dip against -14.4 %), then `ROWS eros-adapters L3 part 2`
  and `touch log/judged-cC3`.
- This run's hand-off builder: `tt-project/state/runs/5332/mk_result.py` reads `l3.json` beside it.

### 14:55 PST 12-07 (run 5332): seed-43 looks and pulse rows of arm L3

- Looked at the seed-43 crops (`crops/c3-s43-{sign,leaves,fur,eyes}.jpg`, `c3-eyes-move-s43.jpg`): 3 forwards
  read like 4 forwards on sign, leaves, fur and eyes, also while the head moves (frames 48-64). No colour fringe
  on the eye rim at frame 120 of seed 43: the faint one of seed 42 is one seed only.
- Pulse tool, three seeds 44 / 42 / 43 (`pulse/c3-s4{4,2,3}-table.txt`):
  still-area flicker S 0.272 / 0.276 / 0.249, 50 0.124 / 0.131 / 0.122, L 0.173 / 0.149 / 0.145,
  L3 0.176 / 0.165 / 0.159 (mean 0.167, 37 % under served's 0.266);
  pulse amplitude S +0.320 / +0.315 / +0.324, L +0.134 / +0.156 / +0.143, L3 +0.173 / +0.191 / +0.182
  (against served 0.54 / 0.61 / 0.56, mean 0.57; L 0.42 / 0.50 / 0.44, mean 0.45);
  sign flicker S 0.465 / 0.470 / 0.458, L 0.248 / 0.248 / 0.253, L3 0.211 / 0.217 / 0.222;
  fur pulse amplitude S +0.891 / +0.194 / +0.936, L +0.589 / +0.564 / +0.325, L3 +0.503 / +0.826 / +0.332:
  seed 42's high fur value at 3 forwards is not a trend over the seeds.
- Diff means of frames 25-240 (`log/look.log`, all / sign / leaves / fur), seed 44: L 11.34 / 3.10 / 2.52 / 23.42,
  L3 11.27 / 2.80 / 2.69 / 23.87; seed 42: L 10.96 / 3.14 / 2.53 / 24.15, L3 10.87 / 2.90 / 2.76 / 23.86.
  Fur under motion at 3 forwards is at the level of 4 forwards.
- Still to come from the post step: seed 43's diff mean, the head-turn eye series (`headturn/series3.txt`,
  `dip3.txt`) and `ROWS-L3.txt`; the verdict on 3 forwards waits for them.

### 15:01 PST 12-07 (run 5332): arm L3 on three seeds (ROWS-L3.txt), part 2

Post step of chain cC3 ended 14:54:54 PST (`log/post-cC3.done`). Table: `/home/smarton/fasth3/private/eros-adapters/ROWS-L3.txt`
(t1334's rows, colour, pulse tool, head-turn eye series, seconds). Seeds 44 / 42 / 43, 3 forwards (L3) beside 4 forwards (L)
and served (S):

- seconds: 7.85 / 7.93 / 7.96 s a warm clip (steady forward 1.87-1.89 s, no stalled forward at load about 102); -0.15 to
  -0.04 s against 8.0 s; -1.88 s against L (9.74 s); -2.33 s against S (10.18 s).
- sign flicker 0.245 / 0.253 / 0.258 (mean 0.252; S 0.541, L 0.291): 53 % under S. Leaves 0.205 / 0.207 / 0.204
  (0.205; S 0.395, L 0.189): 48 % under S.
- pulse amp +0.173 / +0.191 / +0.182 (0.182; S 0.320, L 0.144): 0.57 of S on the mean (0.54 / 0.61 / 0.56); L 0.45.
- luma against the picture at frames 8 / 24 / 120, seed 44: -4.21 / -4.46 / -4.37 (S -6.92 / -6.30 / -6.97, L -3.64 / -3.60 /
  -3.73): 0.6 to 1.2 grey levels darker than L, 2 to 3 lighter than S, on all three seeds.
- colour: saturation and chroma stay within 1.5 % of the clip's own frame 0 over frames 4-120 (no ramp), like L.
- eyes while the head moves (task 1448's line H, limit -14.4 % mean): -21.3 / -10.2 / -6.0, mean -12.5 %: within
  (L mean -13.8 %, S -11.4 %, 50 -9.7 %).
- fur by t1334's hair measure: frame 8 0.874 (S 0.937, L 0.956), frame 24 0.704 (S 0.902, L 0.754), frame 120 1.218
  (S 1.037, L 1.235): 7-9 % under L at frames 8 and 24, level at 120. Not the rule's R3 measure.
- head shift frames 1-8: 24.1 / 24.7 / 21.0 px (L 24.2 / 24.5 / 20.0); sink -7 / -5 / -7 px (L -8 / -5 / -6; S 2 / -3 / -3):
  no head dip. Last frame against the last picture 32.1 / 31.5 / 31.9 dB (S 29.2, L 32.3-32.7).
- by eye (2x crops of sign, leaves, fur, eyes at frames 8, 24, 120, eyes at frames 48-64, diff-mean panels, three seeds):
  3 forwards read like 4 forwards; no new artifact; one faint colour fringe on an eye rim at frame 120 of seed 42 only.

RULE.txt's own measures for R1, R3, R4, R5 (first.py, perframe.py fur box, bgkept.py, crisp.py v2 band c) were not made for
L3 by the post step (post1442.sh and table1442.py know S, 50, L, Lo, H). `l3rule1442.sh` makes them from the three raw
exports (detached `l3rule1442`, started 15:00 PST, log `log/l3rule.log`, marker `log/l3rule.done`) and `l3rule1442.py`
writes `ROWS-L3-rule.txt` (L3 and L against S; its S rows reproduce VERDICT.txt's). After reading it: `touch
log/judged-l3rule`. R6 by the export: the sink row above (D 0 on three seeds; S 0.67). R6 on lossless frames: not possible,
L3's lossless frames were deleted after its rows (message id 3804).

### 15:05 PST 12-07 (run 5332): arm L3, verdict by RULE.txt (part 3 posted)

`l3rule1442.sh` ended 15:02:35 PST (no FAILED line); table `eros-adapters/ROWS-L3-rule.txt`; `log/judged-l3rule` touched.
Arm L3 MISSES R3 and holds R1, R2, R4, R5, R6 (by the export), R7; R8 7.85-7.96 s.
- R3 misses (means of seeds 44/42/43 against S): eyes band c f24 1.45 / 1.50 (-3.4 %), eyes f120 1.24 / 1.35 (-8.0 %;
  per seed 0.96/1.39/1.36 against 1.39/1.62/1.03), quills f120 0.76 / 0.84 (-9.8 %). Six rows hold: eyes f8 +16.5 %,
  quills f8 -1.0 %, f24 +3.8 %, fur detail f8 +4.5 %, f24 -0.5 %, f120 +2.8 %.
- R1: sign 0.25 / 0.55, leaves 0.20 / 0.40. R4: luma -3.67 / -4.80 / -5.00 / -4.30 against S -6.70 / -7.87 / -8.13 / -6.90.
  R5: kept_min 0.76 / 0.75. R2 (ROWS-L3.txt): 0.57 of S. R6: sink -7/-5/-7 px (D 0 inferred from the export; lossless
  frames deleted). Arm L in the same table misses R3 on eyes f120 only.
- The rule is not loosened; the coordinator decides. 3 forwards is not handed to sulphur.
- Left: one-switch arms (job 682 = Ls+Lf, then cC2 = La+Lv), arm H once (cH2), sulphur's twin clips, exabox job 262538.

### 15:38 PST 12-07 (run 5340): update of 15:22 PST, steps 1-2 done, step 3 half read

Coordinator's update of 15:22 PST: L3 goes to sulphur as the stream candidate inside 8.0 s, beside L; RULE.txt is not
rewritten; four steps, one note after each.
- Step 1 done 15:32 PST: `RECIPE-L-L3.txt` (local commit 92bebb76add2 on fasth3-opt) and notes
  `ROWS eros-adapters recipe L L3 (1/2)` and `(2/2)`. Task 1460 chain-tests both arms with it.
- Step 2 done 15:33 PST: note to sulphur d26b61c5e5d44065 (3779 characters; text in `tmp/note-sulphur-L3.txt`): L3 as
  second stream candidate beside arm L's note 81ebcd2436b2b142, its three R3 misses and seed 44's eye dip (-21.3 %) as
  they are. `ttp note --status d26b61c5e5d44065` shows whether sulphur read it.
- Step 3, first half (job 682 = Ls+Lf, post step wrote `eros-adapters/ROWS-b.txt` at 15:32 PST), note
  `ROWS eros-adapters switch split (1/2)` posted 15:34 PST:
  - sign flicker s44/s42: L 0.289/0.288, Ls 0.195/0.196, Lf 0.278/0.264, Lo 0.142/0.143 (S 0.541/0.547, 50 0.148/0.170).
  - leaves: L 0.199/0.192, Ls 0.125/0.122, Lf 0.205/0.200, Lo 0.113/0.105.
  - pulse amp s44 (of S): L 0.145 (0.45), Ls 0.104 (0.33), Lf 0.148 (0.46), Lo 0.109 (0.34), 50 0.106 (0.33).
  - so the attention matmul at lofi (`MINIMAX_H3_SDPA_MM_FIDELITY=lofi`) is the default that costs L most of its shimmer:
    Ls closes 63-64 % of the sign gap to Lo, 80-86 % of the leaves gap and all of the pulse gap. The feed-forward matmul
    (Lf) closes 7-17 % of the sign gap and none of the rest.
  - looks: `crops/b-s44-LsLf-sign.jpg` (stills alike in every arm: the flicker is temporal),
    `look/b-s44-LsLf-diffmean.jpg` and my crop sheet `look/b-s44-LsLf-diffmean-signleaves.jpg` (panels S, 50, L, Lo, Ls,
    Lf; made with `tmp/cropdm.py`): sign outline lit in S, L and Lf, near dark in 50, Lo and Ls. Looks and rows agree.
  - seconds, clean warm clip (s42): L 9.74, Ls 11.24 (+1.50; forward 2.249 against 1.885 s), Lf 10.00 (+0.27; forward
    1.939 s), Lo 12.65 (+2.91: forwards +2.64, decode +0.20). Ls-s44 16.02 s had a 4.83 s stall in forward 4 (left out).
  - reconcile: Ls 2.249 x 4 + 0.10 + 0.38 + 0.16 + 0.38 + 1.11 + 0.09 = 11.23 against 11.24 (residue 0.01 s);
    Lf 1.939 x 4 + 0.09 + 0.39 + 0.16 + 0.38 + 1.11 + 0.09 = 9.98 against 10.00 (residue 0.02 s).
  - gap to 8.0 s: L +1.74, Lf +2.00, Ls +3.24, Lo +4.65; L3 inside (7.85-7.96 s). Ls at 3 forwards: about 8.99 s
    (estimate, not rendered).
  - estimates until job 690, if the costs add up: La about +0.96 s in the forwards, Lv about +0.20 s in the decode.
  - no earlier A/B of these four switches on this request is in this task's records.
  - lossless clips of Ls and Lf are deleted (out/Ls and out/Lf 22M each, records and audio); data folder 198G.
- Running detached from run 5332: sequencer `seqc1442` pid 518137, watcher `watchc1442` pid 520108. Job 690 (chain cC2,
  La+Lv) submitted 15:27:42 PST, queued at 15:37 PST. After it the sequencer starts cH2 (arm H once).
- Next wake (probe `probec1442.sh`): read `ROWS-b.txt` again for La and Lv, look at `crops/b-s44-<sig>-{sign,leaves}.jpg`
  and the diff mean first, post `ROWS eros-adapters switch split (2/2)` with reconcile and gap lines, confirm the
  lossless clips are deleted and post `du -sh /home/smarton/fasth3/data/t1442`; then arm H's rows if cH2 rendered it,
  else one line that it was not rendered.

### 16:57 PST 12-07 (run 5363): one-switch arms La and Lv and arm H read

- Chains: cC2 (La+Lv) = job 690, ended rc 0 at 16:02 PST; cH2 (arm H, three seeds) = job 697, submitted 16:03 PST
  after one refused submit (a live stream held the box), ended rc 0 at 16:26 PST. Sequencer and watcher ended rc 0;
  nothing of this task runs detached or waits in the blx04 line.
- Step 3, part 2 (note `ROWS eros-adapters switch split (2/2)`, table `ROWS-b.txt`): La (`MINIMAX_H3_AGMM_MODE=accurate`)
  closes 6 % / -3 % of the sign gap between L and Lo (seeds 44 / 42), -9 % / -1 % of the leaves gap, pulse 0.145
  (L 0.144), for +1.31 s (11.04 s; forward 2.201 s). Lv (`H3_VAE_TILE_OVERLAP=64`) closes 0 % / 0 % and -2 % / 0 %,
  pulse 0.143, for +0.20 s (9.93 s; decode 1.30 s). So of the four speed defaults only the attention matmul
  (`MINIMAX_H3_SDPA_MM_FIDELITY=lofi`) costs L its shimmer; Ls (hifi2) closes 63-64 % of the sign gap, 80-86 % of the
  leaves gap and all of the pulse gap for +1.50 s. Sum of the four single costs 3.28 s against Lo's 2.91 s (Lo also
  has the step cache and assemble-beside-decode off, and one clean clip per arm: the costs are within 0.4 s).
  Looks: `look/b-s44-LsLfLaLv-diffmean-signleaves.jpg` (panels S, 50, L, Lo, Ls, Lf, La, Lv; `tmp/cropdm.py`): sign
  outline lit in S, L, Lf, La and Lv, near dark in 50, Lo and Ls. Looks and rows agree.
  reconcile: La 2.201 x 4 + 0.09 + 0.38 + 0.16 + 0.40 + 1.11 + 0.09 = 11.03 against 11.04; Lv 1.885 x 4 + 0.09 +
  0.38 + 0.16 + 0.37 + 1.30 + 0.08 = 9.92 against 9.93. gap to 8.0 s: L +1.74, Lf +1.94, Lv +1.93, La +3.04, Ls +3.24.
- Step 4, arm H (note `ROWS eros-adapters H (1/1)`, `ROWS-H.txt`, `VERDICT.txt`): misses R2 and R3, 22.81 s warm
  (forward 2.550 s x 8; +14.81 s to 8.0 s; `reconcile-H.txt` rc 0, residue 0.00). R1 holds (sign 0.31, leaves 0.25
  against S 0.55 / 0.40, L 0.29 / 0.19); R2 misses (pulse 0.24 = 0.75 of S); R3 misses on eyes f120 only
  (1.21 = 0.93/1.48/1.22 against S 1.34); R4-R6 hold; colour shift V +1.1 from frame 24 that S does not have.
  Looks: `crops/s44-eyes.jpg`, `s42-eyes.jpg`, `s43-eyes.jpg`, `s44-fur.jpg`, `s44-sign.jpg`,
  `look/s44-diffmean-signleaves.jpg` (S, 50, L, Lo, H). H's motion follows the 50-step clip, not S or L: on seeds 44
  and 42 the head is tilted up at frame 8 (and 24 on seed 42), so the eyes window holds nose and mouth there, and
  on seed 44 the eyes are closed at frame 120 (a blink): the eyes rows of H are content as much as sharpness.
  Frames clean, no new artifact; the sign outline in the difference video is lit about like L. No stream candidate.
- Background stability of H: `bgstab/pairs-H.txt`, rows `bgstab/rows-H.jsonl` (detached job `bgstabH1442` of run
  5363, the same command as `bgstab1442`); appended to `bgstab/rows.jsonl`, `BGSTAB.txt` made again.
- Lossless clips of H deleted (three .yuv of 376 MB); `du -sh /home/smarton/fasth3/data/t1442` = 198G
  (dit_cache-v1n 125G, h3-layout 62G, jit 11G, tree 254M, out 182M). Kept: `RECIPE-L-L3.txt` points at the tree,
  the weight folder, the converted weights and the kernel cache there, and task 1460 chain-tests that recipe.
  Ledger entries 7831, 7832, 7947 and 7963 stay open (they end 12-10 PST); whoever closes task 1460 can remove
  the data folder with entry 7831's undo.
- Exabox: Slurm job 262538 (node bh-glx-110-a08u14, CPU-only scoring of 2 list lines, queued 12:39 PST) never
  started; cancelled by id and name at 16:54 PST with the driver's own form (line in `/data/smarton/fasth3/alloc.log`),
  staged clips removed (`score/261207-203938-855efc/b1/clips`). No row waited for it. Not scored: motion smoothness
  of L seed 44 and of Lo's three seeds. The driver's state file `state/fasth3-score/exabox/855efc1696a9.json` still
  names the job: a rerun of the list would see it CANCELLED and submit again.
- Sulphur's own measurement of arm L (note 639f0dfed228034b, their box, their measure): one cross-check line in the
  hand-off only; not set beside blx04 rows.
- Cells for the final hand-off: rule, builds, L, Lo and H on three seeds, times; `motion` unrunnable by the spec's
  own condition (job 3 only if L or H holds R1-R7 on the still scene: L misses R3, H misses R2 and R3).
- Background stability rows (`BGSTAB.txt`, ratio_own): S 1.611, L 1.297, Lo 1.285, H 1.424.

### 17:05 PST 12-07 (run 5363): the coordinator's order of 16:55 PST, one last arm Ls3 (job 711 in the line)

- Order: H renders nothing more. Arm Ls3 = L3 (v1n + LightX2V x1.0, 3 forwards, sigmas 1.0, 0.92308, 0.75, 0.0, L3's
  noise) with only `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`; ONE blx04 job, seeds 44 / 42 / 43; then `ROWS eros-adapters
  Ls3`, and, if it holds R1-R6 or misses only where L3 missed, its keys into `RECIPE-L-L3.txt` and one note to sulphur
  (second candidate, misses and seconds told, not served before task 1460's chained and moving-camera rows for L3).
- Rule first: addendum A9 in `/home/smarton/fasth3/private/eros-adapters/ADDENDA.txt` (17:00 PST, before the job).
- Code of this arm: label `Ls3` in `run1442.sh` and `drive_t1442.py`; `postd1442.sh` (rows, crops, pulse group, head
  turn, `ROWS-Ls3.txt`), `l3rule1442.sh` / `l3rule1442.py` / `table3_1442.py` take `ARM3=Ls3` (their L3 output is
  unchanged: compared with `ROWS-L3.txt` and `ROWS-L3-rule.txt`); `tmp/mkls3.py` made those edits.
- Job: chain `cS3`, blx04 broker job 711, submitted 17:03 PST behind jobs 707 (sulphur), 708, 709 (task 1460) and
  710. Sequencer `seqd1442.sh` runs detached from run 5363 (`state/runs/5363/seqd1442.log`, `.rc`): chain, then
  `postd1442.sh` (log `postd-Ls3.log`), `l3rule1442.sh` (log `rule-Ls3.log`), the noise check
  (`eros-adapters/NOISE-Ls3.txt`), `du -sh`, and its code in `seqd1442.done` (0 = rows made; 31 = chain clean but a
  table missing; 99 = device fault, nothing more submitted). A preempt gets one resume job (chain cap 2).
- Next step on a wake (standard tier: it reads and judges rows):
  1. `cat tt-project/t1442/seqd1442.done`; `tail -c 1500 tt-project/state/runs/5363/seqd1442.log`; `cat
     eros-adapters/NOISE-Ls3.txt` (each seed must say "the same as L3's").
  2. Open first: `crops/cLs3-s44-{sign,leaves,fur,eyes}.jpg`, `crops/cLs3-eyes-move-s44.jpg`,
     `look/cLs3-s44-diffmean.jpg` (panels S, 50, L3, Ls3) and frames of `clips/Ls3-ex4fl-10-f3-eu-s44-diff.mp4`;
     then `ROWS-Ls3.txt` (flicker, pulse, colour, head dip, seconds with the reconcile, against-L3 and gap lines)
     and `ROWS-Ls3-rule.txt` (R1, R3, R4, R5 per seed, Ls3 with L3 and L beside it).
  3. Post `ROWS eros-adapters Ls3` (at most 3 parts under 1,100 characters, table paths in the note).
  4. If it holds R1-R6 or misses only where L3 missed: add the Ls3 block to `RECIPE-L-L3.txt` (the only difference
     from L3 is `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2` at load) and `ttp note --to sulphur` from the template
     `tmp/note-sulphur-L3.txt`.
  5. Close: `touch eros-adapters/log/judged-cC2 judged-cH2 judged-cS3 judged-all`; lossless clips gone
     (`ls /home/smarton/fasth3/data/t1442/out/Ls3/*.yuv` empty), `du -sh` in a note; `tp-commit`; obligations o569
     (progress and receipt) and o591 (progress); result.json `done` with the chat message and the cells.
- Draft of the final hand-off (cells, tried, follow-ups, key lines for the chat message; fill the `<<Ls3 ...>>`
  marks): `tmp/handoff-draft.json`. Commits of this run: eac997dad28d, 85edab1690d2.
- Estimate before the job: Ls forward 2.249 s x 3 + stages about 2.2 s = about 8.99 s for Ls3 (L3 7.85-7.96 s).

## State at 17:35 PST 12-07 (run 5373): Ls3 judged, the task is closed

- blx04 job 711 (Ls3, submitted 17:03 PST, exit 0 at 17:21 PST): three timed clips, the same noise as L3's on
  seeds 44, 42, 43. Crops, the eyes-move strips and the difference frames were opened before the rows were posted.
- Ls3 by RULE.txt against S (ADDENDA A9), mean of the three seeds: holds R1 (sign 0.20 against 0.55, -64.0 %;
  leaves 0.15 against 0.40, -62.2 %), R2 (pulse 0.48 of S), R4, R5 (kept_min 0.76), R6 (no dip on the export);
  misses R3 on eyes f120 -10.1 %, quills f120 -6.1 % (both rows L3 missed) and fur detail f24 -3.8 % (a row L3
  held; Ls3 holds eyes f24, which L3 missed). Beside the rule: task 1448's head-turn eye row -18.1 %, past its
  -14.4 % limit (L3 -12.5 %, L -13.8 %, S -11.4 %).
- Seconds: 8.92 / 9.04 / 8.95 s warm (forward 2.239 s x 3), 0.92 s over the 8.0 s target, 1.07 s over L3.
- A9's "misses only where L3 missed" was read by rule line (Ls3 misses R3 only, the line L3 missed): Ls3 went to
  sulphur as a second candidate with every miss and the over-target seconds told, not to be served before task
  1460's chained and moving-camera rows. By row it has one miss L3 did not have (fur f24) and the head-turn row
  past the limit: the hand-off says so.
- Posted: three `ROWS eros-adapters Ls3` notes; section 10 of `RECIPE-L-L3.txt`; the note to sulphur (queued as
  number 11 in the outbox, to be filed as ae761e8423e997ad; text in run 5373's `sulphur.txt`).
- Closed: `log/judged-cC2 judged-cH2 judged-cS3 judged-all` touched; no lossless frames left under
  /home/smarton/fasth3/data/t1442 (find for *.yuv: 0); the folder is 198G (dit_cache-v1n 125G, h3-layout 62G,
  jit 11G), ledger entries 7831, 7832, 7947, 7963 on blx04 stand until 12-10 PST (the recipe's files; task 1460
  and serving may read them).
- Nothing is left for this task. Follow-ups are in the hand-off (the default-on change once task 1460's rows pass,
  the removal of the data folder, the motion-smoothness scoring).
