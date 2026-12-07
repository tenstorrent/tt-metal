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
