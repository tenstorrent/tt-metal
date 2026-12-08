# Task 1482 notes (ErosMax two passes: colour gain, levers left; fast pan clip with const)

## Done
- 21:46-22:00 PST 12-07: capped reads of task 1449's record; update of 21:53 PST acked (sulphur's hold on blx04
  until 02:37 PST 12-08 at the latest: no device wait in a model run; chain retries each minute on exit 75).
- 22:05 PST 12-07: dated addendum in /home/smarton/fasth3/private/erosmax-colour/RULE.txt (lever A forms ps/pg with
  the base a0, lever B arms 2r/2h/2j, the fast stream cell's lines). The rule above it is unchanged.
- tt-project/t1482/: trim1482.py (lever A), levera.sh (wrapper), rule1449.py + sat1449.py (1449's row scripts, copied
  unchanged from its local branch at b531da7f5201's notes commits).

## Lever A (CPU only)
- Run: `ttp detach levera2 -- /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu bash $PWD/tt-project/t1482/levera.sh`
  (blx04 through fasth3-cpu at nice 19: the route to the Beanfield hosts is down tonight).
- Rows land in /home/smarton/fasth3/private/erosmax-colour/t1482/{rows,clips,stills}; frames under
  /home/smarton/fasth3/data/t1482/trim are removed by the wrapper after each clip.
- Then: `T1449_X=.../private/erosmax-colour/t1482 python -I tt-project/t1482/rule1449.py table A0=PS ...` and
  `motion`; read the crop sheets and the difference videos before the numbers; post `ROWS erosmax-colour pixel-trim`.

## Lever B + fast pan (one blx04 job, not yet built)
- Tokens: required ex4s-10-f8-2r-s44, ex4s-10-f8-2h-s44, ex4s-10-f8-2j-s44, ex2fl-10-f3r1-2e-s44, ex2fl-10-f3r1-ec-s44;
  optional in this order ex4s-10-f8-2r-s42, ex4s-10-f8-2r-s43, ex4s-10-f8-2h-s42. Label v1th on tree-b531da7f5201.
- Driver: 1449's drive_t1449.py (copy at /tmp/t1482-drive1449.py) with arms 2r (sampler flipped to euler in the
  hand-off hook), 2h (denoise 0.35), 2j (denoise 0.45). Frames folder needs ex2-last.png (t1227..t1472 have it).
- Before submit: CPU start proof, device-lint.sh, chain with chain_job, `ttp detach ... --idle-ok`.

## Next step
See the last line of this file's log below.

## Log
- 22:03 PST: scripts written, lever A about to start.

## State at 22:12 PST 12-07 (run 5474, after 4th compaction)
- Lever A job `levera2` ended rc 0 (`LEVERA DONE`); rows in /home/smarton/fasth3/private/erosmax-colour/t1482/rows,
  clips in .../clips. Partial read: s44 C0 a0 1.029 1.034 1.039 1.041 1.043 1.060 -> ps 1.000 1.002 1.007 1.009 1.011 1.028
  (misses at 48 and 120); pan clip ps lowers chroma about 2 % from frame 1 (join line misses on the pan).
- Next for lever A: `table` a0=ps and a0=pg on the 3 seeds, `motion` on the pan pair, join read, C7 from *.trim.json,
  crops read by a subagent, then post `ROWS erosmax-colour pixel-trim`.
- fast-crops cell done, row posted.
- Device job: files being written in tt-project/t1482 (drive_t1482.py and run1482.sh are sed copies of 1449's;
  still to add: arms 2r/2h/2j in the driver, R=/home/smarton/fasth3/data/t1482 staging by prep1482.sh, HEAD.sha,
  blx04-submit.sh, chain, spec). Then CPU start proof (check + collect), device-lint, detached chain, hand off waiting.

## State at 22:27 PST 12-07 (run 5474, after 6th compaction)
Lever A is measured and read (crops and difference pictures first, then numbers). ROWS note `pixel-trim`: see Log below for whether it is posted.
Results root /home/smarton/fasth3/private/erosmax-colour/t1482/{rows,clips,stills}; tables /tmp/t1482/table-ps.txt, table-pg.txt.
Per-clip constants (d_u, d_v, gain): s44 -0.822 -0.007 0.9651; s42 -0.901 +0.132 0.9631; s43 -0.987 +0.007 0.9586; pan -0.704 +1.424 1.0037.
C0 chroma / own frame 0 at 2,4,8,24,48,120 (a0 = same clip through the same second export, no trim; ps = shift; pg = gain):
- s44 a0 1.029 1.035 1.040 1.041 1.043 1.060 | ps 1.000 1.002 1.007 1.008 1.011 1.028 | pg 1.000 1.001 1.004 1.004 1.007 1.023
- s42 a0 1.026 1.033 1.047 1.048 1.054 1.058 | ps 0.997 1.001 1.013 1.013 1.020 1.023 | pg 0.995 0.997 1.009 1.009 1.015 1.018
- s43 a0 1.034 1.040 1.050 1.053 1.054 1.054 | ps 1.000 1.004 1.013 1.016 1.017 1.017 | pg 0.996 0.999 1.006 1.008 1.010 1.009
Join frame1/frame0: a0 1.017 1.016 1.024; ps 0.987 0.985 0.988; pg 0.982 0.979 0.982 (both miss 0.99-1.01: the rise is a ramp, a constant over-corrects frame 1).
C3 fur mean (8/24/120): a0 1.483 1.933 2.140; ps 1.483 1.947 2.143; pg 1.480 1.940 2.143. C4 sign 0.300/0.295/0.296 -> ps 0.299/0.294/0.296, pg 0.301/0.296/0.297. C5 15,0,9 px same. C6 0.831,0.846,0.824 same. C7 trim CPU 0.18-0.28 s a clip.
Pan (ex2 s44): near-copy [] -> []; hitch 8.726 -> 8.734 ps, 8.728 pg; kept_min 0.38 same; chroma/frame0 a0 0.996 0.997 0.996 1.005 0.978 0.984 1.012; ps 0.978 0.979 0.976 0.982 0.953 0.960 0.985 (worse); pg as a0 (gain 1.0037).
Look (subagent, 18 fur pairs + joins + pan + difference pictures): fur identical; no visible step 0->1; ps on pan measures toward cyan (R -2.2, G +0.9, B +1.4), not visible; pg adds a 1-level chroma dither in flat coloured areas, only visible at 8x contrast.
Verdict lever A: neither form holds every line. ps misses C0 (all seeds) and join, pulls the pan 2-4 % down. pg closest: C0 inside at frames 2-24, misses s42 f48 (1.015) and s44 f120 (1.023), misses join (0.98), does nothing on pan. Nothing of lever A lands as is. Levers the rows name: a ramped per-frame gain; holding latent means during the refine's sampling.

Device job files: drive_t1482.py has arms 2r (Euler refines, set in the hand-off hook), r3 (refine denoise 0.35 = addendum's 2h), r4 (0.45 = addendum's 2j). run1482.sh = sed copy of run1449.sh.
Plan: ex4s-10-f8-2r-s44,ex4s-10-f8-r3-s44,ex4s-10-f8-r4-s44,ex2fl-10-f3r1-2e-s44,ex2fl-10-f3r1-ec-s44 ; optional ex4s-10-f8-2r-s42,ex4s-10-f8-2r-s43,ex4s-10-f8-r3-s42 ; label v1th.
Still to write: HEAD.sha (b531da7f520148df501405a563bc2dad1060d6d4), prep1482.sh (reflink staging from data/t1449 to data/t1482: tree-b531da7f5201, dit_cache without *.lock, jit, cases.json, frames + ex2-last.png, tmp), blx04-submit.sh (sed of /tmp/t1482/blx04-submit.sh), chain1482.sh (sed of /tmp/t1482/chain1449.sh; fix its line `SHA=$(cat $R/tree-74d30a3909cd/COMMIT)` -> head -c 40 $D/HEAD.sha).
Then: run1482.sh v1th check + T1482_COLLECT=1 (CPU start proof), device-lint, killscan, `ttp detach chain1482 --idle-ok "waits on the blx04 broker" -- bash .../chain1482.sh jb v1th <plan> <opt> 1`, hand off waiting (light wake; probe: chain .done marker exists or driver pid dead).
- 22:26 PST: ROWS erosmax-colour pixel-trim posted (3 parts); o569 progress recorded.

## State at 22:34 PST 12-07 (run 5474, after 7th compaction): the one device job is in the broker's line

- Chain `chain1482.sh ja` launched detached at 22:32 PST (`ttp detach chain1482`, log and rc in run folder 5474;
  state files `tt-project/t1482/ja.{pid,state,log,results,ran,done}`). It submitted blx04 job **994** (600 s,
  preemptable), 5th in the line behind 989 (running), 990, 991, 992, 993. Max 2 jobs: a second one only if the
  first ends before its required plan (a preempt), for the clips left.
- Plan (label v1th = tree b531da7f5201 of task 1449, colour key off unless the arm sets it, noise of job 694):
  required `ex4s-10-f8-2r-s44, ex4s-10-f8-r3-s44, ex4s-10-f8-r4-s44, ex2fl-10-f3r1-2e-s44, ex2fl-10-f3r1-ec-s44`;
  optional `ex4s-10-f8-2r-s42, ex4s-10-f8-2r-s43, ex4s-10-f8-r3-s42`.
  2r = 8 LCM small + 3 Euler refines; r3 = refine denoise 0.35; r4 = 0.45; 2e = fast recipe as served on the pan
  clip (3 Euler small + 1 Euler refine, first+last); ec = the same with colour mode const.
- CPU proofs before the submit: `run1482.sh v1th check` ok, pytest collect rc 0, device-lint rc 0, killscan clean.
- After the job the chain runs `post1482.sh` (colour rows by `sat1449.py` into
  `/home/smarton/fasth3/data/t1482/rows/dev-v1th.{txt,jsonl}`); clips in `/home/smarton/fasth3/data/t1482/out/v1th`.
- Wait probe: `bash tt-project/t1482/probe1482.sh ja || exit 1` (passes on the end marker `ja.done`, or when the
  driver is gone without one, e.g. after a reboot).
- **Exact next step (next run)**: read `tt-project/t1482/ja.results`, `ja.log` and the job's log; if the job failed,
  quote its last 20 log lines and first error line. Rows: colour (C0, join) from `rows/dev-v1th.txt`; C3 fur window
  by `python -I /home/smarton/chat-run/perframe.py` (BOX=100,330,320,240, MARGIN=16) with the 3x crops read first;
  C4 sign flicker, C5, C6 by the row scripts of task 1449 in `tt-project/t1482/`; pan rows by
  `motionrows1482.py`; seconds from the job's own log lines against job 694's. Post `ROWS erosmax-colour refine`
  and `ROWS erosmax-colour fast-pan` (at most 3 parts, each under 1,100 characters). Then decide by RULE.txt and its
  addendum of 22:05 PST: an arm that misses C0, C3 or C4 on seed 44 gets no further job. Fast cell: if (i)-(iii)
  hold, land const alone (cut list `tt-project/state/runs/5470/for-next-task.md`; new CPU tests shown failing on the
  base commit and passing on the head; exact-head job; checks; opus ponytail; `ttp push --detach`; `landed:` note;
  `ttp note --reply e60ec25e985b0916`; `ttp obligation receipt o569`).
- Kept on blx04: `/home/smarton/fasth3/data/t1482` (machine change #8150): the job and its rows need it.

## Log
- 22:32 PST: chain ja launched, blx04 job 994 queued (5th in line).

## State at 23:22 PST 12-07 (run 5499, after 3rd compaction): everything measured and read, notes to post

Job 994 on blx04 completed 22:59 PST (8 clips, label v1th). Clips `/home/smarton/fasth3/data/t1482/out/v1th`, rows JSON
`/home/smarton/fasth3/private/erosmax-colour/t1482/rows`, tables `/tmp/t1482/table-{pr,pf,pan-pr,pan-pf,2r,r3,r4,fastpan}.txt`,
`motion-{pr,pf,fastpan}.txt`, look pictures `.../t1482/look`, crop sheets `.../t1482/stills`. RULE.txt addendum for the
pixel-ramp written 23:02 PST, before its compute. Looks were read first (two opus subagents), numbers after.

### Pixel-ramp (CPU only, fasth3-cpu at nice 19; Beanfield route down)
- pr (per-clip gain from frames 1-8, held after 8): C0 at 2,4,8,24,48,120: s44 1.007 1.004 1.002 1.001 1.003 1.019;
  s42 1.007 1.002 1.002 0.998 1.005 1.008; s43 1.006 1.003 1.001 1.001 1.003 1.002 (all hold). Join 0.997 on 3 seeds
  (a0 1.017 1.016 1.024). Luma identical; fur mean 1.483 1.937 2.140 (a0 1.483 1.933 2.140); sign flicker 0.301 0.294
  0.298 (a0 0.300 0.295 0.296); head dip, background same. Pan (ex2 s44): chroma/frame 0 moves at most 0.003, no
  near-copy frame, hitch 8.726 -> 8.713, kept 0.38: no guard needed.
- pf (fixed curve, leave one seed out): s44 1.005 1.001 0.994 0.992 0.994 1.009; s42 1.002 1.000 1.004 1.002 1.008
  1.011; s43 1.012 1.009 1.008 1.009 1.010 1.009 (one miss, s43 frame 2, by 0.002). Joins 0.994 0.993 1.004. Pan
  chroma/frame 0 0.972 0.963 0.961 0.932 0.939 0.965: guard needed.
- C7: float form 0.42-0.50 s a clip (over the 0.3 s line); table form (`ramplut1482.py`) 0.130-0.164 s, byte-identical
  on all 4 clips, two rounds; measuring the gains 0.02-0.03 s.
- Look: no softer fur, no colour step 0->1, no banding; difference about 2 RGB levels mean.
- Verdict: pr is a candidate (holds every line), pf only with a guard. Not committed, not landed: coordinator decides.

### Lever B (refine settings), against as served from the same noise
- 2r (Euler refines): C0 s44 1.029 1.035 1.037 1.038 1.040 1.052; s42 1.035 1.039 1.049 1.045 1.050 1.055; s43 1.036
  1.041 1.047 1.048 1.050 1.049: miss. Sign flicker 0.356->0.425, 0.348->0.443, 0.347->0.413 (+19-27 %): miss.
- r3 (denoise 0.35): C0 s44 1.011 1.012 1.017 1.016 1.018 1.031; s42 1.012 1.015 1.024 1.025 1.031 1.034: miss. Sign
  flicker 0.356->0.387, 0.348->0.380 (+9 %): miss. Fur number 1.21 1.78 2.28 against 1.40 2.15 2.69 on s44.
- r4 (denoise 0.45), s44: C0 1.000 1.003 1.002 0.996 0.997 0.999 holds; sign flicker 0.356->0.420 (+18 %) miss; fur
  number 1.41 1.36 1.62 against 1.40 2.15 2.69 (-37 %, -40 % at 24, 120); look: smoother, paler fur, other motion,
  price tag on the sign changes at frame 120.
- Seconds (job 994's renders.jsonl): steady 2r 13.81, 13.51; r3 13.74; as served 14.54, 14.10 (task 1449's rows).
- Verdict: no arm holds every line; the refine's settings end as a lever; no further colour device job.

### Fast pan pair (ex2 first+last, seed 44): 2e as served -> ec (colour mode const)
- Near-copy frames 2e [1,13,16,25,58,67,118,127,169,220,229] -> ec [1,13,16,25,31,58,67,118,127,169,229]: frame 31 new,
  220 leaves (11 -> 11). Frame 31 step 4.051 (cut 3.989) -> 3.867 (cut 4.013). Line (i) misses by the letter.
- Hitch 8.268 -> 8.269; kept_min 0.254 same; sign flicker 1.479 -> 1.465, leaves 1.639 -> 1.613; head dip 11 px same;
  chroma/frame 0 at 120 1.043 -> 1.039; seconds 7.144 -> 6.35 (both first clip of their arm). Look: same as 2e.
- Verdict: by the spec nothing lands for the fast cell; near miss told with rows, coordinator decides.

### Exact next step
Post `ROWS erosmax-colour pixel-ramp`, `refine`, `fast-pan` (see Log for which are out), `ttp obligation progress` and
`receipt o569`, `tp-commit --check`, machine change #8150 kept with a reason, write result.json (done, `no_push`).

## Log
- 23:24 PST: ROWS erosmax-colour pixel-ramp (3 parts), refine (3 parts), fast-pan (2 parts) posted; o569 progress recorded. Left: tp-commit --check, machine change #8150 kept with a reason, result.json, o569 receipt.
- 23:28 PST: result.json written in run 5499 (status done, no_push; cells named, fast-landing and landing as cells_unrunnable; two follow-ups: ramp pr landing, fast const landing, each only if the coordinator takes it); o569 receipt recorded. Nothing left for this task.
- 23:40 PST: hand-off sent back once by the de-slop scan of the drivers. Fixed in bf15b6de79b5: chroma_planes, half_size, trim_clip, ramp_clip; header comments of 7 drivers state the rule. Checked after the rename: ramp measure on seed 44 equal (r, s, m), table form still byte-identical (0.156 s against 0.434 s). Left as they are, with the reason in result.json: blx04-submit.sh and chain1482.sh (template copies), rule1449.py and sat1449.py (task 1449's row scripts), short names shared with unrelated programs, literals of the rule in one-off drivers.

## Run 5517 (attempt 3), 23:52 PST 12-07 on: the coordinator's 23:32 PST update (fast-last-frame, then the const landing)
- 23:53 PST: RULE.txt addendum for cell fast-last-frame written before the compute.
- 23:58 PST: line L holds on all four fast pairs (const 0.76-1.03 dB closer to the last picture; rows
  `/home/smarton/fasth3/private/erosmax-colour/t1482/rows/fast-last-frame.jsonl`, script `tt-project/t1482/lastframe1482.py`).
  `ROWS erosmax-colour fast-last-frame` posted.
- Next: cell fast-landing. Second worktree from origin/ltx-rt (never switch this one), const mode only from
  b531da7f5201 (cut list `tt-project/state/runs/5470/for-next-task.md`), on by default for the ErosMax fast stream cell
  only, key `MINIMAX_H3_REFINE_COLOR=off` gives as served. Tests failing on the base; one blx04 job on the exact head.
- Paths for the two-pass ramp task (pr): scripts `tt-project/t1482/ramp1482.py`, `ramplut1482.py`, `ramp.sh`,
  `ramplut.sh` on this branch; curves and clips `/home/smarton/fasth3/private/erosmax-colour/t1482/ramp/`; rows
  `/home/smarton/fasth3/private/erosmax-colour/t1482/rows`; job 994 clips `/home/smarton/fasth3/data/t1482/out/v1th`.

### Cell fast-landing: state at 00:20 PST 12-08 (run 5517, after the 3rd compaction)

- Land worktree: `/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1482-land`, branch `ttp/t1482-land`, base
  origin/ltx-rt 9ef37adb150f. The task worktree stays on its own branch.
- Design: key `MINIMAX_H3_REFINE_COLOR` (`const` | `off`), unset = table `REFINE_COLOR_CONST` in policy.py, which lists
  only ErosMax v1t `((1344, 768), 10, ("first", "last"), 3, 3, 1, "euler")` with first pass (2/3, learned);
  `policy.refine_color(...)` shares the listing logic with `prompt_keyframes` through `_lists`. The pipeline reads it in
  `__call__` beside `text_only`, passes `keep_color` to `_denoise_and_decode` and `_denoise_refine`; there the later
  latent frames get one amount per channel, the plain mean of `(before - before[:1]) - (after - after[:1])` over
  frames 1 on (1449 used lstsq on a ones column: same value up to float bits, so the device clip may differ from ec in
  last bits; report byte-equal or max pixel difference and PSNR).
- Done: policy.py; in the pipeline the import, `frame_color`, the `job` tuple in `__call__`.
- Left: plumbing and the const step in the pipeline, the tests (test_policy_minimax_h3.py and
  test_lowres_steps_minimax_h3.py), tests failing on the base, one commit, the CPU check of mean against lstsq, the
  blx04 job on the exact head (600 s, one in line), ttp checks, the ponytail lane, ttp push --detach, the landed note
  and the reply to sulphur's note e60ec25e985b0916.

### Cell fast-landing: state at 00:30 PST 12-08 (run 5517, after the 4th compaction)
- Land worktree `tt-project/worktrees/t1482-land`, branch `ttp/t1482-land`, base origin/ltx-rt 9ef37adb150f.
  Committed there: fa1194d1e2ca (3 files, +174 -16: policy.py `REFINE_COLOR_ENV`, `REFINE_COLOR_CONST`,
  `refine_color`, `_lists`; pipeline `frame_color`, `keep_color` in `_denoise_refine`; 3 tests in
  test_lowres_steps_minimax_h3.py). Commit made with `SKIP=check-models-do-not-import-tests`: that hook fails on
  ltx-rt itself (models/tt_dit/tools/diffvae_bench.py:756, an LTX file this task does not touch; same as tasks
  1302, 1405, 1409). `ttp push` will need the same SKIP.
- CPU tests before the commit, same tree: 362 passed (the three related files). Env: build
  B=tt-project/worktrees/t1140-land, `TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools
  LD_LIBRARY_PATH=$B/build_Release/lib`, python_env's python, `pytest --rootdir=. --confcutdir=. -p no:cacheprovider`.
- Next: (1) rerun the three files on fa1194d1e2ca; (2) new tests on base 9ef37adb150f (temp worktree, copy the
  test file) must fail; (3) CPU: plain mean against 1449's lstsq on random latents; (4) `ttp slop`; (5) device
  job on the exact head: HEAD.sha = fa1194d1e2ca..., tree copy /home/smarton/fasth3/data/t1482/tree-fa1194d1e2ca
  (prep1482.sh), plan check, device-lint, killscan, CPU start proof, chain_job, ttp detach; (6) ttp checks
  --target origin/ltx-rt, ponytail lane (opus), ttp push --detach; (7) landed note, reply to e60ec25e985b0916.

### Cell fast-landing: state at 00:24 PST 12-08 (run 5517, after the 5th compaction)
- Done since the last state: (1) head fa1194d1e2ca, three related test files: 362 passed (`state/runs/5517/out/clip-4.log`).
  (2) base 9ef37adb150f with the head's test file: collection ImportError on `REFINE_COLOR_ENV` (clip-5.log); with a
  stand-in for that name, `-k "keeps_the_colour or keeps_its_colour or refine_colour"`: 7 failed, 16 passed
  (clip-6.log; the 16 are the jobs expected False). (3) mean against 1449's fit (`scratch/meanfit1482.py`): equal to
  8e-17 in double; in float32 on a real pair 1,939,841 of 7,160,832 latent entries differ, at most 4.77e-07; keyframe
  rows and first frame equal as served in both. Latent rows at 10 s 1344x768: 2016 keyframe rows, then 72 frames x 1008.
  So the head's default clip may differ from ec in last bits: report byte-equal or frames/max diff/PSNR.
- Driver (commit 9b832014d2ea): arm `eo` = arm 2e with `MINIMAX_H3_REFINE_COLOR=off`; arm 2e on the head is the
  default (expects the log's colour line); `req["keeps_color"]` in each record.
- Next, in order: `tt-project/t1482/HEAD.sha` = full sha of fa1194d1e2ca; tree copy
  `/home/smarton/fasth3/data/t1482/tree-fa1194d1e2ca` with `COMMIT` (prep1482.sh); CPU proof that `refine_color` is True
  for the driver's request and False with off; `run1482.sh v1th check <plan> -` and `T1482_COLLECT=1`; plan check;
  device-lint; killscan; chain_job; `ttp detach`. Plan: `ex4fl-10-f3r1-2e-s44,42,43`, `ex2fl-10-f3r1-2e-s44` (default,
  against ec clips), `ex4fl-10-f3r1-eo-s44` (against 2e byte for byte), `ex4s-10-f8-2p-s44` (against job 694's twin).
  Then the HyperFlow 8-step twin as its own job; ttp slop, ttp checks --target origin/ltx-rt, ponytail lane (opus),
  `SKIP=check-models-do-not-import-tests ttp push --detach`, landed note, reply to e60ec25e985b0916.

## Cell fast-landing: state at 00:36 PST 12-08 (run 5517, after the 6th compaction)

Done since the last section:
- Label `v1tl` = the landing commit fa1194d1e2ca (`tt-project/t1482/LAND.sha`), tree
  `/home/smarton/fasth3/data/t1482/tree-fa1194d1e2ca` (staged by `tt-project/t1482/prepland1482.sh`, with reflink
  copies of task 1449's dit_cache and jit; the earlier staged tree-b531da7f5201 was gone). Outputs go to
  `/home/smarton/fasth3/data/t1482/out/v1tl`. The job leaves `MINIMAX_H3_REFINE_COLOR` unset; arm `eo` sends `off`.
- CPU proofs: `run1482.sh v1tl check` ok (build e73131f2687c); `T1482_COLLECT=1 run1482.sh v1tl 570 ...` collects
  `test_t1482[NOTSET-4x8]` (log `state/runs/5517/collect-v1tl.log`); `scratch/refinecolor_proof1482.py` on the
  driver's own requests: fast first+last clips (ex4fl, ex2fl) unset True / off False / const True; two-pass clip
  unset False / off False / const True (the key's `const` forces it on any refine: serving only ever needs `off`).
- Head job plan: PLAN `ex4fl-10-f3r1-2e-s44,ex4fl-10-f3r1-eo-s44,ex4s-10-f8-2p-s44,ex2fl-10-f3r1-2e-s44,ex4fl-10-f3r1-2e-s42,ex4fl-10-f3r1-2e-s43`
  OPT `ex4fl-10-f3r1-eo-s42,ex4fl-10-f3r1-eo-s43,ex2fl-10-f3r1-eo-s44` (about 210 s of 570), chain name `jl`.

Twins to compare with (record `<name>.json`: crc32, latent_sha256):
- default on the head (arm 2e on v1tl) against ec: ex4fl s44 crc 37690938 latent 6c00907f821594df, s42 b89af33f /
  5aa9b4e29a58b627, s43 5a959ca7 / 656b7c12ab8bf182 (`/home/smarton/fasth3/data/t1449/out/v1th`, .lat.npy, no .yuv);
  pan ec crc 01a88071 latent e19d0b8ebfdc2e6c (`/home/smarton/fasth3/data/t1482/out/v1th`, with .yuv). The mean is
  not bit-equal to 1449's fit in float32 (max 4.77e-07): if not byte-equal, report entries differing, max pixel
  difference, PSNR, and re-read the rule rows on the head's clips.
- arm eo against 2e byte for byte: ex4fl s44 crc f71cb1e3 latent f3f30ef3f7f80c9f; pan 333612f4 / e10ff9d10a6afd58
  (2e twins were rendered on b531da7f5201 = base plus 1449's code with the key unset, not on 9ef37adb150f itself).
- arm 2p `ex4s-10-f8-2p-s44`: crc ba839d36 latent c1dbfe1f22ca0615 (seven records across commits 74d30a3909cd..b531da7f5201).
- HyperFlow as served (own job after the ErosMax job, one in line): run script pattern `tt-project/t1465/runs1465.sh`,
  driver `tt-project/t1429/drive_t1429.py`, staged inputs `/home/smarton/fasth3/data/t1429/` (dit_cache, jit,
  cases.json, frames), build t1140-land if its ttnn/tt_metal match (else worktrees/t1442-build), adapter
  `/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors`; twin
  `/home/smarton/fasth3/data/t1465/out/hffm4/hffm4-mos-n243-S-t-s42.json` crc 9c321789 latent 5e80e215e225b132
  (commit 74d30a3909cd; job 746: load 122 s, first clip 115 s with compile). About 240 s for one clip.

Next steps, in order: plan check (box, changes, health) -> device-lint + killscan -> `ttp detach jl --idle-ok ... chain1482.sh jl v1tl PLAN OPT`
-> compare -> HyperFlow job -> `ttp slop`, `ttp checks --target origin/ltx-rt`, opus ponytail lane ->
`SKIP=check-models-do-not-import-tests ttp push --detach` from `worktrees/t1482-land` (GitHub ssh from blx04 was
refused: then waiting on a `git ls-remote` probe) -> `landed:` note, reply to sulphur's note e60ec25e985b0916.

## Cell fast-landing: state at 00:42 PST 12-08 (run 5517, after the 7th compaction)

- Landing commit fa1194d1e2ca on `ttp/t1482-land` (worktree `tt-project/worktrees/t1482-land`), base origin/ltx-rt 9ef37adb150f. Tests: head 362 passed; on the base 7 of its new tests fail. Ponytail lane (opus subagent): pass, two optional notes not applied. `ttp checks --target origin/ltx-rt --detach` started in the land worktree; result: `ttp checks --result tt-project/state/runs/5517`.
- blx04 job 010 (chain jl, label v1tl) FAILED after 90 s, exit 6, no clip rendered. First error: `KeyError: 'v1tl'` at the driver's `assert weights == getattr(policy, FILES[MODEL]), weights`: my driver's label map had no entry for the new label. Fixed in commit 4091f610860c (`"v1tl": "v1t"`). Tail saved: run folder 5517 `job010-tail.txt`.
- Next: rerun as chain `jm` (a new name: `jl.state` records job 010 as ended):
  `ttp detach jm --idle-ok "waits on the blx04 broker" -- env T1482_NEWG="..." bash tt-project/t1482/chain1482.sh jm v1tl "$PLAN" "$OPT" 1`
  PLAN `ex4fl-10-f3r1-2e-s44,ex4fl-10-f3r1-eo-s44,ex4s-10-f8-2p-s44,ex2fl-10-f3r1-2e-s44,ex4fl-10-f3r1-2e-s42,ex4fl-10-f3r1-2e-s43`
  OPT `ex4fl-10-f3r1-eo-s42,ex4fl-10-f3r1-eo-s43,ex2fl-10-f3r1-eo-s44`
- Then: compare v1tl records with the twins (ec: s44 crc 37690938, s42 b89af33f, s43 5a959ca7, pan 01a88071; 2e: s44 f71cb1e3, pan 333612f4; 2p s44 ba839d36), the HyperFlow job on the head (twin crc 9c321789), the checks result, `ttp push --detach` from the land worktree, the `landed:` note and the reply to sulphur's note e60ec25e985b0916.

## Cell fast-landing: state at 00:50 PST 12-08 (run 5517, after the 8th compaction)

Landing commit: fa1194d1e2ca39bfb6d9d1f4c8fa1359a9c4a7cf, branch `ttp/t1482-land`, worktree `tt-project/worktrees/t1482-land`
(base origin/ltx-rt 9ef37adb150f, 174 added lines). `ttp checks --target origin/ltx-rt`: passed (rc 0, 4 checks, the 3
added tests rerun 5 times). Ponytail lane: pass. NOT pushed yet.

blx04 job 012 (chain jm, label v1tl, on fa1194d1e2ca): completed rc 0, 9 clips, 00:40-00:43 PST. Compare
(`scratch/compareland1482.py`, `scratch/latdiff1482.py`, same noise in every pair):
- key `off` (arm eo) against as served (arm 2e twin): frames AND final latent byte-equal on all 4 clips
  (s44 f71cb1e3, s42 1a1e5158, s43 54d60763, pan 333612f4).
- two passes (ex4s-10-f8-2p-s44): frames and latent byte-equal to the twin (ba839d36).
- default (key unset) against 1449's const clip (arm ec twin): final latent differs by at most 2.38e-07 (one float32
  step; 21-30 % of entries; ec against as served differs by up to 0.12-0.15). Frames byte-equal on s42 (b89af33f)
  and the pan (01a88071); crc differs on s44 (993a4dc7 against 37690938) and s43 (a9f20734 against 5a959ca7). The ec
  twins of s44/s43 kept no lossless frames, so the pixel difference is not measured; cause: the landed code takes
  the per-channel mean, 1449's code a fit, equal in double, one float32 step apart.
- log line "colour put back by one amount per channel": 4 times (the 4 default clips), not on eo, not on 2p.
- 2e twins were rendered on b531da7f5201 (base plus 1449's code, key unset), not on 9ef37adb150f itself.

Left, in this order:
1. HyperFlow as served on the head: chain `jh`, label hffml (launch command in the section above; plan check first).
   Records: `/home/smarton/fasth3/data/t1482/hf/out/hffml/hffml-mos-n243-S-t-s44.json` (twin crc a7b65813, latent
   5ba027ef39eccf09) and `-s42` (twin 9c321789, latent 5e80e215e225b132), twins under
   `/home/smarton/fasth3/data/t1465/out/hffm4/`. Differs: one base-tree job (9ef37adb150f) tells whose change it is.
2. `cd tt-project/worktrees/t1482-land && SKIP=check-models-do-not-import-tests ttp push --detach` (`--land` if it is
   refused for no landing step). GitHub refused from blx04: hand off waiting on
   `timeout 20 git -C /home/smarton/fasth3/tt-metal ls-remote origin refs/heads/ltx-rt >/dev/null 2>&1`, light.
3. `ttp note "landed: <sha> ..."`; `ttp note --reply e60ec25e985b0916 "... [Authored by AI]"` (commit, key
   `MINIMAX_H3_REFINE_COLOR`, off value `off`, rows, both known misses, the line (i) miss).
4. result.json with all ten cells; `ttp obligation receipt o569`.

State at 00:52 PST 12-08: chain `jh` launched 00:47 PST, blx04 job 015 (label hffml, the HyperFlow clip on fa1194d1e2ca).
Hand-off of run 5517: waiting on `ttp detach --check .../state/runs/5517/jh.rc`. Next: `python scratch/comparehf1482.py`
(equal: go to the push, step 2 above; GitHub ls-remote was still refused at 00:47 PST, rc 128). Jobs that ran: 4 of cap 6.

## Cell fast-landing: state at 01:25 PST 12-08 (run 5533): everything proven, the push waits on GitHub
- Job 015 (HyperFlow clip on fa1194d1e2ca): byte-identical to job 746's twin on seeds 44 and 42. No device job is left.
- Lean lane on the exact head fa1194d1e2ca, run again in run 5533 (run 5517 wrote no verdict file): pass, one note
  (a comment sentence: REFINE_COLOR_CONST's entries read PROMPT_TEXT_ONLY_FIRST_PASS). Not applied, so the tested
  head stays the pushed one; task #1493 holds it. File: `tt-project/t1482/ponytail-fa1194d1e2ca.json`.
- `ttp push --detach` from `tt-project/worktrees/t1482-land` at 00:57 PST: not pushed, "cannot reach origin:
  git@github.com: Permission denied (publickey)" (record `tt-project/state/pushes/t1482-20261208-085746-4048338.json`).
  Still refused at 01:09 PST. No key, login or tunnel was made.
- The rest is in scripts under `tt-project/t1482/` (state in `/home/smarton/fasth3/data/t1482`):
  - `gh-ssh.sh`: the wait's probe (read-only ls-remote, exit 1 while refused).
  - `push.sh`: run by a worker run once the probe passes: checks the land worktree is clean and on fa1194d1e2ca,
    copies the lane's verdict into `$TTP_RUN_DIR`, starts `ttp push --detach`, keeps the marker (absolute path) in
    `push.marker`.
  - `push-probe.sh` + `after-push.sh` (on_pass_cmd): after the push, the landed note, the reply to sulphur's note
    e60ec25e985b0916 from `sulphur-reply.txt`, the receipt of o569, and the done hand-off from `done_handoff.py`
    (all ten cells, the chat message). `waiting-on-push.json` is the hand-off of the run that ran push.sh.
- Exact next step when `bash tt-project/t1482/gh-ssh.sh` exits 0:
  `bash tt-project/t1482/push.sh && cp tt-project/t1482/waiting-on-push.json "$TTP_RUN_DIR/result.json"`.
- For task #1487 (the two-pass ramp trim pr): scripts `tt-project/t1482/ramp1482.py`, `ramplut1482.py`, `ramp.sh`,
  `ramplut.sh` on this branch; curves and clips `/home/smarton/fasth3/private/erosmax-colour/t1482/ramp/`; rows
  `/home/smarton/fasth3/private/erosmax-colour/t1482/rows`; job 994's clips `/home/smarton/fasth3/data/t1482/out/v1th`;
  the rule `/home/smarton/fasth3/private/erosmax-colour/RULE.txt`. The refine arms end as a lever (rows above).

## State at 05:25 PST 12-08 (run 5605, light wake)
- GitHub ssh from blx04 works again (gh-ssh.sh exit 0 at 05:23 PST). origin/ltx-rt is still 9ef37adb150f, the base of the
  landing commit fa1194d1e2ca; the land worktree was clean and on that head.
- push.sh started the push at 05:24 PST: pid 2401543, record
  /home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1482-20261208-132420-2398692.json (path also in
  /home/smarton/fasth3/data/t1482/push.marker). It waits its turn behind task #1487's push to ltx-rt.
- Hand-off: waiting on push-probe.sh, on_pass_cmd after-push.sh (landed note, reply to sulphur, receipt of o569,
  the done hand-off). If after-push.sh exits non-zero: read push-probe.sh's line (exit 3 = rebase conflict, likely
  with task #1487's change to the same files: resolve keeping both, rerun push.sh).

## State at 06:25 PST 12-08 (run 5618): the commit rebased onto task #1487's commit, one job on the rebased head
- The 05:24 PST push ended exit 75: the push lock was held 900 s by task #1487's push. ltx-rt is now 15bb9b9ec960
  (task #1487: the two-pass ramp trim, `chroma_ramp.ChromaRampTrim`, key `MINIMAX_H3_CHROMA_RAMP_TRIM`).
- Rebased by hand in the land worktree, no conflict: fa1194d1e2ca -> **7e2d14559ea111c63e8fccb2dd66014995eb8112**
  (patch id 51899ef9806241ad before and after; 174 added lines). CPU tests on it: 364 passed (the three related files,
  B = worktrees/t1140-land). `tt-project/t1482/LAND.sha` holds the new head; tree staged at
  `/home/smarton/fasth3/data/t1482/tree-7e2d14559ea1`.
- Job 012's records are set aside: `/home/smarton/fasth3/data/t1482/out/v1tl-fa1194d1e2ca`, rows
  `/home/smarton/fasth3/data/t1482/rows/dev-v1tl-fa1194d1e2ca.{txt,jsonl}`. The stale push marker is
  `/home/smarton/fasth3/data/t1482/push.marker.fa1194d1e2ca-rc75`.
- One blx04 job on the rebased head: chain `jn`, job **111** (the nine clips of job 012, 600 s preemptable), submitted
  05:57 PST behind sulphur's job 110. Chain end: `tt-project/t1482/jn.done` (0 = clean), results `jn.results`.
- Next step, one command, run by a worker run: `bash tt-project/t1482/next1482.sh`. It runs
  `scratch/comparerebase1482.py` through fasth3-cpu (the eight fast clips byte-equal to job 012's in frames and latent;
  the two-pass clip's latent equal and its frames equal to job 012's after the rebased tree's own ChromaRampTrim),
  writes `/home/smarton/fasth3/data/t1482/rebase.pass` on a pass and starts the push (push.sh, guard on the new head
  and on rebase.pass). Exit 0: hand off waiting from `tt-project/t1482/waiting-on-push.json` (retry_when push-probe.sh,
  on_pass_cmd after-push.sh). Exit 3: read `/home/smarton/fasth3/data/t1482/rebase.out` and the job's log, then judge.
- If `ttp push` rebases again onto a newer ltx-rt, that is the normal flow: no further device job (the hand-off names
  the head each proof is on). The lean lane's pass is on fa1194d1e2ca (same patch); the head is under the 400 lines.
- after-push.sh, done_handoff.py and sulphur-reply.txt carry the rebased head, job 111 and task #1487's landing.

## State at 06:15 PST 12-08 (run 5618, later): job 111 passed the compare, lane passed, ttp checks running
- Job 111 (blx04, head 7e2d14559ea1): 9 of 9 clips, ended clean 06:06 PST. `scratch/comparerebase1482.py`:
  `REBASE1482 pass` (rows `/home/smarton/fasth3/data/t1482/rebase.out`, flag `rebase.pass`): the 8 fast clips byte-equal
  to job 012's in frames, latent and noise; two-pass clip: latent and luma equal, frames equal to job 012's after the
  rebased tree's ChromaRampTrim (242 of 243 frames changed by the trim). The compare first failed on its own check
  (it read the commit from the end row too, which has no switches); fixed to read load rows and to need a clean end row.
- `ttp push` refused twice, both fixed the proper way: (1) no lane verdict in the run folder: the lean lane (opus
  subagent, fresh context) was run on the exact head 7e2d14559ea1: pass, two notes, no block; verdict in
  `tt-project/t1482/ponytail-7e2d14559ea1.json` and the run folder (push.sh copies it into a later run's folder);
  (2) `ttp checks` had not passed on this commit: started 06:12 PST in the land worktree,
  `ttp checks --target origin/ltx-rt --detach` (output `tt-project/state/runs/5618/checks.out`, rc `checks.rc`).
- Next: when the checks pass (`ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/5618`),
  `bash tt-project/t1482/next1482.sh` (skips the compare, starts the push), then the waiting hand-off on push-probe.sh
  with after-push.sh. A later run must run `ttp checks` again only if the push says so.

## State at 06:35 PST 12-08 (run 5618, last): the wait is on `ttp checks` of the landing head, one command per wake

- Nothing is pushed. `ttp push` has two gates on the exact head 7e2d14559ea1: the lean lane's verdict (done in this
  run: pass, two notes, `tt-project/t1482/ponytail-7e2d14559ea1.json`, push.sh copies it into a later run's folder)
  and `ttp checks` passed on this commit in the land worktree (not yet).
- `ttp checks --target origin/ltx-rt --detach` in the land worktree: first start 06:12 PST was dropped (the
  coordinator changed the check set at 06:13 PST for the spill host yyz2-d26u02); second start 06:16 PST, pid
  2901795, output in state/runs/5618/checks.out. It is parked at blx04's host load gate (load 57-88 on 32 cores,
  other tasks' work, none mine). Task 1476's proof file `/home/smarton/fasth3/data/t1476/spill-proved` did not
  exist by 06:35 PST (coordinator, 06:13 and 06:18 PST: if it does not appear change nothing; restart only checks
  that still sit at the load gate after it exists; a check failing on the other host: change no code, note the
  test ids, `ttp notify` at normal; no exabox job; no new device job).
- State files in /home/smarton/fasth3/data/t1482: `checks.run` (the run dir of the live checks), `checks.starts`
  (restarts so far, cap 3), `rebase.pass`, later `push.marker`.
- **Next, in any later run: `bash tt-project/t1482/step1482.sh`** (from this worktree). It reads the checks and
  does the one step that follows (push through next1482.sh/push.sh when they passed; start them again when they
  were stopped or dropped; restart after the spill proof), and writes the run's waiting `result.json` itself
  (`wait_handoff.py checks|push`, which replaces the old waiting-on-push.json). Last line `HANDOFF ...`: done for
  that run. `JUDGE ...`: a standard run reads what it names.
- After the push ends: `after-push.sh` is the on_pass_cmd (landed note, reply to sulphur's note e60ec25e985b0916,
  receipt of o569, `done_handoff.py`). done_handoff.py now says the lean lane and `ttp checks` ran on the rebased
  head; only job 015's HyperFlow clip was not rendered again there.
- If ltx-rt moves before the push (task 1487's second push was running its checks at 06:18 PST): `ttp push`
  rebases the commit itself; no further device job (stop condition); done_handoff.py's `moved` text says so.

## State at 07:45 PST 12-08 (run 5658)

- The push of 7e2d14559ea1 (started 07:07 PST) ended in a rebase conflict: ltx-rt had moved by seven commits,
  e1004b93bcb6 (task 1487's `MINIMAX_H3_CHROMA_PICTURE_REF`) and the HyperFlow Flash port (tip 74111facfc6f).
- Hand rebase in `worktrees/t1482-land` onto 74111facfc6f: landing head is now
  **3d4f3384d7bf4431e6dc62d26c05b6cd48e325a1** (174 added lines; pipeline 25/2, policy 64/14, test 85/0).
  One conflict, in `pipeline_minimax_h3.py`, the signature of the shared denoise/decode half: both changes added
  one keyword parameter at the same spot. Resolved by setting them side by side, no logic line of either change
  edited, so no new review is needed (coordinator update of 10:16 EST):
  ```
          seed: int = 0,
          start_picture: Image.Image | None = None,   # e1004b93bcb6, task 1487
          keep_color: bool = False,                    # this task's commit
      ) -> MiniMaxH3Output:
  ```
- On 3d4f3384d7bf: CPU tests of both changes (test_lowres_steps, test_policy, test_decode_order) 364 passed
  (`runs/5658/cpu3d4f.log`); `ttp checks --target origin/ltx-rt --detach` started 07:44 PST (result: `ttp checks
  --result .../state/runs/5658`; `/home/smarton/fasth3/data/t1482/checks.run` points there, checks.starts = 1).
- Done for the device job on the exact head: LAND.sha = 3d4f3384d7bf; job 111's records set aside as
  `out/v1tl-7e2d14559ea1` and `rows/dev-v1tl-7e2d14559ea1.*`; the stale push marker moved to
  `push.marker.7e2d14559ea1-rc3`; tree staged (`tree-3d4f3384d7bf`). The base's seven commits touch only
  models/ Python, so the build `worktrees/t1140-land` stays valid.
- Next, in order: (1) CPU start proof, killscan, then chain `jo` (the nine clips of jobs 012/111, 600 s
  preemptable, blx04 broker; the 6th and last job of the task's cap); (2) lean lane on 3d4f3384d7bf ->
  `tt-project/t1482/ponytail-3d4f3384d7bf.json`; (3) the one reply to sulphur's note ab375718822603d0 from
  records; (4) `scratch/comparerebase2_1482.py` (8 fast clips byte-equal to job 111's; the two-pass clip: latent,
  noise equal, frames = job 012's untrimmed frames through the new tree's ChromaRampTrim with the start picture);
  (5) next1482.sh / push.sh / step1482.sh / after-push.sh / done_handoff.py for chain jo and the new head;
  (6) waiting hand-off with the step script as on_pass_cmd.

## State at 07:36 PST 12-08 (run 5658, after its 4th compaction)

- Landing head 3d4f3384d7bf (LAND.sha): `ttp checks --target origin/ltx-rt` passed on it (4 checks, run folder 5658,
  checks.rc 0); 364 CPU tests passed (cpu3d4f.log); lean lane pass, no finding (`tt-project/t1482/ponytail-3d4f3384d7bf.json`,
  copied to the run folder as ponytail.json).
- blx04 job 148 (chain jo, 600 s preemptable, submitted 07:27 PST) on that head: still pending in the broker at 07:35 PST.
  State: `tt-project/t1482/jo.state`; done marker `jo.done` (0 = clean).
- Compare for job 148: `scratch/comparerebase2_1482.py` (new clips in out/v1tl against job 111's in out/v1tl-7e2d14559ea1;
  the two-pass clip against job 012's decoded frames through the new tree's trim with the start picture). Dry run on job
  111's own clips ran to the end (fails only on the commit and the picture gain, as it must).
- The one reply to sulphur's note ab375718822603d0 is sent (text: `tt-project/t1482/luma-reply.txt`; to be filed as
  399b3f736e8f1c27). The records name no cause: the hand-off carries 'follow-up: luma offset of anchored clips, cause not
  on record'.
- Next: point the step scripts at chain jo and the new head (next1482.sh, push.sh, checks-probe.sh, step1482.sh,
  wait_handoff.py, after-push.sh, done_handoff.py, sulphur-reply.txt), then hand off waiting on jo.done with next step
  `bash tt-project/t1482/step1482.sh` (compare, then `ttp push --detach`, then after-push.sh).

## Hand-off of run 5658 (07:45 PST 12-08): waiting on blx04 job 148

- Step scripts now point at chain jo and head 3d4f3384d7bf (commit 409765029ddd): next1482.sh (jo.done, then
  scratch/comparerebase2_1482.py), push.sh and after-push.sh (TESTED), checks-probe.sh and step1482.sh (gate on jo.done
  after the checks' pass), wait_handoff.py, done_handoff.py, sulphur-reply.txt, followup-luma.json.
- result.json of run 5658: waiting, light, retry_when `bash tt-project/t1482/checks-probe.sh <runs/5658>/checks.rc`.
- Exact next step for the wake: `bash tt-project/t1482/step1482.sh` in this worktree. It runs the compare and, only on
  its pass, `ttp push --detach`; it then writes the waiting hand-off on the push with after-push.sh as on_pass_cmd.
  A compare that fails only on `frames_equal_decoded_trimmed` of the two-pass clip: read
  /home/smarton/fasth3/data/t1482/rebase.out (trim_log, chroma_log) at standard tier before any push; no further
  device job (the cap of 6 is used: 994, 015, 010, 012, 111, 148).

## Light wake, run 5682 (07:50 PST / 10:50 EST 12-08): the wait is over, handed to a standard run
- Probe passed: `ttp checks --target origin/ltx-rt` of the landing head 3d4f3384d7bf passed (runs/5658), and blx04
  job 148 (chain jo) completed, exit 0, 9 clips kept under /home/smarton/fasth3/data/t1482/out/v1tl (07:43 PST).
- Nothing judged and nothing pushed in this run (a light wake does not judge the device test or land).
- **Exact next step (standard run)**: `bash tt-project/t1482/step1482.sh` in this worktree: it runs the compare
  (scratch/comparerebase2_1482.py: job 148's clips against job 111's, the two-pass clip against job 012's frames
  through the new trim) and, only on its pass, `ttp push --detach` from the land worktree, then writes the waiting
  hand-off on the push with after-push.sh as on_pass_cmd. On `JUDGE ...`: read /home/smarton/fasth3/data/t1482/rebase.out
  and tt-project/t1482/jo.results before any push.

## Run 5684 (standard wake, 10:47 EST 12-08 on): compare passed, push started, ltx-rt moved once more
- `bash tt-project/t1482/step1482.sh`: compare of blx04 job 148's clips passed (`REBASE1482 pass head 3d4f3384d7bf`,
  /home/smarton/fasth3/data/t1482/rebase.out: 9 clips ran, the 8 fast clips byte-equal to job 111's in frames and
  latent, the two-pass clip's latent byte-equal and its frames equal to job 012's through the new tree's trim).
- `ttp push --detach` started 10:48 EST: marker
  /home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1482-20261208-154800-2218360.json (in
  /home/smarton/fasth3/data/t1482/push.marker). It waited 106 s behind task #1488's push, which landed
  2cb1d70adf65 (five commits: HyperFlow Flash's block-table floor). `ttp push` then rebased 3d4f3384d7bf onto it with
  no conflict and runs its checks on the rebased commit. The landed sha will differ from the tested head.
- Read of task #1488's diff (74111facfc6f..2cb1d70adf65, no device job): the base pipeline's `_table_floor_rungs`
  returns `()` and `_request_ladder` the whole ladder; only the Flash pipeline overrides them. So ErosMax reads the
  block table as before. This is a read, not a device proof: no device job ran on the rebased commit (cap of 6 used).
- done_handoff.py: the chat message now says so when the landed sha differs from the tested head (`moved_msg`).
- Next: `bash tt-project/t1482/push-probe.sh`; once it prints `pushed`, `TTP_RESULT=$TTP_RUN_DIR/result.json bash
  tt-project/t1482/after-push.sh` (landed note, reply to sulphur's note e60ec25e985b0916, receipt of o569, done hand-off).
- 10:58 EST: the push's moved commit is 7855d92e9333 (parent 2cb1d70adf65), its checks run on yyz2-d26u02 (not at blx04's
  load gate). done_handoff.py names the five commits and the read when the landed commit sits on 2cb1d70adf65.
  Hand-off of run 5684: waiting, light, retry_when push-probe.sh, on_pass_cmd after-push.sh (result.json in run 5684).
- LANDED (run 5684): `ttp push: pushed 7855d92e93333db69d4642fa13e666573e59e3a6 to origin/ltx-rt` (parent 2cb1d70adf65).
  after-push.sh ran by hand in this run, rc 0: landed note sent, reply to sulphur's note e60ec25e985b0916 queued
  (c1eeb80c9841c467; my text whole, 3,569 characters, the tool's own facts suffix fills it to 4,000), receipt of o569
  recorded, done hand-off written to run 5684's result.json (cells incl. `landing` = fast-landing; summary and message
  say the push moved the commit and that no device job ran on the landed one). Nothing is left for this task.

## Run 5684, after the hand-off's code scan sent it back once (12-08, about 11:15 EST)
- The scan counts the task branch's notes and drivers (nothing of it is on ltx-rt). Fixed in c591bb0478c1: the header
  comments of done_handoff.py, push.sh, next1482.sh, checks-probe.sh, gh-ssh.sh and scratch/comparehf1482.py say what
  each script does (comment findings 24 -> 15). What stays and why is in result.json (`slop_answer`, also in the summary).
- result.json of run 5684 was patched by hand after done_handoff.py wrote it (cell `landing`, the "Run 5684" part of
  the summary, `slop_answer`): do not re-run done_handoff.py over it.
- Nothing is left for this task.
