# t1039: LCM sampler (order msg 1829, obligation o302, due 2026-11-30 10:00 PST)

Times in PST. Branch `ttp/t1039-lcm-sampler-for-10eros-max-v1-turbo-and-`. Result folder
`/home/smarton/fasth3/private/lcm-sampler/` (LCM.txt holds the tables), raw data `/home/smarton/fasth3/data/t1039/`.

## State at 03:21 PST 11-30
- Step 1, comfy-check: **yes** (LCM.txt, cites at ComfyUI 77a66bf3; host test `test_lcm_step_matches_comfy_sample_lcm`).
- Rule written first: `tt-project/t1039/RULES.txt` (commit 3b6f34716e6; never rewrite it).
- **v1t-8f: keeps Euler (not better: floor25).** 12 pairs: Euler 0.490, LCM 0.441, LCM lower in 7 of 12, S 0.088; per
  case Euler/LCM 0.274/0.193, 1.223/1.110, 0.098/0.175, 0.363/0.287. Logo (boxes checked on stills): Euler
  0.96/0.88/0.88, LCM 0.74/0.76/0.83, L 0.046: better. Render 16.44 s against 17.41 s. `verdict_v1t-8f.txt`.
  Result note sent 03:04 PST.
- **v1t-6f: keeps Euler (not better: floor25).** Seed 42, cases 1-4 Euler/LCM: 0.316/0.255, 0.562/0.605, 0.084/0.144,
  0.333/0.284; LCM lower in 2 of 4 (the one-seed rule needs 4). Render 13.04 s against 13.64 s. Note sent 03:08 PST.
  Logo (boxes checked): Euler 0.87, LCM 0.75, L 0.046: better. `verdict_v1t-6f.txt`. Note sent 03:15 PST.
- The pairs page exists: `lcm-sampler/index.html` (12 pairs at 8 forwards, 4 at 6; made 03:13 PST by `page1039`).
- v1t 8f audio (C3, 12 pairs, served export, Euler/LCM): -11.4/-12.0 LUFS, range 5.1/5.5 LU, crest 13.9/14.3 dB, words
  98.8 %/98.8 %, no flags: not worse. Note sent 03:16 PST.
- v1t 8f background tool (C4): swim Euler 0.094, LCM 0.093 px a frame, ratio 1.026, no pair counts by the tool's rule
  (still camera): LCM swims no more. In LCM.txt; note sent 03:22 PST. VBench (C2) still scores through `fasth3-score`
  (exabox jobs 244873, 244874; `table1039` waits on it); its line goes into LCM.txt at the next wake (gates nothing).
- mystic-8f, mystic-6f: pending. `chain1039` label `mystic`: blx04 job 599 submitted 03:08 PST (24 clips: 8 and 6
  forwards seed 42 both arms, then Euler seeds 43-44 at 8 forwards for Mystic's own S and L; resumes over 600 s jobs).
- Own branch pushed at `266a9268090` (03:24 PST). Budget: about $44 of the task's $60 spent by 03:24 PST; a Mystic
  landing (lean lane on opus, device run, checks) costs about $8-10: read the tables first, start it only for a pass.
- Nothing landed. A miss is a proposal with playable pairs (`index.html`, made by `judge1039.py page`), never a landing.

## Code on the branch (not on ltx-rt)
- `8c6b0079adf1` LCM sampler behind `MINIMAX_H3_SAMPLER=euler|lcm`, Euler by default (`policy.SAMPLER_LCM_DEFAULT` empty).
- `fd5c6682578` the lean review's two fixes: the noise seed wraps at 2**64; LCM with step endpoints (HyperFlow) raises.
  Host suite on it: 269 passed, 1 skipped.
- `92511d28a96` the seed as one helper, `MiniMaxH3Scheduler.lcm_noise_generator(seed)`, with its test (seed + 1, wraps).
  Host suite on it: 270 passed, 1 skipped. The endpoints refusal still has no test of its own.
- Commit 2 as a patch, unused after the miss: `tt-project/t1039/commit2-v1t-8f-default.patch`.
- Prepared landing head L2 `2c43806c270c` (branch ref `...-land`, never pushed) is OUT OF DATE: it lacks the fixes and
  holds the v1t 8-forward default that missed. Lean review of it: fail (`runs/3771/ponytail.json`). Its default-path run
  (job 594): 8 forwards logged `sampler: lcm`, floor25 0.233 = the measured LCM clip; 6 forwards ran Euler, 0.316.

## Running (detached from run folder `tt-project/state/runs/3771`)
- `chain1039` (rc `chain1039.rc`): label `mystic` now; then it stops at `v1tsol` because `tt-project/t1039/skip-v1tsol`
  and `skip-mysticsol` switch the Sol labels off (moot without a dense landing; remove the file and relaunch the chain
  for the label if a dense cell passes). Files `tt-project/t1039/chain1039.{state,log,results,labels,done}`.
- `table1039` (rc `table1039.rc`): per cell stills, logo, rule, a `result:` note, then VBench (`fasth3-score --list`),
  audio, the background tool, rule again, page. Order v1t 8, v1t 6, mystic 8, mystic 6, then the Sol cells (not
  judged: no clips). Files `tt-project/t1039/table1039.{results,log,done}`.
- `page1039` and `rule6f1039` ended rc 0 (03:13 PST).
- Probe for the whole thing: `ttp detach --check tt-project/state/runs/3771/table1039.rc`.

## Mine at the next wake (the chains cannot do these)
1. Logo boxes: look at `lcm-sampler/logo/stills_<model>-<fw>f_ex1.jpg` for mystic 8, mystic 6 (v1t 6 is done); add each stem to
   `lcm-sampler/logo/boxes.json` (fixed box `[920, 430, 240, 190]` when it holds the door logo, else a moved same-size
   box or `"none"`); then `judge1039.py logo <model> <fw>` and `rule <model> <fw>` through
   `harness/bin/fasth3-cpu <python_env python>`; then `page`.
2. Read `table1039.results` and the verdict files; per-cell lines 5-6 of LCM.txt (`mystic-8f: ...`, `mystic-6f: ...`);
   a `result:` note per Mystic cell with PST times; the guards of v1t 8 (VBench, audio, background tool) into LCM.txt.
3. Look at `lcm-sampler/look/*.jpg` for the pairs not yet seen (AI on stills: say so). Seen so far: all 12 8-forward
   pairs of v1t and all 4 at 6 forwards (no new artifact; LCM.txt 'Looks'). Open: Mystic.
4. Only if a Mystic cell passes its own rows (LCM lower in all 4 pairs, mean gain over Mystic's S*sqrt(3), logo gain over
   its L, guards C1-C4): a landing head on origin/ltx-rt = `8c6b0079adf1` + `fd5c6682578` + `92511d28a96` + one commit with the
   Mystic entry in `policy.SAMPLER_LCM_DEFAULT` and its test (model on commit2's patch; `("text", 8)` or `("text", 6)`,
   `("dense",)`). Then a tree copy `/home/smarton/fasth3/data/t1039/tree-<sha12>`, a default-path device run on that
   exact head (a `mysticdefault` label must be added to drive_t1039.py, run1039.sh and post1039.py, as `v1tdefault`),
   host suite, `ttp checks --target origin/ltx-rt`, the lean lane (opus subagent) on the exact head,
   `git switch <land>; ttp push --detach; git switch <mine>` as ONE command (the chains call the scripts in
   `tt-project/t1039/` by path), `ttp note "landed: ..."`, the note to sulphur.
5. If no cell passes: the hand-off is the proposal (index.html with the pairs), `ttp obligation receipt o302`, and the
   follow-up naming what a user's yes would land (the sampler switch alone, Euler everywhere by default).
