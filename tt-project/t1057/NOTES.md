# t1057 refine switch: state and next step (times PST, 2026-11-30)

Code: one commit on `ttp/t1057-same-resolution-refine-pass-as-an-opt-in`, 8f79ff9811f4 (parent 88df83e0c5e = origin/ltx-rt at 06:35):
`MINIMAX_H3_REFINE_STEPS`, 268 added lines, host gate 288 passed. Commit hook `check-models-do-not-import-tests` fails on the
untouched LTX file `models/tt_dit/tools/diffvae_bench.py:756` (also on base): committed with `SKIP=check-models-do-not-import-tests`.

Rule: `RULES.txt` (copy of the result folder's, written 06:38 before any clip; sha256 08471191b081...; never rewritten).
Result folder: `/home/smarton/fasth3/private/dense-parity-v1t/refine-switch/`. Data: `/home/smarton/fasth3/data/t1057/`.

Device jobs (blx04 broker, 600 s, preemptable), chain `chain1057.sh` (detached, state `chain1057.state`, rows `chain1057.results`):
- job A = broker job 632 (turbo), 07:02-07:06, exit 0, 2 clips. Judged 07:10 (`post1057.py joba`, `job-a.json`):
  - `v1t-unset-identical`: pass. 243 of 243 frames and the sound identical to task 1048's clip.
  - `v1t-8p3-lcm-match`: MISS by the rule. PSNR 36.26 dB against 1045's clip (bar E - 3 = 38.99 dB; E = 41.99), spike height
    0.0325 against 0.0319 (+1.9%), worst tenth +3.0% (bar 2%). Starting and refine noise are 1045's (hashes equal). The known
    differences (RULES cell 2): 1045 ran the refine as a second call from saved rows with task 1030's host edit of the LCM
    step. `joba` now also compares the two earlier main-pass-only clips (1048 landed LCM against 1045 host edit) to say
    whether the main pass alone already differs that much: read `main_pass_only` in `job-a.json`.
  - raw frames `.yuv` of the 8+3 clip deleted 07:14 once scored (E is kept in `job-a.json`).
- job B = broker job 634 (mystic), started 07:08: 4 arms as blocks (ctl, dense, 8+3 LCM, 6+3 LCM), each after one untimed
  warm-up clip, cases 4 and 1, seeds 42 and 43 = 16 kept clips. Resumes as mystic.2 if the 570 s budget ends first.
  The 4 dense clips are beyond the spec's 12: RULES' background and VBench reference.

Measures: `after1057.sh` (detached as `post1057`, rc in run 3804's folder) waits for `chain1057.done`, then runs
`post1057.py joba numbers bg pairs stills page` through fasth3-cpu, VBench through `fasth3-score --list
/home/smarton/fasth3/data/t1057/vbench.list`, then `page` again. `smoke1057.py <scratch>` is a dry run on made-up numbers.

Next step (the wake after `post1057.rc` exists):
1. Read `after1057`'s log tail, `REFINE-SWITCH.txt` (line 1), `judge.json`; a failed stage: fix and rerun that stage
   (`fasth3-cpu python -I post1057.py <stage>`; it skips what is on disk).
2. AI look: the sheets in `stills/` (stills.json); write `looks.json` `{"lines": [...]}` in the result folder; `gap.txt` there
   (clip time against 3.7 s, open cuts with seconds a clip, the gap left); rerun `page`.
3. Land if not yet landed (see "Landing" below), write `landed.json` `{"text": "<sha> on ltx-rt at HH:MM PST"}`, rerun `page`.
4. `ttp note "landed: ..."`, `ttp note --to sulphur` (switch, cost, valid files, measured cells, a cell that swims),
   `ttp obligation receipt o278`, remove `"1057": 4` from `harness/bin/fasth3-blx04-ranks.json` (commit in the harness repo)
   and `ttp machines change close 6747`; `tp-commit --check`; delete `/home/smarton/fasth3/data/t1057/tmp`, `tree-8f79ff9811f4`,
   `dit_cache` (reflink copy) once no job of ours waits; result.json with `cells` as the list of the six names.

Landing: `git switch -c <branch>-land origin/ltx-rt`, cherry-pick 8f79ff9811f4 (only the code commit), `ttp slop --diff
origin/ltx-rt..HEAD`, `ttp checks --target origin/ltx-rt`, `ttp push --detach`. See the "Landing state" lines appended below.
