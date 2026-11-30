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

## Landing state (07:30 PST)

- Review (fresh opus, tt-ponytail-review): pass; `state/runs/3804/ponytail.json` names 8f79ff9811f4. One should-fix kept as a
  follow-up (budget): a host test of the hook in `_denoise_and_decode` (switch unset: one stage, prompt not kept; N=3: main stage
  keeps the prompt, a refine stage follows, prompt freed once; warm-up: no refine). Nice-to-have: `_refine_schedulers()` runs twice.
- `ttp slop --diff 88df83e0c5e4..HEAD`: "models: magic +10 (longest function now 497 lines)".
- `ttp checks --target origin/ltx-rt` on 8f79ff9811f4: 4 checks passed 07:25 (rc 0, `state/runs/3804/checks.log`); the 5x rerun of
  the 7 added tests was SKIPPED (ltx-unit-tests.sh collects none of them; h3-host-tests.sh ran them once): say so in the hand-off.
- Size: 268 added lines against origin/ltx-rt (88df83e0c5e4, unchanged at 07:29). The branch holds only the code commit.
- Push: `ttp push --detach` started 07:26:22. Result:
  `ttp push --result /home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1057-20261130-152622-1229990.json`.
  Once landed: `ttp note "landed: <sha> ..."`, write `landed.json` `{"text": "<sha> on ltx-rt at HH:MM PST 2026-11-30"}` in the
  result folder, rerun `page`.
- Rank line removed (harness 83329f24), ledger entry 6747 closed. Entries 6748 (data folder) and 6749 (result folder) stay.
- `gap.txt` is written (timing split below). `looks.json` is not: look at `stills/*.png` first.
- o278 progress recorded 07:24; next by 09:20. Receipt once REFINE-SWITCH.txt is checked.

Timing, medians of 4 Mystic clips (job 634): control 13.81 s; dense 16.35 s; 8+3 LCM 20.32 s (+6.51: refine forwards 5.54,
refine set-up 0.25, LCM main pass +0.79, around -0.07); 6+3 LCM 17.55 s (+3.74). Job A: plain 13.60 s, 8+3 LCM dense 22.91 s.

Cell 2 miss, narrowed (not pinned to a line): the 8-forward LCM main pass alone is frame-identical between 1048's landed LCM
step and 1045's host edit (job-a.json `main_pass_only`), the refine seed (1042) and the LCM step's generator seed (1043) are
the same in both, and the re-noise formula is the same; so the difference arises inside the refine pass run in one request
against 1045's second request from rows saved at the decoder. 36.26 dB between two encodes that each lose 41.99 dB means the
frames before the encode differ by about 39.6 dB: the size of a rounding difference grown over 3 forwards, not another noise.
Shimmer is the same within 2-3% (spike height 0.0325 against 0.0319).

Message for the chat (result.json `message`) must carry: line 1 of REFINE-SWITCH.txt, the `export:` line, the six cells, render
seconds, the gap to 3.7 s, the cell-2 miss, that the look was by AI on stills, links to index.html and the pairs, the landed sha,
the open condition (the user's look and his word on about 6 s a clip), and that 4 dense reference clips were added to job B.
`cells` in result.json: the list of the six names.
