# t1057 refine switch: state and next step (times PST, 2026-11-30)

Landed: `MINIMAX_H3_REFINE_STEPS` is on ltx-rt since 07:30 as 8f79ff9811f4 (268 added lines, checks 4 passed, review pass; the
5x rerun of the 7 added tests was skipped by checks: say so in the hand-off). The coordinator posted the landing and sent
sulphur a note: send no second landing note. No code change is open. Follow-up kept from the review: a host test of the hook in
`_denoise_and_decode`.

Rule: `RULES.txt` (written 06:38 before any clip; never rewritten). Result folder:
`/home/smarton/fasth3/private/dense-parity-v1t/refine-switch/`. Data: `/home/smarton/fasth3/data/t1057/`.

## What is left (updates of 07:46 and 08:00): the all-dense Mystic set, then the chat message

The user's look is on all-dense arms (control and refine arms dense, refine forwards too). Job 634's arms ran the tree
default (Sol main pass): they stay as the second, labelled set.

- Chain `chain1057d` (run 3818, detached): `chain1057.sh 8f79ff9811f4... mysticd chain1057d` -> blx04 broker job 647,
  submitted 08:19:56, 600 s preemptable, one model load: `mysticd-{ctl,8p3-lcm,6p3-lcm}-c{4,1}-s{42,43}` = 12 clips, every
  request with H3_SOL_DENSE_JOB=1, each arm a block after one untimed warm-up. Clips:
  `/home/smarton/fasth3/data/t1057/out/8f79ff9811f4-mysticd/`. Resumes as mysticd.2 if cut. State `chain1057d.state`, rows
  `chain1057d.results`, end marker `chain1057d.done`.
- Measures: `after1057d.sh` (detached as `post1057d`, rc `state/runs/3818/post1057d.rc`, log beside it) waits for
  `chain1057d.done`, then `T1057_SET=dense post1057.py numbers bg pairs stills page` through fasth3-cpu, VBench through
  `fasth3-score --list /home/smarton/fasth3/data/t1057/vbench-dense.list`, then `page`.
- `post1057.py`: `T1057_SET` (default dense) picks the set for the stages. Dense files: `times-dense.json`,
  `firstpass-dense.json`, `judge-dense.json`, `bg-pairs-dense.txt`, `bg-dense/`, `stills-dense.json`,
  `pairs/dense_mystic-c*-s*_{8p3,6p3}_control-left_refine-right.mp4`, `stills/dense_*.png`. `page` always writes both sets:
  dense first, then "SECOND SET" (Sol). Line 1 of REFINE-SWITCH.txt names the attention mode and the export line.
- Rank line `"1057": 4` is back in `harness/bin/fasth3-blx04-ranks.json` (harness 68e6aa33): remove it (commit in the
  harness repo) once job 647 and any resubmit have ended.

## The wake after `post1057d.rc` exists

1. `tail -30 state/runs/3818/post1057d.log`; `cat t1057/chain1057d.results`; a failed stage: fix and rerun it
   (`T1057_SET=dense fasth3-cpu python -I post1057.py <stage>`; it skips what is on disk). Job 647 failed: quote its last
   20 log lines and first error line.
2. Read `judge-dense.json` and `times-dense.json`. Cross-check the dense control's render time with job 634's dense clips
   (median 16.35 s, host less loaded then; host load at 08:20 was 35-48 from others' work and is recorded with each clip).
3. AI look on `stills/dense_*.png` -> `looks.json` `{"lines": [...]}` in the result folder (say it is an AI's look on stills).
4. Rewrite `gap.txt` there: dense set first (control, 8+3, 6+3 render seconds, gap to 3.7 s, open cuts with seconds a clip,
   the gap left), the Sol set's numbers (control 13.81, 8+3 20.32, 6+3 17.55, dense 16.35) second. The page's Speed block
   already carries the reconcile parts per arm from `times-dense.json`.
5. `page` again; check line 1, the background column (a cell that swims is not proposed) and VBench against the dense control.
6. `ttp obligation receipt o278 "<evidence>"`; remove the rank line; `tp-commit` what changed; `tp-commit --check`; delete
   `/home/smarton/fasth3/data/t1057/tmp`, `tree-8f79ff9811f4`, `dit_cache` (reflink copy) once no job of ours waits.
7. result.json in the new run folder: `message` = the chat deliverable itself (no AI tag): Mystic rows beside Chili (dense
   set), playable pair links, the export line, attention mode, render seconds, gap to 3.7 s, cell-2 miss and cause, that the
   look was by AI on stills, landed sha as a link, the open condition (his look at the pairs and his word on the seconds a
   clip). `cells`: dict name -> row for v1t-unset-identical, v1t-8p3-lcm-match, mystic-c4-s42, mystic-c4-s43, mystic-c1-s42,
   mystic-c1-s43 (a list of rows is read as 0 cells). No default changes; a default-on change is a `followups` entry only.

## Attention modes of every clip (note sent 08:17)

Tree default, nothing set, 10 s text, both files: Sol-Attn preset 10eros-max; 8 forwards = 3 dense + 5 Sol, 6 = 3 + 3.
- Job 632 (v1 Turbo): plain = tree default (Sol), 13.60 s; 8+3 LCM = H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0, all 11
  forwards dense, 22.91 s.
- Job 634 (Mystic): control Sol (median 13.81 s); 8+3 and 6+3 LCM = Sol main pass + 3 dense refine forwards (20.32 s,
  17.55 s); 4 reference clips all dense via H3_SOL_DENSE_JOB=1 (16.35 s). Split: 8+3 = control + 6.51 s (refine forwards
  5.54, refine set-up 0.25, LCM main pass +0.79, about -0.07).
- Job 647 (Mystic): all 12 clips all dense. Step cache unset everywhere.

## Cell v1t-8p3-lcm-match: cause and control (done 08:30; `cell2.txt` in the result folder, shown by `page`)

Miss by the rule (36.26 dB against bar 38.99; worst tenth +3.0% against bar 2%); the rule stays, the miss is reported.
- Cause: no defect. Same attention (all dense), sigmas, noise hashes, refine seed 1042, LCM generator seed 1043; the LCM main
  pass alone is frame-identical between 1048's landed step and 1045's host edit. The re-noise differs by rounding: the
  switch's `scale_noise` uses t = 1 - 0.813 in float32 (rows weight 0.1869999766), 1045 used Python floats (0.1870000064).
  `renoise1057.py` (host): with 1045's saved rows and the same noise (hash edc20f665521b218) 1045's formula gives its
  recorded start ce7e89fb9c7ec50a, the switch's gives 69e9f26c6b33cf48; 48.8% of values differ in the last bit (largest
  2.4e-07). Growth over the 3 forwards (to about 39.6 dB before the encode) was not measured on its own.
- Cut against no refine, same export, all dense (`cell2ctl1057.py`, `cell2-controls.json`): against 1045's dense Euler
  8-forward clip spike height 0.0355 -> 0.0325 (-8.5%), worst tenth 0.039 -> 0.034 (-12.8%); against its dense LCM
  8-forward clip 0.0410 -> 0.0325 (-20.7%), 0.043 -> 0.034 (-20.9%). Holds, 1.5 to 2.6 points smaller than 1045's clip.

## First (Sol) set, on file since 07:51 (export /v1, x264 ultrafast crf 20, no sharpen)

Spike height ctl / dense ref / 8+3 / 6+3 / Chili: c4-s42 0.0534 / 0.0417 / 0.0343 / 0.0351 / 0.0300; c4-s43 0.0601 /
0.0492 / 0.0302 / 0.0319 / 0.0263; c1-s42 0.0357 / 0.0267 / 0.0170 / 0.0183 / 0.0179; c1-s43 0.0321 / 0.0241 / 0.0170 /
0.0170 / 0.0136. All four cells pass the arm rule against the Sol control; 8+3 reaches Chili on both measures in 1 of 4
cells, 6+3 in 0 of 4. Background: all inside.

Ledger entries 6748 (data folder) and 6749 (result folder) stay open.
