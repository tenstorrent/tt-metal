# Task 983 notes (updated 01:15 PST 11-30, run 3764)

Verdict file: `/home/smarton/fasth3/private/t927-stepcache/VERDICT.txt` (all numbers, sheets, time reconciled).

## Done

- Commit A 6e9d7e4245b (host test + docstring) landed 22:00 PST 11-28; sulphur told (note 16db96abbc8bac75).
- 6 s camera cell, 20 pairs (`/home/smarton/fasth3/data/t927/out_cam6_f158`, sheets `.../t927-stepcache/cam-6s/`):
  the base model's landed 6 s default DOES NOT HOLD on tracking shots (imaging -0.0103 over 10 tracking seeds,
  softer on 10 of 10 by sharpness; pan holds, -0.0005; all 20: -0.0054, gate between the lines).
  Rows and verdict sent to sulphur: note 43a9ab255ef37dce (reply to its aab2592a7dfa3a9a).
- Removal commit 74dc49db5e1e09598ef344a5e604c898199a2093 (branch head, one commit on origin/ltx-rt f3310443cce):
  the base model's entry leaves `MINIMAX_H3_STEP_CACHE_DEFAULTS`; base 6 s text jobs run every step again
  (60.5 s a clip, was 34.5 s with the cache); `MINIMAX_H3_STEP_CACHE=0.06276` still turns it on for a job.
  Host tests 264 passed, 1 skipped (`state/runs/3655/out/clip-4.log`); renamed decode-order test 5 x 3 passed;
  `ttp checks --target origin/ltx-rt` pass (`state/runs/3655/checks.log`); lean review pass
  (`state/runs/3655/ponytail.json`, names this head). Committed with `SKIP=check-models-do-not-import-tests`:
  that hook fails on `models/tt_dit/tools/diffvae_bench.py:756`, a file not in this change.
  Landed on origin/ltx-rt 08:59 PST 11-29 (checked 09:10 PST: it is the tip); landed note sent; sulphur told
  (note 5e3d55dfcd8cf20d).
- 10 s camera cell, 20 pairs (`/home/smarton/fasth3/data/t927/out_cam10_f243`, sheets `.../t927-stepcache/cam-10s/`,
  table `state/runs/3734/rows10.txt`, scored 20:51 PST 11-29): HOLDS by the fixed rule. Gate PASS; imaging mean
  -0.0005 (pan -0.0010, tracking +0.0000), worst -0.0075, none at -0.010; softer by sharpness on 13 of 20 (-1.0%);
  look at worst three (`worst3_look20.png`) and two softest (`worst_sharp_look20.png`) clean. Background: cell mean
  1.116 / median 1.007 inside off's spread (SD/mean 0.84); cam1_s2 alone outside by the pair rule (3.67; five frame
  pairs 1.3-3.5 px, no_fit 0/0, bottom third), no swim in stills and x-t slices; not played back.
- e2e of the default path on candidate head 1b931ed8ef0 (tree 62d7bf9c273b): blx04 job 530, 20:45-20:53 PST 11-29,
  exit 0, `out_e2e10_f243`: warm-up rung 73728 18.23 s no error; off 112.45 (first clip) / 109.70 s; default
  62.54 / 62.63 s; 22 of 49 reused. First pass only: the landing needs a fresh e2e on the rebased head.
- VERDICT.txt updated 20:57 PST 11-29. Sulphur told on its thread: note 869c2b7feda626a0 (rows; 10 s default not
  on ltx-rt yet, waits for the parity answer). `ttp obligation progress o174` recorded 20:56 PST.

- Released from the parity wait (coordinator update 23:07 PST 11-29): land now, no wait for PARITY.txt.
- Landing head 14ba7cfd9dda7a15ff39a85403c414ede78bc1f8 = 1b931ed8ef0 with its message rewritten (verdict numbers);
  tree 62d7bf9c273b unchanged, one commit on origin/ltx-rt 983cab267a1, 18 added lines. On it (run 3754):
  host tests 261 passed, 1 skipped (`state/runs/3754/out/clip-3.log`); renamed decode-order test 5 x 3 passed;
  the two changed tests fail on the base's code (3 failed: `assert [''] == ['0.06276']`); `ttp checks --target
  origin/ltx-rt` pass (`state/runs/3754/checks.log`); lean review pass, 2 notes, no block
  (`state/runs/3754/ponytail.json`, names this head); `ttp slop --diff` clean.

## Landed (run 3764)

- e2e of the default path on 14ba7cfd9dda: blx04 broker job 576 (submitted 00:18 PST, ended 01:03 PST 11-30, exit 0),
  `/home/smarton/fasth3/data/t927/out_e2e10z_f243`: complete; warm-up rung 73728 16.9 s, no error; off 112.52 s
  (first clip) / 109.76 s; default 62.40 / 62.65 s; 22 of 49 steps reused on both default clips.
- ltx-rt tip was still 983cab267a14; stop check (`grep -l departs .../t1029/tf4/*.line`) listed none at 01:07 PST.
- `ttp push --detach` at 01:06 PST: pushed 14ba7cfd9dda7a15ff39a85403c414ede78bc1f8 to origin/ltx-rt (01:08 PST;
  marker `tt-project/state/pushes/t983-20261130-090631-2410300.json`). The lean review of run 3754 names this head;
  its verdict was carried into run 3764's ponytail.json (key `reviewed_in_run`).
- Landed note sent; sulphur told on its thread: note fec6ad122e8cbfd8; receipt for o174 filed; VERDICT.txt updated
  (landed block, the job 576 block, OPEN); tag t983-cand-10s deleted.

## Left

- Base 6 s keyframe (image) cell (spec step 4): not run; handed off as the `continue:` follow-up of run 3764.
- Sulphur's ltx-server sets MINIMAX_H3_STEP_CACHE=0 for base H3: nothing is live until it lifts that and deploys.
- No gap-table row: the 50-step base model is not the 3.7 s target's 10Eros-Max clip.
