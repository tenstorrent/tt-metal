# t1072 notes (final, 23:25 PST 2026-11-30, run 3911; the earlier checkpoints follow below)

Done. Nothing more is pushed from the task branch (no_push: the code commit ad0eadcc6592 is on ltx-rt since 21:24 PST
11-30, pushed by review task #1076; the commits above it here are notes).

Verdict by RULE.txt (written 20:30 PST, never rewritten), judged 23:07 PST 11-30, 4 clips an arm, no arm UNCLEAR:
- 10 s (control ddds 9.34 s): Lddd PASS 9.00 s (saves 0.35 s); Ldds PASS 8.44 s (saves 0.90 s);
  LLdd MISS 7.75 s (saves 1.59 s); LLds MISS 7.29 s (saves 2.05 s).
- 4 s (control 4.22 s): Lddd PASS 4.18 s (0.04 s); Ldds PASS 4.17 s (0.05 s); LLdd MISS 3.83 s (0.38 s);
  LLds MISS 3.76 s (0.46 s).
- The misses: band flicker over the limits (whole frame +17.6% to +21.2% on average, worst clip +31.2% to +42.4%,
  limits +10% / +25%) and doubled background edges in the look (store sign, shelf posts and rails).
- Background: only the alley clip ca-s6 counts (camera >= 0.5 px a frame); no arm outside on it.
- The look was by AI on stills and close crops, not playback: tt-project/t1072/look.json (commit f9c9187abc8d on
  fasth3-opt). The 4 s wording was corrected after a second view: only c4-s43 shows doubled posts at frame 53.

This run:
- Eight per-cell `result:` notes 23:08 PST (run 3911 progress.md). Note 2 to sulphur de3de20bd1320077 (23:12 PST).
  o350 receipt filed. Raw frames deleted (40 .yuv, 11 G; both pre-delete checks passed); /home/smarton/fasth3/data/t1072
  is 3.8 G (lossless exports, clips, latents, tables, tree snapshot of a94dc9484370). Ledger #6793 on blx04.
- Results: /home/smarton/fasth3/private/streaming/lowres-frames/ (RULE.txt, TABLE.txt, verdict.json, index.html,
  pairs/, clips/, sheets/).
- Landing record: `ttp task FastH3 superseded 1072 ad0eadcc6592` is refused while the task runs ("task #1072 is
  running, not done"), and `ttp landed --task 1072` read the task as dropped while notes commits sat above the
  landed commit on its branch. So the task branch was set to the landed commit ad0eadcc6592 (its head is now the
  ltx-rt tip commit; rebased_head and _carried of landed.py accept it). The notes commits are kept under the local
  tag archive/t1072-notes-354d5a3ecb7 (354d5a3ecb7a; `git reset --hard 354d5a3ecb7a` in the worktree puts them
  back). The record itself is made after the hand-off by the detached job 3911/supersede1072
  (tt-project/state/runs/3911/supersede1072.sh: `ttp landed --task 1072`, then the superseded command, plain and
  with --ref origin/ltx-rt; up to 40 tries, 45 s apart; log and rc beside it).

Left for a later task (follow-up in result.json): the per-request preset proposal for 10 s stream clips with Ldds
(MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3 H3_SOL_COUNT_LOWRES=1), the user's own look at the pairs
first, never a default.

# t1072 notes (checkpoint 21:35 PST 2026-11-30; the 20:53 PST checkpoint follows below)

State at 21:35 PST (run 3897):
- LANDED: ad0eadcc6592 is the tip of origin/ltx-rt since 21:24 PST 11-30. Review task #1076 passed and pushed it
  (push marker tt-project/state/pushes/t1076-20261201-051939-1781343.json, from worktree t1072-land). land1072.sh's
  own push was refused (exit 9: a worker cannot land; the review does). `landed:` and `result:` notes posted 21:30 PST.
- Timing table done (jobs 809 = 10 s, 816 = 4 s; 4 steady clips an arm; device seconds per clip, no export):
  10 s ctl 9.34, lr1 9.00, lr1c 8.44, lr2 7.75, lr2c 7.29; 4 s ctl 4.22, lr1 4.18, lr1c 4.17, lr2 3.83, lr2c 3.76.
  Stage split: `python3 -I tt-project/t1072/table1072.py full /home/smarton/fasth3/data/t1072/out/a94dc9484370 l10 l4`
  (run it from another directory, e.g. /tmp).
- Tests fail without the change: on a851b7656b8b with the new test file 7 failed, 56 passed; on ad0eadcc6592 63 passed.
  Ponytail lane (run 3897, opus): no block; one note (10 lines of fake-pipeline set-up repeat
  test_decode_order_minimax_h3.py:114-127). The review's lane: pass, one note (warm-up sends no low-size frame request).
- Note 1 to sulphur sent 21:32 PST: 058ab90fe4728b58 (landed commit, nothing needs setting, seconds per arm, verdict
  to follow). Obligation o350: progress recorded 21:30 PST; no receipt yet.
- Quality: after1072b (run 3884) still running at 21:30 PST (measures 14 of 40 clips, VBench behind it), end about
  22:30 PST. Probe: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/3884/after1072b.rc`
  (wait1072.sh is no use any more: it exits 0 on land1072.rc).

Left (the wake after after1072b ended):
1. Read /home/smarton/fasth3/private/streaming/lowres-frames/TABLE.txt and after1072b.log's tail. A stage that failed:
   `tt-project/t1072/after1072.sh` is resumable; relaunch it with `ttp detach ... --idle-ok ... --step none`.
2. The look on the sheets (.../lowres-frames/sheets/arm_*; AI on stills, say so) -> tt-project/t1072/look.json, then
   `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1072/score1072.py judge`
   and `brief`; tp-commit look.json.
3. Note 2 to sulphur: the verdict per arm and length by the rule (PASS / MISS by number / UNCLEAR), background beside
   speed, still not for users. `[Authored by AI]`.
4. `ttp obligation receipt o350`, result.json (cell quality; chat message with the table, the verdict, the sheet
   path, the commit link; follow-up: per-request preset proposal with playable pairs for an arm that passes, the
   user's own look first, never a default). No gap-table row: opt-in, off by default.

# Checkpoint 20:53 PST 2026-11-30

Code: branch ttp/t1072-..., head ad0eadcc6592 (one commit on origin/ltx-rt a851b7656b8b; 267 added lines).
`ttp checks --target origin/ltx-rt` passed on ad0eadcc6592 (run 3884, checks.log). Host suite: 313 passed, 1 skipped.
Not yet landed: spec step 6 wants a device job that shows the control unchanged and the low-res arms warm first.

Device (blx04 broker, tree a94dc9484370 = the same change on the base before task 1070's prompt reuse):
- chain `tt-project/t1072/chain1072.sh a94dc9484370...` runs detached (run 3884, chain1072.log / .rc);
  state in tt-project/t1072/chain1072.state; results in tt-project/t1072/chain1072.results; end marker chain1072.done.
- job 809 = label l10 (10 s arms), then label l4 (4 s arms). Out: /home/smarton/fasth3/data/t1072/out/a94dc9484370-{l10,l4}.
- The chain posts a `result:` note and `ttp obligation progress o350` after each job.
- Table: `python3 -I tt-project/t1072/table1072.py full /home/smarton/fasth3/data/t1072/out/a94dc9484370 l10 l4`.
- Request pattern: no prompt reuse in control or arms (pre-reuse tree); name it with every table.

Quality (rule first: /home/smarton/fasth3/private/streaming/lowres-frames/RULE.txt, written 20:30 PST, never rewrite):
- `tt-project/t1072/after1072.sh` runs detached as after1072b (run 3884): waits for chain1072.done, then export,
  lists, VBench (fasth3-score --list), measures, background, pairs, sheets, looks, judge, a `result:` note.
- Still by a model run: the look on the sheets (/home/smarton/fasth3/private/streaming/lowres-frames/sheets/arm_*),
  written to tt-project/t1072/look.json ({"<arm stem>": {"note": "...", "miss": null or "..."}}), then
  `fasth3-cpu python -I tt-project/t1072/score1072.py judge` and tp-commit look.json.

Landing (model-free): `tt-project/t1072/land1072.sh <worktree> ad0eadcc6592` runs detached as land1072 (run 3884,
land1072.log / .rc). After the l10 job's line in chain1072.results it checks the gate on the table (control: 4 steady
clips, ddds, latents equal job 788's on 4 of 4; lr1 and lr2 there, every arm that ran: 4 steady clips, 0 trace captures,
0 cache misses, its forwards), then `ttp push --detach`, and once landed the `landed:` and `result:` notes and
tt-project/t1072/landed.sha (the commit on ltx-rt). It stops without landing when the gate is not met,
origin/ltx-rt moved off a851b7656b8b (rebase + checks need a model run) or the push fails: its last log line says which.
`bash tt-project/t1072/land1072.sh <worktree> ad0eadcc6592 gate` prints the gate's verdict on the clips on disk.
Wait probe: `bash tt-project/t1072/wait1072.sh <run 3884 folder>`.

Next steps (the wake after the chain, the landing and the scoring ended):
1. `cat tt-project/t1072/landed.sha`, land1072.log. Not landed: read why, fix (rebase on a moved ltx-rt, host suite,
   `ttp checks --target origin/ltx-rt`, `ttp push --detach`), then the `landed:` and `result:` notes.
2. Table: `python3 -I tt-project/t1072/table1072.py full /home/smarton/fasth3/data/t1072/out/a94dc9484370 l10 l4`;
   compare the control with jobs 787/788/790 (10 s 9.06-9.29 s, 4 s 3.92-4.24 s) before trusting an arm.
3. The look on the sheets (AI on stills; say so), look.json, `score1072.py judge` and `brief`, tp-commit look.json.
4. Note to sulphur (nothing needs setting; not for users), `ttp obligation receipt o350`, result.json with the chat
   message (PST times, links), follow-up: per-request preset proposal with playable pairs for an arm that passes.
5. No gap-table row: the switch is opt-in and off by default, so served clips save nothing until a preset is on.
