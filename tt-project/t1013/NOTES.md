# t1013: 20-seed check of the 10 s step cache on 10Eros-Max Non-Turbo (user msg 1613)

## State (run 3605, 2026-11-28 23:10 PST)
- Branch `ttp/t1013-20-seed-check-of-the-10-s-step-cache-on-` (worktree `tt-project/worktrees/t1013`), on ltx-rt 4b3cd3a9569:
  - 64ff3faacad clean-ups (`text_only` without default; the policy test asks `step_cache_default`)
  - 19cb6e6651d image table entry: Non-Turbo, 243 frames, 0.06276
  - b8512e3204a text table entry: Non-Turbo, 243 frames, 0.06276 (HEAD; the device jobs run this head, so arm
    `default` reuses steps on both kinds of job; arm `off` sets MINIMAX_H3_STEP_CACHE=0)
  Host tests on HEAD: 182 passed (policy, step cache, decode order). Nothing is pushed.
- Device chain (detached from run 3605): `run1013.sh b8512e3204a` = parts a, t, b through `chain1013e.sh`
  (600 s preemptable blx04 broker jobs, one at a time; job ids in `chain1013-e2e-<part>.results` / `.state`).
  rc file: `tt-project/state/runs/3605/chain1013.rc`; log `run1013.log` here. First job: broker job 296.
  Relaunch after a stop (same command, finished clips and submitted jobs are kept):
  `ttp detach --step none --resumable --idle-ok "waits on the blx04 broker" chain1013 -- bash tt-project/t1013/run1013.sh b8512e3204a`
- Scoring loop (detached): `score1013.sh <chain rc file>`; rc file `tt-project/state/runs/3605/score1013.rc`.
  Writes per part `$R/e2e/<part>/{vb/<tag>.log, m/<tag>.json, bg.jsonl, rows.txt}` and posts the first-rows note
  once 5 pairs of a part are scored (`first-rows.<part>.txt`, `.sent`). If it was not taken, post it by hand.
- Data: `/home/smarton/fasth3/data/t1013` (ledger #6637); sheet folder `/home/smarton/fasth3/private/stepcache-nt-20seeds`
  (ledger #6638). Kernel cache = hard links to task 932's; `run1013.sh` checks 40 files after the first job
  (`$R/jit.checked` says `ok` or `reflink`).

## The pairs
| part | what | pairs | plan |
|---|---|---|---|
| a | image cell, group A: first+last-frame jobs, still prompts ex1/ex2 (task 932's 10 s image test) | 15 new (seeds 5-19) + ex2 seed 0 again | `plan.a` |
| t | text cell: camera prompts cam1-cam4 | 15 new (seeds 5-19) + cam1 seed 0 again | `plan.t` |
| b | image cell, group B: start-frame jobs, camera prompts (what msg 1613 asked) | 20 (seeds 0-19) | `plan.b` |
Task 932's five pairs a cell are seeds 0-4 of groups A and text: `rows1013.py a932`, `rows1013.py t932`
(image clips `data/t932/out/f243/fl2v_*_{off,0.06276}.mp4`, text clips `data/t932/e2e/df9398148_f243/t2v_*_{off,default}.mp4`).
The seed-0 pairs rendered again (last pair of parts a and t) say whether 932's clips still match today's code:
compare the new full-steps clip with 932's (PSNR); far apart (well under 40 dB) means the code moved, then render
that group's other four pairs again (add them to the plan file and relaunch the chain).

## Rule (fixed before scoring)
Per cell, mean VBench imaging delta over the 20 pairs: >= -0.005 holds on numbers; <= -0.010 misses on numbers;
between, the look decides. In every case look at the worst three pairs: visible softening, seams, doubled figures or
a swimming background mean the cell does not hold. The image cell holds only if group A (932's 5 + 15) and group B
(20) both hold: the image table covers every keyframe request.

## Next steps (the wake after the chain and the scoring loop ended)
1. `python -I rows1013.py <a|t|b|a932|t932>`; per cell the per-seed table (full steps, cache, delta, percent) for
   imaging and sharpness, count lower, median, worst, count beyond the full-steps arm's seed-to-seed spread,
   mean and standard error; where 932's five seeds fall among the 20.
2. Worst / median / best pair by imaging delta per group: side-by-side clip and same-frame stills; look at the worst
   three pairs; background rows (`bg.jsonl`, rule in /home/smarton/fasth3/private/background-stability/TOOL); audio
   (`m/*.json`: lufs, true_peak_db, clipped).
3. Sheet `/home/smarton/fasth3/private/stepcache-nt-20seeds/index.html` and `VERDICT.txt`.
   Steps 1-3 in one command (tried on task 932's pairs in run 3605: tables, numbers.json, side-by-sides and stills):
   `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1013/report1013.py`
   It writes index.html, tables.txt, numbers.json and per cell (text, imageA = first+last frame, imageB = start frame)
   the worst three, median and best pairs (sbs_*.mp4, over_*.png whole frames, det_*.png centre crop) and the
   PSNR of each pair rendered again against task 932's clip. Write VERDICT.txt after the look, then run it again
   (it puts VERDICT.txt at the top of the sheet). The image cell holds only if imageA and imageB both hold.
4. Each cell that holds lands alone: 64ff3faacad plus its own commit on the ltx-rt tip (a text-only landing needs the
   test hunk of b8512e3204a re-applied by hand: it is stacked on the image commit), host tests by exact id,
   `ttp checks --target origin/ltx-rt`, one device run of the default path on the landing head against
   MINIMAX_H3_STEP_CACHE=0, `ttp push --detach`, the `landed:` note, and
   `ttp note --reply 7251c71da2cf1dd2 "<sha, cell, seconds before and after, off switch> [Authored by AI]"`.
   The chain's own clips are that device run when the landing head equals b8512e3204a's tree on an unmoved ltx-rt
   tip (4b3cd3a9569): arm `default` sets no switch, arm `off` sets MINIMAX_H3_STEP_CACHE=0, wall_s and reused are in
   each gen_*.json (`first` clips left out). A rebased or one-cell head needs one short job of its own
   (`chain1013e.sh <sha> 243 <a new part with a 2-pair plan>` after `setup1013.sh <sha>`).
5. Receipts for obligations o174 and o225; result.json `message` = the answer to the user.
