# t1108 notes (repainted background on tt-metal main; re-pointed 15:17 PST 12-01)

Question now: on case ex4 (hedgehog), start frame only, 10 s, 1344x768, does the background get repainted when the clip
is rendered from tt-metal main? Arms: Mystic 0.25 (m025), 10Eros-Max Turbo (v1t), HyperFlow (hf), LightX2V (lx); seeds
42, 43, 44. Output folder: /home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/ (RULE.txt written first, never
rewritten; clips/, strips/, TABLE.txt). Data: /home/smarton/fasth3/data/t1108/ (out/<sha12>-<label>/, jit/, dit_cache/ links).

## State at 15:45 PST 12-01
- main tip ef845e9eb28a370e7f7c19f3cba6dd46803dddc5 built clean in worktrees/t1108-main (build1108.done = 0).
- main's own pipeline reads only the diffusers shards, so the two pruned files (v1tm025, v1t: folded AdaLN table, no
  time embedder) go through the driver-side re-pack repack1108.py, the same path for both. CPU dry run of both passed
  ($TTP_RUN_DIR of run 4032, dry1108.log: HEADERS_OK, AdaLN output error about 0.13% of the whole, DRY_ALL_DONE).
- HyperFlow and LightX2V run as they are through main's MiniMaxH3TurboPipeline (settings of #1060).
- Chain `chain1108` launched 15:42 PST (ttp detach, run 4032): first job m025.1 = blx04 job 007, behind a quad job and
  sulphur's yield job. Cap: 5 started jobs in all (chain1108.jobs). Order and picking rule: head of chain1108.sh.
- The first Mystic job compiles kernels cold and is expected to be cut (exit 7); the next one continues.

## Files
- run1108.sh (job), drive_t1108.py (pytest driver, copied into the main worktree for a job and removed), repack1108.py,
  chain1108.sh, blx04-submit.sh, spec-<label>.txt, post1108.sh + post1108.py (export crf 17, bgkept, strips, sheets, note).
- chain1108.results (one line a job, PST), chain1108.state, chain1108.jobs, chain1108.done (exit code at the end),
  post1108.<label>.posted, bgkept.<label>.jsonl, post1108.<label>.log.

## Next step (a standard wake: it looks at stills)
1. `cat tt-project/t1108/chain1108.results`; a failed job: read $R/out/<sha12>-<label>/batch/run.last.log (last 20
   lines and first error) before anything else. To go on after a fix: relaunch the same chain command (it adopts).
2. For each posted arm: Read strips/look/main-<label>-ex4-s<seed>.jpg (0/50/100%), apply RULE.txt, set the bgkept
   numbers (bgkept.<label>.jsonl) beside the look. Say the look is by an AI on stills.
3. `ttp notify` (normal, one line): seed 42 of Mystic and Turbo on main with strips/sheet-s42.jpg.
4. TABLE.txt: one row per arm and seed (tree sha, model, forwards, attention mode = main's own all-dense attention,
   NEW, kept_50 / kept_100 / kept_min, stills read, strip path), an `export:` line, that Turbo and Mystic went through
   the same re-pack, how the seed is set and how the frame conditions, what could not run and why.
5. `ttp obligation progress o379` then `receipt`; tp-commit; remove /tmp/t1108.dNOvO5 and /tmp/t1108_*.py; result.json.
