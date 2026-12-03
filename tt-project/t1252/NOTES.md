# Task 1252 notes (run 4575, started 11:06 PST 2026-12-03)

## Done
- Step 1, lengths: `LENGTHS.txt` (commit 630bae5a68ce, header time fixed in 1b9ae7ac0e64), note 2dcebc9bbc7f2afa to
  sulphur (reply to ca203fcad80790a4). The recipe is safe only at 4 s (107 frames) and 10 s (243) at 16:9
  (1344x768), 1:1 (768x768) and 9:16 (768x1344); 5-9 s and 11-15 s at those sizes and 21:9 at every length raise
  ValueError before any forward; 4:3 and 3:4 silently run 8 + 3 forwards at full size. The file stays as committed:
  the upscaler code task (order o479, user msg 2867) starts from it.
- Step 2, rule: `RULE-CONFIRM.txt` committed 1b9ae7ac0e64 at about 11:27 PST, before any clip was opened. Never
  rewrite it; a correction goes below a dated line.
- Step 3, tree: route (b). `git diff --name-only 3159993419c8 51a4e808fa4c` lists C++/ttnn files (the main merge
  47da4f5379dd), so the served commit has no build here and none may be made. The jobs run the head tree
  51a4e808fa4c (python copy `/home/smarton/fasth3/data/t1236/tree-51a4e808fa4c`, compiled build of worktree
  t1140-land = e73131f2687c, as task 1236 used) with `H3_VAE_ENCODER_BF16=1` at load and serving's explicit load
  switches (`run1252.sh`). Every row is 'head tree set like the served commit'.
  Still differs from 3159993419c8 and no switch closes it: the compiled C++/ttnn of the main merge 47da4f5379dd;
  the residency manager (pipelines/residency.py, c947577e109c); the tracing self-copy (utils/tracing.py,
  284e53ac464e); models/vae/minimax_h3/vae_minimax_h3.py (38 lines), utils/cache.py (+16), layers/linear.py (+3),
  layers/normalization.py (+27). Closed by a switch: the start-picture encoder dtype (bfloat16, 07d96d4d2f21);
  v1t Sol-Attn default (9d86674d8c1c) and the matmul defaults (946933ca6e94) are overridden by the load env.
- Step 4, jobs: scripts committed b942e7e4b203. blx04 job 480 (chain1252e, ErosMax v1t) submitted 11:44 PST, started
  11:47 PST; blx04 job 481 (chain1252m, Mystic 0.25 v1tm025) submitted 11:45 PST. Plan of each:
  ex4s-10-f8-2p-s44-w, ex4s-10-f8-2p-s44, ex4t-10-f8-2p-s44-w, ex4t-10-f8-2p-s44. 600 s preemptable. Cap: 3 jobs.
  Chain files: `tt-project/t1252/chain1252{e,m}.log/.state/.results/.done`; detach rc files
  `tt-project/state/runs/4575/chain1252{e,m}.rc`. Data folder `/home/smarton/fasth3/data/t1252` (ledger 7209).

## Next step (after both chains wrote their .done)
1. Read `chain1252{e,m}.results` and `.done`; a failed job: last 20 lines and first error line of
   `/var/log/tt-device-broker/*_<id>.log`. A third job only for a cell that failed for a reason of the box.
2. `tt-project/harness/bin/fasth3-cpu bash tt-project/t1252/post1252.sh v1t` and `... v1tm025`: exports to
   `/home/smarton/fasth3/private/two-pass-recipe/clips/`, rows, crops, stills, sheets there.
3. Read each cell by RULE-CONFIRM.txt (P1 record, P2 log lines, P3 look at the stills and sheet; L, D, F beside
   task 1236's clip). `ttp note` the first result the minute a cell is read.
4. W line from the read clips' `trace_captures` and `program_cache_misses` (no time figure).
5. Write `/home/smarton/fasth3/private/two-pass-recipe/CONFIRM.txt`; ledger entry for the folder's new files;
   `ttp note --reply ca203fcad80790a4` to sulphur; delete the .yuv frame dumps; tp-commit; `ttp obligation receipt
   o478`; result.json with the L:/T:/S:/W:/N:/X: lines first.
