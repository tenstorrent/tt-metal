# Task 1407: Mystic two passes, the near-copy frame (notes for the next run)

## Done (all times PST, 2026-12-06)
- Steps 1-4 and the finding reply to sulphur (note 2d01f5a223c68c15, a reply to its 5cca2291542903ab): notes
  `ROWS mystic-2p-records`, `ROWS mystic-2p-nearcopy-disk`, `ROWS mystic-2p-stage`, `ROWS sulphur-note mystic-2p-finding`.
  Tables: rows-nearcopy-disk.txt, rows-sul-disk.txt (clips on disk of tasks 1402/1386/1361, decode overlap 64).
- Finding from disk: the near copy is real (one pair in three, period 2.99) on 8+3 and 4+3 LCM with the start picture
  in the prompt, hedgehog seeds 42 and 43; 0.0% with text alone (a weaker mod-3 dip stays on seed 42); the stage is
  the LCM step with the picture in the prompt on Mystic's weights (present after the small pass alone and on one
  pass 8 LCM, seed 43), not the upscaler, the refine, the decode or the export.
- Rule: /home/smarton/fasth3/private/mystic-twopass/RULE-NEARCOPY.txt (read-only; additions 1 and 2 dated before any
  clip; sha256 901fffeaabfb74a949a57dc82e01d9b9e8521e2262b1eb5bac1d447d1a1b6080 after addition 2).
- Step 5 launched 05:13: chain `mys` (chain1407.sh, detached as chain1407mys of run 5061), first broker job 287.
  Plan: plan.txt (31 clips), optional: opt.txt (6 clips). Output: /home/smarton/fasth3/data/t1407/out/mys/
  (`mys-<token>.yuv` lossless 1344x768 yuv420p 243 frames, `.json` record, renders.jsonl, run.log).
  Chain files here: mys.log, mys.results, mys.state, mys.ran, mys.done (rc, written when the chain ends).

## Decisions
- Load has H3_VAE_TILE_OVERLAP=32 (serving's worker sets it for Mystic): no earlier clip (decode 64) enters a row
  with this task's clips.
- H4p/H4t/H4e/H4x carry no H3_SOL_DENSE_JOB (serving's 4-forward start-picture request has none); H1/H2/H3 and
  the alley arms carry it. It changes nothing with H3_SOL_ATTN=0.
- One sampler key for both passes (MINIMAX_H3_SAMPLER): "LCM small pass, Euler refine" needs a code change.

## Next
1. When mys.done exists: `tail -5 mys.results`; clips kept = `ls /home/smarton/fasth3/data/t1407/out/mys/*.json`.
2. `bash post1407.sh` through harness/bin/fasth3-cpu (raw export, both near-copy measures, cadence.py, bgkept,
   perframe, first.py, pairs, difference videos, face crops) -> /home/smarton/fasth3/private/mystic-twopass/.
3. Judge by the rule; notes `ROWS mystic-2p hedgehog`, `ROWS mystic-2p alley`, `ROWS mystic-1p key0-vs-key1`.
4. Step 6: if an arm holds every line, one reply to sulphur (`ttp note --reply 5cca2291542903ab`), note
   `ROWS sulphur-note mystic-2p`, then dynamic_degree through fasth3-score --list. Else rows, look, recommendation.
5. tp-commit, `ttp obligation receipt o497`, result.json with the answer in `message`.
