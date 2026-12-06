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

## Next (written 05:30 PST; the detached `post1407` runs the post step by itself once chain `mys` ends)
1. `tail -5 mys.results; cat mys.done; ls /home/smarton/fasth3/data/t1407/out/mys/*.json | wc -l; ls .../out/mys/*.error`.
   A failed job: quote the last 20 lines of its log and its first error line before naming a cause.
   Clips missing after 3 jobs: relaunch `chain1407.sh` only if the rule's lines need them (alley fix arms go first).
2. Read `/home/smarton/fasth3/private/mystic-twopass/rows/table.txt` (never whole: grep the `== `, ` -- lines`, `seed` rows)
   and `log/post.log` for FAILED lines. `post1407.sh` resumes: rerun it through plain `bash` after any fix.
3. Alley face window: `python -I -B post1407.py frame /tmp/a1.png <out>/mys-alley-10-A1-s6.yuv 150`, look, find the woman
   beside the blue door, then `FACE=x,y,w,h bash post1407.sh` -> crops/face-alley-s<seed>.png; look at each sheet
   (rule line (b): eyes and mouth in one piece at frames 120 150 152 154 180; AI look, named so).
4. Look at the pairs of the candidate arms (pairs/pair-*.mp4: colour on top, frame minus previous x8 under it).
5. Judge by RULE-NEARCOPY (candidates H3, H4t, H4e, H4x on hedgehog seeds 42 and 43; A2 and fix arms on the alley);
   notes `ROWS mystic-2p hedgehog` (with cell hedgehog-4p3-text-alone), `ROWS mystic-2p alley`,
   `ROWS mystic-1p key0-vs-key1`; figures from rows/table.json; both measures on every arm.
6. Step 6: if an arm holds every line, one reply to sulphur (`ttp note --reply 5cca2291542903ab "<text>"`, at most 4000
   chars, ends `[Authored by AI]`), note `ROWS sulphur-note mystic-2p`, then dynamic_degree of that arm and of one pass
   on the alley seeds through `harness/bin/fasth3-score --list` (one list, at most 4 clips, detached). Else rows, look,
   recommendation, and the code change described (not made): a per-pass sampler key, or the LCM re-noise.
7. tp-commit the t1407 files (chain state too), `tp-commit --check`, `ttp obligation receipt o497 "<evidence>"`,
   result.json with the whole answer in `message` and `no_push`.
