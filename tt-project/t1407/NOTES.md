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

## Done in run 5073 (06:10-06:55 PST): step 5 judged, step 6 = no arm holds everything
- Chain `mys`: blx04 jobs 287 (stopped by its own time budget with 30 clips kept, mys.results) and 291 (the rest):
  37 clips. The third job was not used. Post step ran; rows under /home/smarton/fasth3/private/mystic-twopass/rows/
  (table.txt, table.json, judge.txt from judge1407.py, cadence.txt), pairs/ (28), crops/ (face sheets, 2x and 6x,
  made by face1407.py + face-windows.txt + face1407.sh), looks/ (11 sheets: wall, fur window, frames 118-123).
- Verdict by RULE-NEARCOPY: H4x (4 small + 3 full, Euler both passes, text alone) holds every hedgehog line on
  seeds 42 and 43; with seed 44 it misses a2's mod-3 bar only (0.74; 0.0% near copies; served one pass 8 has 0.53).
  H4t misses a2 (0.83 on seed 42); H3 misses a2 and d; H4p (what serving ran) and H4e miss a1, a2, c, d.
  Alley: A2 holds a1, a2, f; line b (the face, AI look) is missed by every arm, one pass 8 included (face 25-30 px).
  So no request holds every line on both scenes: no note to sulphur, no dynamic_degree run; the coordinator decides.
- Notes posted 06:44 PST: `ROWS mystic-2p hedgehog`, `ROWS mystic-2p alley`, `ROWS mystic-1p key0-vs-key1`.
- Code change described, not made: models/tt_dit/pipelines/minimax_h3/policy.py, table PROMPT_TEXT_ONLY (lines
  254-262 at f0920c13c067), add `((1344, 768), 10, ("first",), 4, 4, 3, "euler")` to EROS_MAX_V1_TURBO_MYSTIC_025;
  test row in models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py.

## Left for follow-ups (in result.json of run 5073)
- Fe (4+3 Euler, text job) on alley seeds 7 and 8, and a scene with a closer face for line b.
- VBench dynamic_degree of the chosen arm against one pass before serving switches.
- The serving change itself (H4x request for Mystic's 4-forward start-picture job) is the coordinator's to decide.
