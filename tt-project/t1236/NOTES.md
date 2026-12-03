# Task #1236 notes (ErosMax one pass against the card's two-pass recipe; user's order, message id 2802)

## State at 07:45 PST 12-03 (run 4517)
- Rule file written before any clip: /home/smarton/fasth3/private/two-pass-erosmax/RULE-2P.txt
  (sha256 d12f3fecf9f070348f156c77947fbf36724b313a4df80be2d562c4cfcf18f2f2). Never rewrite it; additions only as a
  dated paragraph at the end.
- Data folder /home/smarton/fasth3/data/t1236 (prep1236.sh ran: tree of ltx-rt 51a4e808fa4c, cache links, kernel
  cache copy of task 1230's, frames, cases). No leaf is built. blx04 change ledger: #7189 (data folder, undo
  `rm -rf /home/smarton/fasth3/data/t1236`), #7190 (result files in /home/smarton/fasth3/private/two-pass-erosmax/).
- Chains launched 07:22 PST with `ttp detach` (run 4517):
  - chain1236e: label v1t (ErosMax), blx04 job 444. Plan ex4s-10-f8-eu-s44-w, ex4s-10-f8-eu-s44, ex4s-10-f8-2p-s44-w,
    ex4s-10-f8-2p-s44; optional ex4s-10-f6-eu-s44(-w), ex4s-10-f4-eu-s44(-w).
  - chain1236m: label v1tm025 (Mystic 0.25), blx04 job 445. The same four plan clips, no optional.
  - `-w` clips are the warm-up renders (not timed, not measured unless the spread is needed: rule (i)).
  - Chain files: tt-project/t1236/chain1236{e,m}.{log,state,results,ran,done}; job output in
    /home/smarton/fasth3/data/t1236/out/{v1t,v1tm025}/ (<name>.yuv, .json, .aud.npy, run.log; `done` or `stopped`).
  - At 07:44 PST both were queued behind jobs 439 (another project's, running), 440, 441, 442, 443.
- After-drivers launched 07:40 PST with `ttp detach --idle-ok` (run 4517), no model run:
  - after1236e = `after1236.sh v1t chain1236e ms`; after1236m = `after1236.sh v1tm025 chain1236m`.
  - Each waits for its chain's .done, runs `fasth3-cpu bash post1236.sh <label>` (export with sound, method.py, dark.py,
    first.py, pair1236.py, table1236.py; log tt-project/t1236/post-<label>.log), appends one line to
    tt-project/t1236/rows-<label>.txt, then scores the timed pair with VBench through `fasth3-score --list`
    (v1t: three fast dimensions, then motion_smoothness; v1tm025: fast only) and appends a second line.
  - rc files: tt-project/state/runs/4517/after1236{e,m}.rc. Output: /home/smarton/fasth3/private/two-pass-erosmax/
    {clips,rows,pairs,crops,sheets}; VBench logs rows/vbench/<label>-<eu|2p>-<fast|ms>.log (a `VB {json}` line each).
- Arms: eu = one pass, 8 Euler forwards, serving's load switches (H3_SOL_ATTN=0, QKV hifi2, AGMM balanced, FF_UP lofi,
  SDPA lofi), no per-request switch for ErosMax (Mystic: H3_SOL_DENSE_JOB=1 as serving sets for its 8-forward
  start-picture job), no sharpen. 2p = one request: MINIMAX_H3_SAMPLER=lcm, LOWRES_STEPS=8, LOWRES_SCALE=2/3
  (896x512 first pass), REFINE_STEPS=3 (denoise 0.3), LOWRES_UPSCALE=learned; the upscaler
  /home/smarton/fasth3/data/t1106/ref/upscaler.safetensors (sha256 e45171c8...e4e9, 364,309,088 bytes) is read at load,
  so the one-pass clips run in a process that also holds it.
- Checked 07:43 PST: the one-pass arm runs what serving runs. Serving (ltx-server 53b0d6c93, ltx_server/h3.py lines
  150-151) sets only H3_SOL_ATTN=0 for ErosMax modes and leaves MINIMAX_H3_LOWRES_STEPS unset (it sets 0 only for the
  text 10 s 4-forward cell, lines 178-179). In the tree (pipeline_minimax_h3.py lines 2746-2751) a start-picture job
  runs a low-res first stage only when the request names it, and LOWRES_DEFAULTS (line 740) has no 8-forward cell.
  The driver removes MINIMAX_H3_LOWRES_STEPS for the eu arm: all 8 forwards at full size. The records' `lowres_forwards`
  must show none for eu.
- Serving's source lines for the table: h3.py 135 (SOL_ENV), 150-151 (OFF_ENV), 161-162 (BASE_MATMUL_ENV), 178-179
  (LOWRES_OFF_CELLS), 186 (H3_SOL_DENSE_JOB), 209 (EROS_V1_FORWARDS: 6, Mystic 8), 210 (STREAM_FORWARDS 4), 312
  (RES_MULTISTEP off: Euler), 335 (DEFAULT_STEPS 8).
- Risk: `_refine_schedulers()` may refuse v1t (task 1106 ran the one-request two-pass only on v1tm025). The driver
  then writes <name>.error and goes on; say so plainly with the reason and report the Mystic pair.

## Next step (the wake reads and judges; no number before the look)
1. Once tt-project/t1236/rows-v1t.txt has its first line: read tt-project/t1236/chain1236e.results, post-v1t.log,
   /home/smarton/fasth3/private/two-pass-erosmax/rows/{table,pair,first,dark}-v1t.txt and out/v1t/*.json (warnings,
   .error files, lowres_forwards). A failed job: quote its last 20 log lines and first error line. If the post step did
   not run: `tt-project/harness/bin/fasth3-cpu bash tt-project/t1236/post1236.sh v1t`.
2. Look at sheets/v1t-open.png, crops/v1t-text-frames.png, -text-big.png, -text-slices.png, -text-slices-v.png and
   frames of pairs/v1t-pair.mp4; check rule (ii) a, b, c; write TABLE-2P.txt with the spec's lines (verdict, background,
   export, model card, sources, reconcile, conclusion, the gap line against 3.7 s).
3. One `ttp notify --severity normal "Two-pass: ..."` with C and W once the ErosMax row exists; then
   `ttp obligation receipt o475 "<evidence>"`; the Mystic row (rows-v1tm025.txt, table-v1tm025.txt) by the same rule;
   commit the generated files with tp-commit; result.json with the C, W, D, P, M, X lines in `message`.
