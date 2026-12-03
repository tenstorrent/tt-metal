# Task #1236 notes (ErosMax one pass against the card's two-pass recipe; user's order, message id 2802)

## State at 07:25 PST 12-03 (run 4517)
- Rule file written before any clip: /home/smarton/fasth3/private/two-pass-erosmax/RULE-2P.txt
  (sha256 d12f3fecf9f070348f156c77947fbf36724b313a4df80be2d562c4cfcf18f2f2). Never rewrite it; additions only as a
  dated paragraph at the end.
- Data folder /home/smarton/fasth3/data/t1236 (prep1236.sh ran: tree of ltx-rt 51a4e808fa4c, cache links, kernel
  cache copy of task 1230's, frames, cases). No leaf is built.
- Chains launched 07:22 PST with `ttp detach` (run 4517):
  - chain1236e: label v1t (ErosMax), blx04 job 444. Plan ex4s-10-f8-eu-s44-w, ex4s-10-f8-eu-s44, ex4s-10-f8-2p-s44-w,
    ex4s-10-f8-2p-s44; optional ex4s-10-f6-eu-s44(-w), ex4s-10-f4-eu-s44(-w).
  - chain1236m: label v1tm025 (Mystic 0.25), blx04 job 445. The same four plan clips, no optional.
  - `-w` clips are the warm-up renders (not timed, not measured unless the spread is needed: rule (i)).
  - Chain files: tt-project/t1236/chain1236{e,m}.{log,state,results,ran,done}; job output in
    /home/smarton/fasth3/data/t1236/out/{v1t,v1tm025}/ (<name>.yuv, .json, .wav, run.log; `done` or `stopped`).
- Arms: eu = one pass, 8 Euler forwards, serving's load switches (H3_SOL_ATTN=0, QKV hifi2, AGMM balanced, FF_UP lofi,
  SDPA lofi), no per-request switch for ErosMax (Mystic: H3_SOL_DENSE_JOB=1 as serving sets for its 8-forward
  start-picture job), no sharpen. 2p = one request: MINIMAX_H3_SAMPLER=lcm, LOWRES_STEPS=8, LOWRES_SCALE=2/3
  (896x512 first pass), REFINE_STEPS=3 (denoise 0.3), LOWRES_UPSCALE=learned; the upscaler
  /home/smarton/fasth3/data/t1106/ref/upscaler.safetensors (sha256 e45171c8...e4e9, 364,309,088 bytes) is read at load,
  so the one-pass clips run in a process that also holds it.
- Risk: `_refine_schedulers()` may refuse v1t (task 1106 ran the one-request two-pass only on v1tm025). The driver
  then writes <name>.error and goes on; say so plainly with the reason and report the Mystic pair.

## Next step
1. When a chain's .done exists: read tt-project/t1236/chain1236e.results and out/v1t/*.json (warnings, step times).
2. `tt-project/harness/bin/fasth3-cpu bash tt-project/t1236/post1236.sh v1t` (export, first.py, dark.py, method.py,
   difference video under the colour video, pair, crops, window Laplacian, cost rows), then look at the videos and
   crops before any number is reported; verdict by RULE-2P.txt; TABLE-2P.txt.
3. One `ttp notify --severity normal "Two-pass: ..."` with C and W once the ErosMax row exists; then
   `ttp obligation receipt o475 "<evidence>"`; result.json with the C, W, D, P, M, X lines in `message`.
