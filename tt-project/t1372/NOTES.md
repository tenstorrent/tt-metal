# Task 1372 notes (times PST, 2026-12-05)

Goal: an arm that keeps the background on hedgehog ex4 start-picture clips (10 s, 1344x768, seeds 42/43/44) for
(A) Mystic and (B) ErosMax 4 steps; renders, measures, pairs, an answer; no code change, no push.

## State
- 15:06 FIRST: note posted (leads hold except one: tree f08d45a1ebf1 refuses the two-pass recipe for HyperFlow,
  a file with step endpoints: `_refine_schedulers` and the LCM step both raise). Cell mystic-hf8-two-pass goes in
  `cells_unrunnable`; its refusal is recorded on device by clip `ex4s-10-f8-2p-s44` of chain hf (a `.error` file).
  No low-res-only substitute (order o497: no low-res first steps without a refine).
- Step 0 done: note to sulphur a66af44abfed37c6.
- Ledger: blx04 change #7453 (data /home/smarton/fasth3/data/t1372, results /home/smarton/fasth3/private/bg-kept/t1372).
- prep1372.sh ran (tree, caches, cases, frames; out/v1t seeded with task 1361's 6 reference clips).
- hybrid1372.sh (CPU, detached as hyb1372 in run 4942) builds /home/smarton/fasth3/data/t1372/h3-layout/v1nm025;
  done marker SOURCE.json.
- drive_t1372.py: copy of task 1361's driver + adapter labels v1nm025hf / v1nm025lx (Turbo pipeline, own leaf).
  Sent dense (H3_SOL_DENSE_JOB=1) like the served Mystic start-picture request; load switches as served.
- all1372.sh runs the chains b (v1t), lx, hf in that order; T1372_CAP=10.

## Arms (clip tokens)
- B, label v1t: f4-2m = 4 small Euler + 3 full LCM (erosmax4-euler-small); f4-2e = Euler both (erosmax4-euler-both);
  f6-2p = 6 small + 3 full LCM (erosmax4-6-small). References on disk (task 1361): f4-2p (served), f4-eu (one pass).
- A, label v1nm025lx: f4-eu (mystic-lx4), f4-2p = 4 small + 3 full LCM (mystic-lx4-two-pass); optional f4-2m.
- A, label v1nm025hf: f8-eu (mystic-hf8); f8-2p-s44 = the refusal record.
- Served Mystic control: /home/smarton/fasth3/data/t1361/out/v1tm025/v1tm025-ex4s-10-f8-2p-s4[234].*

## Next
1. When chains end: post step (export, kept quarters, sheets, fur head + chest windows, flicker, head, luma, seconds),
   tables per the 14:59 update, pairs into /home/smarton/fasth3/private/bg-kept/t1372/, verdict by RULE-BG part 5 and
   (Mystic) RULE-MYSTIC-ADD-1 + the 14.10 s line.
2. ROWS note, answer, result.json (message = the full answer), obligation o497 receipt.
