# t1006 notes (Sol on the full-resolution step after the low-res steps; 10Eros-Max v1.0 Turbo 10 s text, 4 forwards)

- Code: ad35e1f20ba on this branch = opt-in `H3_SOL_COUNT_LOWRES=1` (the full-resolution forward counts the low-res
  forwards as Sol-Attn steps, so it runs sparse). Two new host tests fail on origin/ltx-rt 2a13c065d65, pass on head.
- Premise (step 1): today the full-resolution forward of this cell runs dense (its stage starts the schedule at 0).
  blx04 job 242 (t1001): default clip 5.47 s, steps [0.79, 0.58, 0.58, 1.90]; low-res off: [1.89, 1.78, 1.78, 1.24]
  (4th forward sparse 1.24 s against 1.78 s dense). Expected saving about 0.54 s a clip.
- Device A/B (step 3): kit in tt-project/t1006/ (root commit c66ebbb7839). Launched 2026-11-28 19:30 PST:
  `ttp detach chain1006ab --idle-ok "waits on the blx04 broker" -- bash tt-project/t1006/chain1006.sh ad35e1f20ba ab`
  Arms as blocks: def (switches unset), sol (H3_SOL_COUNT_LOWRES=1), full (MINIMAX_H3_LOWRES_STEPS=0), seeds 0-4 of
  cases-cam.json. Output: /home/smarton/fasth3/data/t1006/out/ad35e1f20ba5-ab/ (results.jsonl, setup.jsonl,
  <arm>_s<seed>.mp4). Chain results: tt-project/t1006/chain1006ab.results, end marker chain1006ab.done.
  Ledger entry blx04 #6619 for the data folder.
- Next: step 4 verdict on the 5 seed pairs (fasth3-score, sheet under /home/smarton/fasth3/private/t1006-sol-fullres/,
  t990/bgstab.py through fasth3-cpu, audio by its own quality). If it holds: step 5 (default for the one cell, off
  switch H3_SOL_COUNT_LOWRES=0, checks, ponytail, `chain1006.sh <land sha> land`, ttp push --detach from a -land branch).
