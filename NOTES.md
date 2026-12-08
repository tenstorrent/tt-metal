# Task 1510 notes
Base 59c3debd2a7d (ltx-rt + Flash floor rung 113664). Step 1 = settings-only Q-chunk A/B; no code edit yet.
- Arms are one blx04 job each (600 s cap, 1 warm + 3 timed per job): chain1510.sh (tt-project/t1510/), labels flashq<Q>_<10|15>,
  hook = T1510_Q in drive_flash1510.py (overrides MiniMaxH3Attention.measured_sdpa_chunk_sizes at 9728 / 14208, k=512; Q=256 = today).
- Tree copy: /home/smarton/fasth3/data/t1510/tree-59c3debd2a7d; results under data/t1510/out/<label>/; summary RESULT1.txt.
- Chunk arithmetic: 10 s (9728 rows/dev) q=96 only reaches 1.008x (13 chunks of 14*102/110); 15 s (14208) q=128/160/192 give 1.062x, q=96 1.009x.
- True tile-row split (step 3) needs the compute kernel's compile-time Sq_chunk_t to vary per core: kernel change, not factory-only.
Next: after 06:25 PST 12-08: device-lint, submit chain via `ttp detach chain1510 --idle-ok ...`, then read step_t per forward + frames_sha256.
