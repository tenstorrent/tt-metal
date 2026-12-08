# Task 1510 notes
Base 59c3debd2a7d (ltx-rt + Flash floor rung 113664). Step 1 = settings-only Q-chunk A/B; no code edit yet.
- Arms are one blx04 job each (600 s cap, 1 warm + 3 timed per job): chain1510.sh (tt-project/t1510/), labels flashq<Q>_<10|15>,
  hook = T1510_Q in drive_flash1510.py (overrides MiniMaxH3Attention.measured_sdpa_chunk_sizes at 9728 / 14208, k=512; Q=256 = today).
- Tree copy: /home/smarton/fasth3/data/t1510/tree-59c3debd2a7d; results under data/t1510/out/<label>/; summary RESULT1.txt.
- Chunk arithmetic: 10 s (9728 rows/dev) q=96 only reaches 1.008x (13 chunks of 14*102/110); 15 s (14208) q=128/160/192 give 1.062x, q=96 1.009x.
- True tile-row split (step 3) needs the compute kernel's compile-time Sq_chunk_t to vary per core: kernel change, not factory-only.
Next: after 06:25 PST 12-08: device-lint, submit chain via `ttp detach chain1510 --idle-ok ...`, then read step_t per forward + frames_sha256.
## 12-08 06:57 PST (run 5650)
- Job 126 (b10.1, flashq256_10) was cancelled in the queue at 06:41 PST by the coordinator (users-first gap, message id 4126): the chain
  logged it as no try, waited out the hold (8 refused submits, rc 75) and resubmitted the arm itself as job 135 (b10.2) at 06:53 PST.
- Wait: tt-project/t1510/chain1510-probe.sh (DONE line in RESULT1.txt, or the driver gone -> relaunch with launch.sh; the chain adopts its state file).
- Reading wake: per pair check both arms' job times lie in the same hour (rule of the 06:42 PST update); a 15 s arm that gains
  >= 0.1 s a clip but ran over an hour from flashq256_15 gets a baseline job beside it before it counts.
  Then step_t per forward + clip seconds via fasth3_ab.py table, frames_sha256 per seed across arms, stop check, step 3 decision.
## 12-08 10:45 EST (run 5670): step 1 rows, chain b, quality rule
Rows (blx04, Flash dense, first+last 1344x768, 6 forwards, seeds 44/42/43, warm clip dropped; `python3 scratch/read1510.py <label>...`):
| arm | job | UTC 12-08 | s a forward | denoise s | call s | bytes vs q256 |
| flashq256_10 | 135 | 15:01 | 2.2233 | 13.450 | 15.228 | base |
| flashq96_10 | 139 | 15:11 | 2.9214 | 17.632 | 19.405 | differ; 4.2 s a clip slower |
| flashq256_15 | 142 | 15:18 | 4.4161 | 26.615 | 29.088 | base |
| flashq192_15 | 145 | 15:30 | 4.3585 | 26.263 | 28.826 | differ; 0.35 s denoise / 0.26 s call faster |
- Job 126 = first flashq256_10 submit, cancelled in queue by coordinator (no try). Job 150 (flashq96_15) cancelled in queue by me.
- Max tile rows on busiest core: 10 s q256 40 (ideal 38.7); only q96 is more even (39) and it loses -> 10 s has nothing in settings.
  15 s q256 64, q192/q320/q384/q160/q128 60, q96 57 (ideal 56.5). q96/q160/q128 at 15 s dropped as dominated (more K/V passes).
- Chain a stopped (`ttp detach --stop chain1510`). Chain b = tt-project/t1510/chain1510b.sh, detached as `chain1510b` in run 5670:
  b15b (flashq256b_15, job 151) then q320k384_15 (flashq320k384_15); writes data/t1510/RESULT2.txt ending `CHAIN1510B DONE`.
  Labels: flashq<Q>[k<K>][letter]_<len> (run1510.sh), hook T1510_Q="len:q[:k],..." (drive_flash1510.py).
- Step 3 (bit-equal even split in the factory alone): not buildable. Sq_chunk_t is compile-time in compute/reader/writer kernels, no
  per-chunk valid-row arg; output bits depend on chunk boundaries (first 2 tile rows of each Q chunk take the split-drain V matmul,
  compute_streaming.hpp ~1288-1350 vs ~1473-1530). Bit-equal needs whole 256-token chunks = today's split. Kernel change = sibling's area.
- Landing state: Flash is on origin/ltx-rt (74111facfc6f at 10:40 EST) but the floor rung (59c3debd2a7d, task 1488) is NOT; a 14208
  entry only matters with the floor -> landing waits on task 1488's landing.
- Quality rule for a byte-changing setting (same as 1488): /home/smarton/fasth3/private/flash/RULE.txt lines 26-46 +
  RULE-port-add-1488.txt 23-40 + RULE-port-add2-1488.txt 20-29. Tool: tt-project/t1488/qual1488.sh (hard-wired to data/t1488/out, copy
  and repoint to data/t1510/out), background row worktrees/t1488/scratch/bgkept15.sh (bgkept.py), each through fasth3-cpu.
Next: when RESULT2.txt has `CHAIN1510B DONE`: `python3 scratch/read1510.py flashq256_15 flashq256b_15 flashq192_15 flashq320k384_15`;
  same-hour check; pick the 15 s pair (q192 +0.35 s so far vs (320,384)); write RULE-1510 before reading clips; qual rows winner vs
  flashq256(b)_15; then table entry 14208 + off switch + CPU test, checks, review, land after 1488's floor is on ltx-rt.
