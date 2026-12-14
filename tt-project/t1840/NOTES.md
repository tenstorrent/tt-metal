# Task 1840 notes

Run 7190 (started 21:00 PST 2026-12-13). Results: /home/smarton/fasth3/data/flash-skipmax/

## Done
- Step 1: task 1811 kept no exported clips of either arm -> a device job is needed.
- Rule (RULE.txt, written 21:04 PST before any clip): 'same picture' when every frame pair has PSNR >= 40 dB
  (lossless yuv, luma, peak 255) and the look at frames 8, 24, 120, 230 with 2x crops shows no difference.
- Kit (task 1811's kit, folder name changed): local stage /home/smarton/fasth3/data/flash-skipmax/stage/t1840/,
  on the box yyz2-c21u08:/mnt/raid/smarton/fasth3-c21u08/t1840 (setup1840.sh ran: SETUP1840 OK).
  Ledger: ttp machines change #10194 (undo: rm -rf of that folder; expires 2026-12-14 12:00 PST).
- Chain started 21:10 PST: `ttp detach chain1840 ... -- bash tt-project/t1840/chain1840.sh`
  (jobs p0 = cold twin, b0 = cold skip-max, ab = both arms in one lock hold, seeds 42-44, text and first + last).
  Chain log: tt-project/state/runs/7190/chain1840.log ; job logs and rc: /home/smarton/fasth3/data/flash-skipmax/chain/
  retry_when: tt-project/harness/bin/ttp detach --check tt-project/state/runs/7190/chain1840.rc
- Update 21:10 PST (message id 5636): take the lock and run now; if the lock wait passes 10 min, note the holder and
  use yyz2-d30u08 (Flash weights under /mnt/raid/smarton/fasth3-t1793/flash). No wait so far.

## Clips on the box (after the chain)
- twin: $Q/out/t1840p-served/frames/t1840p-served-<token>.yuv (+ .mp4, .json one level up), arm: t1840b-served
- cold jobs' seed-42 clips (t1840p0-served, t1840b0-served) = repeat controls (run-to-run floor)
- tokens: st1s-n243-f4-t-s{42,43,44}-d3 (text), ex4s-n243-f4-e-s{42,43,44}-d3 (first + last)

## Next
1. Write read1840.py + post1840.sh (from tt-project/t1815/read1815.py, post1815.sh): per-frame PSNR/PCC on the yuv
   pairs, flicker both scales (beside Console LightX2V), luma 0/8/24/120, detail 0/8/24, 2x pair + diff video per kind,
   background ratio (tt-project/t990/bgstab.py). On the box: nice 19, CPUs outside 8-31, `ttp lock --cpu yyz2-c21u08`.
2. When chain/ab.rc is 0: run the reads, fetch the small files, look at frames 8/24/120/230.
3. ROWS and PATHS notes; dated row in Table 2 of /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md
   (before-copy in the results dir); 1811's seconds beside (9.83 s -> about 9.34 s; gap to 8.0 s about 1.34 s).
4. Delete the yuvs / the box folder, close ledger #10194; result.json (cells: clips, rule, rows, table; no_push).
