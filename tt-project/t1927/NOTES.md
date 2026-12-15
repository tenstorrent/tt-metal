# Task 1927 notes (ErosMax fast export sharpen: first-generation check of the rounding kernel; measure only, no_push)

Run 7579, from 18:36 PST 12-14.

- 18:41 PST: `RULE.txt` written before the job (never rewritten).
- Reuse: `tt-project/t1923/box/drive1923.py` (driver, unchanged, T1923_ARMS=a,b), `job1923.sh` with the folder
  changed to t1927 (`box/job1927.sh`), `export1923.py` extended by the kernel variants (`box/export1927.py`).
- Box: yyz2-d30u08, tree `/mnt/raid/smarton/fasth3-d30u08/t1916/tree-03e000630779`, build `build-91b739f8f40b`,
  kernels `t1908/tree-c1386094baad`, caches `cache/jit`, `cache/dit` (job 410's settings; its folder t1923 on the box
  was removed, ledger 10700 closed).

## 18:50 PST 12-14: before the job
- Box check 18:44 PST (one read-only ssh): tree t1916/tree-03e000630779, build-91b739f8f40b, kernel path
  t1908/tree-c1386094baad, cache/jit, cache/dit, t1912/in, models: all there (job 410's). t1923's box folder is
  gone, so the driver is staged again, unchanged, to /mnt/raid/smarton/fasth3-d30u08/t1927/bin.
- box/job1927.sh = job1923.sh with Q=t1927 and default arms a,b (sed; nothing else changed). Driver: t1923's
  drive1923.py unchanged (test id test_t1923, env T1923_*).
- box/export1927.py: export1923.py's hqdn3d + x264 line; variants u00 (none), u25 (unsharp 0.25), k25, k15, k10
  (ffmpeg convolution through PyAV, the same string serving would give ffmpeg). Kernel of amount num/den:
  off-centre -num x B, centre 256 (den + num) - 36 num, rdiv 1/(256 den), B = (1 4 6 4 1) x (1 4 6 4 1):
  k25 centre 1244 rdiv 1/1024; k15 weights -3B centre 5780 rdiv 1/5120; k10 centre 2780 rdiv 1/2560.
  Prints T1927 KCHECK (frame 100 of the first clip: each kernel against exact rounding, u25 minus k25 shares,
  fitted strength, chroma changed).
- box/export1927.sh: runs it per clip at nice 19 on the box, waits for a gap between broker jobs.
- Job 410 kept no noise hash (the driver records the frames hash only): same noise is shown by the frames hash of
  each clip against job 410's rows (/home/smarton/fasth3/data/t1923/job/rows.jsonl): a-42 2b95fd6e88b0892c,
  b-42 cef29a1c36ded426, a-43 2a02fc31d753a30e, b-43 a18b559b2bc9c368, a-44 c61d96a189b42f36, b-44 bf3d726defdc2f7e.
- Next: stage, ledger entry, send (send.sh run yyz2-d30u08 1927 main 570, QUIET=1, under ttp detach t1927-j1).
