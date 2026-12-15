# Task 1927 notes (ErosMax fast export sharpen: first-generation check of the rounding kernel; measure only, no_push)

Run 7579, from 18:36 PST 12-14.

- 18:41 PST: `RULE.txt` written before the job (never rewritten).
- Reuse: `tt-project/t1923/box/drive1923.py` (driver, unchanged, T1923_ARMS=a,b), `job1923.sh` with the folder
  changed to t1927 (`box/job1927.sh`), `export1923.py` extended by the kernel variants (`box/export1927.py`).
- Box: yyz2-d30u08, tree `/mnt/raid/smarton/fasth3-d30u08/t1916/tree-03e000630779`, build `build-91b739f8f40b`,
  kernels `t1908/tree-c1386094baad`, caches `cache/jit`, `cache/dit` (job 410's settings; its folder t1923 on the box
  was removed, ledger 10700 closed).
