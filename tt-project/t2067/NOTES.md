# Task 2067: yyz2-c31u02 clean-up of finished tasks' FastH3 folders under /mnt/raid/smarton

Times are PST, 2026-12-17. Run folder: tt-project/state/runs/8429 (lists and hashes in its `inv/`).

## State at 10:55 PST
- df before (10:46 PST): /mnt/raid 880G, 577G used, 303G free (bytes free 325099368448).
- Kept, in use: fasth3-checks, fasth3-score, fasth3-t1735.
- 18 candidate folders, every task `done`; only queued task 1556 names any of them (it is the later full undo).
  All entries owned by smarton; one mount (/mnt/raid itself); no process of any account names a candidate
  folder in its arguments and none of ours has its cwd there (cwd and open files of other accounts cannot be
  read without root). Hard links exist only between venv and uv-cache inside t1659 and t1895 (and 7 inside t1895).
- Reproducible content (no copy needed): model weight fetches (t1659 dl-minimax-h3 + lx, t1917 dl-minimax-h3 +
  dl-lx, t1792 lane/models, t1895 parts/minimax-h3 and w/fl2va_bf16), venv, uv-cache, hf-home.
- Result files to match: 4,634 files, 82.6 GB; sha256 on the box done (`inv/sha-box.txt`).
- Nothing removed, copied or closed yet.

## Next step
Match `inv/sha-box.txt` against project-host copies (size index `inv/host-index.tsv`, then sha256 through
fasth3-cpu), copy what has no copy (box to project host, under 20 GB a folder), then remove and close entries.
