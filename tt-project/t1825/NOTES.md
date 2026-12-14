# Task 1825: CPU fold check (LightX2V v1.3, device-style fold, 107 frames, seed 44)

Run 7164, 19:57 PST 12-13. Luma lines are read on raw clips; the serving host corrects them for users.

- Host: yyz2-c21u08 (c). Out: (a) no free host, exabox (b) no idle node in bh_wan_machines (all allocated/drained/down at 19:50).
- Folder /mnt/raid/smarton/fasth3-t1825fold (ledger #10170, ends 2026-12-20). Job `fold1825` (detach, pid file in detach/):
  `tt-project/t1825/jobfold1825.sh` (task 1770's job, CPUs 8-31, 24 threads, nice 19, H3 parts and the v1.3 adapter read in
  place from /mnt/raid/smarton/fasth3-c21u08/models, sha256 checked against the lists, waits for task 1792's queue
  (`fasth3-t1792/detach/queue.rc`), other renders and 240 GB of memory).
- Expected: start about 07:00 PST 12-14, render about 3 h, rows about 10:30 PST 12-14.
- Next: when `ttp detach --check ... fold1825.rc` passes: `bash tt-project/t1825/readfold1825.sh` (fetches to
  /home/smarton/fasth3/data/fold-check/read, encodes, B1 rows, verdict by tt-project/t1740/RULE.txt, unchanged). Then notes
  `ROWS fold check: ...`, `ttp note --to sulphur` (<=1000 chars, ends [Authored by AI]), result.json message, close ledger #10170
  after fetching, `tp-commit --check`.
- fp32 arm on record: /home/smarton/fasth3/data/t1740/lx107/dark96-ref.txt (same decode pipeline).

Run 7172, 20:12 PST 12-13 (coordinator update 19:58, owner msg 5601): moved to yyz2-d35u02. Job fold1825 stopped on c21u08 (render had not started);
its folder there removed, ledger #10170 closed. New folder /mnt/raid/smarton/fasth3-t1825fold on d35u02 (ledger #10175, ends 2026-12-20).
jobfold1825.sh/gofold1825.sh edited: host d35u02, models read in place from /mnt/raid/smarton/fasth3-d35u02/models (sha256 checked against lists),
no wait for task 1792's queue (its render runs beside on CPUs 32-55), memory wait kept (NEED_GB 240). Venv built 20:10, adapter hash ok; parts hash (73 GB) running.
Render 24 threads, nice 19, CPUs 8-31, about 3 h: rows about 00:30 PST 12-14, latest 02:00. Job log /mnt/raid/smarton/fasth3-t1825fold/job.log, state file `state`.
Next: when `ttp detach --check --host yyz2-d35u02 ...fold1825.rc` passes: readfold1825.sh must be edited for host d35u02 (it fetches from c21u08: check its H line), then
ROWS note, `ttp note --to sulphur`, result.json message, close #10175 after fetching, tp-commit --check.
