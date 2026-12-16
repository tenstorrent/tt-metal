# Task 1933: task 1841's box folders (state of 12-15 21:42 PST)

Nothing was removed on any box. Both folders stay, results are pulled, the removals are follow-ups.

## yyz2-c21u08: /mnt/raid/smarton/fasth3-t1841 (1.6 G) - kept
- Results: 156 files; 138 were on the project host with equal sha256; 18 small ones (under 1 MB together) pulled to
  /home/smarton/fasth3/data/flash-voice-authors/box-yyz2-c21u08, sha256 equal on both sides.
- Use check 12-15 21:35 PST: no process of any account uses it; no open task names it (task 1895 on this box uses
  task 1792's venv and the lane's weights). 0 files of another owner, 0 mount points.
- Why kept: 13 symlinks point outside the folder (the spec: on any hit do not remove, report it):
  7 model/* -> /mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/* (our lane), 5 snd/work/ecapa-run/* ->
  /mnt/raid/smarton/fasth3-t1735/... (task 1735's folder), venv/bin/python -> /usr/bin/python3.10.
- Ledger 10272: open, ends 12-21 23:48 PST. Freed: 0.
- Next: with the coordinator's word, rm the 13 link names only (no following), re-run check2.sh, remove the folder,
  close 10272.

## yyz2-d26u08: /home/smarton/fasth3-t1841 (39 G) - kept, in use
- In use by task 1895's ex2 seed 46 author render (pid 200114, account smarton, until about 13:00 PST 12-16): it runs
  venv/bin/python and maps files under lane/models; its env file (tt-project/t1895/author/box-yyz2-d26u08.env) also
  names src-flash/repo/src and src-flash.commit. Not used by it: q/flash (26 G), uv-cache (1.2 G), the result folders.
- /home/smarton/fasth3-t1870/weights/* (finished task 1870, ledger 10312) are symlinks into this folder.
- Results: 389 files; 138 on the host already; 251 (240 MB, 238 of them ref-voice-s42/frames) pulled to
  /home/smarton/fasth3/data/flash-voice-authors/box-yyz2-d26u08, sha256 equal on both sides. No pull is needed later.
- 0 files of another owner, 0 mount points; one outside symlink: venv/bin/python -> /usr/bin/python3.10.
- Ledger 10276: renewed by 7 days at 12-15 21:42 PST. Freed: 0.
- Next, after task 1895 is done: use check again (usecheck.sh through stdin: ssh host 'sh -s <folder>' < usecheck.sh),
  then the same link question as on c21u08, remove the folder, close 10276.

## yyz2-d30u08: lost with the box (message id 6290). No connection made; ledger 10208 left as it is.

## Files
- Each box-<alias> folder holds BOX-FILES.sha256 (all result files on the box), PULLED.sha256, ALREADY-ON-HOST.tsv
  and README.txt. Ledger entry on blx04 for the two subfolders: added in this run.
- usecheck.sh, check2.sh, plan.py: the checks and the dedupe by hash. check2.sh reports relative links
  (venv/bin/python3.10 -> python) wrongly as outside; only the 13 above and d26u08's venv/bin/python are real.
- Not copied: weights, venvs, uv caches.
