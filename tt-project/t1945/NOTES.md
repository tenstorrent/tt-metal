# Task 1945: remove task 1841's folder on yyz2-d26u08

Run 8135, started 15:00 PST 12-16. No code branch (no_push).

## State 15:10 PST (nothing removed yet)

- 15:00 PST `ttp lock --probe yyz2-d26u08`: free. `ttp occupancy yyz2-d26u08 --step test`: free.
- df of / (home file system) before: 879G size, 480G used, 355G available, 58%.
- Use check 15:02 PST (`use1945.sh`, via stdin, reads cwd, exe, command line, open files, maps; no environment):
  `/home/smarton/fasth3-t1841: use=0` (1172 processes, 62 fully readable: account smarton's; of the
  other accounts only the command lines are readable without sudo, the same limit task 1933 had);
  `/home/smarton/fasth3-t1870: use=0`. Task 1895's render pid 200114 is gone.
- Task 1895 is done (run 8078, 13:35 PST 12-16): its newest notes say nothing of it runs; they no longer name
  the folder as in use. Its two follow-ups (24247 scoring, 24248 folder removal) render nothing on the box.
- Structure check 15:03 PST (`struct1945.sh`, find -xdev, no following of links):
  - t1841: owner smarton; 48068 files, 4852 dirs, 72 symlinks; 0 not owned by smarton; 0 mount points;
    the only symlink that points outside is `venv/bin/python -> /usr/bin/python3.10`. About 39 G
    (q 26.6 G, lane 10.5 G, uv-cache 1.1 G, ref-voice-s42 0.8 G).
  - t1870: owner smarton; 169 files, 40 dirs, 18 symlinks; 0 not owned; 0 mount points; 15 symlinks into
    t1841 (8 `weights/*`, 7 `model/*`). About 480 M.
- Found, not in the spec: `/mnt/raid/smarton/fasth3-t1895/model/{audio_vae,processor,model_index.json,
  scheduler,audio_scheduler,vae,tokenizer}` (task 1895's kept folder, ledger 10481) are 7 symlinks into
  `/home/smarton/fasth3-t1841/lane/models/minimax-h3/`. They go dead with the removal. They are inputs
  (public MiniMax-H3 parts), not evidence; task 1895's `author/box-yyz2-d26u08.env` also names the venv and
  src-flash of t1841. A new author render on this box would need them fetched and built again.

## Done 15:12 PST 12-16

- Task 1870's folder: 126 of its 169 files were already on the project host by sha256; the other 43 (99 MB: logs,
  markers, scripts, 8 decode-split frames `dsplit/out/v6/auth-f*-{rgb,vae}.npy`, `rows-flv.txt`) pulled with
  `ttp copy rsync` to `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/box-yyz2-d26u08-t1870` (blx04 ledger 11213,
  ends 01-14); second compare: 169 of 169 on the host (`match1945.py`; `BOX-FILES.sha256` and `WHERE-ON-HOST.json`
  in that folder).
- 15:11 PST `/home/smarton/fasth3-t1870` removed with `rm1945.sh go` (its 15 links into t1841 unlinked first;
  check: 0 not owned, 0 mounts, 0 outside links, use=0). 475 MiB freed. Ledger 10312 closed.
- 15:12 PST `/home/smarton/fasth3-t1841` removed with `rm1945.sh go` (`venv/bin/python` unlinked first; check:
  48068 files, 0 not owned by smarton, 0 mounts, 0 outside links, use=0 of 1190 processes). rm rc 0, folder gone.
  df of / before: 879G size, 480G used, 355G free, 58% (514,461,106,176 bytes used); after: 441G used, 394G free,
  53% (473,203,433,472 bytes). Freed 41,257,672,704 bytes = 38.4 GiB. Ledger 10276 closed.
- Logs: `tmp/rm-t1870.log`, `tmp/rm-t1841.log`, `tmp/t1870-box.sha256`.
- Left dead by the removal: the 7 `model/*` links in `/mnt/raid/smarton/fasth3-t1895` (ledger 10481, follow-up
  24248 removes that folder; `rm -rf` needs nothing from them). Task 1895's `author/box-yyz2-d26u08.env` names a
  venv, source and model parts that no longer exist on this box.
- Limit of the use check: without sudo, cwd, exe, open files and maps are readable only for account smarton's
  processes; of every other account only the command lines were read (none names either folder).
