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

## Next

1. Step 3: sha256 of t1870's 169 files against the project-host copies; pull what is missing; if all there,
   remove t1870 and close 10312.
2. Step 4: unlink `venv/bin/python`, structure check again (0 / 0 / 0).
3. Fresh use check, df, `rm -rf --one-file-system /home/smarton/fasth3-t1841`, df.
4. `ttp machines change close 10276` with the freed size.
