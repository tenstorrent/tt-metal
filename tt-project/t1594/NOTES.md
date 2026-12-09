# t1594: FastH3 device lane on yyz2-d26u08 (host bh-glx-803-d26u08)

Lane folder on the box: `/home/smarton/fasth3-d26u08` (the box has no /mnt/raid; root disk, cap near 270 G).
READY marker (not written yet): `/home/smarton/fasth3-d26u08/READY`.
Lock for every device command: `ttp lock yyz2-d26u08 -- <cmd>` (shared with Quad; Quad note 492f901c49c11f4c).
Machine ledger: #8475 (lane folder, undo `rm -rf /home/smarton/fasth3-d26u08`).
Scripts: commit 75ed4db4370b (box1594.sh, job1594.sh, stage1594.sh, chain1594.sh, drive_flash1594.py).

## Done (00:56 EST 12-09, run 6024)
- State read, `FIRST:` note. Chip reads (read only, nothing opened): 31 at 00:42 EST (08:00.0 and
  /dev/tenstorrent/7 absent during Quad's tray-test reset stage), 32 at 00:47 EST (the note to Quad also names 00:58 EST: wrong, no such read).
- Small stage sent (`SMALL_OK 14 files`, DONE-small).
- Box set-up running detached on the box: `box1594.sh all`
  (log `/home/smarton/fasth3-d26u08/detach/box1594.log`, rc `.../detach/box1594.rc`).
  At 00:55 EST: VENV_OK (torch 2.11.0+cpu), SRC_OK ba296b215de6 (863 M), Flash 26 G fetched from
  Hugging Face, `SHA_OK flash: 9 files equal blx04's list`; build running (build.log), base fetch running.
- Adapters copy from blx04 running detached here: `adapters1594` (rc in run 6024's folder).
- Chain started detached here: `chain1594` (rc `tt-project/state/runs/6024/chain1594.rc`, data in
  `/home/smarton/fasth3/data/t1594/`): waits for the 7 markers, chip count under the lock, up to 14
  cache-build jobs (label flashon-d26b), up to 3 proof jobs (label flashon-d26), then `ROWS.txt`.

## Next step
1. Markers on the box: `ssh yyz2-d26u08 ls /home/smarton/fasth3-d26u08 | grep DONE`.
   A failed build: `tail /home/smarton/fasth3-d26u08/tmp/build.log`; fallback is blx04's build
   `/home/smarton/fasth3/data/builds/f1d42f712847` by rsync (then B != W in box1594.sh and job1594.sh).
   Once DONE-build and DONE-venv exist, `box1594.sh check` may be run by hand (CPU only) so the chain
   need not wait for the transformer fetch.
2. Chain end: read `/home/smarton/fasth3/data/t1594/ROWS.txt` (BYTES_EQUAL or BYTES_DIFFER against the
   blx04 twin `/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-ex4s-n243-f6-e-s44.json`,
   blx04 job 343, tree 14036f3c9c2f; `call_s` beside blx04's, with the LOAD lines; retake at load > 16).
   Differ: PSNR and first stage that differs (noise, latent, frames, audio). Post `ROWS`.
   `CPU_ONLY` in ROWS.txt (chips under 32): no device job, one note to Quad with the read, `ROWS` says CPU only.
3. Write `/home/smarton/fasth3-d26u08/READY` (commit, weights table, command line
   `ttp lock yyz2-d26u08 -- ssh -o BatchMode=yes yyz2-d26u08 /home/smarton/fasth3-d26u08/bin/job1594.sh flash <tag> <budget 150..570> <label> <plan> [tasks file]`),
   post `READY: yyz2-d26u08` with the lane folder and the marker's full path, then
   `ttp obligation receipt o634 "<evidence>"`.

## State at 01:03 EST 12-09 (run 6024, after its 3rd compaction)

- Box: `DONE-small DONE-venv DONE-src DONE-flash DONE-base`; Flash 9 files and base H3 45 files equal blx04's sha256 lists;
  transformer fetch (62 G) running; build at [1301/1687]; 377 G free; box load 39 while the build runs.
- Detached jobs of this run (folder `tt-project/state/runs/6024`):
  - `box1594` on the box (`box1594.sh all`): rc `/home/smarton/fasth3-d26u08/detach/box1594.rc`, log beside it.
  - `adapters1594` (blx04 → box rsync of the two adapters, then sha): `adapters1594.rc`.
  - `chain1594c` (the chain; `chain1594` and `chain1594b` were my own earlier starts, stopped by me for script edits):
    waits for the set-up markers, reads the chip count under the lock, builds the Flash cache leaves (jobs b*, label
    `flashon-d26b`), renders the proof clip (jobs p*, label `flashon-d26`), writes `/home/smarton/fasth3/data/t1594/ROWS.txt`
    (rows, BYTES_EQUAL or BYTES_DIFFER, LOAD lines, PSNR_FRAMES over the lossless frames when bytes differ), ends `CHAIN_DONE`.
- Lane scripts since the first notes: `job1594.sh` takes `T1594_TREE=tree-<12 hex>` from its tasks/ file (another commit's
  Python tree on the tip's build); `stage1594.sh tree <commit>` sends such a tree (refused when ttnn or tt_metal differ from
  the tip), `stage1594.sh task <file>` sends a job's KEY=VALUE file into tasks/.
- Twin: blx04 job 343's clip `/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-ex4s-n243-f6-e-s44.json`, tree
  14036f3c9c2f (two commits before the tip; no blx04 Flash clip of the tip itself is on record). Its call_s 42.66 s is a
  first-of-kind clip under blx04 load 62: compare the forwards (about 2.22 s each on blx04), and say so.
- Chip reads so far: 31 at 00:42 EST (one PCI function absent while Quad's tray test reset), 32 at 00:47 EST. The note to
  Quad (492f901c49c11f4c) wrongly says "00:47 and 00:58 EST": say so in the hand-off, send no second note.

Next step, in order:
1. `ttp detach --check tt-project/state/runs/6024/chain1594c.rc` (and the box job's rc: not 0 means a failed build or
   fetch: read `$T/tmp/build.log`, `$T/detach/box1594.log`; fallback for a failed build: rsync blx04's build
   `/home/smarton/fasth3/data/builds/f1d42f712847`, whose ttnn and tt_metal equal the tip's).
2. Read `ROWS.txt`; post `ttp note "ROWS: ..."` (bytes, PSNR, first stage that differs by `equal_to_twin`, warm seconds and
   forwards beside blx04's, the box's load; take the row again when the load was over 16). `CPU_ONLY`: one note to Quad.
3. Write `/home/smarton/fasth3-d26u08/READY` and `tt-project/t1594/READY` (same text), post `READY: yyz2-d26u08` naming the
   lane folder and the marker's full path, then `ttp obligation receipt o634 "<evidence>"`.
