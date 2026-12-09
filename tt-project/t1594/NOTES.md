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
