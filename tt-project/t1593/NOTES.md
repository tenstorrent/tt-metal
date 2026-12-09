# t1593: device lane on yyz2-c21u08 (notes)

Lane folder on the box: /mnt/raid/smarton/fasth3-c21u08 (change ledger entry 8470; never run its undo).
Scripts (this folder): stage1593.sh (blx04 side: small | build | weights | more), box1593.sh (box: venv | check | fetch | sha),
job1593.sh (box: one device job, or `holders`), drive_flash1593.py (byte copy of t1588's driver).

## State read, 00:40 EST 12-09
32 chips on PCI and in /dev/tenstorrent, no process holds a chip, load 3.5 on 64 cores, 508 G RAM free, 32 of 32 1G hugepages
free, /mnt/raid 762 G free, box restarted about 23:45 EST 12-08, c6:00.0 at Gen4 with 0 correctable errors this boot.
Quad: note 1f96c02626d1c449 sent (hand-over time, lock name `ttp lock yyz2-c21u08`, our rules). Quad's answer (relayed by the
coordinator, 00:55 EST): soak stopped 00:38 EST, 32 of 32 chips read 00:40 EST, the box is FastH3's for device jobs, about
390 G in the lane folder is fine, the Gen4-cap boot units (06:00.0, c6:00.0, 81:00.0, 85:00.0) are left alone.

## Set-up (as of 01:30 EST 12-09)
- DONE-small (tree of ltx-rt tip ba296b215de6, driver, cases, frames, lists), DONE-venv.
- DONE-flash: HyperFlow Flash from public Hugging Face with no token, 9 files, sha256 equal to blx04's list (26 G).
- base H3 parts fetched (45 files; models/minimax-h3), sha check NOT yet run: weights1593b ended rc 2 because the regex
  argument broke the ssh command line. Fixed: `box1593.sh sha ... base @base` / `transformer @transformer`.
- Build: blx04's build f1d42f712847 is copied (its ttnn and tt_metal equal the tip's), not compiled on the box; CMake object
  folders left out. Detached job build1593c (run 6023) was at the last folders at 01:30 EST. Then `box1593.sh check` (IMPORT_OK).
- hf ends a whole download with rc 1 ("click.exceptions.Exit: 0"): only the sha256 check judges a fetch.
- The link blx04 -> box is slow (about 1 MB/s); the box -> Hugging Face is fast.

## Next steps, in order
1. `tt-project/t1593/stage1593.sh small` (sends the fixed box script), then on the box
   `bin/box1593.sh sha SHA256SUMS.minimax-h3 models/minimax-h3 base @base` -> DONE-base.
2. After build1593c: `ssh yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/bin/box1593.sh check` -> DONE-check.
3. `stage1593.sh more` detached (transformer from HF, the two adapters from blx04; not needed by the proof clip).
4. Proof, each job detached and at most 570 s: read-only first (`ttp lock --probe yyz2-c21u08`, `ttp occupancy yyz2-c21u08
   --step test`, `job1593.sh holders`, 32 chips), then
   `ttp lock yyz2-c21u08 -- ssh -o BatchMode=yes yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/bin/job1593.sh flash <tag> 570
   flashon-c21 wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44 build.env`; exit 7 = send again with a new tag (cache leaves are built).
5. Twin: blx04 job 343, /home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-ex4s-n243-f6-e-s44.json, tree
   14036f3c9c2f (no blx04 Flash clip of the tip itself; 8 blx04 trees gave the same hashes): latent_sha256 9e4ba95f7a2ecf18...,
   frames_sha256 0b9816e082610250... Bytes differ: stage tree 14036f3c9c2f on the box and render again there, then PSNR and
   the first stage that differs. Seconds rows carry the 1-minute host load; taken again if the load was over 16.
6. READY file in the lane folder (commit, weights list, the command line under the lock), `READY: yyz2-c21u08` note, `ROWS` note,
   `ttp obligation receipt o634`.
