# Task #1182: ErosMax low-step file, text scene forward 1: ComfyUI on the device's text rows (CPU only)

Order o423 (message id 2377, item 1). No device job, no code change under models/, no push.

## State (run 4316, 2026-12-02 17:25 PST)

- Step 0 done: inputs present, 496 G memory available, no other fp32 CPU reference run of ours in the process list.
- Step 1 running, detached: `chain1182` (pid 954683), started 17:20 PST.
  log `/home/smarton/fasth3/tt-metal/tt-project/state/runs/4316/chain1182.log`, rc file beside it (`chain1182.rc`).
  It runs `run1182cpu.sh` (ComfyUI forward 1 with the device's 270 text rows put in at the entry of block 1, rows
  after each block kept in `/home/smarton/fasth3/data/t1182/comfy/`, about 6.9 G), then `cmp1182.py` and
  `feat1182.py`, tables in `/home/smarton/fasth3/data/t1182/out/`. Task #1176's same run took 1941 s; the host is
  loaded (load average about 32), so 35 to 60 minutes.
- Pre-check (before the run): the device's entry rows against ComfyUI's kept `in.npy` repeat task #1176's gate:
  text PCC 0.99928796 (rel err 0.03773), audio 0.99999276 (0.00478), video 0.99999292 (0.00466).
- Ledger: entry 7040 on blx04 for `/home/smarton/fasth3/data/t1182` (mine), entry 7026 for
  `/home/smarton/fasth3/data/t1176` (task #1176's, this task closes it in step 4).

## What the result means

- (a) `done.json` of `/home/smarton/fasth3/data/t1182/comfy/`: `row.clean_audio`, `row.clean_video` = this run's
  clean estimates against ComfyUI's saved x0-0. The device's forward 1 against ComfyUI was audio 0.95771, video
  0.99403 (task #1176). Audio near 0.96 here: the device's text rows alone make the gap (our text encode). Audio near
  0.9999: the text rows are not it, the gap comes from the device's 50 blocks.
- (b) `out/blocks-devtext.txt` (gate, then every block) and `out/blocks-devtext-features.txt` (per feature): the
  device's rows against this run's rows, equal text rows at entry. First block under 0.9999, 0.999, 0.99.
  With unequal text rows (task #1176): audio 31 / 33 / 38, video 1 / 26 / 33; per feature both at block 1.

## Next steps (the wake)

1. `ttp detach --check .../runs/4316/chain1182.rc`; read the log's tail (`CHAIN1182 ended rc N`; rc 5 = gate missed,
   then report and end; rc 75 = memory under 140 G, retry in 20 min, at most 3 times).
2. Copy `out/blocks-devtext*.txt(.json)` into this folder; read (a) and (b).
3. Write sections headed "CHECKED BY TASK #1182" into `/home/smarton/fasth3/private/turbo-sampler/DIFF.txt`,
   `CELLS.txt` (cell 4) and `TABLE.txt` (earlier bytes unchanged; check with `cmp -n <old size>` against a copy);
   copy the two tables into `/home/smarton/fasth3/private/turbo-sampler/reference/` as `blocks-f1-c4-devtext*.txt`.
4. Cleanup: `ls` each, grep that no open task's script or link names them, then
   `rm -rf /home/smarton/fasth3/data/t1176` and `rm -rf /home/smarton/fasth3/data/t1182`;
   `ttp machines change close 7026`, `ttp machines change close 7040`.
   Never touch `/home/smarton/fasth3/data/t1125/ref/text-c4/`.
5. `tp-commit` this folder's files; `tp-commit --check`; result.json with `message` (the answer for the user's chat),
   `cells` f1-comfy-on-device-text and f1-blocks-equal-text, `no_push`.
