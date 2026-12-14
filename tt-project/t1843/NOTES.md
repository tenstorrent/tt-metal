# t1843: Flash port against the authors' code (drift per block, bf16 control)

Times are PST. No push: measurement and diagnosis only.

## State at 22:50 PST 12-13 (end of run 7196)

Done:
- Staged on yyz2-d30u08 under `/mnt/raid/smarton/fasth3-t1843` (ledger entry 10202, ends 12-16 21:20 PST,
  undo `ssh yyz2-d30u08 rm -rf /mnt/raid/smarton/fasth3-t1843`): the rig of task 1792, my scripts in
  `bin1843/`, the authors' fp32 states of task 1792 in `ref-text-s42-fp32/` (hashes equal to
  `/home/smarton/fasth3/data/flash-drift/ref-text-s42/SHA256SUMS.c21u08`).
- `setup.rc` 0 at 22:44 PST: weight hashes pass (21 + 9 files), venv built.
- Both CPU runs started 22:44 PST by `bin1843/chain1843.sh` (log `chain.log`), nice 19, no `--cpu` lock
  (task 1831's chain held the box lock exclusively since 22:26 PST; update 21:20 PST allows it):
  - bf16 control: `ref-text-s42-bf16/`, CPUs 8-31, log `bf16.log`, rc `bf16.rc`, 6 steps, block outputs of
    forwards 1-2 in `blocks-f1/`, `blocks-f2/`. When it ends the chain runs `cmpref1843.py` into `cmp-bf16.log`.
  - fp32 per-block run: `blk-text-s42-fp32/`, CPUs 32-55, log `blocks.log`, rc `blocks.rc`, ends after forward 2
    (`BLK-DONE`).
  - An empty file `stop` in the folder pauses a run between forwards (exit 75); finished forwards are kept as
    `forwardNN.pt` and replayed on a restart.
- Which tensors are bf16 in the control (the run's own `dtypes` line, first parameter of each part):
  bf16 = `transformer_blocks`, `context_embedder`, `token_refiner`, `norm_out`;
  fp32 = `proj_in`, `proj_out`, `audio_proj_in`, `audio_proj_out`, `time_embedder`, `endpoint_time_embedder`;
  the loop's latents, the scheduler and the VAEs fp32. The attention score matrix is 112 GB against 223 GB in
  fp32, so the attention runs in bf16. Check `v` dtype in `forward00.pt` once it exists.

Late: setup first stopped at 21:22 PST (rc 3) on my own manifest check: my copy left out `__pycache__`, the
manifest lists 8 `.pyc` files. I did not look for 80 minutes (the session sat in one subagent call). Fixed
(`grep -v __pycache__` in the check), relaunched 22:43 PST. Corrected due times posted: bf16 first signal
about 23:55 PST, per-block compare about 00:45 PST (latest 01:00 PST).

## Next steps

Start with step 3 (the device job) at once: it needs nothing from the CPU runs (forward 1 starts from the
staged noise, forward 2 from `ref-text-s42-fp32/forward01.pt`). Steps 1-2 as soon as their files exist
(forward 2 of both CPU runs about 23:50 PST to 00:05 PST).

1. On the box, after bf16 `forward01.pt` exists:
   `cd /mnt/raid/smarton/fasth3-t1843 && nice -n 19 venv/bin/python -I bin1843/cmpref1843.py ref-text-s42-fp32 ref-text-s42-bf16`
   (it prints what exists). Note `ROWS flash authors bf16 vs fp32: f1..fk velocity PCC <...> | latent PCC <...>`.
2. Check the fp32 block run: its `forward00.pt`/`forward01.pt` against `ref-text-s42-fp32/` (should be equal or
   PCC 1.0: same code, same noise). Then the yardstick per block:
   `venv/bin/python -I bin1843/cmpblk1843.py blk-text-s42-fp32/blocks-f1 ref-text-s42-bf16/blocks-f1` (and f2).
3. Device job (ours, per block). Before the first submit, in `devjob1843.sh`:
   - the broker command must end 0 for every stop code of its own, 6 too (now only 7 and 75 map to 0); the
     true code stays in `dev-blocks/job.rc`. The broker resets the mesh and holds the box about 4 min after a
     job that does not end 0 (update 22:10 PST).
   - the holder check reads only the head of each command line (pattern: project-root commit 2332a72cf86b).
   - `drive1843.py` and `devjob1843.sh` were written by a subagent and tested only on a host-only fake: read
     the first job's log closely.
   Then `ttp occupancy yyz2-d30u08 --step test`, `bin/fasth3-warm-cover yyz2-d30u08`, and submit through
   tt-buddy's broker only (no direct job, no private lock):
   `ssh yyz2-d30u08 "cd /mnt/raid/smarton/fasth3-t1843 && tt-device-mcp run-bg -w /mnt/raid/smarton/fasth3-t1843 -e <job.env> -t 600 --preemptable 'bash /mnt/raid/smarton/fasth3-t1843/bin1843/devjob1843.sh both'"`
   job.env: `TT_METAL_HOME=/mnt/raid/smarton/fasth3-d30u08/tree-721c4cfd08d2` (the script takes build
   `build-a29b7b89691c` with it), `H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=0`.
   Tree = the ltx-rt tip 721c4cfd08d2. Its build key is 7521c0d87053; the only build-input commit after
   a29b7b89691c is 7521c0d87053 (one dispatch kernel file, compiled at run time from the kernel path), so the
   tip's Python and kernels run against build-a29b7b89691c (`TT_METAL_KERNEL_PATH=<tree>`), as task 1842 does.
   Send the same command again until `dev-blocks/DONE-f1` and `DONE-f2` exist. Never a timeout over 600.
   After each job: `bin/fasth3-box-hours add yyz2-d30u08 1843 <seconds> <what>`.
4. Compare: `cmpblk1843.py blk-text-s42-fp32/blocks-f1 dev-blocks/blocks-f1 --points dev-blocks/points.json`
   (and f2), scalars from `dev-blocks/blocks-fN/scalars.json` against the authors' `inputs.pt`/`temb.pt`.
   Our block k maps to the authors' slot: 0-5 = 0-5, 6-19 = 7-20, 20-46 = 23-49 (in `points.json`).
   Notes: `ROWS flash drift per block, forward 1: ...`, same for forward 2, `FIRST flash drift: ...`.
5. Copy the result rows to `/home/smarton/fasth3/data/flash-drift/`. Final bf16 rows at the 6-step end (about
   02:00 PST): final latent and clip rows. Reading, `ttp obligation receipt o913`, final result.json with
   `message`, `cells`, `conclusion`, and a code follow-up for the fix.

## Files here

`job1843.sh`, `chain1843.sh` (box side: setup and the two CPU runs), `stage1843.sh` (sender), `mkblk1843.py`
(makes `blk1843.py` from task 1792's `ref1517.py` plus the recorders), `blk1843.py`, `cmpref1843.py`,
`cmpblk1843.py`, `drive1843.py` (pytest driver with read-back hooks for our port), `devjob1843.sh`.
