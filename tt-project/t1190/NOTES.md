# Task 1190 notes

LightX2V forward 1 on base H3 (case c4, seed 42, 448x256): what is left in the device blocks once the time
embedder's share is taken out, op by op. CPU only, from the rows task 1161 saved (blx04 job 274). No device job.

## Rule (written before any run)

- File: `/home/smarton/fasth3/private/lightx2v-text-fwd1/blocks-left/RULE.txt`, read-only.
- sha256: `352392b4fe2fbee608f395f18a0f32f08dcaca4edf2b1aa6758caf6024332db4`
- Written 19:12 PST 12-02, before the run below (started 19:20 PST). One change after the first write, said openly:
  its first line carried a wrong time ("19:35 PST"); corrected to the true write time "19:12 PST" before any run
  and before the sha was recorded anywhere (sha with the wrong time: 468502bd3c06...). Nothing else was changed.

## What was built

- `fwd1190.py`: a copy of `tt-project/t1161/fwd1161.py` (untouched there) whose `force_passes` is replaced.
  Built by `patch1190.py` from `force1190.part.py`. New switches: `--left-temb`, `--left-keep`, `--left-check`.
- Per block, each given the device's input rows of that block and the device's time embedding
  (`/home/smarton/fasth3/data/t1161/out/lx.d/lx.d-embedder-t0.pt`, key `linear_2`, job 301's readback):
  - D: device output against the authors' fp32 block (of the block's change of the rows)
  - A: the authors' block cast to bfloat16 (torch CPU; time embedding and RoPE fp32) against the same fp32 block
  - floor: fp32 output rounded to bf16; direct: device against the bf16 block (both listed only)
  - for blocks with op rows (0-based 0, 1, 12, 24, 36, 48, 49): the same four for norm1, attention, norm2, ff
  - check: blocks 0, 24, 49 (0-based) with the authors' own time embedding, to compare with task 1161's
    `/home/smarton/fasth3/data/t1161/cpu-force/force.json`
- `--merge port`: weights are W + LoRA in fp32 rounded to bf16 as the port rounds them, so both arms hold the
  device's weights and A is arithmetic alone (`block0_weights_bf16_exact` in left.json records it).
- `smoke1190.py`: seconds-long check on two tiny blocks of the authors' class with a made-up device equal to the
  bf16 block: D == A, direct == 0. Printed "SMOKE OK" (19:17 PST 12-02).
- `cpurun1190.sh`: the run (fasth3-cpu, venv-ref python -I, 4 threads, cores 16-23; needs 220 GB MemAvailable to
  start, ends itself under 40 GB).

## The run

- `ttp detach left1190 --cores 4 --mem-gb 140 -- bash tt-project/t1190/cpurun1190.sh`, pid 2962707,
  started 19:20:07 PST 12-02 with 336 GB of host memory available.
- Log: `tt-project/state/runs/4349/left1190.log`; rc: `tt-project/state/runs/4349/left1190.rc`;
  the script's own log: `/home/smarton/fasth3/data/t1190/cpu-left/run.log`.
- Result: `/home/smarton/fasth3/data/t1190/cpu-left/left.json` (saved after every block; `"complete": true` at the
  end). Keep folder: `/home/smarton/fasth3/data/t1190/keep/` (`tabKK.pt` AdaLN tables, `bKK.ops.pt` raw op outputs).
- Wait probe: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/4349/left1190.rc`

## left.json layout

- `blocks[i]`: `block` (0-based k), `own.{D,A,floor,direct}.{video,audio,text}.{rel,gain,pcc,rms}`,
  `state.{D,A}`, `tables.<name>.{rms,dev_temb_vs_this_temb,bf16_vs_fp32}`.
- `stages["KK"]`: `norm1`, `attention`, `norm2`, `ff` (each D, A, floor, direct), `raw_A`,
  `whole_block_from_ops_fp32`.
- `check["KK"]`: the block with the authors' own time embedding (task 1161's figure).
- `temb`, `input`, `block0_weights_bf16_exact`, `cpu_bf16_flags`.

## Next step

1. When `left1190.rc` exists: it must read 0 and left.json must hold `"complete": true`.
2. `python3 -I tt-project/t1190/read1190.py` applies RULE.txt to left.json and writes
   `/home/smarton/fasth3/private/lightx2v-text-fwd1/blocks-left/BLOCKS-2.txt`.
3. Write `CONCLUSION.txt` there by the rule's three outcomes, with the not-checked list and the closing line on
   the ErosMax forward-1 audio drift (from `/home/smarton/fasth3/private/turbo-sampler/DIFF.txt`, task 1182's
   section, read only, no run on that file).
4. A proposal (op, unit test, one device job, not started) only if a port difference is named.
