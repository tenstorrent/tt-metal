# Task 1535: ErosMax 2pLs3, the jump off the start picture (2026-12-08 EST)

Result: 2pLs3 misses the start-pop line and is withdrawn as an ErosMax option. The task stopped at step 1 as its spec
says: no pan clip, no colour trim, no code change, no device job, nothing on ltx-rt.

## Step 1: start pop (existing hedgehog clips, CPU only)
- Rule, written and hashed before measuring: `RULE-pop.txt`, sha256 db82ed6540ed8ee9944e60970d5c48256512d85a5ba70445c027b7880ae3dd60.
- Measure `pop1535.py` (sha256 4bb5ec5c149a...), rows `pop1535.jsonl` (sha256 f148b28b8d55...), table `TABLE-pop.txt`.
- Verdict MISS: 9 of the 12 cells are over the limit (head move frames 1-2 and 1-8 on seeds 44 and 43, eye opening
  frames 1-2 on all three seeds, eye opening frames 1-8 on seeds 44 and 42). 2pLs3 opens the eyes in one frame
  (frame 2; frame 1 on seed 43) with the head moving up; the served two-pass clip takes about 4 frames.
- The three checks on the measure pass (frame 0 at rest; the downward move by frame 24 reproduces task 1523's dip rows
  15/0/9 and 0/0/7; 2pLs3's lossless frames give the same shifts).
- Pairs and sheets: `pairs1535.sh` wrote the slow-motion pairs and the frames-0-1-2 sheets into
  /home/smarton/fasth3/private/eros-adapters/round3 (ledger entry 8265 on blx04, ends 2026-12-12 13:54 EST).

## Step 0: loader compare (CPU only)
- `loadercmp1535.py`, `.log`, `.json`. Sulphur's single file /home/sulphur/models/v1/v1n.safetensors against the folder
  /home/smarton/fasth3/data/t1442/h3-layout/v1n: 634 shared keys, 524 bit-identical, 8 same values in another dtype,
  51 AdaLN weights of another shape, 51 AdaLN biases of other values, 4 time_embedder tensors only in the folder.
  Modulation differs by about 0.1 % at the recipe's timesteps. The adapter fold is identical.
- Code defaults differ as well: `pruned_speed_defaults` is off on the single-file route by the name v1n
  (pipeline_minimax_h3.py:2107), and `_lowres_weights()` is None there, so the adapter-keyed defaults do not apply.
- The same-noise device pair on the single-file route was NOT rendered: the option is withdrawn by step 1, and a device
  job for a withdrawn option lands nothing. All pop rows are from the folder route.

## Told
- sulphur: `sulphur-note-withdraw.txt`, note id a39acf29895a5459.
- The user: the proposal in this run's hand-off message.

## Left before anyone brings 2pLs3 back
1. The cause of the jump (4 small Euler forwards with LightX2V on the 50-step file; not looked for here).
2. Part 4 of the model accuracy method: one request four ways, with the authors' code on CPU.
3. One same-noise clip on sulphur's single-file route (seed 44, the noise of blx04 job 164), measured with pop1535.py.
   The first write of the 62 G weight cache took about 570 s in task 1523, so it needs its own job under the 600 s cap.
4. The pan clip and the colour trims of steps 2 and 3 of this task's spec.
