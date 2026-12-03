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

## After the run (written while it ran)

- `read1190.py` (json only): applies RULE.txt to left.json and writes BLOCKS-2.txt: controls, TABLE 1 (each block:
  task 1161's figure, D, A, D / A, verdict), TABLE 2 (the ops of the 7 blocks with op rows), BY THE RULE (steps 1
  to 3, mechanical), LISTED ONLY (floor, direct, gain, PCC, table movement, the recovered tables). Its layout was
  tried on a made-up left.json built from task 1161's figures (`/home/smarton/fasth3/data/t1190/work/fake/`), not
  on results.
- `extras1190.py` (listed only, not part of the rule): fits the device's effective AdaLN scale, shift and gate from
  its own op rows (a per-feature line of the device's op output on the authors' fp32 op output before the table)
  and splits each op's D into a table part and a rest; writes `/home/smarton/fasth3/data/t1190/cpu-left/extras.json`.
  `--selftest` printed "EXTRAS SELFTEST OK" (19:26 PST 12-02).
- `post1190.sh`: waits on fasth3-cpu's place for the forward to end, then runs extras1190.py and read1190.py.
  Detached as `post1190` at 19:30 PST 12-02 (pid 3473983): log `tt-project/state/runs/4349/post1190.log`,
  rc `tt-project/state/runs/4349/post1190.rc`; probe
  `tt-project/harness/bin/ttp detach --check tt-project/state/runs/4349/post1190.rc`. Reads files only.
- Quick checks (selftest, the reader on the made-up file, a look at saved rows) ran directly, single thread,
  seconds long; the forward and extras1190.py on the real rows go through fasth3-cpu.
- Edge case said openly: RULE.txt does not judge block 50's text rows. The device's block 50 leaves the text rows
  unset (task 1161's figure for them is nan), and read1190.py applies the rule as written: it prints
  "(not judged: text would be above)" if an op of block 50 would be above on text rows only.
- First control from the run (19:29 PST): block 1 with the authors' own time embedding gives video 0.1062,
  audio 0.0271, the same as task 1161's force.json (`own`), so this copy of the script reproduces task 1161.

## Next step

1. When `left1190.rc` and `post1190.rc` exist: both must read 0 and left.json must hold `"complete": true`.
2. Read `/home/smarton/fasth3/private/lightx2v-text-fwd1/blocks-left/BLOCKS-2.txt` (post1190.sh writes it; by hand:
   `python3 -I tt-project/t1190/read1190.py --out <that path>`).
3. Write `CONCLUSION.txt` there by the rule's three outcomes, with the not-checked list and the closing line on
   the ErosMax forward-1 audio drift (from `/home/smarton/fasth3/private/turbo-sampler/DIFF.txt`, task 1182's
   section, read only, no run on that file).
4. A proposal (op, unit test, one device job, not started) only if a port difference is named.
5. `ttp obligation receipt o413 "<evidence>"` once CONCLUSION.txt exists and is checked.

## First results (block 1, from the partial left.json, 19:31 PST 12-02)

- Controls: block 1 with the authors' own time embedding 0.1062 video / 0.0271 audio (= task 1161). The device's
  time embedding against the authors': rel 0.0673, gain 0.989. Device rows entering block 1 against this code's:
  video 0.0047, audio 0.0047, text 0.0129. `block0_weights_bf16_exact` all True. CPU flag avx512_bf16.
- AdaLN table row of each kind (from the run): video 0, audio 2, text 1.
- Block 1 alone with the device's time embedding: D video 0.0484, audio 0.0112, text 0.0076; A video 0.0101,
  audio 0.0038, text 0.0055 (D / A 4.8, 2.9, 1.4): above the margin on video and audio rows. So the stop
  condition (every block at the authors' bf16 level) is not met.
- Ops of block 1 (video / audio / text), D against A:
  - norm1 0.0061/0.0061/0.0054 against 0.0050/0.0049/0.0039: at level
  - attention 0.0368/0.0111/0.0136 against 0.0073/0.0037/0.0038 (D / A 5.0, 3.0, 3.6): above on all three kinds
  - norm2 0.0099/0.0269/0.0047 against 0.0072/0.0167/0.0044: at level
  - feed-forward 0.0050/0.0415/0.0040 against 0.0039/0.0407/0.0036: at level
- Listed only (extras1190.py tried on block 1's rows): attention video rows: table (gate) part 0.0101, rest 0.0353
  (bf16 arm 0.0019 / 0.0071); audio 0.0058 / 0.0095 (bf16 arm 0.0018 / 0.0032); text 0.0084 / 0.0107 (bf16 arm
  0.0009 / 0.0037). Most of block 1's attention figure is the attention output before the gate, not the gate.
  The saved rows cannot split attention further (only its input n1 and the state after it, h1, were saved).
- Blocks 2 to 4 (19:34 PST): D video 0.0118, 0.0104, 0.0255 against A 0.0042, 0.0071, 0.0158.
- Per block about 45 to 60 s (stage blocks longer): the run should end around 20:15 PST (not measured further).

## For the closing line (from DIFF.txt, task 1182's section, lines 596-713, read only, no run on that file)

- ErosMax low-step file v1t, c4, seed 42, 448x256, ComfyUI fp32 CPU forward 1 fed the device's text rows:
  "THE BLOCKS, NOT THE TEXT ENCODE"; audio PCC 0.94741 (rel err 0.337), video 0.99489 (0.101); after block 1 rel err
  0.0120 audio, 0.0441 video; "No single block breaks"; "The slide runs over blocks 30 to 45".
- Not checked there: the error each block adds on its own; which op inside the blocks; whether base H3 shows the
  same slide; the output head; forwards 2-8. That table used the device's time embedder before any fix.
- This task's block-alone and op figures on base H3 answer its "same for base H3" item for base H3 only; whether
  they hold for the ErosMax file is not checked (no run on that file here).

## For the proposal (if attention is named)

- Port attention at the device job's commit: `git show 3159993419c8:models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py`
  (copy for reading: `/home/smarton/fasth3/data/t1190/work/port_attention_3159993.py`).
- Authors' attention: `MiniMaxH3AttnProcessor` (line 160) and `MiniMaxH3Attention` (212) in the venv's
  `diffusers/models/transformers/transformer_minimax_h3.py`.

## Read of the port's attention at the job's commit (19:36 PST 12-02; a reading, no run)

- Job 274's switches (`tt-project/t1161/run1161.sh` lines 36-38): `MINIMAX_H3_AGMM_MODE=accurate` (fp32 dest
  accumulation on the pinned matmuls), `MINIMAX_H3_QKV_MM_FIDELITY=hifi4`, `MINIMAX_H3_SDPA_MM_FIDELITY=hifi4`,
  `MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4`, `H3_SOL_ATTN=0`, `MINIMAX_H3_DYNAMIC_LENGTH=0`.
- What the port's attention still does differently from the authors' bf16 attention with those switches
  (`attention_minimax_h3.py` at 3159993419c8; none of these is measured, they are candidates for the proposal):
  1. the ring attention op's own kernel config is HiFi2 with `fp32_dest_acc_en=False` (lines 297-301): its sums
     over the keys are kept in bf16, in chunks around the ring; torch's bf16 attention sums in fp32 and rounds once.
  2. `to_out` runs with `mm_compute_kernel_config`: HiFi2, `math_approx_mode=True` (lines 228-234); no switch of
     job 274 raised it (the qkv and SDPA matmuls were raised to HiFi4).
  3. q/k RMS norm and RoPE are one fused device op (`DistributedRMSNorm` with `rope_cos`, `rope_sin`,
     `trans_mat`), RoPE tables in bf16.
- Blocks 1 and 2 (partial table, 19:36 PST): attention video rows D 0.0368 and 0.0379 against A 0.0073 and 0.0073.
- The reader was tried on the real partial left.json (6 blocks): rc 0, layout as planned
  (`/home/smarton/fasth3/data/t1190/work/BLOCKS-2.partial.txt`).
- Proposal sketch if attention is named: one device job (forward 1, block 1 only, same clip and switches) that
  saves q and k after norm + RoPE, v, the attention op's output before `to_out`, and `to_out`'s output before the
  gate, with two extra arms: fp32 accumulation in the attention op, `to_out` at HiFi4. Unit test: block 1's
  attention on job 274's saved norm1 rows against the authors' fp32 attention must be within 2.0 x the authors'
  bf16 figure (video rows 0.0073); today it is 0.0368.

## Result (run 4367, 20:24 PST 12-02): the task is finished

- left1190 rc 0 (50 blocks, `left.json` complete), post1190 rc 0: `BLOCKS-2.txt` written 20:13 PST, RULE.txt unchanged
  (sha256 352392b4...2db4).
- By the rule: stop condition not met, 31 of 50 blocks above the margin (block 1; 10 of blocks 2-29, each on one
  kind of row; all 20 of blocks 30-49; block 50 at level). The op: attention (blocks 1, 37, 49 above; norm1, norm2,
  feed-forward at level in all seven blocks with op rows). Largest D / A: block 37 audio rows, 0.0382 / 0.0075 = 5.06.
- conclusion: 'a port difference in attention of block 37 (proposal attached)'.
- Written this run in `/home/smarton/fasth3/private/lightx2v-text-fwd1/blocks-left/`:
  `CONCLUSION.txt` (sha256 83bf6c35485ded181c7794db4de3d556c79f8cb794d03a8e71e29935e4d5a27a) and
  `PROPOSAL-attention.txt` (sha256 a7409d0dc0171ec6dfa9657c077850c7a872ed3dfc9f71e74ecf7c8469a60367; proposed only). Final wording 20:29 PST.
- Hand-off: `tt-project/state/runs/4367/result.json` (status done; order o413: progress filed, no receipt, since the
  port difference is not fixed).
- Listed only: the device's attention is about 1% small (gain 0.984 to 0.995 on 19 of 20 rows) and scatters 3 to 5
  times more than the authors' bf16; correlation 0.9992 or more in blocks 1 to 49. Reads as a precision setting.
- Code reading added this run (no run): on the 4x8 mesh the sequence factor is 8 (`pipeline_minimax_h3.py` line
  1060), so `use_exp_ring_sdpa` (needs 32) was off and job 274 took the ring joint SDPA path, which
  `MINIMAX_H3_SDPA_MM_FIDELITY=hifi4` reaches. `to_out` has no switch: HiFi2 with `math_approx_mode=True`. So
  BLOCKS-2.txt's header "HiFi4 matmuls" is wrong for `to_out`; corrected in CONCLUSION.txt, the table not rewritten.
- Not measured: which setting inside attention; what a fix does to the forward's 15.0% (authors' bf16 10.9%);
  whether any of it is visible.
- Nothing is left to run for this task. The proposed device job and fix are a follow-up in the hand-off, not started.
