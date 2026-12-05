# Task #1306: LightX2V reference clip at 158 frames, forward 1 block by block (device against the authors' code on CPU)

no_push: notes, drivers and measurement only. Base H3 + LightX2V reference adapter v1.0 768p, strength 1, case ex4
(two reference pictures), seed 44, 1344x768, 158 frames, 4 forwards. No time figure is read or reported.

## State at the first hand-off (2026-12-04, about 10:30 PST)

- Step 0 (files only): (a) task #1296's final level row for the 158-frame CPU clip is not in yet (auto1296 was on
  forward 4 of 4); (b) forward 1 at 124 frames skipped: no 124-frame CPU reference and no 124-frame device save exist.
- Rule first: `/home/smarton/fasth3/private/lx-ref-dark/blocks/RULE-BLOCKS.txt`, written 09:21 PST before any block
  output was opened, read-only, sha256 starts `7628f6da2a62bc44` (89 lines). Never rewritten.
- Device step: **both blx04 jobs of the task's cap (650 and 651) ended at this driver's own error before forward 1**:
  `UnboundLocalError: local variable 'blocks' referenced before assignment` (drive_t1306_pin_job.py:818). In `render`
  the saver object was named `blocks`, and the nested `pack` wrapper taken over from task #1305's driver has a local
  list `blocks`; the CPU selftest covered `class Blocks` alone, not `render`. Nothing rendered, nothing saved
  (`blocks/dev/` holds only meta-job650.json and meta-job651.json), exit 6 each, the broker's health gate read the
  device healthy after both. Fixed by renaming the object to `saver` in drive_t1306.py (a symtable check for other
  clashes found none). Logs: `/var/log/tt-device-broker/2026-12-04_175645_650.log`, `..._175929_651.log`.
  **No third job is submitted without the coordinator's or the user's word.** `chain1306b.sh` is ready for exactly
  one more job (step A3, CAP 1, own state files): gates first, read-only (`fasth3-box-health blx04`,
  `ttp occupancy blx04 --step test`, `ttp machines change list blx04`), then
  `ttp detach chain1306b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1306/chain1306b.sh`.
  Its post step (post1306.sh) writes the bit-equal check against job 643's arm cpu-both and the device-only rows.
- CPU step: `cpu1306.sh`, detached as `cpu1306` in run folder 4751 (`cpu1306.log`, `cpu1306.rc`). It waits for
  auto1296's end (it could not start beside it: 374.7 GB free at 10:06 PST against 149 + 187 + 40 = 376 GB needed, and
  auto1296 holds CPUs 16-23), then runs `ref1306.py` (task #1296's ref1296.py plus the saves) the way task #1296 ran
  forward 1: fasth3-cpu, nice 19, CPUs 16-23, 8 threads, `python -I`, `--stop-after-forward 1`. Saves, fp32, under
  `/home/smarton/fasth3/data/t1306/cpu/blocks/`: `E.npy` (rows entering block 0), `B00.npy`..`B49.npy`, the block
  arguments `arg_0` (temb), `arg_1` (modulation indices), `arg_2_0`/`arg_2_1` (cos, sin), the forward's inputs `in_*`.
  About 57 GB. Then `read1306.py` reads by the rule and checks the state after forward 1 against task #1296's
  `forward00.pt`. With no device save on disk the table goes to `TABLE-CPU-ONLY.txt` (CPU norms only, verdict
  'not placed by the rule: a miss'), never to `TABLE-BLOCKS.txt`.
- Reader: `read1306.py --cpu DIR --dev DIR --out DIR [--table PATH] [--bit-equal yes|no|unknown] [--state-mine F
  --state-ref F]`; implements RULE-BLOCKS.txt (points E, T, P, B0..B49; classes video, picture, audio, text; verdicts
  1-4; the forced test's rows when `F{k}.npy` exist; device-only rows). Tested on stand-in data only.
- Not made: the true-bf16 host run of the forced test (h_k); the controls (blocks 0, 24, 49) stand in, as the rule allows.
  The forced test itself runs inside the CPU process only when the device's save is on disk at that time; all block
  arguments are saved, so it can be made later from files.

## Second run (2026-12-04, about 11:25 PST): the third and last blx04 job, allowed by the coordinator's update

- Why job 651 hit the same error as job 650: `chain1306.sh` retried by itself. Job 650 ended at 09:58:47 PST and its
  step A2 submitted job 651 at 09:59:30 PST, 43 s later, with the same driver and no read of job 650's log; the fix
  was made at 10:03 PST. It was not a stale staged copy (`run1306.sh` copies the driver at job time). The cause is
  gone: `chain1306b.sh` has one step (A3), CAP 1 and no retry of a job that ran our script, and `run1306.sh` now
  refuses, in its pre-submit check and at job time, a driver whose sha256 is not the one the host check passed.
- Host check, no device (`hostcheck1306.sh`, through fasth3-cpu; `hostcheck1306.py`): `python3 -I -m py_compile`
  passes; then the driver's own `test_t1306 -> render -> forward 1` runs on stand-ins for the pipeline, the
  transformer (50 blocks called as the pinned tree's block_stack calls them) and the device calls. It checks the call
  order, the hooks' restore, meta-job990.json (no errors, forward 1 seen at prologue call 1, 50 of 50 kept), `E.npy`
  and `B00`..`B49.npy` bit for bit against forward 1's stand-in outputs (and unequal to forward 2's), the block
  arguments' files, the exact 64 file names of the blocks folder, the clip's files and record, the stage files after
  forward 1 and at the end, and that a second run renders nothing. Passed; it records the driver's sha256 in
  `drive_t1306.sha256`: `e90620d3b00ed2de6f320ca7128d59a7f98205a03eec64a49701f9607c97b2b6`.
  `run1306.sh ... pin check cpu-both` prints `driver sha256 e90620d3b00ed2de (host-checked)`; at job time it prints
  `T1306 staged driver sha256 ...: equal to the host-checked file` or exits 3.
- What the host check cannot show: the reads of real multi-device tensors (`Blocks._hidden`, `_sp_last`, `_sp_rows`).
  Each sits in a try that records the error in the job's meta file and never raises into the render. Jobs 650 and 651
  ran everything up to `pack` (line 818) on the device; the hooks' call shapes were checked against the pinned tree.
- Driver changes of this run: the object is `saver` (the name clash); `render`'s `finally` restores the saver before
  the stages; the stage files are written once at the end of forward 1 as well (so the bit-equal check against job
  643 survives a job cut later), and `post1306.py` reads them when the clip's `.json` is not there.
- If the third job ends without the block outputs: no further job; the cause, its first error line and at most the
  last 40 lines of its log go back to the coordinator.

## The submit (2026-12-04, 11:26 PST): launched, waiting behind sulphur's hold on blx04

- All pre-submit work passed and is committed (266ec7dff9e1). Read-only gates at 11:24 PST: `fasth3-box-health blx04`
  rc 0, `ttp occupancy blx04 --step test` free, `fasth3-blx04-disk` rc 0.
- Launched 11:26 PST: `ttp detach chain1306b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1306/chain1306b.sh`
  (run folder 4758: `chain1306b.log`, `chain1306b.rc`; task folder: `chain1306b.log`, `chain1306b.state`, later
  `chain1306b.ran`, `chain1306b.results`, `chain1306b.done`, `spec-A3.txt`). Its input check passed
  (`T1306 check ok ... driver sha256 e90620d3b00ed2de (host-checked)`).
- **The job is not submitted yet.** `blx04-submit.sh` answers: `blx04: users first: sulphur holds the box
  (/home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04.test-hold); no FastH3 job until it lifts the hold`.
  The hold is sulphur's (its task 8627), set 11:12 PST, ends by 17:12 PST at the latest, earlier when its own gate
  passes. It is not removed or worked around. The chain retries the submit each 60 s, up to 720 times (12 h), and
  submits FIFO when the hold lifts; its `LINE:` note goes out at the submit. A refused submit uses nothing of the
  one-job allowance (`chain1306b.ran` stays empty until a job ran).
- Done markers (`chain1306b.done`): 0 saves in, 1 saves missing, 5 the job did not start, 12/13 submit or input,
  99 device fault. If it ends 12 with no job run: nothing was consumed; hand off `waiting` on the hold, do not bypass.

## Device job in (run 4770, light wake, 14:50 PST 12-04)

- blx04 job 675 (the third and last): submitted 14:39 PST (sulphur's hold had lifted), ended 14:41 PST, completed,
  exit 0. `chain1306b.done` 0; E.npy and 50 of 50 block files on disk, save errors 0.
- Bit-equal check (post1306.json): state after forward 1 equals job 643's arm cpu-both; 20 of 20 stage arrays
  byte-equal, clip bytes equal. So the saves did not change the render.
- Notes sent by the chain (run 4758's progress.md): `LINE:` at 14:39 PST, the job-end line at 14:41 PST, the
  device-only rows (not a comparison) at 14:45 PST. Table: `/home/smarton/fasth3/data/t1306/post/DEVICE-ONLY.txt`.
- CPU chain `cpu1306` (run 4751): alive, still waits for auto1296's end (auto1296's log line at 14:20 PST: 158
  frames, clip written; it still runs). Item 1 below is done; items 2-4 are left, at standard tier.

## Run 4824 (standard wake, 2026-12-05, 05:10 to 05:55 PST): step 0, the reader's T row, the wait for the final table

- Step 0 (a), from task 1296's files (`/home/smarton/fasth3/private/lx-ref-dark/cpu/TABLE-CPU.txt`, rule RULE-CPU.txt):
  the authors' code on CPU, fp32, 158 frames, crf-17 export: L 84.0 (lossless 83.9), median 72.4, H 160.8, C 11.3,
  five frames 118.0 74.9 75.5 75.7 75.6; device set like main (job 574) L 79.8, as served (job 477) 78.7; line L 103.
  Task 1296's rule reads 'DIM TOO (as dim as the device)'; its 124-frame CPU control holds (110.3). So the darkness at
  158 frames is not a device fault; it was said first in the note of 05:42 PST. Its latent rows, CPU against job 574:
  forward 1 PCC 0.773 / rel L2 0.666, forward 4 0.796 / 0.634.
- Step 0 (b): skipped, nothing rendered. A 124-frame CPU state is on disk
  (`/home/smarton/fasth3/data/t1296/ref/ex4-124-s44/forward00.pt`); every device forward-1 save on disk is 158 frames
  (t1292 `pin-fp-d-s44`, t1305 `pin-twin-s44`, `pin-cpu-text-s44`, `pin-cpu-both-s44`).
- CPU forward 1 (step 3) is kept: E, B00..B49 and the inputs in `/home/smarton/fasth3/data/t1306/cpu/blocks`. The
  chain's reader before the forced test (05:07 PST, `/home/smarton/fasth3/data/t1306/cpu/read/TABLE-BLOCKS.txt`, a
  first table, the final one replaces it): E agrees in every class (video 0.005 / 1.0000, text 0.013 / 0.9999), P
  0.000; video rows B00 0.032, B01-B17 0.014-0.020, B24 0.041, B30 0.107 (last AGREES), B31 0.138 (first 'close, not
  equal'), B37 0.292 / 0.957, B38 0.334 / 0.944 (first PARTS, k* 38, rise from B37 +0.043), B48 0.749 / 0.710, B49
  0.602 / 0.818; picture and audio rows never read PARTS (B49 0.274 and 0.161). Verdict 2b: 'not one block: the
  difference grows over blocks 31..38', a miss on naming one block.
- The reader's T row read 'not compared: IndexError' in that first table: the CPU's `arg_1` and the device's
  `adaln_idx` are modulation-row indices, not rows of the timestep tables (2 rows on the CPU, 4 on the device).
  `read1306.py` now pairs the tables' rows by timestep value (commit df25efedb38d, renamed over the file at 05:40 PST,
  before the chain's final reader run). Alone on the saved tables: T rel L2 0.006, PCC 1.0000, AGREES (t = 0 row
  0.014, t = 0.999 row 0.003; the device's t = 1 row has no CPU twin). RULE-BLOCKS.txt is untouched.
- Forced test (the authors' fp32 block k on the device's own input): F00 05:16, F24 05:27, F37 05:38, F38 05:46 PST;
  F49 and the final reader were still to come at 05:50 PST.
- Device settings of job 675 (run1306.sh, arm main): QKV, FF up and SDPA matmuls at HiFi2 (main's values), dense
  attention (H3_SOL_ATTN=0), no low-res steps, no step cache, no AdaLN precompute. What is left against the CPU is
  bf16 against fp32: the stream between blocks is bf16 (`MiniMaxH3TransformerBlock.forward`,
  `models/tt_dit/models/transformers/minimax_h3/transformer_block_minimax_h3.py`: the gated residuals are written by
  the to_out and ff2 matmul epilogues), bf16 weights with the adapter folded in, the SDPA kernel config with
  fp32_dest_acc_en off (`attention_minimax_h3.py` line 324). None of these is shown to be the cause yet.
- Extra read, OUTSIDE the rule (it never moves the verdict): `extra1306.py` (per channel: the rule's rel L2 beside the
  bulk channels without the 54 with the most CPU energy, the centred figure, per-channel medians, per latent frame;
  and the same for the forced rows with u). Why: the CPU's video-row norm goes 34520 (E), 70852 (B00), 3.14e6 (B01),
  1.24e8 (B49), so a few giant channels may carry the rule's figure. Detached as `extra1306` (run folder 4824,
  `extra1306.sh`): it waits for `cpu1306.rc`, then one read through fasth3-cpu, table
  `/home/smarton/fasth3/data/t1306/cpu/read/EXTRA-BLOCKS.txt` (copied to the private blocks folder).

## Run 4834 (standard wake, 2026-12-05, about 06:05 to 06:25 PST): the final read; the task ends here

The chain `cpu1306` and the extra read both ended 0. Final table: `/home/smarton/fasth3/private/lx-ref-dark/blocks/TABLE-BLOCKS.txt`.

- Rule's verdict (RULE-BLOCKS.txt, written first): 2b, 'not one block: the difference grows over blocks 31..38', k* 38
  on video rows (B37 0.292 / PCC 0.957, B38 0.334 / 0.944, rise +0.043, under the 0.10 a single block needs): a miss
  on naming one block. Inputs: E agrees in all four classes (rel L2 0.004 to 0.013), T agrees (0.006, rows paired by
  timestep value), P agrees (0.000). Picture and audio rows never part; text rows part only at B49 (0.368 / 0.932).
- Forced test: 'not told apart' (no bf16 host run was made, the controls stood in). Video rows, f / u: block 0
  0.033 / 0.038, 24 0.006 / 0.026, 37 0.021 / 0.040, 38 0.024 / 0.051, 49 0.036 / 0.048.
- State check: this CPU run's state after forward 1 is bit-equal to task 1296's forward00.pt (x, xa, v, va).
  Device save job 675: bit-equal to job 643's arm cpu-both.
- Video rows over the 50 blocks: 0.032 at B00, 0.014 to 0.020 from B01 to B17, 0.037 at B18, 0.041 at B24, 0.078 at
  B29, 0.107 at B30, 0.138 at B31, 0.292 at B37, 0.334 at B38, 0.597 at B44, 0.749 at B48, 0.602 at B49.
- Outside the rule (never moves its verdict), `amp1306.py`, table `AMP-BLOCKS.txt` beside the others: the authors'
  own fp32 block k on the device's input to block k, against the CPU's block k ('own'), beside the device's block
  against the CPU ('dev'). Video rows, in / own / dev: block 0 0.005 / 0.005 / 0.032; 24 0.041 / 0.041 / 0.041;
  37 0.262 / 0.291 / 0.292; 38 0.292 / 0.334 / 0.334; 49 0.749 / 0.603 / 0.602. So at blocks 24, 37, 38 and 49 the
  authors' own fp32 block makes of the incoming difference what the device's block makes of it: the growth over
  blocks 18 to 48 is the model's own response at sigma 1.0 to a difference that is already in the stream, not a
  fault of those device blocks. Only at block 0 is the device's own share visible beside the input (0.005 in,
  0.032 out, f 0.033). `EXTRA-BLOCKS.txt`: the growth is in the bulk channels too (not carried by a few giant
  channels) and even over the latent frames.
- Fix named, none made: no one block and no input to fix. What is left is the per-block arithmetic difference of the
  device (f 0.006 to 0.036 on video rows, 2.6 to 5.1% of a block's update), a part common to all tested blocks:
  `MiniMaxH3TransformerBlock.forward` (`models/tt_dit/models/transformers/minimax_h3/transformer_block_minimax_h3.py`:
  bf16 stream between blocks, bf16 weights with the adapter folded in, HiFi2 matmuls) and the attention's kernel
  settings in `MiniMaxH3Attention.__init__` (`attention_minimax_h3.py`, `sdpa_compute_kernel_config`: HiFi2,
  `fp32_dest_acc_en=False`). None of them is shown to be the cause; whether the per-block figure is all bf16's share
  is not told apart.
- Smallest check (CPU only, no device): the authors' forward 1 on the host with the weights (adapter folded in) and
  the stream between blocks rounded to bf16, block outputs kept, read by RULE-BLOCKS.txt against the fp32 blocks on
  disk, with h_0 and h_38 for the rule's forced test. Video rows that grow like the device's (about 0.33 at B38, 0.60
  at B49): the difference is bf16's share. Rows that stay at AGREES: a forced read per sublayer inside block 0 is
  next, and a device arm with `MINIMAX_H3_SDPA_MM_FIDELITY`, `MINIMAX_H3_QKV_MM_FIDELITY` and
  `MINIMAX_H3_FF_UP_MM_FIDELITY` at HiFi4 is a task of its own. Both are in the hand-off's `followups`.
- Step 0 (a) stands first in the answer: the authors' code on CPU is dark at 158 frames too (L 84.0 against the
  device's 79.8 set like main and 78.7 as served; line 103), so the darkness is not a device fault.
- Not covered: one seed, one case, forward 1 only, 158 frames where the card's workflow runs 124; step 0 (b); no bf16
  host run; the forced test on blocks 0, 24, 37, 38 and 49 only; which timestep-table row each token reads.

Nothing of this task is left running. No device job is left to it.

Machine change #7277 covers `/home/smarton/fasth3/data/t1306` (undo `rm -rf` of it, ends 2026-12-11).
