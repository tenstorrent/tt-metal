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

## Update 22:47 PST (msg 5667): scalars at forward 2 first. What a code read gave by 22:58 PST

Order of the next run: this check first (host only, minutes), then the device job, then the per-block rows.

Authors' saved step values (`forwardNN.pt`, [video, audio]): the model gets t = 1 - shifted sigma of this step
and r = 1 - shifted sigma of the next step, each stream under its own shift (12 and 3):
f1 t [0, 0] r [0.017344, 0.065945]; f2 t [0.017344, 0.065945] r [0.085357, 0.271823];
f3 t [0.085357, 0.271823] r [0.325244, 0.658478]; ... f6 r [1, 1].
Authors: `time_embedding(t, r) = time_embedder(time_proj(t)) + gate * (endpoint_time_embedder(time_proj(r)) - ...)`
(`transformer.py:218-225`, gate 0.25), pairs picked per token through `adaln_indices`.

Ours at 721c4cfd08d2, read only so far (no difference found, nothing proven):
- endpoints: `hyperflow.endpoints(sigmas) = 1 - sigmas[1:]` on each stream's shifted grid: the same rule as the
  authors' r.
- host time rows (`MiniMaxH3FlashTimeEmbedding`): cos first, max_period 10000, freqs arange(half)/half, no
  scale on t, float64, `emb_t + gate * (emb_r - emb_t)`: the same form as the base model's `time_proj`.
- NOT read yet: the `timestep` values `step_levels` hands over at forward 2 (`pipeline_minimax_h3.py` about
  line 5320-5333), which row of the time table each token takes (text rows and the padding rows above all:
  at forward 1 both streams have t = 0, so a wrong row for text or padding shows only from forward 2 on),
  the authors' `time_proj` (inherited from the base class; check scale and flip) and what is built once and
  reused (AdaLN tables, kept device rows, static sources from `prepare_static_sources`).

Cheap proving check, no device: with the authors' classes and checkpoint compute `time_embedding(t, r)` for the
forward-2 pair above, and ours with `MiniMaxH3FlashTimeEmbedding` through `_timestep_inputs`; compare values
per stream and the token-to-row map (`adaln_indices` in the authors' `blocks-f2/inputs.pt` against our slot
layout). The authors' `blocks-f1/temb.pt`, `inputs.pt` exist on the box already (forward 1), `blocks-f2/` from
about 23:20 PST on. The device driver also writes `scalars.json` per forward. If these differ: note
`FIRST flash drift: ...` with both values, then the bf16 control row. If equal to rounding: say so in one
line, then the per-block rows.

### Added 22:52 PST: the rest of the code read (still nothing proven)

- (1) step values: by rule the same on both sides. Ours: `MiniMaxH3Scheduler.set_timesteps` gives
  `timesteps = 1 - sigmas[:-1]` on each stream's shifted grid (`scheduler.py:113`), `step_levels(i)` hands
  `timesteps[i]` to the video slot and `audio_timesteps[i]` to the audio slot, endpoints `1 - sigmas[i+1]`
  (`pipeline_minimax_h3.py:5073-5290`). By the shift formula s' = k s / (1 + (k-1) s) at s = 0.825217: video
  (k 12) t = 0.017344, audio (k 3) t = 0.065945: the authors' saved forward-2 values. Not sigma x 1000, not the
  next step's value. The numbers our scheduler really gives are not printed yet (`scalars.json` of the device job).
- row map: the same rule. Authors (`schedule.py:82-85`): every row takes the video pair, generated audio rows the
  audio pair; text follows video. Ours (`packing.py` `build_slot_routing`): `row_slot` defaults to the video slot,
  audio rows to the audio slot.
- (5) built once and reused: `adaln_segment = self._adaln_segment(...)` builds the resident AdaLN tables for the
  whole schedule before the loop, and `upload_levels(i)` sends a per-step selector into them
  (`self._adaln_plan.selector(adaln_segment, i, slot_roles)`). This is the one thing forward 1 cannot show and
  the first candidate left. Switch: `MINIMAX_H3_ADALN_PRECOMPUTE=0` keeps every block's AdaLN projection on the
  device (no tables). Proving arm in the device job: forward 2 from the authors' forward-1 state with the switch
  at 0 against the default; if the velocity PCC against the authors' moves from about 0.95 to about 0.998 the
  tables or their selector at step 2 are the cause. The per-block rows show the same at `block00.adaln_proj`.

o920 (yyz2-c21u08, chip 22 stuck after 22:16 PST) is task 1847's: no device job of this task ran there.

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

## State at 23:03 PST 12-13 (run 7238)

- Sender: `send1843.sh <f1|f2|both> [OUTNAME dev-*] [KEY=VALUE ...]` (occupancy, warm-cover, device-lint, then
  `tt-device-mcp run-bg -t 600 --preemptable` with the exit mapping; `SENT <id> <OUTNAME>`; log `tmp/sent.log`).
- Broker jobs sent 22:58 PST: 042 `dev-blocks` (mode both, default tables), 043 `dev-notables` (mode f2,
  `T1843_ADALN=0 T1843_PRECOMP=0 T1843_SLOTS=0,24,49`). 042 started 23:01 PST. A job that stops early is sent again
  with the same call and resumes from its files.
- Three AdaLN routes of our tree: (A) default resident schedule tables + per-step selector; (B)
  `MINIMAX_H3_ADALN_PRECOMPUTE=0` alone falls to the whole-denoise stacked tables; (C) that plus
  `create_pipeline(precompute_adaln_modulation=False)` (key `T1843_PRECOMP=0`): each block projects temb on the device.
  If forward-2 velocity PCC against the authors moves from about 0.95 (A) to about 0.998 (C), the tables or their
  selector at step 2 are the cause.
- Scalar check of update 5667: `cmpscal1843.py <authors>/blocks-f2 dev-blocks/blocks-f2` (on the box in bin1843/).
- CPU runs: authors' bf16 control forward 1 ends about 23:18 PST, forward 2 about 23:52 PST, 6 forwards about
  02:00 PST; authors' fp32 per-block forward 1 about 23:48 PST, forward 2 about 00:52 PST (`BLK-DONE`).

## State at 23:15 PST 12-13 (run 7238): device rows are in, per-block rows of forward 1 partly

Device jobs (broker on yyz2-d30u08, tree ltx-rt 721c4cfd08d2, text s42, 4 s 1344x768, dense, both ended clean):
- 042 `dev-blocks` (default tables, mode both, 118 s): forward 1 from the same noise: velocity against the authors'
  fp32 video PCC 0.99772 rel 6.83 %, audio 0.99957 rel 2.97 %. Forward 2 with the authors' forward-1 output fed in
  (device copy = bf16 of the authors' x; that rounding alone is rel 0.166 %): video PCC 0.98398 rel 17.8 %, audio
  0.99916 rel 4.17 %. Free-running forward 2 was 0.9503 (task 1792). 59 of 59 points each forward.
- 043 `dev-notables` (T1843_ADALN=0 T1843_PRECOMP=0: every block projects its AdaLN on the device; f2, slots 0, 24, 49;
  45 s): forward-2 velocity bit-identical to 042. The resident AdaLN tables and the step selector are not the cause.
- Scalars (`cmpscal1843.py`): t and r equal exactly at forwards 1 and 2 (video, audio); at forward 1 temb equal to
  rounding (rel 4.5e-5, no slot swap), timestep_indices, token_tags, position_ids, index lists equal; prompt rows
  PCC 0.99997 rel 1.16 % (our device text encoder against theirs): an input difference at every forward.
- Forward 1, device against the authors' bf16 blocks (slots 0-28 so far; `cmp/f1-dev-vs-abf16.txt`, table by
  `rows1843.py FILE [YARDSTICK FILE]`): video rel proj_in 0.47 %, block00 2.82 %, 01 1.52 %, 02-17 2.1-2.3 % flat,
  18 3.20 %, 23 3.48 %, 24 3.68, 25 3.98, 26 4.51, 27 5.51, 28 6.50 %. Yardstick (authors' bf16 against their fp32,
  slots 0-13, `cmp/f1-abf16-vs-afp32-early.txt`): video 0.54-0.83 %, text 0.5-0.7 %, token_refiner 0.62 % (ours
  2.24 %), context_embedder 0.22 % (ours 0.95 %). So ours is about 3-3.8x over the yardstick from block 0 on, evenly.
- The device runs its matmuls at HiFi2 (to_qkv, FF up, SDPA, the rest), not HiFi4: device arithmetic below torch bf16.
- Cores: at 23:10 PST my fp32 per-block run (pid 2113661) widened from 32-55 to 0-7,32-63 (it shared 32-55 with task
  1841's render); the bf16 control (pid 2113660) stays on 8-31.

Next: (1) two device arms through `send1843.sh`: the authors' prompt rows fed in (T1843_FEED_PROMPT=1) and HiFi4
matmuls (T1843_HIFI4=1), mode both, each against 042; (2) `cmpscal1843.py ref-text-s42-bf16/blocks-f2
dev-blocks/blocks-f2` when the authors' forward 2 starts (about 23:25 PST); (3) full forward-1 rows against the
authors' bf16 and fp32 blocks; (4) `cmpref1843.py ref-text-s42-fp32 ref-text-s42-bf16` after the bf16 forward 2
(about 23:55 PST) for the ROWS note; (5) forward-2 rows; FIRST note; result.json.

## State at 23:17 PST 12-13 (run 7238, after the 4th compaction)

- Two device arms sent to the yyz2-d30u08 broker at 23:15 PST, each `both` (forward 1 + forward 2 fed), to be read
  against job 042: **052 `dev-hifi4`** (`T1843_HIFI4=1`: the driver wraps `ttnn.init_device_compute_kernel_config` so
  every compute config the models build is HiFi4, plus the three `MINIMAX_H3_*_MM_FIDELITY=HiFi4` keys; the run log
  says how many configs were built that way; new programs compile cold, so a first send may stop with rc 7: resend)
  and **053 `dev-aprompt`** (`T1843_FEED_PROMPT=1`: the authors' prompt rows from
  `blk-text-s42-fp32/blocks-f1/inputs.pt` uploaded in place of our text encoder's; `prompt_fed` in the facts).
  After each: `fasth3-box-hours add yyz2-d30u08 1843 <s> "<what> (broker job <id>)"`.
- **Watcher on the box** (`bin1843/watch1843.sh`, pid in `$Q/watch.pid`, log `$Q/watch.log`, CPU only, nice 19, ends by
  itself, 6 h at most): runs every compare once its inputs are complete and leaves `cmp/OK-<stage>` markers:
  `f1abf16` (device forward 1 against the authors' bf16, all slots; forward-2 scalars `cmp/f2-scal-dev-vs-abf16.txt`
  and first-block inputs `cmp/f2-in-dev-vs-abf16.txt`), `f1afp32` (yardstick of forward 1, tables `cmp/T-f1-*.txt`),
  `ref2` (`cmp/ref-bf16-vs-fp32-f2.txt` = the ROWS note of the bf16 control after forward 2; device forward 2 against
  bf16), `f2afp32` (yardstick of forward 2, `cmp/T-f2-dev-vs-afp32.txt` = the clean forward-2 table: same input),
  `arm-dev-hifi4`, `arm-dev-aprompt` (tables `cmp/T-f<N>-<arm>-vs-<abf16|afp32>.txt`), `refend` (bf16 control, all
  forwards: `cmp/ref-bf16-vs-fp32-end.txt`).
- Times seen at 23:16 PST: the authors' bf16 run at forward 1 block 44/50 (forward 1 ends about 23:21, forward 2 about
  23:57, six forwards about 02:15 PST); the fp32 block run at block 24-28/50 (forward 1 about 23:40, forward 2 about
  00:40 PST).
- Next: read `cmp/f2-scal-dev-vs-abf16.txt` (update points 1-3), then the markers above in order; notes
  `ROWS flash authors bf16 vs fp32`, `ROWS flash drift per block, forward 1/2`, `FIRST flash drift`; result.json.

## State at 23:31 PST 12-13 (run 7238, after the 5th compaction)

Device arms, video velocity against the authors' fp32 (text seed 42, 6-step case; forward 2 = the authors' forward-1 output fed in):

| arm (broker job) | forward 1 rel / PCC | forward 2 rel / PCC |
|---|---|---|
| default, HiFi2 (042) | 6.83 % / 0.99772 | 17.8 % / 0.98398 |
| no AdaLN tables (043) | - | bit-identical to 042 |
| HiFi4 compute configs (052, 1117 configs) | 4.785 % / 0.998893 | 15.79 % / 0.987338 |
| the authors' prompt rows fed in (053; ours against theirs 1.163 %, fed 0.186 %) | 6.74 % / 0.997814 | 17.60 % / 0.984334 |
| HiFi4 + no approximate math mode + the authors' prompt rows (055, `dev-hifi4x`) | sent 23:27 PST, not read yet |

Task 1792's 4-step rows (`/home/smarton/fasth3/data/flash-authors-ref/rows/text4bf16f2.cmpref.txt`): the authors' bf16 against
their fp32 is 2.9 % at forward 1 and 21.0 % at forward 2 (PCC 0.9996, 0.9777), forward-2 input 0.18 % off; ours 6.9 % and 38.9 %.

Reading so far: step values and AdaLN tables are not the cause; the text-encoder input is not (6.83 -> 6.74 %); HiFi2 matmuls are
a located part of the forward-1 excess (6.83 -> 4.79 %, the bf16 control is at about 2.9 %); forward 2 amplifies what forward 1
leaves (the authors' own bf16 leaves their fp32 by about 21 % there). The rest of the forward-1 excess (4.79 against 2.9 %) is
not located yet: arm 055 tests the approximate math mode; then bf16 latent + bf16 proj_in (0.47 % at proj_in against 0.00 %).

Order 5677 (23:22 PST): device jobs go to yyz2-c21u08 or yyz2-d35u02 first; mine stay on yyz2-d30u08 for one reason: the tree,
weights, the authors' reference states and the venv of this compare sit only there (a copy is far over 10 minutes). Acked.

Box: the watcher (pid 2354453) writes `cmp/OK-<stage>`; the authors' bf16 run ends forward 2 about 23:58 PST, the fp32
per-block run ends forward 1 about 23:42 PST and forward 2 about 00:45 PST. Box hours recorded for 042, 043, 052, 053.

Next: read job 055; `cmp/f2-scal-dev-vs-abf16.txt`, `cmp/f2-in-dev-vs-abf16.txt`; the T tables as the markers appear; the
ROWS and FIRST notes; copy rows to `/home/smarton/fasth3/data/flash-drift/`; result.json (`waiting` on `cmp/OK-f2afp32` or
`OK-refend` if the run ends first).

## State at 23:44 PST 12-13 (run 7238, after the 6th compaction)

Device arms, video velocity against the authors' fp32 (forward 1 rel / PCC; forward 2 with the authors' forward-1 output fed in):
- default HiFi2 (job 042): 6.83 % / 0.99772; 17.8 % / 0.98398
- no AdaLN tables (043): bit-identical to 042
- HiFi4 compute configs (052): 4.785 % / 0.998893; 15.79 % / 0.987338
- the authors' prompt rows fed in (053): 6.74 % / 0.997814; 17.60 % / 0.984334
- HiFi4 + no approximate math mode + the authors' prompt rows (055, `dev-hifi4x`): 4.82 % / 0.998795; 17.38 % / 0.984643
- default with the attention-half points (056, `dev-mid`, T1843_MID=all): 47 `blockNN.mid.pt` a forward
Box hours recorded for all six jobs.

Forward 1 per block, device default against the authors' bf16 run, video rel: proj_in 0.47 %; block00 2.82; 01 1.52;
02-17 flat 2.09-2.34; 18 3.20 (step); 19-20 3.2; 23 3.48; 24 3.68; 25 3.98; 26 4.51; 27 5.51; 28 6.50; 29 7.80; 30 10.61;
31 13.21; 32 15.87; 33 18.24; 34 21.32; 35 23.29; 36 20.50; 37 22.38; 38 24.74; 39 26.08; 40 27.89; 41 29.20; 42 29.60;
43 31.72; 44 27.62; 45 25.18; 46 22.43; 47 20.99; 48 17.48; 49 10.29; norm_out 12.69; proj_out 7.28 % (PCC 0.99748).
HiFi4 (052): blocks 02-17 1.48-1.81 %, 18 3.03, same growth to 30.36 % at block 43, proj_out 5.25 %.
Attention half against FF half (056, `cmp/hand-mid-f1.txt`): block00.mid 1.94 -> block00 2.82; block01.mid 4.25 -> 1.52;
block17.mid 2.23 -> 2.24; block18.mid 2.31 -> block18 3.20 (the step at block 18 is in the feed-forward half).
Early yardstick (the authors' bf16 against their fp32, slots 0-13 only, `cmp/f1-abf16-vs-afp32-early.txt`): block00 0.83 %,
01 0.54 %, 02-13 0.59-0.73 %. The yardstick of slots 14-49 is the open key number (does their bf16 also step at 18 and grow
to tens of percent at 30-43?).

Processes of mine on the box: the authors' bf16 control pid 2113660 (forward 2 ends about 23:59 PST, six forwards about
02:15 PST), the authors' fp32 block run pid 2113661 (forward 1 ends about 23:50 PST, forward 2 about 00:55 PST),
watcher a pid 2354453 (`watch1843.sh`, log `$Q/watch.log`), watcher b pid 2457196 (`watch1843b.sh`, arms dev-hifi4x and
dev-mid, log `$Q/watchb.log`). All end by themselves; never stop the two CPU runs.

Known issue: watcher a's yardstick compares (`f1-abf16-vs-afp32.txt`, `f2-...`) have no `--only` filter and compare all
~447 recorder points: slow on the loaded box. Hand compare limited to block outputs instead:
`cmpblk1843.py $Q/blk-text-s42-fp32/blocks-f1 $Q/ref-text-s42-bf16/blocks-f1 --only 'packed|proj_in|context_embedder|token_refiner|block[0-9]+$|norm_out|proj_out'`
to `cmp/hand-f1-abf16-vs-afp32.txt`; then `rows1843.py cmp/f1-dev-vs-afp32.txt cmp/hand-f1-abf16-vs-afp32.txt`.
`side1843.sh [-s v|a|t] T-a.txt T-b.txt` prints one stream's rel column of several tables side by side.

Next steps: (1) hand yardstick of forward 1 once the fp32 run has started forward 2; (2) notes ROWS forward 1, FIRST;
(3) `cmp/ref-bf16-vs-fp32-f2.txt` after OK-ref2 (about 00:00 PST) for ROWS authors bf16 vs fp32; (4) forward-2 table
against the authors' bf16 (`T-f2-dev-vs-abf16.txt`), clean one against fp32 after about 00:55 PST (`OK-f2afp32`);
(5) copy rows to /home/smarton/fasth3/data/flash-drift/; (6) obligation progress o913; (7) result.json: `waiting` on
`cmp/OK-f2afp32` if the fp32 forward 2 is not in by about 00:40 PST.

## State at 23:58 PST 12-13 (run 7238, after the 7th compaction)

Posted: `ROWS flash drift per block, forward 1` (23:50), `FIRST flash drift` (23:56), `DUE` (bf16 first signal 00:05,
forward-2 table against fp32 01:15 PST). Note to ltx-rt-mac (order 5689) filed as 51d88296e96a32b8 through
`ttp note --reply 77400dbb2bbde6a2` (the project is on another machine); its text: `tmp/note-ltx-rt-mac.txt`.

Yardstick (the authors' bf16 against their fp32), forward 1, video rel: block 14 0.75, 18 1.08, 26 1.37, 30 2.97,
35 8.02, 40 11.56, 43 13.80 (peak), 44 12.22, 45 11.20, 46 9.93, 47 9.23, 48 7.49, 49 4.23, norm_out 4.78,
proj_out 1.98 % (PCC 0.99981), audio_proj_out audio 1.02 %. Ours against the authors' bf16 is 2.3-3.7 times that at
every point (44-49: 2.25-2.43 times; norm_out 2.65; proj_out 3.7: our last two points keep more of the error than
the control, 12.69 -> 7.28 % against 4.78 -> 1.98 %; HiFi4 arm 10.97 -> 5.32 %).

Halves (`halves1843.py`; `cmp/halves-f1-dev-vs-abf16.txt` beside `cmp/halves-f1-abf16-vs-afp32.txt`), video, each
half's own contribution, ours against the authors' bf16 / the control, rel %:
block: attention half | feed-forward half
00: 2.07 / 0.42 | 1.85 / 0.83      01: 4.37 / 0.96 | 1.06 / 0.50     02: 4.62 / 0.63 | 5.07 / 1.55
10: 5.43 / 0.99 | 5.78 / 5.31      17: 4.26 / 0.94 | 4.31 / 1.96     18: 5.01 / 1.20 | 6.62 / 2.11
19: 4.32 / 1.07 | 6.63 / 2.32      26: 5.82 / 1.28 | 5.37 / 1.58     30: 10.87 / 2.84 | 14.96 / 4.22
35: 20.04 / 7.18 | 24.34 / 8.66    40: 37.00 / 16.26 | 46.79 / 20.18  43: 31.25 / 14.05 | 36.84 / 16.37
Reading: in blocks 1-19 the attention half is 4-7 times the control, the feed-forward half 1.1-3 times.

Device job 067 (sent 23:55 PST, `send1843.sh f1 dev-hifi4mid T1843_HIFI4=1 T1843_MID=all`): HiFi4 with half-block
points; picker said yyz2-c21u08, sent to yyz2-d30u08 by the reason line above (tree, weights, reference states and
venv of this compare sit only there). When `dev-hifi4mid/job.rc` is 0: box hours, then
`halves1843.py ref-text-s42-bf16/blocks-f1 dev-hifi4mid/blocks-f1 0,1,2,10,17,18,19,26,30,35,40,43 --points dev-hifi4mid/points.json`
to `cmp/halves-f1-hifi4mid-vs-abf16.txt` and read the attention column against the table above.

Running on the box (mine, never stopped): bf16 control pid 2113660 (forward 2 ends about 00:02, six forwards about
02:15 PST), fp32 per-block run pid 2113661 (forward 2 ends about 01:00 PST), watcher a 2354453 (stage f1afp32,
unfiltered), watcher b 2457196, hand compare `cmp/hand-f1-dev-vs-afp32.txt` (+ `T-`).

Next: (1) when `ref-text-s42-bf16/forward01.pt` exists: `cmpref1843.py ref-text-s42-fp32 ref-text-s42-bf16` to
`cmp/hand-ref-bf16-vs-fp32-f2.txt` and the note `ROWS flash authors bf16 vs fp32: f1..f2 ...`; (2) read
`T-hand-f1-dev-vs-afp32.txt`; (3) job 067 halves; (4) at `cmp/OK-f2afp32`: `T-f2-dev-vs-afp32.txt` and the note
`ROWS flash drift per block, forward 2`; (5) at the end of the bf16 run the six-forward ROWS note, obligation o913
receipt, final hand-off. Open ideas: one-key arms (SDPA, QKV, FF-up alone at HiFi4: needs a key in drive1843.py),
the authors' fp32 proj_out applied to our norm_out dump.
Orders 5688 and 5689 reached this run cut at 500 characters (context gap).

## State at 00:10 PST 12-14 (run 7238, after the 8th compaction: hand-off `waiting`)

**The authors' bf16 against their fp32, 6 steps, text seed 42** (`cmp/hand-ref-bf16-vs-fp32-f1f2.txt`; the authors' files count
from 0, `cmpref1843.py` now starts at `forward00.pt`, its "forward" 0 is forward 1):

| forward | video velocity PCC | error | audio velocity PCC | error | input error | latent after, PCC | error |
|---|---|---|---|---|---|---|---|
| 1 | 0.999809 | 1.97 % | 0.99995 | 1.02 % | 0 | 1.000000 | 0.064 % |
| 2 | 0.984967 | 17.18 % | 0.99986 | 1.67 % | 0.064 % | 0.999830 | 1.85 % |

Posted as the `ROWS flash authors bf16 vs fp32` note at 00:08 PST. Forwards 3-6 come with the bf16 run's end (about 02:15 PST;
watcher a's last stage writes the six-forward table, marker `cmp/OK-refend`).

**What it says beside ours.** Forward 2 with the authors' forward-1 output fed in: ours 17.8 % (PCC 0.98398), HiFi4 15.8 %
(0.98734). The control is 17.2 % (0.98497) from an input only 0.064 % off. So at forward 2 our device sits at the control's
level: no excess of ours, no port difference. Our excess is at forward 1 only: 6.83 % (HiFi4 4.79 %) against 1.97 %.

**Forward 1, video, ours against the authors' fp32, rel % (PCC) | the control | ratio** (`cmp/T-hand-f1-dev-vs-afp32.txt`):
block00 2.73 (0.99963) | 0.83; 01 1.41 | 0.54; 17 2.17 (0.99977) | 0.81 | 2.7; 18 3.06 | 1.08 | 2.8; 26 4.28 | 1.37 | 3.1;
30 10.14 | 2.97 | 3.4; 35 22.49 | 8.02 | 2.8; 40 27.18 | 11.56 | 2.4; 43 30.91 (0.95224) | 13.80 | 2.2; 46 21.87 | 9.93 | 2.2;
49 9.96 | 4.23 | 2.4; norm_out 12.16 | 4.78 | 2.5; proj_out 6.83 (0.99772) | 1.98 | 3.5. Ours against their bf16 is within
0.1-0.8 points of ours against their fp32 at every block: our error is not the same rounding as theirs, it sits on top.

**Device jobs: none may be sent now.** Update of 00:01 PST (order 5706): no further device job before
`/home/smarton/fasth3/data/broker-sender-proof.txt` says PASSED (task 1857 writes it; absent at 00:07 PST); yyz2-d30u08's
device is reported down since 23:48 PST (recovery owner Quad, no reset by us). Job 067 (HiFi4 with half-block points,
`dev-hifi4mid`) was still queued, so it was withdrawn at 00:03 PST (`tt-device-mcp kill 067`: "Job 067 cancelled"); it never
ran, no box hours. This run did not run the two-job sender proof (its kit is not named in what reached me; task 1857 has it).

**Running on the box (CPU only, all end by themselves, never to be stopped):** bf16 control pid 2113660 (at forward 3 of 6);
fp32 per-block run pid 2113661 (forward 2 ends about 01:00 PST); watcher a 2354453 (stages f1afp32, ref2, f2afp32, refend);
watcher b 2457196; watcher c 2741064 (its step 1 is done; step 2 waits for `dev-hifi4mid/job.rc`, ends after 3 h).
Box load 89 on 64 cores at 00:07 PST, so the watcher's stages run late.

**Next wake, in this order:**
1. `ls $Q/cmp | grep OK-`; read `cmp/T-f2-dev-vs-afp32.txt` (and `T-f2-dev-vs-abf16.txt`), post
   `ROWS flash drift per block, forward 2: ...`; rsync `cmp/*.txt` to `/home/smarton/fasth3/data/flash-drift/t1843/cmp/`.
2. When the bf16 run has ended: `cmpref1843.py ref-text-s42-fp32 ref-text-s42-bf16` (or watcher a's refend table), post the
   six-forward `ROWS flash authors bf16 vs fp32` note.
3. Device job only if the proof file says PASSED: `send1843.sh f1 dev-hifi4mid T1843_HIFI4=1 T1843_MID=all
   T1843_SLOTS=0,1,2,10,17,18,19,26,30,35,40,43` once yyz2-d30u08's broker answers (tree, weights and reference states are
   only there); watcher c reads it if it still runs, else `halves1843.py ref-text-s42-bf16/blocks-f1 dev-hifi4mid/blocks-f1
   <slots> --points dev-hifi4mid/points.json`. Optional: one-key arms (SDPA, QKV, FF-up alone at HiFi4).
4. `ttp obligation progress o913` near 01:50 PST; `ttp obligation receipt o913` once both ROWS notes of forward 2 and the
   six-forward control are posted; then the `done` hand-off with the fix as a code follow-up.

**Reading corrected at 00:12 PST.** The FIRST note of 23:56 PST said the model amplifies forward-1 error at forward 2. The
fed-in runs say more exactly: forward 2's error arises inside forward 2 (ours had the authors' own forward-1 output as input
and is still 17.8 % off; the authors' bf16 is 17.2 % off from an input 0.064 % off). Forward 2 is about 9 times more
sensitive to bf16 rounding than forward 1, in the authors' code as in ours, and HiFi4 matmuls move it little (15.8 %).
The fix entry (code follow-up) goes into the `done` hand-off, after task 1792's flicker read of the authors' bf16 clip.

## State at 00:36 PST 12-14 (run 7270): order 5718, block 0 inputs read

**Order 5718 (00:10 PST update):** read our excess at the input of block 0, tensor by tensor, before further block arms;
send both tables to ltx-rt-mac, which owns the diagnosis now. Done: the read, the ROWS note (00:29 PST), both tables to
ltx-rt-mac (`ttp note --reply a63c65cbf6b9ebc4`, ids c9c70816f1d40058 and d8b917cb2f2d2131, plus aa444558eea30ad7 that
corrects their time stamp to 00:29 PST).

**Corrected fact (task 1792, 23:59 PST):** our clip's still-area flicker is 1.30 times the authors' fp32 clip with no codec
loss, not 3.85.

**Proof file:** `/home/smarton/fasth3/data/broker-sender-proof.txt` says PASSED (task 1857, 00:05 PST): device jobs may go
again; collect only after the probe exits 0 (`send1843.sh` does so).

**Job 070** (yyz2-d30u08 broker, `dev-b0in`, `T1843_SLOTS=0` with the block-0 input dump): rc 0 after 89 s, 13 points,
no errors; booked with `tt-project/harness/bin/fasth3-box-hours`. Dumps: `dev-b0in/blocks-f1/block00.in.*.pt`
(mod0..5, rope_cos, rope_sin, adaln_indices, tilerow0, tilerow1, norm1_w, norm2_w).

**Block 0 inputs, forward 1, seed 42, rel L2 % against the authors' fp32: ours on the device | the authors' bf16 | ratio**
(tables: `/home/smarton/fasth3/data/flash-authors-ref/rows/t1843-block0-inputs-f1.txt`, per block
`.../t1843-per-block-f1-dev-vs-afp32.txt`; raw `cmp/b0in.txt`, `cmp/b0in-rope.txt`, `cmp/b0in-ropelay.txt`):
- start latent 0.166 | 0 (ours a bf16 upload); text encoder rows 1.163 | 0; timestep, tags, position ids equal.
- (a) proj_in 0.475 | 0 as run, 0.166 once cast to bf16 for their blocks | 2.9 (ours bf16 on the device, theirs fp32).
- (e) audio_proj_in 0.468 | 0.166 cast | 2.8.
- (b) token_refiner 2.16 | 0.62 | 3.5 (bf16 both); with the authors' prompt rows (job 055) 1.32 against their bf16.
- (c) temb 4.7e-5 | 0 (fp32 both); modulation rows a token 0.23-0.55 | 0.16-0.44 | 1.2-2.0 (bf16 tables both).
- (d) RoPE cos/sin bit-equal (ours 128 columns: the same 48 frequencies as pairs + 32 pass-through; the Q/K weight
  columns are permuted the same way, `rope_channel_permutation`).
- block 0 output: text 2.16 / video 2.73 / audio 1.71 | 0.70 / 0.83 / 0.34 | 3.1 / 3.3 / 5.0.
- other arms: HiFi4 (job 053) proj_in 0.25, block 0 video 2.61 against their bf16 (default 2.82); the authors' prompt rows
  leave block 0 video at 2.82.

**Verdict by the rule of order 5718.** Picture, audio and text inputs carry about 3 times the bf16 error, so part of the
fault sits before the blocks (our bf16 projections on the device where the authors keep fp32; our text rows 1.16 % off
before the embedder). Time embedding, RoPE and modulation are clean. But the inputs do not explain block 0's output:
HiFi4 halves the proj_in error and block 0 moves only 2.82 to 2.61, and the authors' prompt rows leave it at 2.82. Most of
the excess is made inside block 0 (device arithmetic of the block).

**Step values at forward 2: equal.** t video 0.01734405755996704, audio 0.06594502925872803; r video 0.0853574275970459,
audio 0.27182328701019287, same floats both sides; temb rel 0.004 %; timestep indices equal on all 32712 rows
(`cmp/f2-scal-dev-vs-abf16.txt`).

**Scripts added:** `b0in1843.py` (block 0 input compare; `venv/bin/python -I bin1843/b0in1843.py [DEV] [all|old|casts|mod|rope|tile]`),
`ropelay1843.py` (RoPE column layout); `drive1843.py` got `_raw_point` / `_b0_inputs` (dump at kept block 0).

**Box at 00:27 PST:** fp32 block run at forward 2 block 28/50; bf16 control at forward 3 block 28/50; marker so far only
`cmp/OK-f1abf16`.

**Next, in this order:**
1. Optional arm (announced in the ROWS note): feed the authors' projections (their fp32 `packed` cast to bf16) into our
   block 0 on the device, to measure how much of block 0's excess comes from its inputs. Needs a driver key and one
   broker job (about 90 s).
2. `cmp/OK-f2afp32`: read `cmp/T-f2-dev-vs-afp32.txt`, post `ROWS flash drift per block, forward 2: ...`.
3. `cmp/OK-refend` (about 02:15-02:40 PST): six-forward `ROWS flash authors bf16 vs fp32` note.
4. `ttp obligation progress o913` by 01:50 PST; receipt once the notes of 2 and 3 are posted; hand-off with the fix as a
   code follow-up.

## State at 00:41 PST 12-14 (run 7270, after the 4th compaction)

Done since 00:36 PST:
- Notes to ltx-rt-mac (reply a63c65cbf6b9ebc4): c9c70816f1d40058 (per-block table), d8b917cb2f2d2131 (block 0 inputs),
  aa444558eea30ad7 (correction: the stamp in both reads 00:29 PST 12-14, not 08:29).
- New arm `dev-b0feed` (commit d429b5a43d26): `T1843_FEED_PACKED=ref-text-s42-bf16` puts the authors' block input
  (token_refiner, audio_proj_in, proj_in rows of that run, rounded to bf16) in place of ours before block 0, forward 1,
  and refuses to go on unless the device holds exactly what was fed (`dev-b0feed/feed-packed.json`).
  Broker job 074 on yyz2-d30u08, sent 00:36:02 PST, slots 0,1,2,10,19,30,40,46. It ends PARTIAL (job.rc 7) by design.
  Untested on a device until it runs: `hidden.layout` / `hidden.dtype`, the two-axis upload, the read-back check.
- `b0feed1843.sh` on the box (`bin1843/`): once `dev-b0feed/job.rc` is there, `nice -n 19 bash bin1843/b0feed1843.sh`
  writes `cmp/T-f1-dev-b0feed-vs-{afp32,abf16}.txt` and `cmp/OK-b0feed`.
- Forward 2 (the authors' forward-1 output fed in), ours against the authors' bf16, video rows, rel L2 %
  (`cmp/T-f2-dev-vs-abf16.txt`): block 0 1.93 (text 1.75, audio 1.57), 1 1.19, 10 2.22, 19 3.08, 30 9.88, 40 31.7,
  46 36.6, norm_out 41.9, velocity 23.1 (PCC 0.9727), audio velocity 3.73. Fits two independent errors of 17-18 %
  against fp32 each. Not yet in a ROWS note: it goes with the fp32 side (`cmp/T-f2-dev-vs-afp32.txt`).

Exact next steps:
1. Job 074: `ssh yyz2-d30u08 'cat /mnt/raid/smarton/fasth3-t1843/dev-b0feed/job.rc'` after the broker says it ended;
   book `fasth3-box-hours add yyz2-d30u08 1843 <s> "block-0 fed-input arm (broker job 074, rc N)"`; run b0feed1843.sh;
   read block 0 against fp32: near 2.7 % = all block arithmetic, near 0.83 % = the inputs matter. One row note, and a
   short follow-on to ltx-rt-mac.
2. `cmp/OK-f2afp32` (about 01:00-01:10 PST): read `cmp/T-f2-dev-vs-afp32.txt`, post
   `ROWS flash drift per block, forward 2: ...`; rsync `cmp/*.txt` to `/home/smarton/fasth3/data/flash-drift/t1843/cmp/`.
3. `cmp/OK-refend` (about 02:15-02:40 PST): six-forward `ROWS flash authors bf16 vs fp32: f1..f6 ...` with the final
   latent and clip rows; then the reading and `ttp obligation receipt o913`.
4. `ttp obligation progress o913` by 02:30 PST.

## State at 01:28 PST 12-14 (run 7289)

Done in this run:
- Update of 00:58 PST acked (no new CPU render on yyz2-d30u08; a render in state T is paused, never restart or signal
  it; no device job on yyz2-c21u08 before tt-buddy's note).
- Job 074 (`dev-b0feed`): rc 0 after 86 s, job.rc 7 by design, 20 points, `on_device_equals_fed: true`. Box hours booked.
  Fed arm, forward 1: block 0 against fp32 text 1.73 % (control 0.70), audio 1.66 (0.34), video 2.75 (0.83); as served
  2.16 / 1.71 / 2.73. Against the authors' bf16 with bit-equal inputs: t 1.40, a 1.63, v 2.87 %. Later points barely
  move (block 30 v 9.92, 40 28.51, velocity 6.41 against 6.83 as served). So the forward-1 excess is made inside the
  blocks on the device, not by the inputs. Note posted 01:14 PST (`ROWS flash block0 fed arm`).
- Forward 2 against the authors' fp32 with the control beside it: `cmp/T-hand2-f2-dev-vs-afp32.txt` (made by hand from
  `cmp/hand-f2-dev-vs-afp32.txt`, `hand2.sh`, and watcher a's `cmp/f2-abf16-vs-afp32.txt`). Video rel % (control):
  block 0 1.87 (0.80), 1 1.16 (0.60), 10 2.36 (0.75), 19 3.05 (1.29), 26 4.03 (2.01), 30 9.02 (4.86), 35 21.95 (13.97),
  40 31.09 (23.21), 43 35.63 (26.98), 46 32.44 (26.77), 49 23.28 (21.15), norm_out 34.65 (32.82), velocity 17.81
  (17.36, PCC 0.98398), audio velocity 4.17 (1.67). Ours is 2-3 times the control up to block 29, then the gap closes.
  `ROWS flash drift per block, forward 2` posted 01:19 PST.
- Tables copied to blx04: `/home/smarton/fasth3/data/flash-drift/t1843/cmp/` (66 files) and
  `/home/smarton/fasth3/data/flash-authors-ref/rows/t1843-per-block-f2-dev-vs-afp32.txt`,
  `t1843-block0-fed-f1-dev-vs-afp32.txt`.
- Follow-on to ltx-rt-mac: e5702c173778c4c0 (01:24 PST). `ttp obligation progress o913` recorded 01:25 PST.
- Broker job 096 on yyz2-d30u08, sent 01:18:56 PST: `send1843.sh f1 dev-hifi4mid T1843_HIFI4=1 T1843_MID=all
  T1843_SLOTS=0,1,2,10,17,18,19,26,30,35,40,43`. Watcher c (pid 2741064, ends about 02:39 PST) writes
  `cmp/halves-f1-hifi4mid-vs-abf16.txt` only when `dev-hifi4mid/job.rc` is 0; with job.rc 7 run by hand:
  `venv/bin/python -I bin1843/halves1843.py ref-text-s42-bf16/blocks-f1 dev-hifi4mid/blocks-f1
  0,1,2,10,17,18,19,26,30,35,40,43 --points dev-hifi4mid/points.json` (nice 19, 4 threads) and set it beside
  `cmp/halves-f1-*mid*` of the HiFi2 arm (block 0 attention half 2.07 / control 0.42, feed-forward half 1.85 / 0.83).

Exact next steps:
1. Job 096: after it ends, `cat dev-hifi4mid/job.rc`, book box hours
   (`fasth3-box-hours add yyz2-d30u08 1843 <s> "forward 1 at HiFi4 with half-block points (broker job 096, rc N)"`),
   read the halves, one row note: which half HiFi4 repairs.
2. `cmp/OK-refend` (about 02:30 PST, later if the re-timing task pauses the render: state T = still waiting): six-forward
   `ROWS flash authors bf16 vs fp32: f1..f6 ...` with the final latent and clip rows; the reading; `ttp obligation
   receipt o913`; hand-off `done` with the fix as a code follow-up.

## State at 01:40 PST 12-14 (run 7289, after the 3rd compaction)

Done since 01:28 PST:
- Broker job 096 (`dev-hifi4mid`, HiFi4 with half-block points, 12 slots) ended clean: 108 s, job.rc 7 (partial by
  design), box hours booked 01:26 PST. Two device runs at HiFi4 give bit-equal block outputs (blocks 2, 10, 19, 30,
  proj_in checked), so the device is deterministic run to run.
- Watcher d (`watch1843d.sh`) ended 01:31 PST. Its `cmp/halves-f1-hifi4mid-d-vs-abf16.txt` is WRONG in the attention
  half and input rows of blocks 10, 17, 26, 30, 35, 40, 43: `halves1843.py` takes a block's input from the last
  earlier block the folder has, and `dev-hifi4mid` has only 12 slots. Use
  `cmp/halves-f1-hifi4mid-merged-vs-abf16.txt` instead (side B = `dev-hifi4mid-merged/blocks-f1`: links to all of
  `dev-hifi4/blocks-f1` plus the 12 `.mid.pt` files). Compact table: `halvestab1843.py LABEL=FILE ... --stream video`.
- HiFi4 halves, forward 1, video, each half's own contribution against the authors' bf16, rel %,
  HiFi4 | HiFi2 | control (authors' bf16 against fp32):
  b0 attn 1.92 | 2.07 | 0.42, ff 1.53 | 1.85 | 0.83;  b1 attn 4.24 | 4.37 | 0.96, ff 0.90 | 1.06 | 0.50;
  b2 attn 2.48 | 4.62 | 0.63, ff 2.80 | 5.07 | 1.55;  b10 attn 5.32 | 5.43 | 0.99, ff 5.82 | 5.78 | 5.31;
  b17 attn 3.77 | 4.26 | 0.94, ff 4.04 | 4.31 | 1.96;  b18 attn 4.60 | 5.01 | 1.20, ff 6.85 | 6.62 | 2.11;
  b19 attn 3.97 | 4.32 | 1.07, ff 5.45 | 6.63 | 2.32;  b26 attn 5.10 | 5.82 | 1.28, ff 5.14 | 5.37 | 1.58;
  b30 attn 10.20 | 10.87 | 2.84, ff 14.20 | 14.96 | 4.22;  b35 attn 18.95 | 20.04 | 7.18, ff 23.10 | 24.34 | 8.66;
  b40 attn 35.45 | 37.00 | 16.26, ff 44.84 | 46.79 | 20.18;  b43 attn 29.70 | 31.25 | 14.05, ff 37.03 | 36.84 | 16.37.
  Reading: HiFi4 on every matmul moves a block's halves by 5-10 % only (block 2 apart). The attention half stays 4-5
  times the control. So matmul fidelity is not what makes the excess inside the blocks; HiFi4's gain at the velocity
  (6.83 -> 4.79 %) is made at norm_out / proj_out (12.69 -> 7.28 % at HiFi2, 10.97 -> 5.32 % at HiFi4).
- Code read at 721c4cfd08d2 (a subagent's read, NOT measured): the attention op (SDPA) runs with
  `fp32_dest_acc_en=False` (scores, row sums and the running output kept in bf16 over the key chunks;
  attention_minimax_h3.py:349-354, ring_joint_sdpa_program_factory.cpp:2513-2517) and its softmax uses an approximate
  exp that is hard-coded in the kernel (sdpa/device/kernels/compute/compute_streaming.hpp:385, 997); no env key and
  not the HiFi4 arm reaches either. to_out, ff2 and adaln_proj have no fidelity key (HiFi2). Weights are bf16
  everywhere (no bfp8). These are the candidates for the attention half; a split inside the attention half would
  prove it.
- Control, free-running, forwards 1-4 (`cmp/ref-bf16-vs-fp32-f1-f4.txt`), the authors' bf16 against their fp32:
  velocity PCC 0.999809, 0.984967, 0.960182, 0.963160 (rel 1.97, 17.18, 28.00, 26.93 %); audio velocity PCC
  0.99995, 0.99986, 0.99883, 0.99818; latent after forward 4 PCC 0.961904 (rel 27.3 %). Ours free-running
  (task 1792): 0.9977, 0.9503, 0.9261, 0.9352, 0.9244, 0.9046, final latent 0.880.
- Control pid 2113660: forward 5 at block 28 of 50 at 01:36 PST; forward 5 ends about 01:55, forward 6 about 02:32,
  then the decode. Wake probe of this run's hand-off: `tt-project/t1843/probe1843c.sh` (exit 0 at `cmp/OK-refend`
  or after 04:30 PST; a paused render, state T, just means still waiting).

Exact next steps:
1. Post the notes (HiFi4 halves row; `ROWS flash authors bf16 vs fp32: f1..f4`), follow-on to ltx-rt-mac
   (`ttp note --reply a63c65cbf6b9ebc4`, under 1000 characters), `ttp obligation progress o913`.
2. At `cmp/OK-refend`: `cat cmp/ref-bf16-vs-fp32-end.txt` on the box: `ROWS flash authors bf16 vs fp32: f1..f6 ...`
   with the final latent row and the clip rows (the control's clip in `ref-text-s42-bf16/`; the authors' fp32 clip
   on blx04 under `/home/smarton/fasth3/data/flash-authors-ref/`); the final reading; `ttp obligation receipt o913`;
   rsync `cmp/*.txt` to `/home/smarton/fasth3/data/flash-drift/t1843/cmp/`; hand-off `done`, `no_push`, with the fix
   as `kind: code` follow-ups (proj_out / norm_out at HiFi4; SDPA fp32 accumulation and exact exp behind a switch,
   each with its measured cost and the split that proves it).

01:42 PST: step 1 of the next steps is done (two ROWS notes; note a9f5d620d0cbc305 to ltx-rt-mac; o913 progress at
01:41 PST, next by 03:41 PST). Control at forward 5, block 32 of 50 at 01:38 PST (forward 6 ends about 02:22 PST, then
the decode). Run 7289 handed off `waiting` on `tt-project/t1843/probe1843c.sh`. Left: step 2 only.

## State at 02:05 PST 12-14 (run 7302): block 0 step read, order 5751 (plan, rule; nothing measured yet)

Order (the 01:45 PST update, message id 5751): read block 0 step by step with the fed inputs of job 074, ours against the
authors' fp32 beside their bf16; the first step where ours jumps above bf16 names the op; table to ltx-rt-mac and the chat
(about 03:30 PST); no fix proposed, nothing on ltx-rt. Done at 01:50 PST: `DUE flash block0 steps:` note, note
0793ab031d9dfae3 to ltx-rt-mac.

**Rule, written before any row is read:** a step "jumps above bf16" when, on the video rows, ours against the authors'
fp32 is over 1.5 times the authors' bf16 against their fp32 AND more than 0.2 points (rel err %) above it. The first step
in execution order that meets it is the named one. Text and audio rows are shown beside it; if only they meet it, say so.

Steps readable on the device (block 0, forward 1, untraced read forward):
1. norm1 + modulation: one fused op (`DistributedRMSNorm` with dynamic weight/bias); raw norm1 is not separately readable.
2. q, k, v after `to_qkv` (one fused all-gather + matmul, three outputs).
3. q, k after `norm_q` / `norm_k`: one fused op each (per-head RMSNorm + head split + RoPE); after-norm and after-rotary
   are not separately readable; output head-split `[B, 14 local heads, N, 128]`, channels in `rope_channel_permutation` order.
4. attention product and softmax: inside the SDPA kernel (ring joint SDPA), not readable. Read instead: the SDPA output
   (the input of `to_out`, heads concatenated).
5. `to_out`: on the real path the gated residual add is in the matmul epilogue; the raw projection is read by a guarded
   beside call of the same layer without the addcmul arguments.
6. first residual add: `block00.mid`.
7. norm2 + modulation: fused as 1.
8. ff first layer + activation: one op (SwiGLU in the matmul epilogue); only "after the activation" (width 14336) is readable.
9. ff second layer: fused with reduce-scatter + gated residual; raw by a guarded beside call of `RowParallelLinear.forward`.
10. second residual add: `block00`.

Plan: (a) `drive1843.py` hooks behind `T1843_B0STEPS=1`; job `send1843.sh f1 dev-b0steps T1843_FEED_PACKED=ref-text-s42-bf16
T1843_SLOTS=0 T1843_MID=0 T1843_B0STEPS=1`. (b) `b0steps1843.py` on yyz2-d30u08 (CPU, nice 19, 16 threads): the authors'
block 0 alone, fp32 on `blk-text-s42-fp32/blocks-f1` and bf16 on `ref-text-s42-bf16/blocks-f1`, every step saved on a row
sample (all text, all audio, every 5th video row), self-checked against the saved block 0 points. (c) `b0cmp1843.py`: table.
After the table: step-value line (equal), then the control's forwards 3-6 (`cmp/OK-refend`, forward 6 about 03:03 PST).

## State at 02:14 PST 12-14 (run 7302): block 0 step read, both sides ran

- Device side: job 108 on yyz2-d30u08 (`dev-b0steps`, `T1843_FEED_PACKED=ref-text-s42-bf16 T1843_SLOTS=0 T1843_MID=0
  T1843_B0STEPS=1`, mode f1), sent 02:07 PST, completed about 02:14 PST (198 s). The hooks are in `drive1843.py`
  (`_b0_arm`, `_b0_step`, `_b0_disarm`), nothing on ltx-rt. Points `$Q/dev-b0steps/blocks-f1/block00.s.<name>.pt`:
  norm1mod, q, k, v (after to_qkv), qn, kn (after norm + rotary, our permuted channels, head-major), sdpa (the input
  of to_out), to_out (beside call without the fused gate), norm2mod, ff1 (after the activation), ff2 (beside call),
  plus block00.mid and block00. Facts (classes, dtypes, kernel configs, SDPA op as called): `blocks-f1/b0steps.json`.
- Authors' side: `b0steps1843.py` (their block 0 alone with the run's saved inputs and modulation tables, hooks on
  every step, CPU, nice 19, 16 threads), pid 61260 on the box, started 02:09 PST; outputs `$Q/b0steps-fp32/` and
  `$Q/b0steps-bf16/` (`<step>.pt`, `facts.json` with the self-check against the run's saved points, `DONE`).
  Steps: in, norm1, norm1mod, q, k, v, qn, kn, qr, kr, sdpa, to_out, mid, norm2, norm2mod, ffproj, ff1, ff2, out.
- Next: write `b0cmp1843.py` (table by the rule above; q/k/qn/kn compared through `rope_channel_permutation(128, 96)`
  per head), run it on the box (nice 19), copy the table to blx04 `/home/smarton/fasth3/data/flash-drift/`, post the
  `FIRST flash block0 steps:` and `ROWS flash block0 steps:` lines, send the table and a five-line reading to
  ltx-rt-mac (thread 099500074bcf7011 / 0793ab031d9dfae3), `ttp obligation progress o913`, book job 108's box hours.
  Then the step-value line (equal) and the control's forwards 3-6 once `cmp/OK-refend` exists.

## State at 02:32 PST 12-14 (run 7302): block 0 step table written

- Table: `tt-project/t1843/cmp/b0steps.txt` (copy), on blx04 `/home/smarton/fasth3/data/flash-drift/t1843/cmp/b0steps.txt`
  sha256 ffb32715ce26892d660834bf0d0da240d834e4118f3616b955619c5864eae319 (`b0steps.json` beside it,
  sha256 d925e8541a591a07e682735f2ef7c34fce823f11b253e460751da3773eb2d05a); on the box `$Q/cmp/b0steps.txt`.
  Made by `b0cmp1843.py` (`--fp32 $Q/b0steps-fp32 --bf16 $Q/b0steps-bf16 --dev $Q/dev-b0steps/blocks-f1
  --weights $Q/weights --out $Q/cmp/b0steps`), log `$Q/b0cmp.log`.
- Table A (as run, video, ours vs fp32 | their bf16 vs fp32): input 0.166 | 0.166; norm1+mod 0.573 | 0.519; to_q
  0.463 | 0.300; to_k 0.482 | 0.290; to_v 0.681 | 0.344 (first by the written rule: 1.98 x, +0.34 points); norm_q+rot
  0.509 | 0.469; norm_k+rot 0.473 | 0.452; SDPA out 2.218 | 0.474 (4.7 x; text 2.58 | 0.58, audio 4.43 | 0.50);
  to_out 2.006 | 0.439; first add 1.888 | 0.461; norm2+mod 1.580 | 0.925; ff1+act 3.190 | 1.505; ff2 2.682 | 1.309;
  block out 2.753 | 0.832.
- Table B (each op's own error: the authors' fp32 op on that side's own input, video, ours | their bf16): norm1+mod
  0.627 | 0.287; to_q 0.351 | 0.165; to_k 0.349 | 0.167; to_v 0.369 | 0.166; norm_q+rot 0.239 | 0.303; norm_k+rot
  0.240 | 0.302; SDPA 2.161 | 0.171 (12.7 x; text 2.43 | 0.17, audio 4.59 | 0.17); to_out 0.352 | 0.169; first add
  0.480 | 0.237; norm2+mod 0.682 | 0.355; ff1+act 0.766 | 0.341; ff2 0.362 | 0.167; second add 0.434 | 0.206.
- Reading: every op of ours but one has an own error about 2 x the authors' bf16 (the norm + rotary steps 0.8 x).
  The one is the SDPA: `ttnn.transformer.ring_joint_scaled_dot_product_attention`,
  models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py:905, q/k/v bf16, compute kernel config
  HiFi2, math_approx_mode False, fp32_dest_acc_en False (lines 349-354), SDPAProgramConfig q_chunk 256, k_chunk 512,
  exp_approx_mode False (lines 558-565). The rule's first step, to_v, is the to_qkv matmul (ColParallelLinear,
  attention_minimax_h3.py:817-830, bf16, HiFi2, math_approx_mode True, fp32_dest_acc_en True, packer_l1_acc True):
  its own error 0.369 is the level of every device matmul here (to_out 0.352, ff2 0.362).
- Route to the box dropped once at about 02:26 PST (port 2251 refused), back at the next try.
- Next: FIRST / ROWS note lines, the note to ltx-rt-mac (path, sha256, five lines, no fix), obligation progress;
  the order's weights check of to_qkv (job 108 saved only shape and dtype: one short broker job with a readback
  hook, or a follow-up); the step-value line (equal); the control's forwards 3-6 once `$Q/cmp/OK-refend` exists.

## State at 02:36 PST 12-14 (run 7302): weights readback job 129 queued

- Order 5751 step 3 owes the weights of the rule's first op (to_v = the `to_qkv` matmul) as held on the device
  against the checkpoint. Kit change for it: `T1843_WREAD=1` (drive1843.py `_b0_weights`, devjob1843.sh and
  send1843.sh pass it through); it only reads `ttnn.get_device_tensors(part.weight.data)` and saves one file per
  distinct device copy plus `b0weights.json`.
- Broker job 129 on yyz2-d30u08, OUTNAME `dev-b0w`, sent 02:32:13 PST, queued at 02:33 PST (expected 200-230 s
  once it starts). Its files: `/mnt/raid/smarton/fasth3-t1843/dev-b0w/blocks-f1/` (`b0weights.json`,
  `block00.w.<role>.<weight|bias>.devNN.pt`). Hours NOT booked yet:
  `tt-project/harness/bin/fasth3-box-hours add yyz2-d30u08 1843 <seconds> "t1843 job 129 to_qkv weights readback"`.
- Compare script: `tt-project/t1843/wcmp1843.py` (on the box in `bin1843/`). Run, CPU only:
  `cd /mnt/raid/smarton/fasth3-t1843 && nice -n 19 venv/bin/python -I bin1843/wcmp1843.py --dev dev-b0w/blocks-f1 --weights weights --out cmp/b0weights`
  It writes `cmp/b0weights.txt` and `.json`: channels bit-equal to the checkpoint row cast to bf16, the layout,
  bias present or not.
- Coordinator update of 02:30 PST (user order o928, user msg 5771: one LightX2V device job, forward 1 against the
  kept CPU forward, read per block like the Flash table): task 1876 holds it and copies this folder's kit. Nothing in
  this task's plan changes for it; the kit is committed here so it can copy it.
- Next, in order: (1) job 129 done -> book hours, run wcmp1843.py, post the line and a short reply to ltx-rt-mac
  (thread 099500074bcf7011, under 1000 characters, no fix proposed); (2) note line: step values at forward 2 equal
  (message id 5667); (3) once `cmp/OK-refend` exists (`tt-project/t1843/probe1843c.sh`, about 03:03 PST): read
  `cmp/ref-bf16-vs-fp32-end.txt`, post `ROWS flash authors bf16 vs fp32:`, rsync `cmp/*.txt` to
  `/home/smarton/fasth3/data/flash-drift/t1843/cmp/`; (4) `ttp obligation progress o913` / `receipt`; result.json
  by about 03:18 PST.

## State at 02:41 PST 12-14 (run 7302): weights readback and fp32 final heads done

- **Weights of block 0's to_qkv as held on the device (job 129, 85 s, hours booked; `cmp/b0weights.txt`,
  sha256 e963af03...)**: 21504 of 21504 output channels bit-equal to the checkpoint's to_q / to_k / to_v rows (the
  checkpoint stores bf16, so there is no cast loss and the authors' fp32 run uses the same values); no bias on the
  device and none in the checkpoint; 4 distinct copies (heads 0-13, 14-27, 28-41, 42-55), each held by 8 devices;
  q and k with the rotary pairs interleaved, v in checkpoint order. norm_q, norm_k, norm1, norm2 weights bit-equal
  too. No hook error. So the to_v row's own error (0.37 % against the authors' bf16 0.17 %) is the device matmul's
  arithmetic, not its weights.
- **fp32 final heads on saved norm_out dumps (ltx-rt-mac's request, note 099500074bcf7011; `head1843.py`,
  `cmp/head-fp32.txt`, sha256 a7dfa210...)**, forward 1, against the authors' fp32, rel err %:
  proj_out, video rows: ours norm_out in 12.16, as run 6.83, the authors' fp32 head on our norm_out 6.75, the head's
  own error 0.37; authors' bf16: 4.78, 1.98, 1.98, 0.00 (their bf16 run computes the head in fp32); ours HiFi4:
  10.47, 4.79, 4.78, 0.18. audio_proj_out, audio rows: ours 19.87, 2.97, 3.02, 0.38; bf16 6.36, 1.02, 1.02, 0.00;
  HiFi4 21.55, 2.92, 2.92, 0.17.
  Reading: the device's final heads add nothing (6.75 -> 6.83). The projection itself shrinks the norm_out error on
  every side (12.16 -> 6.75 ours, 4.78 -> 1.98 theirs).
  **Correction of the 01:3x PST reading above ("HiFi4's gain at the velocity is made at norm_out / proj_out"):**
  the proj_out matmul is not where HiFi4 gains (an exact head on the HiFi2 norm_out still gives 6.75, on the HiFi4
  norm_out 4.78); the gain is in what reaches norm_out. The norm_out op's own error (block 49 out -> norm_out) is not
  split here.
- Left: reply to ltx-rt-mac with both; at `cmp/OK-refend` the six-forward control rows; o913 receipt; result.json.

## State at 02:43 PST 12-14 (run 7302): six-forward control rows in; clip rows wait on the paused decode

- Sent: note 1870551d32ad99f1 to ltx-rt-mac (weights bit-equal; fp32 final-head rows), `WEIGHTS flash block0 to_qkv`
  and `ROWS flash fp32 final heads` note lines, o913 progress at 02:41 PST.
- **Authors' bf16 against their fp32, six forwards, free-running** (`cmp/ref-bf16-vs-fp32-f1-f6.txt`, run by hand
  from the saved forwards at 02:40 PST; the watcher's `ref-bf16-vs-fp32-end.txt` comes when the process ends):
  velocity PCC 0.999809, 0.984967, 0.960182, 0.963160, 0.956221, 0.941205 (rel 1.97, 17.18, 28.00, 26.93, 29.36,
  34.03 %); audio velocity PCC 0.99995, 0.99986, 0.99883, 0.99818, 0.99419, 0.99066; final latent PCC 0.937720
  (rel 34.70 %), audio latent 0.99789. Ours (task 1792): 0.9977, 0.9503, 0.9261, 0.9352, 0.9244, 0.9046, final
  latent 0.880. `ROWS flash authors bf16 vs fp32:` note posted.
- Control pid 2113660: forward 6 ended 02:25:42 PST (final-latents.pt written), then the video decode; the process
  is in state T (paused, not dead: never signal it) at 02:41 PST. No mp4 yet. Clip rows (the control's clip against
  the authors' fp32 clip under `/home/smarton/fasth3/data/flash-authors-ref/` on blx04 and against ours) are the one
  thing left: `fasth3-cpu ffmpeg -i A -i B -lavfi "[0:v][1:v]ssim;[0:v][1:v]psnr" -f null -` once
  `ref-text-s42-bf16/flash.mp4` (or the authors' export) exists; probe `tt-project/t1843/probe1843c.sh`.

## State at 02:48 PST 12-14 (run 7302): hand-off; only the control's clip rows are left

- Sent: note 132b92ca01d1adb7 to ltx-rt-mac (six-forward control rows beside ours); o913 receipt recorded 02:47 PST.
- Order 5771 (LightX2V device job, user order o928) is task 1876's; nothing changed here for it beyond committing the
  kit it copies (564755c8d758, 84a165a11341).
- `clip1843.sh` (commit 833113bb5144): at `cmp/OK-refend` it copies the control's clip and the watcher's end table to
  `/home/smarton/fasth3/data/flash-drift/t1843/` and runs task 1792's `clipcmp1792.py` (fasth3-cpu) against the
  authors' fp32 clip `/home/smarton/fasth3/data/flash-authors-ref/ref-text-s42/authors-export.mp4`; rows in
  `.../t1843/rows/clip-bf16-vs-fp32.txt`. Ours on record (task 1792, `flash-authors-ref/rows/text-clip-*.txt`):
  served arm `dense` PSNR 16.24 dB, PCC 0.7869; `nv` 16.02 dB, 0.7759; `t2` 14.41 dB, 0.6814.
- Control pid 2113660 at 02:47 PST: running (state R), in the video decode since 02:25:42 PST, paused for a while in
  between; the authors' fp32 decode took 1307 s. No mp4, no `OK-refend` yet.
- **Exact next step**: when `tt-project/t1843/probe1843c.sh` exits 0, run `tt-project/t1843/clip1843.sh`; post its
  FINAL line (`ROWS flash authors bf16 clip vs fp32: ...`) beside ours, reply to ltx-rt-mac
  (`ttp note --reply 099500074bcf7011`), add the rows here. No device job, no render, no fix (order 5751: ltx-rt-mac
  owns what to do). The hand-off text is built by `tmp/mkresult.py [clip line]`.

## State at 02:59 PST 12-14 (task 1877): the control is still in its decode; the finish runs with no model run

- Probe `tt-project/t1843/probe1843c.sh` said not yet at 02:51, 02:55 and 02:57 PST. At 02:58 PST pid 2113660 on
  yyz2-d30u08 was paused again (state T, by another task's quiet kit; it ran from about 02:47 to 02:57 PST): never
  signal it. Decode began 02:25:42 PST; no mp4 yet; watcher `watch1843.sh` (pid 2354453) is alive and writes
  `cmp/OK-refend` when the control ends.
- The steps left are in `tt-project/t1843/finish1877.sh` (commit 6237c0460bf8), the wait's `on_pass_cmd`: it runs
  `clip1843.sh`, builds the texts with `finish1877.py`, posts the `ROWS flash authors bf16 clip vs fp32` note, replies
  to ltx-rt-mac on note 099500074bcf7011, appends the rows here with tp-commit and writes the `done` hand-off.
  Markers and texts: `/home/smarton/fasth3/data/flash-drift/t1843/finish1877/` (SENT-note, SENT-reply: a rerun skips
  what was sent).
- It exits 1 and wakes a run when the control left no clip, when the backstop (04:30 PST) passed with no
  `cmp/OK-refend`, or when a send failed. Then: read its one line; no clip means quoting the last 20 lines of
  `run.log` in the hand-off and not rerunning; a control still paused or decoding means the same wait again with a
  later backstop (`T1843_BACKSTOP=<epoch>` before the probe command).

## State at 03:28 PST 12-14 (task 1877, continues this task): the control's clip rows are in; nothing is left

- The authors' bf16 control (pid 2113660 on yyz2-d30u08) ended by itself; `clip1843.sh` copied its clip, `run.log` and
  the watcher's end table to `/home/smarton/fasth3/data/flash-drift/t1843/` and ran task 1792's `clipcmp1792.py` through fasth3-cpu.
- **Clip rows** (text, seed 42, 6 forwards, 107 frames 1344x768, luma, each clip against the authors' fp32 clip; `/home/smarton/fasth3/data/flash-drift/t1843/rows/clip-bf16-vs-fp32.txt`):
  - authors' bf16 clip (their code on CPU): PSNR 18.86 dB (min 18.70), PCC 0.8862 (min 0.8816), still-area flicker against fp32 1.248 x. Flicker values: bf16 0.056, fp32 0.045; on blocks still in both clips the ratio is 0.855.
  - our clip (task #1792, served arm dense, ltx-rt 721c4cfd08d2): PSNR 16.24 dB (min 15.95), PCC 0.7869 (min 0.7727), still-area flicker against fp32 3.814 x.
  - CORRECTION (task #1883, 04:06 PST 12-14): two things in the two lines above do not stand. (1) The tree label: task #1792's clip (sha256 01888b89...64af) was made from ltx-rt 46dfa072d6a5 (Python overlay) on build a29b7b89691c, as its metric file and `tt-project/t1792/devsend1792.sh` say; 721c4cfd08d2 is the tree of this task's own device jobs, committed four hours after that clip. (2) The flicker ratios 1.248 x and 3.814 x are read on the blocks stillest in fp32 alone (3.814 also at unequal encodes, ours crf 20 ultrafast against theirs crf 23): not comparable between different pictures. On blocks still in both and on each clip's own stillest, with no codec loss: bf16 1.01-1.02 x fp32, ours 1.05-1.09 x. Table: `/home/smarton/fasth3/data/flash-drift/t1843/rows/flicker-fair.txt` (copy in `tt-project/t1883/rows/`).
  - theirs minus ours: PSNR +2.62 dB, PCC +0.0993. Final video latent PCC of the same two runs: 0.938 theirs, 0.880 ours.
- Sent: the `ROWS flash authors bf16 clip vs fp32` note line and the reply to ltx-rt-mac on note 099500074bcf7011.
  No device job, no render, no fix (order 5751: ltx-rt-mac owns what to do).
