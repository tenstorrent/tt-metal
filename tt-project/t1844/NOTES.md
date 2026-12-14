# Task 1844: Flash 4-step dense, the set-up split (row E6) and the to_qkv read (row E2)

no_push: a timing job and a code read. Target file for both answers: section 8 of
/home/smarton/fasth3/private/best-timings/FLASH-LEFT.md (new 8.8 and 8.9). Result cells: setup-split, qkv-read, table.

## State (update at each step)

- 21:55 PST 12-13: kit staged on yyz2-c21u08 at /mnt/raid/smarton/fasth3-c21u08/t1844 (ledger entry #10221, undo:
  rm -rf of that folder). Kit = `patch1844.py` applied to task 1801's driver (saved there as `drive1801.py`, the name
  job1801.sh looks for), `job1844.sh` = job1801.sh with `P=$T/t1844` on line 68 (the tree, the env file and the kernel
  cache stay task 1801's, so nothing is compiled again), `run1844.sh` (the broker job body), `rows1844.py` (reader).
- One broker job: `tt-device-mcp run-bg -w $Q -e $Q/job.env -t 600 --preemptable 'bash $Q/run1844.sh a'`; body budget
  420 s; label `t1844a-served`; rows land in `$Q/out/t1844a-served/results.jsonl`, the log in `$Q/jobs/a.log`, the
  exit code in `$Q/jobs/a.rc` (0 done; 7 out of time: send it again as `run1844.sh a-2`, finished clips are skipped).
- 21:55:03 PST 12-13: sent as broker job 006 on yyz2-c21u08 (log /var/log/tt-device-broker/2026-12-14_055503_006.log).
- 21:58 PST 12-13: job 006 ended rc 0 after 185 s (the first job on yyz2-c21u08 through the broker, order 5651). Rows
  copied here: `results.jsonl`, `rows.txt` (the reader's output), `job-a.log`. Box folder removed, ledger entry #10221
  closed, box hours logged (185 s).
- Reader fix after the first read: a row counts as capped only when every chip reads 1200 MHz or less (highest read),
  calls are kept only inside the window, and the gaps between them show as `(inline) before <next call>`.
- Clock: 1350 MHz on all 32 chips at each clip's start; mid-clip lowest 1106-1168, highest 1275-1350; no row capped.
- Result: sections 8.8 (set-up split) and 8.9 (to_qkv read) of FLASH-LEFT.md, with gap, reconcile and ab-check lines.
  Text window 0.171 s (noise make 0.041, noise upload 0.048, static sources 0.022, condition rows 0.008, driver's own
  noise copy 0.030, rest 0.022); first + last 0.545 s (picture encode 0.196, RoPE 0.060, mask 0.048, index tables 0.024).
- Open: why RoPE, index tables and the mask are rebuilt on every first + last clip (not read): a follow-up.
- Done: hand-off written; nothing is left for this task.

## Part 1 design

- Tree 79d8c58b378a on build a29b7b89691c (the rows of tasks 1801 and 1811). It differs from origin/ltx-rt
  (721c4cfd08d2) in 7 Python files; two differences touch the set-up: ltx-rt keeps the encoded start and last pictures
  across clips (`_keyframe_reuse`), 79d8 encodes them every clip; ltx-rt runs 4 forwards dense by default.
- Window: `marks["encoder:end"]` to `forward_start_t[0]`; pre = to `marks["denoising:start"]`, set-up = the rest
  (rows1815.py's names). The path is eager: an upload only queues device work; the first blocking point is the sync
  at the end of forward 0. So plain clips give host seconds per part, and the seed 46 clips add a
  `ttnn.synchronize_device` after each device part to see its device seconds; the first forward's surplus over the
  mean of forwards 2-4 is read in both modes.
- The driver itself saves a copy of the noise inside the clip (`_save_noise` in its `draw` wrap): timed as its own row.
- Chip clock: `/sys/class/tenstorrent/*/tt_aiclk` at clip start, at the second forward's start and at the row's end;
  a row whose mid-clip clock is 1200 MHz or less is left out (Quad's cap), as is a row at host load 48 or more.

## Part 2 result (code read; origin/ltx-rt 721c4cfd08d2 = R, the author's tip 94a1a1172c4b = H; nothing was run)

Files: CFG `models/tt_dit/models/transformers/minimax_h3/agmm_config.py`, ATT `.../attention_minimax_h3.py`,
MM `models/tt_dit/utils/matmul.py`, LIN `models/tt_dit/layers/linear.py`, OP
`ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_minimal_matmul_async/device` (PF = its program factory, CK =
kernels/compute.cpp, DS = kernels/dm_in0_sender.cpp, VAL = the device operation's validate).

- to_qkv and to_out both run `all_gather_minimal_matmul_async` (R:LIN:468-524).
- to_qkv, ours as served: blocks M/K/N 4/6/16, subblock 2x2, grid 12x9 transposed, 6 workers a link; 19 N tiles a
  core = 2 N blocks (16 + 3); 24 M tiles a core = 6 M blocks (R:CFG:66, 118-127, 318-334; R:MM:849, 854). His: same
  blocks, subblock and kernel config; grid 11x10 not transposed, 5 workers a link; 16 N tiles a core = 1 N block;
  29 M tiles a core = 8 M blocks (H:CFG:125; H:ATT:269-277). Our arm of it: commit 3f453d8cb087 (task 1681).
- What moves bytes: the partials buffer is fp32 and each K block is added into it, rounded to bf16 once at the end
  (R:PF:338; R:CK:538, 592-594, 600, 623). The K direction starts forward at every M block and flips after every N
  block (R:DS:459, 476, 544, 837-839; R:CK:573-579). With 2 N blocks a core, our last 3 N tiles of each core add the
  28 K partials backward: 24 of 168 tile columns (768 of 5376 outputs). His one N block adds all forward. fp32
  addition depends on order, so those columns round differently (inferred). Neither order is the more accurate one.
  Not moving bytes (inferred): M block and M cores, subblock, transposition, workers a link (R:CK:406-431, R:PF:414-418).
- A grid with his speed and our bytes: none in the kernel as built (inferred). Our bytes need 9 N cores with N block
  16; 12x9 transposed is the only full grid with that. His speed (15.6-21.0 ms a forward in our tree, task 1681)
  comes mainly from dropping the second N pass: K steps a core 336 against 224, activation tiles read about 7,920
  against 4,872.
- Byte-neutral trial left: M block 4 to 6 on the served grid, (6,6,16): 4 M blocks, 224 K steps (his count), a third
  fewer weight reads, activation still read twice; legal (R:VAL:459, 471); L1 about 1,130 KB of 1,536 KB
  (R:PF:482-505). (8,6,16) gives 168 steps but about 1,376 KB and may not fit. Share of his gain kept: not known from
  code. Cost: one table entry in CFG, the table test, one device job for bytes and to_qkv time.
- Exact in principle but kernel work: the 24 backward columns on cores of their own (9x16 forward + 2x12 backward on
  11 N cores): per-core start direction, separate activation chains, a column permutation.
- Mechanism check (optional): (4,6,20) on 12x9 transposed is one N pass and should give the task 1681 arm's bytes.
- to_out: ours (6,8,8) (R:CFG:90), his (6,8,6) (H:CFG:131), both 12x9 transposed; N 42 tiles padded to 45, 5 a core,
  one N block, all forward: same arithmetic (inferred), 107 against 109 ms (task 1675). The row-parallel arm
  (7f747c276d2a, task 1498) sums four per-chip partials afterwards: cannot be byte-equal. Only M block 6 to 8 or 12
  is left, gain untested.
- Not verified: the split of his gain between K steps and activation reads; L1 left after kernel code and stack; the
  LLK's rounding mode; that his Flash runs the dynamic-length path by default.
