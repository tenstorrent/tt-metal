# Task 1652: Flash softmax with a constant shift per block (row 7 build)

Design: /home/smarton/fasth3/private/flash-cuts/ROW7-DESIGN-1643.md (task 1643, branch 2bde8bc1c243).

## Step 1 rules (written 2026-12-09 about 10:20 EST, before any job)

Gate, per block (47 self-attention blocks of Flash; S_b = sqrt(128) * max|g_q| * max|g_k| from the weights):
a block qualifies for the constant shift when, over every sampled row of every read (10 s text 73,728 rows and
10 s first + last 77,824 rows, forwards 1, 3 and 6, 2 seeds, 2,048 sampled Q rows against all K, every head read):
- its highest row max <= S_b, and
- its lowest row max >= S_b - 60 + 10 (10 to spare), that is S_b - lowest row max <= 50.
The kernel's exp is good on [-88, 0.72]; the 60 is the design's window, the 10 is the margin of the spec.

Kill rule (never rewritten): fewer than 19 of 47 blocks qualify (under 50 ms a forward) AND candidate B's
per-row bound (|q_i| * max_j|k_j| * scale) is over 60 loose on more than 1 row in 10,000 in more than 27 blocks:
write that into row 7 of FLASH-BEYOND.txt and end, building nothing. The design's two other ways (first K chunk's
max plus a margin; exact max with no pass of its own) then need a written decision of the coordinator.

Candidate C read from the same data: full row max minus the max over the first K chunk; C dies if any sampled row's
full max is more than 30 over its first chunk's max.

## State

- (10:20 EST) nothing built or submitted yet.

## State (10:25 EST 12-09, 3rd compaction; nothing submitted yet)

Done (read-only):
- The 4x8 denoise is not traced (`trace_denoise` is quad-only), so a Python wrapper around
  `ttnn.transformer.ring_joint_scaled_dot_product_attention` sees all 6 forwards x 47 calls.
- Runner for step 1: the lane's own `bin/job1637.sh` + `in/drive1637.py` (tree e6b750851e27, build
  a29b7b89691c, warm `cache/jit` on yyz2-d30u08) with a tasks env file that sets
  `T1637_PROF=<lane>/in/hook1652.py` (no `T1637_PROFILE=1`): the driver calls the hook's
  `install/mark/dump/ops`, ends each clip at the `audio` section (no decode, no mp4).
- Hook design (`tt-project/t1652/hook1652.py`): per block on forwards 1, 3, 6: 256 strided Q rows per SP
  device (2,048 rows x 24 heads), `matmul(K_local, QsT)` on each device, max over rows (all rows; rows
  below the pad tail; the first N_local/4 rows for candidate C), |q_i| and max_j |k_j| for candidate B,
  all scaled by 1/sqrt(128). Rows: `out/<label>/win.<job>.jsonl` + raw npz per read.
- S_b per block: `bound_max` of /home/smarton/fasth3/data/t1643/qkgain-1643.txt (never `tight_*`:
  wrong RoPE pairing, update of 10:18 EST).
- Coordinator update 10:18 EST: no 1643 test carried; first timing job runs both arms with zones on
  in one job; fasth3_ab.py copied byte-equal.

Next step: write hook1652.py, t1652-win.env, stage1652.sh, chain1652.sh under tt-project/t1652/,
killscan, commit, stage on yyz2-d30u08 (ledger entry), launch `ttp detach chain1652`, hand off waiting.

## State (10:40 EST 12-09, 4th compaction): step 1 drivers written, chain about to launch
- Drivers in tt-project/t1652/: hook1652.py (the read; `python hook1652.py` runs its host self-test: passes),
  t1652-win.env, stage1652.sh (copies hook + env to yyz2-d30u08), chain1652.sh (2 jobs: text s44+s42, first+last
  s44+s42; each one `ttp lock yyz2-d30u08` hold of the lane's job1637.sh, 570 s; fetches rows; runs win1652.py),
  win1652.py (the table; prints `FIRST1652 {json}` with the gate count, B and C counts, the kill flag).
- Results land in /home/smarton/fasth3/data/t1652/: out/win1652{t,e}/win.<job>.jsonl (+ win/*.npz raw rows,
  prof.<job>.json with the hook's errors and the ring-call count at each step end), jobs/<tag>.out and
  .flash.log, chain1652.state, RESULT-win1652.txt.
- On the wake: read RESULT-win1652.txt. Checks first: 141 reads a clip, calls at step ends = 47 x step, B min >= 0,
  `check` rowmax_maxdiff under about 0.5, data bound <= S_b. A clip short of rows: send only that clip again
  (edit the plan in chain1652.sh, remove its line from the state). Then `ttp note "FIRST: ..."`, the kill rule,
  and step 2 (kernel option; base origin/ltx-rt; build through fasth3-build --tree).

## Step 1 result (10:50 EST 12-09): window check done, not killed

- Chain `tt-project/t1652/chain1652.sh` ran on yyz2-d30u08: jobs t1652-t-103045 (10 s text, seeds 44, 42) and
  t1652-e-103823 (10 s first + last, seeds 44, 42), both rc 0. Table: `/home/smarton/fasth3/data/t1652/RESULT-win1652.txt`,
  rows `/home/smarton/fasth3/data/t1652/out/win1652{t,e}/` (jsonl + npz). Ledger #8711 (lane files) still open.
- Checks: 564 reads in 4 clips (141 a clip = forwards 1, 3, 6 x 47), ring calls at step ends 47 x step, modes
  strided/seg/dev (no fallback), B min 0.34-0.42 (>= 0), host cross-check row max diff 0.05-0.19, no data bound above S_b.
  `errs` in prof.*.json holds `KeyError: 'input_tensor_q'` entries: not yet read which calls (all 141 reads a clip are there).
- FIRST1652: 31 of 47 blocks qualify over both cells (32 in each cell): 0 1 2 4 5 7 10-20 23-35 41. Estimated
  93.5 ms a forward = 0.56 s a clip at 73,728 rows; 105.6 ms = 0.63 s a clip at 77,824 rows (1643's 2.92 / 3.30 ms a block).
  Candidate B fails in 3 blocks (44 ok); candidate C fails in 8 blocks (3, 14, 44-49). Kill rule: no (31 >= 19).
- Kernel map for step 2 (subagent read, line numbers of this branch): shift goes into the approx exp's bias register
  (LREG13 = B_minus_C - A*S, loaded after `exp_packthread_tile_init` at compute_streaming.hpp ~L997), so
  `sub_exp_block_bcast_cols` becomes copy-to-DST + exp; drop `reduce_c_row_group`, the save_max mirror, the
  `sub_exp_first_col_blocks` rescale and the early-reduce posts; `salad_correct_row` becomes a plain add of prev.out /
  prev.sum; writer max staging (ring_joint_writer.cpp L136-214, L264-297) gated by the same define; a zero-sum row needs a
  guard in normalize (recip of 0). Field `std::optional<float>` in SDPAProgramConfig (hashed by reflection).
- Shift classes: to keep the number of programs small, Python rounds S_b up to a multiple of 8 (a block then qualifies
  only if that rounded shift - lowest row max <= 50; recount from RESULT-win1652.txt before turning blocks on).
