# t872: the 2.34 ms mask pass against #773's 0 ms, the sync waits' barriers, a plan cache (user msg #1221)

Written 2026-11-27 16:25 PST. CPU only: code at origin/ltx-rt 98bac7b10f3e and data on disk. No device job.

Paths: `K/` = `ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/`, factory =
`ttnn/cpp/ttnn/operations/transformer/sdpa/device/sparse_ring_sdpa_program_factory.cpp`, pre-pass =
`models/tt_dit/models/transformers/minimax_h3/sol_prepass.py`. Profile data: `P/` =
`/home/smarton/fasth3/data/exabox/t840-prof-1127T171601/out_mprofg/` (main with the row-max cut, d149eaae9a9c).
#773's data: `/home/smarton/fasth3/data/t773/`.

## Answer in five lines

1. Both numbers are right: they are two different passes. #773's held mode skipped the host-level ops that **make**
   the mask (`SolPrepass.forward`: pool, two gathers, route). The profile's 2.34 ms is inside the sparse op: its own
   planning **from** the mask, and held mode still ran it on all 400 calls.
2. The pass was skipped at 10 s: held gens count pool 50, gather 100, route 50 against 400 sparse calls
   (`post773.report.txt:8`). And the 2.34 ms is real: the profiler holds at most 0.12 ms of it.
3. So reusing the mask as tested cannot save the 2.34 ms. A plan cache inside the op could save up to 1.52 ms a
   call (73 ms a sparse step, 0.51 s a 10 s clip), but only with held masks, whose quality is not shown, and part
   of it may only move into the K/Q wait.
4. Cheapest cut: the member tables (cut C), up to 0.77 ms a call = 37 ms a sparse step = 0.30 s a 10 s clip. It
   needs no held mask and touches one function. #874 sizes it on CPU.
5. Sync waits: only the K/Q wait (0.97 ms) has a barrier compute could overlap; it sits behind the cross-chip
   row-block swap. The other 1.93 ms is not a wait on a barrier (piece pops 0.25, core imbalance 1.05, chip
   imbalance 0.63). #873's swap-off arm measures the swap.

## 1. What held mode skipped, and what the profile's bucket holds

- Held mode is a monkeypatch of `SolPrepass.forward` (`tt-project/t773/test_t773_drive.py`, mode `held`): after a
  layer's first call it returns that call's mask and pooled K/V. It skips all of pre-pass `:623-654`: `_run_pool`
  (`:430`), `_gather` twice (`:590`), `_run_route` (`:569`). It leaves every `sparse_ring_sdpa` call as it is.
- The profile's mask pass (2.28 ms on main, 2.34 on ltx-rt; `tt-project/t840/MESSAGE.md` section 2) is three parts
  inside the op, on every call, whoever made the mask:
  - balance pre-pass 1.13 ms: the compute core waits for its unit table at `K/compute/sparse_ring_sdpa.cpp:146`
    (`cb_balance.wait_front(1)`). Before it: the reader reads one mask row per unit and posts costs
    (`K/dataflow/sparse_ring_reader.cpp:468-493`), then waits at `:495` (`balance_sem_table.wait_min(1)`); the
    balance core waits for all cores' costs (`K/dataflow/sparse_ring_balance.cpp:101`), trades cost pages with the
    other 7 chips of the ring (`:153-154`), places swaps (`:183`), plans the tables (`:228`) and releases them
    (`:253`).
  - mask read + step plan 0.39 ms: compute waits for a plan page at `K/compute/sparse_ring_streaming.hpp:1126`
    and `:1135` (`cb_sparse_plan.wait_front(1)`), 16 pages a call, while the reader builds each
    (`sparse_ring_reader.cpp:608-698`).
  - member tables 0.77 ms: `step_pieces` (`sparse_ring_streaming.hpp:1310`), rebuilt 330 times a core a call.
- None of the 2.28 ms was skipped by held mode. #773's own cost for the host ops is a third number, 0.61 ms a
  call by doubling them (`post773.report.txt:4`); the op profile does not contain it.

### Why held saved 13 ms a step at 6 s and 0 ms at 10 s

- 6 s: removal (-13 ms a step, 0.26 ms a call) and doubling (+16 ms, 0.32 ms a call) agree
  (`post773.report.txt:14-19`).
- 10 s: doubling costs +30 ms a step (0.61 ms a call), removal gives 0: steady steps 1414, 1414 held against
  1414, 1414 Sol at 1 ms resolution (`out_time-243/run.log:289,644,999,1070`).
- Ruled out: the pass was skipped (the counts above). The held mask (forward 1) is not costlier for the op: its
  density is 1.010 x that of forwards 2 to 8 and the busiest chip sits 0.32 above the mean on every forward
  (`tt-project/t872/mask_by_forward.py` on #773's 80 dumped masks). That is at most about 3 ms a step.
- **Not explained from data on disk: about 27 to 30 ms a step.** #773 planned a control (`hostdelay`, a 0.6 ms
  host delay per call) and never ran it. One device job settles it (proposed task T4).

## 2. Real or profiler overhead

- The profiler adds 0.445 ms a call on main (12.053 profiled against 11.608 unprofiled, `P/table.txt`), 0.31 ms
  on ltx-rt. #840's table already took it out of the loop code, where the clock reads sit.
- Pre-pass: it is a residual of the compute kernel's lifetime (`tt-project/t840/table840.py`), but the reader
  times the same block directly (slot 29, reader `:460-503`): 1.203 ms on chip 0 against the residual's 1.23
  (`P/reduced.json`). The only profiler code in it is the start-up (`T767_INIT`, `t767_prof.hpp:22-36`), bounded
  by the almost empty mask's whole profiler cost: 0.084 ms.
- Member tables: 330 mark pairs a core. The whole 0.445 ms over about 4,300 mark pairs a core is at most 0.10 us a
  pair, so at most 0.03 ms.
- Mask pass in all: at least 2.16 of 2.28 ms is real. Even with the whole 0.445 ms charged to it, 1.84 ms.

## 3. Table (ms a call on main with the row-max cut; x48 a sparse step; x384 a 10 s clip)

| part | ms a call | real or overhead | barrier (ltx-rt file:line) | the cut | ceiling: call / step / clip | effort to a first device test |
|---|---|---|---|---|---|---|
| mask pass: balance pre-pass | 1.13 (1.23 on the 28 chips that swap, 0.44 on the 4 that do not, 0.44 with a random mask) | real; profiler <= 0.08 | `sparse_ring_sdpa.cpp:146`, behind reader `:495` and balance `:101`, `:154`, `:253` | plan cache: keep each layer's unit tables and swap list while the mask is held | 1.13 / 54 ms / 0.43 s (0.38 s over the 336 calls that reuse); may move into the K/Q wait | 2 agent-days; needs held masks |
| mask pass: mask read + step plan | 0.39 | real; profiler < 0.01 | `sparse_ring_streaming.hpp:1126`, `:1135`, behind reader `:608-698` | plan cache: keep the plan pages | 0.39 / 18 ms / 0.15 s (0.13 s over 336 calls) | +2 agent-days; needs held masks |
| mask pass: member tables | 0.77 | real; profiler <= 0.03 | none: compute's own work, `step_pieces` at `sparse_ring_streaming.hpp:1310` | C: build once a call, or in the reader | 0.77 / 37 ms / 0.30 s | 1.5 to 2 agent-days after #874's CPU sizing; no held mask |
| sync: wait for K/Q | 0.97 (1.00 on chips that swap, 1.70 on those that do not, 0.25 with a random mask) | real; profiler <= 0.04 | `sparse_ring_streaming.hpp:496-497`; the reader's Q push waits at `:495` (unit table) and `:579` (`balance_sem_import`, released at balance `:260-262` once swapped rows arrive) | D: start each core on its home rows before the swap lands, imported rows last | 0.72 / 35 ms / 0.28 s (the part above a random mask) | 3 agent-days; #873 measures the ceiling first |
| sync: popping K/V pieces | 0.25 | real; profiler <= 0.06 | `sparse_ring_streaming.hpp:1283-1286` (`pop_kv`): 599 pops a core, used or not | F: do not stream a piece to a core that keeps none of it | 0.25 / 12 ms / 0.09 s | no design; matters for sparser masks |
| sync: chip's last core after its mean core | 1.05 | real (a difference of end times) | none: the call ends with the last core. Load split by `plan_unit_tables` (`sparse_ring_balance_plan.hpp:381-424`), cost = kept blocks + 24 a unit (`:28-31`) | B: balance by steps, not blocks | 1.05 / 50 ms / 0.40 s | #874 sizes it on CPU |
| sync: slowest chip after the mean chip | 0.63 | real (a difference of end times) | none inside the op: the host call ends with the slowest chip. Chips are evened by `place_swaps` (`sparse_ring_balance_plan.hpp:126-131`) | B, and #873 shows what the swap buys | 0.63 / 30 ms / 0.24 s | #873 |
| profiler | 0.445 | overhead | | not in the buckets above | | |
| host pre-pass ops (outside the op) | 0.61 by doubling at 10 s (#773) | real by doubling; 0 by removal at 10 s, unexplained | | held or reused masks | 0 to 30 ms a step | T4 settles it |

Sums: mask pass 1.13 + 0.39 + 0.77 = 2.28; sync waits 0.97 + 0.25 + 1.05 + 0.63 + 0.01 (V wait) = 2.90.
The split into parts is main's; for ltx-rt only the totals are on disk (2.34 and 2.92).

## 4. Plan cache: size

- Pays only while a layer's mask is unchanged between calls. Today every call has a new mask, so it needs held
  masks: the first sparse step builds, the other 7 reuse (336 of 384 calls).
- Skips: the cost reads, the cost exchange between chips, swap placement and table planning (pre-pass), and the
  mask slice reads and plan records (step plan). Stays: the swap's data (Q rows and outputs change every call)
  and one read of the cached table and of each plan page.
- Bytes a layer a chip: unit tables 110 cores x 256 B = 28 KB (`kTableWords = 64`,
  `sparse_ring_balance_plan.hpp:13-15`; factory `:1120`); swap list about 0.6 KB; plan pages about 5.9 KB a core
  = 0.65 MB (153 records a core a call x 32 B, `kPlanRec`, reader `:650-698`; 16 headers x 64 B, factory `:599`;
  assumption: 5 kept-bit words a record at 150 blocks a chip).
- 48 layers: 33 MB a chip in DRAM (1.4 MB for the unit tables and swap lists alone). It does not fit in L1:
  about 300 KB a core, and L1 is already short (#837). Assumption to check: free DRAM at 10 s.
- Files: factory (a cache tensor and a build or reuse flag; sizes at `:321`, `:599`, `:1109`, `:1120`),
  `sparse_ring_reader.cpp:460-503` and `:608-698`, `sparse_ring_balance.cpp:101-256`,
  `sparse_ring_writer.cpp:170`, the op's Python binding, `sol_prepass.py:623-654` (its `mask_reuse` hold is dead
  today: the caller frees the mask after every call, #773), and a test in
  `tests/nightly/blackhole/sdpa/test_sparse_ring_sdpa.py` (a reuse call equals a build call on the same mask).
- Saving: up to 1.52 ms a call, 73 ms a sparse step, 0.51 s a 10 s clip (336 calls).
- Two cautions from the profile:
  - On the 4 chips that do not swap, the table arrives 0.77 ms earlier and the K/Q wait is 0.70 ms longer
    (pre-pass + K/Q wait: 2.14 ms there, 2.23 on the others, 0.69 with a random mask). So removing the pre-pass
    wait may only move it. The saving of the pre-pass part is between 0 and 1.13 ms.
  - The code does not show why the table is 0.77 ms later on chips that swap: its release (balance `:253`) comes
    before the swap block (`:258-273`). Planning time or contention with the swap's sends: the balance kernel has
    no marks inside.
- Quality with held masks (#773): the held video is 18.4 dB PSNR from Sol at 10 s, inside the 18 to 24.6 dB
  spread between two Sol runs, so PSNR says nothing. Block overlap with a mask frozen at forward 2: 0.74 min,
  0.80 mean over layers at 10 s; with the previous step's mask: 0.91 / 0.92. At 6 s the frozen mask keeps 0.88
  to 0.92 of the attention mass, the previous step's 0.96 to 0.98. No VBench and nobody looked. The held clips
  were not saved.

## 5. Sync waits: what could overlap, what only a device arm settles

- K/Q wait: yes. A core's home rows need nothing from the swap. What has to start earlier: the reader's Q push
  and first K pieces for home units (reader `:573-605`) ahead of `:495`, with imported units ordered last in the
  unit table (`kImported`, `sparse_ring_balance_plan.hpp:16`).
- Piece pops, last core, slowest chip: nothing to overlap; they are work order and load split.
- Only a device arm settles: (a) what the swap costs and buys (#873, running); (b) whether the 0.77 ms is
  planning or transfer (marks inside the balance kernel, T5); (c) the 0 against 30 ms at 10 s (T4);
  (d) quality with held masks (T4's clips).

## 6. Reconciles

- ab-check (`tt-project/t872/reconcile.jsonl`, `fasth3-reconcile bucket`):
  - in-op mask pass 2.34 ms x 48 = 112 ms a step against #773 held 0 ms (10 s) and 13 ms (6 s): flagged, and
    reconciled here as two different stages (section 1).
  - host pre-pass ops 0.61 ms x 50 = 30 ms a step by doubling against 0 ms by removal at 10 s: flagged, open, T4.
    At 6 s (0.32 ms x 50 = 16 ms against 13 ms) it passes.
  - Member tables, step plan, K/Q wait, pops, core and chip spread: no earlier A/B on record. #873 is the first
    for the swap, #874 for B and C.
- #773 counts 50 sparse calls a forward, #840's accounting uses 48; the x48 and x384 columns follow #840.
- Whole clip (from #840): 13.15 s = preamble 0.1 + first step 1.4 + 7 x 1.414 + VAE decode 1.35 + other 0.35,
  residue 0.05 s. A step: 1414 ms = 758 outside attention + 48 x 13.7; the call is 13.21 ms on ltx-rt
  (7.56 compute + 0.002 ring + 2.34 mask pass + 2.92 sync waits + 0.39 rest), 0.45 ms a call sits between calls.
- Target: 1.55x needs 1217 ms a step, 197 ms less than today. A and A2 (#871 lands them) give 77 ms: 1337 ms,
  120 ms left. Ceilings on top: C 37 ms leaves 83; plan cache 73 ms leaves 47 with nothing else, 10 with C; the
  K/Q part of D 35 ms. All three in full: about 1192 ms a step, 1.58x. None alone reaches 1.55x, and these are
  ceilings, not designs.
- Clip: 13.15 s today, about 12.5 s after A and A2; C, the plan cache and D's K/Q part in full take 1.09 s more:
  about 11.4 s against NVIDIA's 3.7 s. The rest is outside these buckets: 758 ms a step outside attention (6.1 s
  a clip) and compute (7.56 ms a call on ltx-rt).

## 7. Proposed tasks

| task | what | size | gate |
|---|---|---|---|
| T1 | Member tables once a call (cut C), `step_pieces` | 1.5 to 2 agent-days to a device test | #874's CPU count of distinct tables against builds |
| T2 | Home rows first: overlap the K/Q wait with compute (cut D) | 3 agent-days | #873's swap-off arm |
| T3 | Plan cache: unit tables and swap list, then plan pages | 2 + 2 agent-days | T4 (held-mask quality) and T5 |
| T4 | One blx04 job at 10 s: Sol, held and `hostdelay` gens (driver exists, `tt-project/t773/`), held clips saved; then VBench and a look | 0.5 agent-day, one job under 600 s | none |
| T5 | Marks inside the balance kernel in the next profile job | 0.5 agent-day, one exabox job | rides on #873's switch |
