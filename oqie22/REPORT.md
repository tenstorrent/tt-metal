# oqie.22: #68547's staging gains, re-measured on bh-glx-110-c10u20

Work item `tt_metal_tracker-oqie.22`. Owner sources (read as data): PR #68547 (`db8ee377fb2` on main `03012cc5c28`),
its description's tables, and the follow-ups page PBeuoamiB5raxLiprgJuRy, version 1796470804-9f61.

STATUS: round 1 complete (2026-12-07). Rounds 2 and 3 were held by the orchestrator because device time for P2 work
on this host is short; the user decides whether they run. So most cells below rest on one run per side. Each verdict
says what it rests on.

## Summary

- **The PR's op-alone values reproduce; the owner's K3.1 "main" values reproduce only without `l1_small_size`.**
  With main's own perf test (no `l1_small_size`), the sparse_sdpa semaphores sit in general L1. Main then sees
  1,078,144 B free L1 and stages 3 blocks, which are exactly the owner's figures, and the K3.1 L11 64K timed call
  takes 563 µs (owner 615). With the model's `l1_small_size`, which the PR's table says both sides use, main has
  1,123,456 B and 7 blocks, and takes 425 µs. So at K3.1 L11 64K, 138 of the owner's 212 µs come from the test
  harness and 18 µs from the PR itself. The remaining 56 µs are the gap between his 615 and our 563, a difference
  between his op server and our in-situ replay.
- **At a matched harness the PR is faster on every case:** op alone by 14–152 µs (K3.1 L11 128K and 256K gain the
  most: −152 and −106 µs).
- **The full-layer table (claim a) does not reproduce case by case.** Some deltas match the owner's sign and size,
  for example K3.1 L11 256K traced: −104 µs ours against −103 µs his. Others have the opposite sign, for example
  K3.1 L11 64K untraced: +19 µs ours (n=2, ranges apart) against −22 µs his. Most cells have n=1, and the layer metric's run-to-run
  spread (below) is as large as most of the deltas. A verdict needs rounds 2–3.
- **Follow-ups:** .19 (BS 10), .11 (samples 32/stride 8), and .13 (ring 8) are all reproduced as the right settings:
  close. .20 (mla.py reservation) is worth 54–60 µs at K3.1 64K/128K, but its free-L1 gain is +49,152 B, not the
  owner's +94,464 B: close, with the number corrected.
- **New observation (not in scope here):** at main's free L1 (1,123,456 B), the PR's planner picks a 4-slab FIFO with
  37 blocks. That runs 42 µs slower than main's planner, which picks 8 slabs and 7 blocks. Proposed to the
  orchestrator as input to .18.

## Method

### What runs

- **Test:** the in-tree `test_sparse_mla_perf.py::test_sparse_mla_real_data_perf` on the Galaxy 4x4 subtorus.
  It uses the `single_bh_galaxy_subtorus_xy4` descriptor, `TT_VISIBLE_DEVICES=2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31`,
  FABRIC_2D_TORUS_XY, and 2560-token chunks. Data is real: the K3.1 `k31-real-prompt-517k` and GLM-5.3
  `glm53-real-prompt-517k` prompts, with pretrained layer weights. Each item fills its caches with the real prompt's
  chunks up to the case's depth, then times the next chunk (the "timed call").
- **Sides:**
  - `prlog` is the PR worktree: `db8ee377fb2` plus this harness, and the plan-log patch.
  - `mainlog` is main `03012cc5c28` plus the PR's 3-line `perf_cases.py` hunk (`patches/main-l1small-perf-test.patch`).
    The PR's table says "both sides with the model's l1_small_size". With the hunk, main's `perf_cases.py` is
    byte-identical to the PR's, and it is the only test file the PR changes. `mla.py` is model code and stays main's.
  - `main-nol1small` is main with its own `perf_cases.py`. This is the orchestrator's check of how the owner's "main"
    op values were taken.
- **Variants** each change one compile constant or `mla.py` on the PR worktree (`patches/v-*.patch`), followed by an
  incremental host build:
  - `v-bs11` sets BLOCK_SHIFT to 11;
  - `v-bs9` sets BLOCK_SHIFT to 9;
  - `v-samp4x16` sets SAMPLER_STRIDE 4 and SAMPLES 16;
  - `v-ring4` sets SCALED_K_TRID_RING to 4;
  - `v-nores` turns off mla.py's q/output L1 reservation.
- **Plan readout:** a host-only log line in `select_plan` (`patches/pr-plan-log.patch`, `patches/main-plan-log.patch`).
  It prints only while `OQIE22_LOG_PLAN` is set, which the plugin does around one warm call before timing. It is in
  every build, the baselines included, and does not change device code. Main's block count is the same
  `ks::cap_blocks` value that main's op uses.
- **Builds:** every measured state is a committed or saved-patch state with a fresh host build. `run_case.sh` refuses
  to run when a `sparse_sdpa*` host source or the tuning header is newer than `_ttnncpp.so`. Each label has its own
  JIT cache (`TT_METAL_CACHE=~/.cache/oqie22-jit/<label>`). Each run's JSON records the head, the dirty files and the
  diff hash; `driver-*.log` and `variant-<label>.diff` record the variant state.
- **Driver:** `oqie22/run_case.sh` runs one pytest process per job through `scripts/run_safe_pytest.sh`, under device
  priority marker P2a and with `HF_HUB_OFFLINE=1`. `oqie22/driver.sh` steps through a plan file.
  - Round 1 ran as two hand-started K3.1 L11 64K jobs, `plans/round1.txt` steps 1–3, then `plans/round1d.txt`. Round 1d batches the work (one job per side
    with all 12 cases, one job per variant) to save lock acquisitions.
  - `round1b`, `round1c` and a first `round1d` start were stopped while they were waiting for the lock and used no device time.

### Metrics

- **Layer (claim a):** the test's own metrics, unchanged. Untraced is the fastest of 10 timed forwards after 10
  warm-up forwards; traced is one replay of the captured trace. Both are host-observed ms per forward of the timed
  chunk.
- **Op alone, timed call (claims b, c):**
  - **Owner's path:** his numbers come from an "op server": an isolated sparse_sdpa call on real data, median of
    30–50 replays (page header). That server is not in the tree. It is not in `db8ee377fb2`, not on main, and not on
    any pushed `pjosipovic/*` branch (checked with `git ls-remote`).
  - **Our path (`oqie22/oqie22_opalone.py`), the closest one in the tree:**
    1. After the test's own measurement, run one more untraced forward of the timed chunk.
    2. At its sparse_sdpa call, before the call itself runs, replay the same call alone: same tensors, and the same
       in-situ L1 state, with q and the output slot of that forward.
    3. Warm it once, then capture a trace of 1 call (T1) and a trace of 2 back-to-back calls (T2).
    4. Replay T1 and T2 30 times each through a device sync, with a 2 ms idle gap before each replay.
    5. Per-call time = median(T2) − median(T1). This removes trace launch and sync overhead.
  - An earlier draft (trace of 10 calls, (T10 − T1)/9) drifted upward along the trace and was dropped; see the
    bd notes.
  - **Differences from the owner's server:**
    - In-situ L1: the replay sees the forward's own free L1, with q in L1 and the output slot taken, i.e. the model's
      capacity, which is what the PR's mla.py reservation targets.
    - Mesh-wide: the call runs on 16 chips, and the time is the slowest chip's.
    - The marginal cost of a call that follows another call: no host dispatch and no other op in between.

### Spread and verdict rule

**Measured run-to-run spread** (separate pytest processes, same label, same case):

| Metric | Cases with ≥ 2 runs | Range within a label |
|---|---|---|
| Op alone | K3.1 L11 64K (PR n=2, main n=2, main-nol1small n=3), L11 256K, L31 256K (n=2 each) | 0.2–4.0 µs |
| Layer untraced | same | 2–126 µs (PR L31 256K: 4.306–4.432 ms) |
| Layer traced | same | 5–40 µs |

**Verdict rule** (set before the runs):

- **Reproduced:** our difference has the owner's sign, and the two sides' run ranges do not overlap. For a "no change"
  claim, the difference must be within the spread.
- **Not reproduced:** otherwise.
- **Not measured:** with the reason given.

The plan asked for ≥ 3 runs per cell. Round 1 gives n=1 for most cells, so this report applies the rule against the
measured spread above:

- **Op alone:** a difference counts when it is greater than 4 µs.
- **Layer:** a difference counts when it is greater than 40 µs traced and greater than 126 µs untraced.

Verdicts that rest on n=1 say so.

## Results

All run logs are in `/home/mvasilijevic/repos/sparse-sdpa-orch/logs/oqie.22/`:

| Label | Run logs |
|---|---|
| prlog | `run-prlog-20261207T123252Z.log`, `…T130200Z.log`, `…T201210Z.log` |
| mainlog | `run-mainlog-20261207T124452Z.log`, `…T131000Z.log`, `…T184038Z.log` |
| main-nol1small | `run-main-nol1small-20261207T182001Z.log`, `…T202248Z.log`, `…T203957Z.log` |
| v-bs11 | `run-v-bs11-20261207T202534Z.log` |
| v-bs9 | `run-v-bs9-20261207T203111Z.log` |
| v-samp4x16 | `run-v-samp4x16-20261207T203451Z.log` |
| v-ring4 | `run-v-ring4-20261207T204140Z.log` |
| v-nores | `run-v-nores-20261207T204617Z.log` |

The first prlog and mainlog K3.1 L11 64K runs (12:32Z, 12:44Z) were started by hand with `oqie22/run_case.sh`. The rest ran from the driver logs `driver-20261207T130122Z-round1.log` (steps 1–3) and `driver-20261207T181947Z-round1d.log`. Drivers `round1b`, `round1c` and the first `round1d` (`…T165721Z`) were stopped while they were waiting for the lock. Per-run JSON is in
`/data/mvasilijevic/experiments/2026-12-07-oqie/oqie.22/runs/<label>/`. Aggregates are in `summary-round1.{md,json}` in
the same directory, written by `python oqie22/summarize.py <log dir> --json <path>`.

Heads:
- PR side: `b6d11a3cd33` for the first two prlog runs, `c7954da56a2` for the rest. Both are `db8ee377fb2` plus
  harness-only commits.
- Main side: `03012cc5c28`.

Cells are median [min–max] n.

### Plans (from `select_plan`, the timed call)

| Side / variant | Model | free L1 B | split_k | k_slabs | stage_pages | blocks | block shift |
|---|---|---|---|---|---|---|---|
| main-nol1small | K3.1 64K | 1,078,144 | yes | 8 | 64 | 3 | 11 |
| mainlog | K3.1 64K–512K | 1,123,456 | yes | 8 | 128 | 7 | 11 |
| mainlog | GLM 64K–512K | 1,219,968 | no | 8 | 608 | 23 | 11 |
| prlog | K3.1 64K, 128K | 1,172,608 | yes | 8 | 192 | 22 | 10 |
| prlog | K3.1 256K, 512K | 1,172,608 | yes | 4 | 384 | 44 | 10 |
| prlog | GLM 64K–512K | 1,265,024 | no | 8 | 672 | 52 | 10 |
| v-bs11 | K3.1 64K, 128K / 512K | 1,172,608 | yes | 8 / 4 | 192 / 384 | 11 / 22 | 11 |
| v-bs11 | GLM | 1,265,024 | no | 8 | 672 | 26 | 11 |
| v-bs9 | K3.1 64K / 512K | 1,172,608 | yes | 8 / 4 | 192 / 384 | 44 / 89 | 9 |
| v-samp4x16, v-ring4 | as prlog | | | | | | |
| v-nores | K3.1 64K–256K | 1,123,456 | yes | 4 | 320 | 37 | 10 |

### Claim (a): full layer, PR table, main (with l1_small) vs PR

Δ is PR − main in µs. Our absolute untraced values are 0.1–0.9 ms above the owner's; the traced values are close to
his.

| Case | metric | owner main → PR (Δ) | our main | our PR | our Δ | verdict |
|---|---|---|---|---|---|---|
| K3.1 L31 64K | untraced | 2.317 → 2.300 (−17) | 2.486 (n=1) | 2.429 (n=1) | −56 | within spread (n=1) |
| | traced | 2.097 → 2.087 (−10) | 2.144 (n=1) | 2.111 (n=1) | −33 | within spread (n=1) |
| K3.1 L31 128K | untraced | 2.852 → 2.837 (−15) | 3.072 (n=1) | 3.036 (n=1) | −36 | within spread (n=1) |
| | traced | 2.626 → 2.601 (−25) | 2.664 (n=1) | 2.635 (n=1) | −29 | within spread (n=1) |
| K3.1 L31 256K | untraced | 3.990 → 3.921 (−69) | 4.303 [4.281–4.325] n=2 | 4.369 [4.306–4.432] n=2 | +66 | not reproduced (ranges overlap) |
| | traced | 3.757 → 3.689 (−68) | 3.764 [3.744–3.784] n=2 | 3.758 [3.750–3.765] n=2 | −7 | not reproduced (ranges overlap) |
| K3.1 L31 512K | untraced | 6.161 → 6.005 (−156) | 6.909 (n=1) | 6.944 (n=1) | +35 | not reproduced (n=1; opposite sign, within spread) |
| | traced | 5.860 → 5.755 (−105) | 5.966 (n=1) | 6.007 (n=1) | +41 | not reproduced (n=1; opposite sign) |
| K3.1 L11 64K | untraced | 2.368 → 2.346 (−22) | 2.496 [2.489–2.503] n=2 | 2.515 [2.514–2.516] n=2 | +19 | not reproduced (opposite sign, ranges apart) |
| | traced | 2.135 → 2.104 (−31) | 2.165 [2.163–2.168] n=2 | 2.175 [2.159–2.191] n=2 | +10 | not reproduced (ranges overlap) |
| K3.1 L11 128K | untraced | 3.036 → 2.859 (−177) | 3.086 (n=1) | 3.062 (n=1) | −24 | not reproduced (n=1; sign matches, size 1/7) |
| | traced | 2.818 → 2.637 (−181) | 2.744 (n=1) | 2.676 (n=1) | −68 | sign and direction reproduced, size 0.4× (n=1) |
| K3.1 L11 256K | untraced | 4.145 → 4.014 (−131) | 4.454 [4.446–4.463] n=2 | 4.388 [4.348–4.428] n=2 | −66 | reproduced in sign (ranges apart), size 0.5× |
| | traced | 3.893 → 3.790 (−103) | 3.917 [3.910–3.925] n=2 | 3.813 [3.803–3.823] n=2 | −104 | **reproduced** |
| K3.1 L11 512K | untraced | 6.246 → 6.227 (−19) | 7.054 (n=1) | 7.052 (n=1) | −2 | within spread (n=1) |
| | traced | 6.028 → 5.968 (−60) | 6.117 (n=1) | 5.963 (n=1) | −155 | sign reproduced, size 2.6× (n=1) |
| GLM L42 64K | untraced | 2.425 → 2.378 (−47) | 2.511 (n=1) | 2.556 (n=1) | +45 | within spread (n=1) |
| | traced | 2.076 → 2.062 (−14) | 2.127 (n=1) | 2.113 (n=1) | −14 | within spread (n=1) |
| GLM L42 128K | untraced | 3.013 → 2.956 (−57) | 3.145 (n=1) | 3.446 (n=1) | +301 | outlier: PR traced is −57, and v-bs11 untraced is 3.046 |
| | traced | 2.681 → 2.678 (−3) | 2.689 (n=1) | 2.632 (n=1) | −57 | not reproduced (n=1; larger gain than claimed) |
| GLM L42 256K | untraced | 4.212 → 4.215 (+3) | 4.457 (n=1) | 4.477 (n=1) | +20 | within spread (n=1) |
| | traced | 3.867 → 3.884 (+17) | 3.932 (n=1) | 3.892 (n=1) | −41 | at spread; opposite sign (n=1) |
| GLM L42 512K | untraced | 6.997 → 7.018 (+21) | 7.684 (n=1) | 7.618 (n=1) | −66 | within spread (n=1) |
| | traced | 6.634 → 6.605 (−29) | 6.621 (n=1) | 6.650 (n=1) | +29 | within spread (n=1) |

**Verdict (a): not reproduced as a table.**

- One cell reproduces: K3.1 L11 256K traced.
- Cells that contradict it in sign beyond the spread:
  - K3.1 L11 64K untraced, with ranges apart;
  - K3.1 L31 512K traced, +41 µs at n=1 against −105 µs, at the spread.
  - GLM 256K traced, −41 µs at n=1 against +17 µs, also at the spread, has the opposite sign the other way.
- Most cells sit inside the layer metric's spread at n=1.

The layer deltas are small next to the layer's run-to-run noise. Rounds 2–3 of the two table jobs (4 lock
acquisitions, about 16 lock-minutes) would turn the n=1 cells into verdicts.

### Claim (b): op alone, timed call

Main is shown both ways; the owner's "main" matches main-nol1small (see Summary).

| Case | owner main → PR | main-nol1small | main (l1_small) | PR | verdict |
|---|---|---|---|---|---|
| K3.1 L11 64K | 615 → ~403 | 563.3 [562.6–564.0] n=3 | 425.1 [423.1–427.1] n=2 | 407.0 [406.7–407.3] n=2 | PR value reproduced (+4 µs). Owner's main: closer to main-nol1small (−52 µs), not main (l1_small). Gain at matched harness: −18 µs, not −212 |
| K3.1 L31 512K | 653 → ~491 | not measured (only the owner's 64K case was asked for) | 543.5 (n=1) | 495.4 (n=1) | PR value reproduced (+4 µs, n=1). Owner's main not reproduced with l1_small (−110 µs). Gain −48 µs, not −162 |
| GLM L42 512K | 560 → ~541 | not measured | 569.6 (n=1) | 551.0 (n=1) | **reproduced** (+10/+10 µs; gain −19 µs against the owner's −19; n=1) |

The other cases, at matched harness (main with l1_small → PR, µs):

| Case | main → PR | Δ |
|---|---|---|
| K3.1 L31 64K | 412.1 → 397.9 | −14 |
| K3.1 L31 128K | 411.2 → 394.1 | −17 |
| K3.1 L31 256K | 501.6 → 483.1 (n=2) | −19 |
| K3.1 L11 128K | 568.7 → 416.3 | −152 |
| K3.1 L11 256K | 633.7 → 527.8 (n=2) | −106 |
| K3.1 L11 512K | 642.5 → 586.8 | −56 |
| GLM L42 64K | 445.7 → 411.7 | −34 |
| GLM L42 128K | 469.2 → 408.0 | −61 |
| GLM L42 256K | 466.0 → 441.6 | −24 |

### Claim (c): per-change attribution on the PR head, op alone

Δ = PR − variant, in µs. A negative Δ means the PR's setting is faster. Variant cells are n=1 and compared against the
4 µs op spread.

**BLOCK_SHIFT 10 (PR) vs 11 (.19)**

| Case | owner Δ | PR | v-bs11 | our Δ | verdict |
|---|---|---|---|---|---|
| K3.1 L11 64K | +5 | 407.0 n=2 | 402.6 | +4.4 | reproduced (sign and size; at spread) |
| K3.1 L31 128K | −13 | 394.1 | 399.3 | −5.2 | reproduced in sign, size 0.4× |
| K3.1 L31 512K | −11 | 495.4 | 498.8 | −3.5 | within spread: not reproduced |
| GLM L42 64K | −14 | 411.7 | 426.4 | −14.7 | **reproduced** |
| GLM L42 128K | −12 | 408.0 | 440.1 | −32.1 | reproduced in sign, size 2.7× |
| GLM L42 512K | −5 | 551.0 | 563.3 | −12.3 | reproduced in sign, size 2.5× |

**BLOCK_SHIFT 9** (no owner number)

| Case | PR | v-bs9 | our Δ |
|---|---|---|---|
| K3.1 L11 64K | 407.0 n=2 | 405.9 | +1.1 |
| K3.1 L31 512K | 495.4 | 492.9 | +2.4 |

Both are within the spread: BS 9 gains nothing measurable over BS 10.

**Sampling 8/32 (PR) vs 4/16** (owner: within 1 µs)

| Case | PR | v-samp4x16 | our Δ |
|---|---|---|---|
| K3.1 L11 64K | 407.0 n=2 | 405.3 | +1.7 |
| K3.1 L31 64K | 397.9 | 395.2 | +2.7 |
| K3.1 L31 512K | 495.4 | 496.5 | −1.2 |
| GLM L42 512K | 551.0 | 555.6 | −4.5 |

Reproduced as "no change": every difference is within about 4.5 µs, so within our spread. The owner's "within 1 µs"
is tighter than we can resolve.

**SCALED_K_TRID_RING 8 (PR) vs 4 (.13)** (owner: already at best)

| Case | PR | v-ring4 | our Δ |
|---|---|---|---|
| K3.1 L11 64K | 407.0 n=2 | 405.3 | +1.7 |
| K3.1 L31 64K | 397.9 | 395.4 | +2.5 |
| K3.1 L31 512K | 495.4 | 512.3 | −17.0 |

Reproduced: ring 4 is no better at 64K and 17 µs worse at 512K.

**mla.py L1 reservation on (PR) vs off (.20)**

| Case | PR | v-nores | our Δ |
|---|---|---|---|
| K3.1 L11 64K | 407.0 n=2 | 467.1 | −60.1 |
| K3.1 L31 64K | 397.9 | 452.2 | −54.3 |
| K3.1 L11 128K | 416.3 | 476.3 | −60.0 |
| K3.1 L31 128K | 394.1 | 452.3 | −58.2 |
| K3.1 L31 256K | 483.1 n=2 | 478.7 | +4.4 |

- **Free L1:** owner 1,078,144 → 1,172,608 B (+94,464). Ours: 1,123,456 → 1,172,608 B (+49,152). Not reproduced.
  His "before" figure is main-nol1small's free L1, so it includes the semaphores that the missing `l1_small_size` puts
  in general L1 (45,312 B). The reservation itself frees 49,152 B.
- **Plan:**
  - Off: k_slabs 4, stage_pages 320, 37 blocks.
  - On: k_slabs 8, stage_pages 192, 22 blocks at 64K/128K; k_slabs 4, stage_pages 384, 44 blocks at 256K+.
- **Time:** the reservation is worth 54–60 µs at 64K/128K and nothing measurable at 256K (+4.4 µs, at the spread).
- **Planner observation:** at the same free L1 (1,123,456 B), v-nores (the PR's planner: 4 slabs, 37 blocks, 467 µs)
  is 42 µs slower than main (main's planner: 8 slabs, 7 blocks, 425 µs) at K3.1 L11 64K. Observed, not understood.
  It is outside this item's scope and was reported to the orchestrator.

### Claim (d): .11, SAMPLES 32 / stride 8

SAMPLES 32 / stride 8 builds and runs in every PR build here: all 12 cases and all variants, rc=0.

Reader (NCRISC) local memory, read from each JIT cache's `sparse_sdpa_reader` ELF with `oqie22/reader_ldm.sh <jit dir>`.
The limit is 8 KiB, with a 256 B minimum stack.

| Programs | text B | firmware globals B | kernel bss B | stack B | headroom over 256 B min |
|---|---|---|---|---|---|
| PR, split-K (K3.1) | 7568–7584 | 3216 | 4164 | 800 | **544** |
| PR, no split-K (GLM) | 8416–8424 | 3216 | 3684 | 1280 | 1024 |
| main (l1_small and nol1small), split-K | 7160–7196 | 3216 | 4164 | 800 | 544 |
| main, no split-K | 8084–8096 | 3216 | 3684 | 1280 | 1024 |
| v-samp4x16 (4/16), both | as PR | 3216 | 4164 / 3684 | 800 / 1280 | 544 / 1024 |

- **The sample array uses no local memory beyond main's or 4/16's:** the kernel bss is the same in all three. The
  largest items in the K3.1 reader's bss are: counts 1025 B, table 1024 B, seen 960 B, fp16 512 B, coord 480 B,
  level 128 B.
- **Verdict (d):** reproduced. Builds and runs; reader headroom is 544 B (K3.1) and 1024 B (GLM).

## Follow-up verdicts

| Item | Verdict | Evidence |
|---|---|---|
| .19 small blocks (BS 10) | **close** | BS 10 vs 11 matches the owner's sign in all 6 cases, and is beyond the spread in 4 (GLM 64K −14.7 against his −14). BS 9 gains nothing (within 2.4 µs). |
| .11 sample array (32/8) | **close** | Builds and runs; 8/32 vs 4/16 within ±4.5 µs; reader headroom 544 B, same bss as 4/16. |
| .13 trid ring per grid (8) | **close** | Ring 4 is no better at 64K and 17 µs worse at K3.1 L31 512K. |
| .20 L1 hole (mla.py reservation) | **close, with the number corrected** | Worth 54–60 µs at K3.1 64K/128K and 0 at 256K. Frees 49,152 B, not 94,464 B; the owner's baseline included the missing `l1_small_size`. |

The planner observation (v-nores vs main at equal free L1) and the claim-(a) layer cells are not grounds to reopen
these four items. They concern the plan chooser (.18) and the layer table, and were handed to the orchestrator.

## Not validated

- Claim (a) layer cells at n ≥ 3. Rounds 2–3 were held for device time.
- main-nol1small at K3.1 L31 512K and GLM L42 512K. Only the owner's 64K case was run, to test the hypothesis.
- Our op-alone path is not the owner's op server. The PR values agree within 4–10 µs; the 615 vs 563 µs main-nol1small
  gap (52 µs) is unexplained.
- Absolute layer untraced values are 0.1–0.9 ms above the owner's; traced values are close. Host or date difference,
  not investigated.
