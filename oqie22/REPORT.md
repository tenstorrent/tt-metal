# oqie.22: #68547's staging gains, re-measured on bh-glx-110-c10u20

Work item `tt_metal_tracker-oqie.22`. Owner sources (read as data): PR #68547 (`db8ee377fb2` on main `03012cc5c28`),
its description's tables, and the follow-ups page PBeuoamiB5raxLiprgJuRy, version 1796470804-9f61.

STATUS: complete (2026-12-07). Claims (a) and (b): main and PR were each run three times (four for the cases that
had an extra round-1 run). Variants (claim c): one run each, on the orchestrator's default. Revised after reviews
r1–r4. Each verdict says what it rests on.

## Summary

- **The PR's op-alone values reproduce on K3.1 (within 3 µs); on GLM 512K ours is 13 µs above his. The owner's
  K3.1 "main" value of 615 µs reproduces under neither harness.**
  - **Plan match:** his main *plan* (1,078,144 B free L1, 3 staged blocks) matches main run with main's own perf test,
    which does not pass `l1_small_size`, so the sparse_sdpa semaphores sit in general L1. That he took his main values
    this way is an inference from this plan match, not an observation.
  - **Time:** the same run measures 563 µs at K3.1 L11 64K (n=3), not 615. With the model's `l1_small_size`, which
    the PR's table says both sides use, main has 1,123,456 B and 7 blocks, and takes 427 µs (n=4).
  - **Decomposition** of his 212 µs at K3.1 L11 64K (615 → ~403):
    - 136 µs harness (563 → 427);
    - 21 µs PR at a matched harness (427 → 406);
    - 52 µs unexplained gap between his main and ours (615 vs 563);
    - 3 µs PR-side gap (~403 vs 406).
  - **Not measured:** his other K3.1 main value (L31 512K, 653 µs) was not measured without `l1_small_size`.
- **At a matched harness the PR is faster on all 12 cases, with run ranges apart:** op alone by 16–158 µs. K3.1 L11
  128K and 256K gain the most: −158 and −107 µs.
- **The full-layer table (claim a) is not reproduced as a table.** 4 of 24 cells are reproduced (same sign, run ranges
  apart): the K3.1 L11 traced cells at 128K, 256K and 512K, and K3.1 L11 128K untraced. GLM 128K traced is not
  reproduced: the PR is 59 µs faster, with ranges apart, where he reports no change (−3 µs). The other 19 cells have
  overlapping ranges.
  - Among those 19 are the owner's large K3.1 L31 gains. At 256K he has −69/−68 µs (untraced/traced) and we have
    +40/−6. At 512K he has −156/−105 and we have +90/+47.
  - No cell contradicts him with ranges apart.
  - The round-1 GLM 128K untraced outlier (3.446 ms) did not recur: 3.040 and 3.067 ms in rounds 2–3.
- **Follow-ups, on the owner's prompt** (one prompt, see Not validated):
  - .19 (BS 10): close. BS 10 is faster on GLM 64K and 128K. On the other four cases the difference is within
    the 11 µs spread (his direction in all four, single runs).
    BS 7–8 were not tested.
  - .13 (ring 8): close. K3.1 now stages by default, and staged ring 4 is no better than 8. Ring 3 and the unstaged
    case were not measured.
  - .11 (sample array): close as **not needed**. The PR keeps total samples at 480, and the local-memory bound that
    .11 targets remains.
  - .20 (mla.py reservation): close. It frees 49,152 B (the owner says +94,464 B, which includes the missing
    `l1_small_size`), equal to .20's measured hole.
    - Given the PR's other changes, the reservation is worth 61 µs at K3.1 L11 64K (467 → 406).
    - Without it, those other changes are 40 µs slower than main at the same free L1. We infer this is mostly the
      planner; that inference was handed to .18.
    - Net: the PR gains 21 µs at a matched harness.
- **New observation (not in scope here):** at main's free L1 (1,123,456 B), the PR's planner picks a 4-slab FIFO with
  37 blocks. That runs 40 µs slower than main, whose planner picks 8 slabs and 7 blocks. We infer that the planner
  causes most of the gap; BS, samples and ring were not varied at that free L1. Proposed to the orchestrator as input to
  .18.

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
  - Rounds 2–3 ran as `plans/round23.txt`: the two 12-case table jobs only, PR → main → main → PR, after review r1.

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
    bd notes. Round 1 also captured, between the T1 and T2 replays, a traced tiny op and a 10-call trace that fed no
    reported number. They were removed after round 1 (`ad58d5f3797`), so rounds 2–3 replay T1 and T2 only.
  - **Differences from the owner's server:**
    - In-situ L1: the replay sees the forward's own free L1, with q in L1 and the output slot taken, i.e. the model's
      capacity, which is what the PR's mla.py reservation targets.
    - Mesh-wide: the call runs on 16 chips, and the time is the slowest chip's.
    - The marginal cost of a call that follows another call: no host dispatch and no other op in between.

### Spread and verdict rule

**Measured run-to-run spread**: separate pytest processes, same label, same case, over the 25 cells with n ≥ 3
(mainlog and prlog for all 12 cases, plus main-nol1small K3.1 L11 64K).

| Metric | Range within a label: smallest / median / largest | Largest at |
|---|---|---|
| Op alone | 1.0 / 4.4 / 11.4 µs | mainlog K3.1 L31 512K (532.1–543.5) |
| Layer untraced | 6 / 55 / 406 µs | prlog GLM 128K (3.040–3.446 ms, the round-1 outlier) |
| Layer traced | 9 / 32 / 88 µs | prlog K3.1 L11 512K (5.949–6.037 ms) |

**Verdict rule** (set before the runs, for claims a and b):

- **Reproduced:** our difference has the owner's sign, and the two sides' run ranges do not overlap. For a "no change"
  claim, the difference must be within the spread.
- **Not reproduced:** otherwise.
- **Not measured:** with the reason given.

How the rule applies to each claim:

- **Claims (a) and (b):** both sides have n ≥ 3, so the rule applies to their run ranges directly.
- **Claim (c):** the variants have one run each. A single variant run differs from the PR when |Δ| exceeds the op
  spread (> 11 µs); otherwise it is "within the spread", which reproduces a "no change" claim.
  - This threshold was set after rounds 2–3. It replaces round 1's 4 µs threshold, because with n ≥ 3 the measured
    op spread is 11.4 µs.

## Results

All run logs are in `/home/mvasilijevic/repos/sparse-sdpa-orch/logs/oqie.22/`:

| Label | Run logs |
|---|---|
| prlog | `run-prlog-20261207T123252Z.log`, `…T130200Z.log`, `…T201210Z.log`, `…T210136Z.log`, `…T211336Z.log` |
| mainlog | `run-mainlog-20261207T124452Z.log`, `…T131000Z.log`, `…T184038Z.log`, `…T210536Z.log`, `…T210936Z.log` |
| main-nol1small | `run-main-nol1small-20261207T182001Z.log`, `…T202248Z.log`, `…T203957Z.log` |
| v-bs11 | `run-v-bs11-20261207T202534Z.log` |
| v-bs9 | `run-v-bs9-20261207T203111Z.log` |
| v-samp4x16 | `run-v-samp4x16-20261207T203451Z.log` |
| v-ring4 | `run-v-ring4-20261207T204140Z.log` |
| v-nores | `run-v-nores-20261207T204617Z.log` |

The first prlog and mainlog K3.1 L11 64K runs (12:32Z, 12:44Z) were started by hand with `oqie22/run_case.sh`. The rest ran from the driver logs `driver-20261207T130122Z-round1.log` (steps 1–3) and `driver-20261207T181947Z-round1d.log`, then `driver-20261207T210052Z-round23.log`. Drivers `round1b`, `round1c` and the first `round1d` (`…T165721Z`) were stopped while they were waiting for the lock. Per-run JSON is in
`/data/mvasilijevic/experiments/2026-12-07-oqie/oqie.22/runs/<label>/`. Aggregates are in `summary-final.{md,json}` (round 1 alone: `summary-round1.{md,json}`) in
the same directory, written by `python oqie22/summarize.py <log dir> --json <path>`.

Heads:
- PR side: `b6d11a3cd33` for the first two prlog runs, `c7954da56a2` for the rest of round 1, `ad58d5f3797` for rounds
  2–3. Rounds 2–3 records also show `5c674185caf` and `e916be6b9e3`: report-only commits made while the jobs ran.
  `git diff --stat ad58d5f3797 e916be6b9e3` touches only `oqie22/REPORT.md` and `oqie22/plans/round23.txt`, so every
  rounds 2–3 run used the `ad58d5f3797` code and library. All heads are `db8ee377fb2` plus harness-only commits.
- **One record's tree snapshot reads empty** (`dirty_diff_sha1` da39a3ee, the hash of an empty diff): prlog K3.1 L31
  64K at 21:02:02Z. The run is valid and is kept.
  - **Why it reads empty:** the plugin takes `git diff` when it writes each record. That record was written in the same
    second that the pre-commit hook of commit `5c674185caf` stashed the uncommitted plan-log edit (hook patch file at
    21:02:02.6).
  - **Why it is valid:** the run used the library built at 21:01:08 with the plan log. Its `OQIE22_PLAN` line
    (21:02:02.549) shows the PR plan: free_l1 1,172,608 B, 22 blocks, BS 10.
  - **The other 47 rounds 2–3 records** carry the expected hashes: d221b79c on prlog, dfe0ea95 on mainlog.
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
| K3.1 L31 64K | untraced | 2.317 → 2.300 (−17) | 2.483 [2.479–2.486] n=3 | 2.488 [2.429–2.502] n=3 | +5 | not reproduced (ranges overlap) |
| | traced | 2.097 → 2.087 (−10) | 2.144 [2.128–2.158] n=3 | 2.131 [2.111–2.143] n=3 | −13 | not reproduced (ranges overlap) |
| K3.1 L31 128K | untraced | 2.852 → 2.837 (−15) | 3.064 [3.040–3.072] n=3 | 3.051 [3.036–3.071] n=3 | −13 | not reproduced (ranges overlap) |
| | traced | 2.626 → 2.601 (−25) | 2.664 [2.648–2.665] n=3 | 2.647 [2.635–2.656] n=3 | −17 | not reproduced (ranges overlap) |
| K3.1 L31 256K | untraced | 3.990 → 3.921 (−69) | 4.303 [4.258–4.345] n=4 | 4.343 [4.299–4.432] n=4 | +40 | not reproduced (ranges overlap) |
| | traced | 3.757 → 3.689 (−68) | 3.759 [3.729–3.784] n=4 | 3.753 [3.750–3.765] n=4 | −6 | not reproduced (ranges overlap) |
| K3.1 L31 512K | untraced | 6.161 → 6.005 (−156) | 6.909 [6.896–6.951] n=3 | 6.999 [6.944–7.027] n=3 | +90 | not reproduced (ranges overlap) |
| | traced | 5.860 → 5.755 (−105) | 5.936 [5.901–5.966] n=3 | 5.983 [5.933–6.007] n=3 | +47 | not reproduced (ranges overlap) |
| K3.1 L11 64K | untraced | 2.368 → 2.346 (−22) | 2.494 [2.467–2.503] n=4 | 2.513 [2.478–2.516] n=4 | +19 | not reproduced (ranges overlap) |
| | traced | 2.135 → 2.104 (−31) | 2.173 [2.163–2.183] n=4 | 2.161 [2.158–2.191] n=4 | −13 | not reproduced (ranges overlap) |
| K3.1 L11 128K | untraced | 3.036 → 2.859 (−177) | 3.132 [3.086–3.133] n=3 | 3.070 [3.062–3.082] n=3 | −62 | **reproduced** (size 0.35×) |
| | traced | 2.818 → 2.637 (−181) | 2.744 [2.717–2.749] n=3 | 2.676 [2.668–2.680] n=3 | −68 | **reproduced** (size 0.38×) |
| K3.1 L11 256K | untraced | 4.145 → 4.014 (−131) | 4.418 [4.373–4.463] n=4 | 4.376 [4.348–4.428] n=4 | −42 | not reproduced (ranges overlap) |
| | traced | 3.893 → 3.790 (−103) | 3.917 [3.906–3.926] n=4 | 3.808 [3.803–3.823] n=4 | −110 | **reproduced** |
| K3.1 L11 512K | untraced | 6.246 → 6.227 (−19) | 7.060 [7.054–7.082] n=3 | 7.052 [6.974–7.096] n=3 | −8 | not reproduced (ranges overlap) |
| | traced | 6.028 → 5.968 (−60) | 6.117 [6.107–6.163] n=3 | 5.963 [5.949–6.037] n=3 | −155 | **reproduced** (size 2.6×) |
| GLM L42 64K | untraced | 2.425 → 2.378 (−47) | 2.511 [2.505–2.511] n=3 | 2.480 [2.479–2.556] n=3 | −31 | not reproduced (ranges overlap) |
| | traced | 2.076 → 2.062 (−14) | 2.127 [2.116–2.129] n=3 | 2.113 [2.070–2.133] n=3 | −14 | not reproduced (ranges overlap) |
| GLM L42 128K | untraced | 3.013 → 2.956 (−57) | 3.143 [3.126–3.145] n=3 | 3.067 [3.040–3.446] n=3 | −77 | not reproduced (ranges overlap; the PR's 3.446 is the round-1 outlier) |
| | traced | 2.681 → 2.678 (−3) | 2.689 [2.640–2.709] n=3 | 2.630 [2.618–2.632] n=3 | −59 | not reproduced: PR 59 µs faster, ranges apart, where he reports no change (his −3 µs is below the 9 µs spread) |
| GLM L42 256K | untraced | 4.212 → 4.215 (+3) | 4.457 [4.451–4.483] n=3 | 4.485 [4.477–4.655] n=3 | +28 | not reproduced (ranges overlap) |
| | traced | 3.867 → 3.884 (+17) | 3.911 [3.891–3.932] n=3 | 3.892 [3.892–3.900] n=3 | −19 | not reproduced (ranges overlap) |
| GLM L42 512K | untraced | 6.997 → 7.018 (+21) | 7.650 [7.588–7.684] n=3 | 7.618 [7.575–7.631] n=3 | −32 | not reproduced (ranges overlap) |
| | traced | 6.634 → 6.605 (−29) | 6.654 [6.621–6.694] n=3 | 6.650 [6.633–6.698] n=3 | −4 | not reproduced (ranges overlap) |

**Verdict (a): not reproduced as a table.** Main and PR were each run three times (four for 3 cases).

- **Reproduced: 4 of 24 cells.** These are K3.1 L11 128K untraced and traced, and K3.1 L11 256K and 512K traced.
  Their sizes differ from his: 0.35–0.38× at L11 128K, 1.07× at L11 256K, 2.6× at L11 512K.
- **Not reproduced, ranges apart: GLM 128K traced.** He reports no change (−3 µs, below the 9 µs spread); the PR is
  59 µs faster.
- **Not reproduced: 19 cells,** all with overlapping ranges.
  - **The owner's large K3.1 L31 gains:** 256K −69/−68 µs and 512K −156/−105 µs (untraced/traced). We measure
    +40/−6 and +90/+47.
  - **Opposite sign:** 7 of the 19 cells have the opposite sign to his, all within overlapping ranges, so none
    contradicts him with ranges apart.
- **Op alone vs layer:** at K3.1 L31 512K the op alone is 50 µs faster on the PR (claim b), with ranges apart, but
  the layer is not faster. Observed, not understood.

### Claim (b): op alone, timed call

Main is shown both ways. The owner's main *plan* matches main-nol1small; his main *time* matches neither (see Summary).

| Case | owner main → PR | main-nol1small | main (l1_small) | PR | verdict |
|---|---|---|---|---|---|
| K3.1 L11 64K | 615 → ~403 | 563.3 [562.6–564.0] n=3 | 427.1 [423.1–428.4] n=4 | 406.1 [404.7–407.3] n=4 | PR value **reproduced** (+3 µs). Owner's main **not reproduced** under either harness: −52 µs without l1_small, −188 µs with it. Gain at matched harness −21 µs, not −212 (ranges apart) |
| K3.1 L31 512K | 653 → ~491 | not measured (only the owner's 64K case was asked for) | 542.3 [532.1–543.5] n=3 | 492.0 [491.8–495.4] n=3 | PR value **reproduced** (+1 µs). Owner's main not reproduced with l1_small (−111 µs). Gain −50 µs, not −162 (ranges apart) |
| GLM L42 512K | 560 → ~541 | not measured | 570.4 [569.6–571.0] n=3 | 553.6 [551.0–558.7] n=3 | Gain **reproduced**: −17 µs against his −19, ranges apart. Both our values are above his: main +10, PR +13 µs |

The other cases, at matched harness (main with l1_small → PR, µs):

| Case | main → PR | Δ |
|---|---|---|
| K3.1 L31 64K | 411.9 → 390.7 | −21 |
| K3.1 L31 128K | 410.4 → 394.1 | −16 |
| K3.1 L31 256K | 504.0 → 481.5 (n=4) | −22 |
| K3.1 L11 128K | 573.8 → 416.3 | −158 |
| K3.1 L11 256K | 634.3 → 527.6 (n=4) | −107 |
| K3.1 L11 512K | 640.0 → 586.8 | −53 |
| GLM L42 64K | 444.7 → 409.9 | −35 |
| GLM L42 128K | 465.8 → 408.0 | −58 |
| GLM L42 256K | 462.9 → 445.4 | −17 |

All n=3 unless marked; the main and PR ranges are apart in every case (`summary-final.md`).

### Claim (c): per-change attribution on the PR head, op alone

Δ = PR − variant, in µs. A negative Δ means the PR's setting is faster. The PR column is its median [range] over n=3–4.
The variant cells are n=1: a variant differs when |Δ| > 11 µs, the op spread (see the verdict rule).

**BLOCK_SHIFT 10 (PR) vs 11 (.19)**

| Case | owner Δ | PR | v-bs11 | our Δ | verdict |
|---|---|---|---|---|---|
| K3.1 L11 64K | +5 | 406.1 [404.7–407.3] | 402.6 | +3.5 | within the spread |
| K3.1 L31 128K | −13 | 394.1 [390.6–394.5] | 399.3 | −5.2 | within the spread |
| K3.1 L31 512K | −11 | 492.0 [491.8–495.4] | 498.8 | −6.8 | within the spread |
| GLM L42 64K | −14 | 409.9 [408.6–411.7] | 426.4 | −16.5 | **reproduced** |
| GLM L42 128K | −12 | 408.0 [407.5–415.6] | 440.1 | −32.1 | **reproduced**, size 2.7× |
| GLM L42 512K | −5 | 553.6 [551.0–558.7] | 563.3 | −9.7 | within the spread |

BS 10 is faster on GLM 64K and 128K (16–32 µs). On the other four cases the difference is within the 11 µs spread,
though in his direction in all four (single variant runs). Where he reports a gain, none of the four is reproduced;
none shows a loss beyond the spread either.

**BLOCK_SHIFT 9** (no owner number)

| Case | PR | v-bs9 | our Δ |
|---|---|---|---|
| K3.1 L11 64K | 406.1 [404.7–407.3] | 405.9 | +0.2 |
| K3.1 L31 512K | 492.0 [491.8–495.4] | 492.9 | −0.9 |

Both are within the spread: BS 9 gains nothing measurable over BS 10.

**Sampling 8/32 (PR) vs 4/16** (owner: within 1 µs)

| Case | PR | v-samp4x16 | our Δ |
|---|---|---|---|
| K3.1 L11 64K | 406.1 [404.7–407.3] | 405.3 | +0.8 |
| K3.1 L31 64K | 390.7 [390.4–397.9] | 395.2 | −4.5 |
| K3.1 L31 512K | 492.0 [491.8–495.4] | 496.5 | −4.5 |
| GLM L42 512K | 553.6 [551.0–558.7] | 555.6 | −2.0 |

Reproduced as "no change": every |Δ| is ≤ 4.5 µs, within the 11 µs spread. The owner's "within 1 µs" is tighter
than we can resolve.

**SCALED_K_TRID_RING 8 (PR) vs 4 (.13)** (owner: already at best)

| Case | PR | v-ring4 | our Δ |
|---|---|---|---|
| K3.1 L11 64K | 406.1 [404.7–407.3] | 405.3 | +0.8 |
| K3.1 L31 64K | 390.7 [390.4–397.9] | 395.4 | −4.7 |
| K3.1 L31 512K | 492.0 [491.8–495.4] | 512.3 | −20.3 |

Reproduced. Ring 4 is within the spread at 64K, and 20 µs worse at K3.1 L31 512K (beyond the spread).

**mla.py L1 reservation on (PR) vs off (.20)**

| Case | PR | v-nores | our Δ |
|---|---|---|---|
| K3.1 L11 64K | 406.1 [404.7–407.3] | 467.1 | −61.0 |
| K3.1 L31 64K | 390.7 [390.4–397.9] | 452.2 | −61.5 |
| K3.1 L11 128K | 416.3 [412.8–420.0] | 476.3 | −60.0 |
| K3.1 L31 128K | 394.1 [390.6–394.5] | 452.3 | −58.2 |
| K3.1 L31 256K | 481.5 [479.1–483.5] | 478.7 | +2.8 |

- **Free L1:** owner 1,078,144 → 1,172,608 B (+94,464). Ours: 1,123,456 → 1,172,608 B (+49,152). Not reproduced.
  His "before" figure is main-nol1small's free L1, so it includes the semaphores that the missing `l1_small_size` puts
  in general L1 (45,312 B). The reservation itself frees 49,152 B.
- **Plan:**
  - Off: k_slabs 4, stage_pages 320, 37 blocks.
  - On: k_slabs 8, stage_pages 192, 22 blocks at 64K/128K; k_slabs 4, stage_pages 384, 44 blocks at 256K+.
- **Time:** at K3.1 L11 64K the three measured points are:
  - main, 1,123,456 B: 427 µs (n=4);
  - v-nores, the PR without the reservation, at the same 1,123,456 B: 467 µs (n=1);
  - PR, 1,172,608 B: 406 µs (n=4).

  They give three differences:
  - **The reservation, with everything else in the PR fixed:** PR − v-nores = 406 − 467 = **−61 µs**.
  - **The PR's other changes at main's free L1:** v-nores − main = 467 − 427 = **+40 µs**. These are the planner,
    BS 10, samples 32/8 and ring 8. We attribute the 40 µs mostly to the planner, which picks 4 slabs / 37 blocks
    against main's 8 / 7. That is an inference, not a measurement: at K3.1 L11 64K, v-bs11, v-ring4 and v-samp4x16
    each differ from the PR by ≤ 3.5 µs, but they were measured at the PR's free L1, not at 1,123,456 B.
  - **Net:** −61 + 40 = **−21 µs**, the PR's whole gain over main at a matched harness (427 → 406). This is not the
    reservation's value alone.
- **Across the cases:** PR − v-nores is 58–62 µs at 64K/128K. At 256K it is +2.8 µs, within the spread.
- **Hole match:** the measured reservation gain equals .20's measured hole on both models. On K3.1 the gain is
  1,172,608 − 1,123,456 = 49,152 B. On GLM, PR − main is 1,265,024 − 1,219,968 = 45,056 B, and .20's GLM hole is
  45,056 B. On GLM this is PR vs main, not a v-nores run; the reservation is the only change in free L1 between them,
  because K3.1's v-nores equals main's free L1 exactly.
- **Planner observation:** at the same free L1 (1,123,456 B), v-nores (the PR's planner: 4 slabs, 37 blocks, 467 µs)
  is 40 µs slower than main (main's planner: 8 slabs, 7 blocks, 427 µs) at K3.1 L11 64K. The gap is observed; that the
  planner causes it is an inference, and why is not understood.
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

- **The PR keeps the total sample count at 480; the sample array is still in reader local memory.** The kernel
  bss is the same in all three builds because `seen` (480 samples × 2 B = 960 B) is the same size:
  - the PR's stride 8 × 32 samples on 120 cores gives 15 samplers × 32 = 480;
  - main's stride 4 × 16 gives 30 × 16 = 480.

  The largest items in the K3.1 reader's bss are: counts 1025 B, table 1024 B, seen 960 B, fp16 512 B, coord 480 B,
  level 128 B.
- **The local-memory bound that .11 targets remains.** At stride 4 (30 samplers), the 544 B of headroom gives at most
  about (960 + 544) / (2 × 30) ≈ 25 samples per sampler. That drops to about 22 if `coord` also scales with the sample
  count. This is .11's own "SAMPLES>~25 / SAMPLER_STRIDE<4" limit.
- **Verdict (d):** reproduced. Builds and runs; reader headroom is 544 B (K3.1) and 1024 B (GLM).

## Follow-up verdicts

| Item | Verdict | Evidence |
|---|---|---|
| .19 small blocks (BS 10) | **close** | BS 10 is faster on GLM 64K and 128K (−16.5 and −32.1 µs against his −14 and −12, beyond the 11 µs spread). On the other four cases the difference is within the spread, his direction in all four (single runs); there is no regression beyond the spread. BS 9 is within the spread (no gain). BS 7–8, which are in .19's scope, were not tested. The owner's bound is unchanged: MAX_BLOCKS cannot grow because the reader's local memory is full. |
| .11 sample array (32/8) | **close as not needed** | .11 reads "Do only if oqie.8 selects SAMPLES>25 or stride<4"; nothing selected that. The PR keeps total samples at 480 (32 × stride 8, against 16 × stride 4 on main), builds and runs, with 544 B reader headroom. 8/32 vs 4/16 is within ±4.5 µs, inside the op spread. The owner measured ≤ 49% vs ~40% hit with 8× samples. The local-memory bound remains (about 22–25 samples per sampler at stride 4); it is not resolved upstream. |
| .13 trid ring per grid (8) | **close** | K3.1 now stages by default (stage_pages > 0 in every K3.1 plan). Staged, ring 4 is no better than 8 at 64K and 20 µs worse at K3.1 L31 512K. .13's finding was ring 3–4 on unstaged K3.1. Ring 3, and the unstaged case, were not measured. |
| .20 L1 hole (mla.py reservation) | **close, with the number corrected** | Frees 49,152 B on K3.1, equal to .20's hole; on GLM, PR − main is 45,056 B, also equal to .20's hole. Not 94,464 B: the owner's baseline included the missing `l1_small_size`. The reservation is worth 58–62 µs (PR − v-nores) at K3.1 64K/128K given the PR's other changes, and 0 at 256K. Without it, those changes are 40 µs slower than main at the same free L1 (K3.1 L11 64K); we infer this is mostly the planner, handed to .18. The PR's net gain at a matched harness is 21 µs. |

The planner observation (v-nores vs main at equal free L1) and the claim-(a) layer cells are not grounds to reopen
these four items. They concern the plan chooser (.18) and the layer table, and were handed to the orchestrator.

## Not validated

- **One prompt.** Every case uses one prompt, InfiniteBench code_debug. The K3.1 trace is "on the same prompt
  (InfiniteBench code_debug ...)" (`perf_cases.py:84`), and GLM uses the 517k trace of the same prompt. Staging hit
  rates depend on the prompt, and so do the BS, sampling, ring and reservation deltas. This is enough to verify the
  owner's claims, which use the same prompt, but not to generalize them.
- Variant cells (claim c) at n ≥ 3: only round 1 was run for them, on the orchestrator's default.
- main-nol1small at K3.1 L31 512K and GLM L42 512K. Only the owner's 64K case was run, to test the hypothesis.
- Our op-alone path is not the owner's op server. The PR values agree within 1–3 µs on K3.1, and are 13 µs above his
  on GLM 512K. The 615 vs 563 µs main-nol1small gap (52 µs) is unexplained.
- Absolute layer untraced values are 0.1–0.9 ms above the owner's; traced values are close. Host or date difference,
  not investigated.
- Why the K3.1 L31 512K op-alone gain (−50 µs) does not show in the layer (+90/+47 µs, ranges overlap). Not
  investigated.
