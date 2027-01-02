# Blackhole perf for twelve SFPU op-class ports

One command measures, on a single Blackhole card, main against branch for:

| Key | PR | Branch | Head |
|---|---|---|---|
| `ln` | #72052 logical_not | `virdhatchani/logical_not_sfpu_op_class` | `79f730253fd` |
| `shift` | #72055 binary shifts | `virdhatchani/binary_shift_sfpu_op_class` | `31431676eec` |
| `cmp` | #72081 comparisons to zero | `virdhatchani/zero_comparison_sfpu_op_class` | `8698c6a2f8f` |
| `sign` | #72094 sign | `virdhatchani/sign_sfpu_op_class` | `8c578e9103a` |
| `sbw` | #72129 sigmoid_bw | `virdhatchani/sigmoid_bw_sfpu_op_class` | `f10f5390f2e` |
| `elubw` | #72130 elu_bw | `virdhatchani/elu_bw_sfpu_op_class` | `469f043337e` |
| `hsbw` | #72131 hardsigmoid_bw | `virdhatchani/hardsigmoid_bw_sfpu_op_class` | `6958e284a22` |
| `hwbw` | #72132 hardswish_bw | `virdhatchani/hardswish_bw_sfpu_op_class` | `8486d166721` |
| `asbw` | #72141 asin_bw | `virdhatchani/asin_bw_sfpu_op_class` | `55043439c53` |
| `acbw` | #72142 acos_bw | `virdhatchani/acos_bw_sfpu_op_class` | `72df0aecfdf` |
| `ahbw` | #72140 asinh_bw | `virdhatchani/asinh_bw_sfpu_op_class` | `1ee40ca497a` |
| `lbw` | #72139 logit_bw | `virdhatchani/logit_bw_sfpu_op_class` | `5ea4cea2607` |

All twelve are on main `84cf6a9540a`. The last eight (`sbw` … `lbw`) are the backward ops.

## Prerequisites

- **One Blackhole card**, with nothing else running on it. On a shared machine, set `LOCK` to the flock file the
  other jobs use (for example `/tmp/tt-llk-test-blackhole.lock`).
- **A tt-metal checkout built with `./build_metal.sh`.** Keep the Tracy profiler on (the default; the kernel-time
  stage needs it) and create `python_env` (`./create_venv.sh`). Check it out at `8c74ac580a4`, at main `84cf6a9540a`,
  or at any of the branches: they change device code, tt-llk tests and docs only, so the host build is the same. Main's commits from `8c74ac580a4` to `84cf6a9540a` change host files only in
  `models/`, `tt-train/`, the MoE block op (`ttnn/cpp/ttnn/operations/experimental/moe_block`) and its tests, and a
  CI test list. Nothing here loads them, and the host check leaves them out. It needs
  a clean tree: no local changes to host code. The script uses this checkout's git only. It fetches the
  branches and adds detached worktrees under `OUT/work`. It never changes the checkout or its files.
- **`git fetch` access to tenstorrent/tt-metal** as `origin` (set `REMOTE` if your remote has another name).
- **tt-llk test environment:** the script reuses the checkout's `tt_metal/tt-llk/tests/.venv` and `tests/sfpi` if they
  exist (from `tt_metal/tt-llk/tests/setup_testing_env.sh`). Otherwise it creates both under `OUT/llk_env`
  (about 2 GB). That step needs pip and GitHub release downloads.
- **About 10 GB free disk.** The script stops when fewer than `MIN_FREE_GB` (8) are free. JIT caches, profiler
  dumps and raw bit-exact data are deleted after each stage.

## Caches

Device code is compiled at run time, and both caches involved are keyed by kernel path and variant, not by
source. A stale entry would therefore measure the wrong side without any error. The script handles this:

- **ttnn JIT cache:** every ttnn run gets its own `TT_METAL_CACHE` under `OUT/work/cache`, one per PR, stage
  and side. The default `~/.cache/tt-metal-cache` is never read.
- **tt-llk ELFs:** each side builds under its own `RUNNER_TEMP` (`OUT/work/rt_<pr>_<side>`), and that folder is
  deleted before each side compiles. The default `/tmp/tt-llk-build-<uid>` is never read.
- **Kernel sources:** each ttnn run points `TT_METAL_HOME` at that side's worktree. The kernels compile from
  main's or the branch's sources, never from `REPO`'s checkout.
- **Start and end:** every cache, profiler dump and worktree under `OUT/work` is deleted when the script
  starts and when it ends (also on Ctrl-C).
- **Environment:** `TT_METAL_CACHE`, `TT_METAL_SIMULATOR*`, `TT_METAL_SLOW_DISPATCH_MODE`, `TT_METAL_WATCHER`,
  `TT_METAL_DPRINT_CORES`, `TT_METAL_DEVICE_PROFILER`, `TT_METAL_PROFILER_DIR` and `LLK_HOME` are unset if
  set.

Before starting, check that nothing else is using the card (`tt-smi -ls`, `pgrep -af pytest`). Use a fresh
`OUT` directory, so old results can't mix into `SUMMARY.md`.

## Command

```bash
cd /path/to/bh_all                                         # this directory: run_all.sh, lib/, README.md
REPO=/path/to/tt-metal bash run_all.sh 2>&1 | tee run_all.out   # all twelve PRs, in tmux or screen
```

To run some of the PRs only, name their keys: `REPO=/path/to/tt-metal bash run_all.sh sbw elubw hsbw hwbw asbw acbw
ahbw lbw` runs the eight backward ops. Results go to `./results_blackhole`.

| Knob | Default | Meaning |
|---|---|---|
| `OUT` | `./results_blackhole` | Results directory |
| `BUILD` | `$REPO` | Where the build lives (`ttnn/`, `runtime/`, `build/`) |
| `PY` | `$BUILD/python_env/bin/python` | Python with ttnn |
| `LOCK` | none | flock file for a shared card. Each card command holds it from outside. The tt-llk runner gets a private lock, since its watchdog would take a long wait for the lock as a hang. |
| `NO_CARD_RESET` | 1 (on) | The tt-llk runner's hang watchdog (300 s without output) normally runs `tt-smi -r`; by default this blocks that. Set 0 to allow it |
| `SKIP_LLK=1`, `SKIP_TTNN_PERF=1`, `SKIP_BITS=1` | off | Skip a stage |
| `DRY_SHORT=1` | off | Smoke test: 1 run per side, 2 shapes, smaller bit-exact sets. Not for PR numbers |
| `ARCH=wormhole` | `blackhole` | Run on a Wormhole card instead |
| `KEEP_WORKTREES=1` | off | Keep `OUT/work` for debugging |
| `MIN_FREE_GB`, `TTNN_TIMEOUT` | 8, 5400 | Stop below this much free disk; kill a ttnn run after this many seconds |
| `ALLOW_HOST_DIFF=1` | off | Run even if the build's host code differs from the PR's main (outside `tt_metal/hw`, `tt_metal/tt-llk`, `docs` and `models`) |

## What it measures, per PR

1. **tt-llk perf** (`<pr>/llk_perf.md`): cycles of the op's slice of the LLK perf harness. It compares the branch's
   first commit (main's kernel plus the PR's new test cases) with its HEAD, over 3 interleaved runs per side. It
   gives TILE_LOOP (cycles per tile) and INIT tables, each with `MATH_ISOLATE` and `L1_TO_L1`, and each side's
   run-to-run range.
   - `ln`: `perf_eltwise_unary_sfpu.py --op LogicalNot`
   - `shift`: `perf_eltwise_binary_sfpu.py -k test_perf_eltwise_binary_sfpu_shift`
   - `cmp`: `perf_eltwise_unary_sfpu.py` with the six `*Zero` ops
   - `sign`: `perf_eltwise_unary_sfpu.py --op Sign`
   - `sbw`, `elubw`, `hsbw`, `hwbw`, `asbw`, `acbw`, `ahbw`, `lbw`: `perf_eltwise_binary_sfpu.py --op SfpuSigmoidBw`
     (`SfpuEluBw`, `SfpuHardsigmoidBw`, `SfpuHardswishBw`, `SfpuAsinBw`, `SfpuAcosBw`, `SfpuAsinhBw`, `SfpuLogitBw`):
     each op's one perf test, bfloat16

   Commit 0 is the parent of the op-class commit, the one whose subject reads "`[LLK] [SFPU] <Class> [as an [SFPU]] op
   class, <what> through it`". It must change only tt-llk tests; the backward ops' commit 0 may also add the op's
   value to Wormhole's `BinaryOp` enum (`ckernel_defs.h`), which the new tests need and commit 0's kernels don't use.
   Commits after the op class (its tests, unrolling or other optimizations, the legacy kernel's removal) are all part
   of HEAD, so commit 0 against HEAD is the whole change.
2. **ttnn kernel time** (`<pr>/ttnn_perf.md`): the first `-KERNEL` zone start to the last zone end of each program,
   as the median of 40 calls per config. `lib/kspan.py` reads it from the raw device-profiler log and measures it
   within each group of cores that share a timer: on the Blackhole p150b used so far, one column of cores counts from
   another zero, which made Tracy's `DEVICE KERNEL DURATION` read ~1.6e12 ns. With one timer group (Wormhole) the two
   are equal; the run log's `kspan:` line counts the programs with more than one group. kspan reads the raw log only
   when it is whole (header lines, no cut row) and re-reads one that is not for up to 5 s; a log that stays
   malformed, as a full disk leaves it, stops the run with a `kspan:` error. Each op and dtype runs 9 L1-sharded
   configs and 10 interleaved ones (5 shapes, DRAM and L1).
   Main's device sources run against the branch's on the same host build, 3 runs per side in alternating order. The
   ops and dtypes are the ones each PR timed on Wormhole:
   - `ln`: `ttnn.logical_not` (bfloat16, int32), plus 11 fused uses (`ttnn.add` / `ttnn.multiply` activations,
     `[ABS, LOGICAL_NOT]` chain)
   - `shift`: left int32, right int32 / uint32 / uint16, logical right int32. No other op uses the shifts.
   - `cmp`: `eqz` … `lez` and `logical_and/or/xor` (22 op/dtype pairs); `eq` … `le` on bfloat8_b and bfloat4_b;
     7 fused uses; `ttnn.moe` at its 4 test shapes
   - `sign`: `ttnn.sign` (bfloat16, float32), plus 5 fused uses
   - `sbw`, `hsbw`, `hwbw`, `asbw`, `acbw`, `ahbw`, `lbw`: `ttnn.sigmoid_bw`, `ttnn.hardsigmoid_bw`,
     `ttnn.hardswish_bw`, `ttnn.asin_bw`, `ttnn.acos_bw`, `ttnn.asinh_bw`, `ttnn.logit_bw`, bfloat16 (only bfloat16
     tiles reach the op's tile API; other dtypes run the composite)
   - `elubw`: `ttnn.elu_bw` and `ttnn.celu_bw` at alpha 1 (the same kernel), bfloat16
3. **Bit-exactness** (`<pr>/bits.txt`): the same ops on main and on the branch, bit for bit. The inputs are every
   bfloat16 / uint16 word, about 1M float32 / int32 / uint32 words (with ±0, ±inf, NaN and denormals), and
   bfloat8_b. Shifts run 108 cases (with broadcast and scalar amounts) plus `logical_left_shift`. Comparisons also
   run `eq` … `le` on block-float inputs. The backward ops run every bfloat16 word as x against a set of grads and
   as grad against a set of x (edges, infinities, NaNs), in DRAM and height-sharded L1, plus a bfloat8_b set that
   checks the composite path is unchanged.

## Expected runtime

These times come from the Wormhole n300 runs of these scripts. `sign` ran in full here in 8.5 min, and the first
four ran in 21 min with `DRY_SHORT=1`. For the eight backward ops, `asbw acbw ahbw lbw` ran in 10 min and `sbw` in
2.5 min with `DRY_SHORT=1`, and `acbw` ran in full in 4.5 min (tt-llk 2 min, ttnn 1.5 min, bit-exact 45 s over its
4.8M words). The other backward rows scale that run by each op's ttnn combos and bit-exact set. Blackhole should take
about as long. Each stage's first run on each side also JIT-compiles its kernels, which takes 20-60 s; the times
include it.

| PR | tt-llk perf | ttnn kernel time | Bit-exact | Total |
|---|---|---|---|---|
| `ln` | ~3 min | ~10 min | ~1 min | ~15 min |
| `shift` | ~3 min | ~5 min | ~4 min | ~12 min |
| `cmp` | ~4 min | ~25 min | ~10 min | ~40 min |
| `sign` | ~2 min | ~5 min | ~1 min | ~8.5 min (measured) |
| `sbw` | ~2 min | ~1.5 min | ~0.5 min | ~4.5 min |
| `elubw` | ~2 min | ~2.5 min | ~1 min | ~5.5 min |
| `hsbw` | ~2 min | ~1.5 min | ~0.5 min | ~4.5 min |
| `hwbw` | ~2 min | ~1.5 min | ~1 min | ~5 min |
| `asbw` | ~2 min | ~1.5 min | ~0.5 min | ~4.5 min |
| `acbw` | 2 min | 1.5 min | 0.75 min | 4.5 min (measured) |
| `ahbw` | ~2 min | ~1.5 min | ~0.5 min | ~4.5 min |
| `lbw` | ~2 min | ~1.5 min | ~1 min | ~5 min |

The first four take about 1 h 15 min, the eight backward ops about 40 min.

## What to send back

- One paste file: `python3 lib/paste.py <OUT> <file.md> [key ...]` reads `OUT` only and writes `SUMMARY.md`, every
  ttnn run's per-config medians and kspan stats, the tt-llk rows, the bit-exact verdicts, `run.log` and the end of
  each failed stage's log into one Markdown file (about 10 KB per PR). Its last line, `canonical-sha256`, lets the
  receiver check that nothing changed in transit.
- `results_blackhole/results.tgz`: `SUMMARY.md`, the per-PR tables, raw JSON / CSV and logs (no raw bit data,
  a few MB).
- `results_blackhole/SUMMARY.md` alone gives, per PR, the mean change of math-only cycles per tile and of sharded /
  interleaved kernel time, the bit-exact verdict, and a **"Paste line"** ready for the PR description.

If a stage fails, the script records it and goes on. `SUMMARY.md` lists each stage's status, `run.log` has the
timeline, and the logs are under `<pr>/logs`, `<pr>/ttnn` and `<pr>/bits`. To rerun one PR, run
`bash run_all.sh <pr>` with the same `OUT`. `SUMMARY.md` is then rebuilt from every PR's results in `OUT`.
