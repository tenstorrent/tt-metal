# DIDT Tests

This directory contains DIDT tests for validating the behavior, performance, and power consumption characteristics of TT-Metal operations across various hardware configurations.

## Available Tests

- **`test_binary_mul.py`**: Binary element-wise multiplication for power consumption analysis
- **`test_deepseek_v3_128k_matmul.py`**: Deepseek V3 prefill matmuls with 128k sequence length
- **`test_duty_cycle.py`**: Duty cycle testing with alternating matmul/non-matmul workloads
- **`test_ff1_matmul.py`**: Feed-forward layer matmul with/without GELU activation
- **`test_lm_head_matmul.py`**: Language model head matmul operations
- **`test_matmul_run_to_run_determinism.py`**: Run-to-run determinism gate for the 2D-mcast MLA matmul on a Blackhole galaxy
- **`test_minimal_matmul.py`**: Basic matmul operations for baseline testing
- **`test_mla_sdpa.py`**: Multi-Layer Attention SDPA with submesh support
- **`test_mm_after_non_mm.py`**: Matmul operations following non-matmul workloads
- **`test_mm_mcast_write_ack_failure.py`**: Per-chip screen for a multicast write-acknowledgement hang on a Blackhole galaxy
- **`test_resnet_conv.py`**: ResNet convolution operations
- **`test_sdpa_op.py`**: Scaled Dot Product Attention operations
- **`test_sdxl_conv.py`**: Stable Diffusion XL convolution tests (UNet and VAE)
- **`test_sdxl_conv_1280x1280_upsample.py`**: SDXL upsample convolution tests
- **`test_sdxl_matmul.py`**: SDXL-specific matmul operations
- **`test_sharded_ff1.py`**: Legacy sharded FF1 tests
- **`scratch_core_sweep.py`**: Scratch per-core determinism sweep (`TT_SWEEP_MODE=fullgrid` or `percore`)

## didt_runner

`didt_runner.py` runs the DIDT ND/hang screens of one config on one Blackhole galaxy, with one command.
It writes one `status.json` that names each failing chip by hardware identity (`bdf tray asic asic_id kmd`) and,
when the test logs it, the failing cores. A FAIL or HANG in one step never stops the next step.

### Setup

- Build as usual: `./build_metal.sh`, then `./create_venv.sh` and `source python_env/bin/activate`.
- Run from the repo root, on the galaxy itself. Never on a login node.
- Needs a Blackhole galaxy (32 chips) and permission to run `tt-smi -glx_reset_auto`: the runner resets before every attempt.
- Under SLURM `sbatch`: launch with `srun --propagate=NONE` and wrap the command in `sg slurmusers -c '...'`.
  Without them the job gets `ulimit -u 512` (too few processes for metal) and the reset fails with `Operation not permitted`.

### Run

| command | what it does |
|---|---|
| `python tests/didt/didt_runner.py` | every step of the weekly config |
| `python tests/didt/didt_runner.py --list` | print step keys, test ids and fallbacks, then exit |
| `python tests/didt/didt_runner.py --co` | collect gate only: every test id must still collect; no device work |
| `python tests/didt/didt_runner.py --only nd:ff1,nd:mcast-ack` | only these step keys (comma-separated) |
| `python tests/didt/didt_runner.py --skip maxutil:all-devices` | every step except these |
| `python tests/didt/didt_runner.py --config daily` | a shipped tier config by name, or `--config <file.json>`; default `weekly` |
| `python tests/didt/didt_runner.py --out <dir>` | parent of the run dir; default `generated/didt_runner` |

Exit code: `0` every step PASS or WARN, `1` any step FAIL or HANG, `2` config/usage error or no chips found.

Shipped configs, in `tests/didt/runner_configs/`:

| tier | steps | used by |
|---|---|---|
| `daily` | `nd:minimal` with `throttle` and `pin_core` | exabox health check `daily` |
| `weekly` | every step; last the NOC data integrity steps `nd:noc-from-*` (all five in the C++ tool `tools/diagnostics/noc_integrity`; `vf_sweep` sweeps ND, a hang is reported as HANG) | exabox health check `weekly` and `full`; the default |
| `install` | a copy of `weekly` (a test keeps them equal); kept apart because the two may diverge | exabox health check `install`, which the deployment test suite `test_runner.sh` runs (all steps, NOC integrity included) |

### Results

Each run makes a new dir `<out>/LOG_<YYYY_MM_DD_HH_MM>_<host>_<commit>/` (suffix `_2`, `_3`, ... if it exists).

| path | content |
|---|---|
| `status.json` | the only result: chips, steps, attempts, failing devices; rewritten after every change |
| `run.log` | one timestamped line per attempt start and end |
| `collect/` | collect gate logs |
| `nd/<name>/` | first attempt of step `nd:<name>`: `reset.log`, `log` (test output), `tt-smi.json`, `crash_triage.csv` on a hang, `chips/chip<N>/` (`each_chip` steps: that chip's `pytest.log`, `crash_triage.csv` on a hang) |
| `nd/<name>_throttle/` | `throttle` fallback: same test with `TT_MM_THROTTLE_PERF=5` |
| `nd/<name>_pin_core_dev<N>/` | `pin_core` fallback: the per-chip test on failing device `N` alone, twice the iterations |
| `nd/<name>_throttle_hang/` | `throttle_hang` fallback (`each_chip` steps): every chip again, `TT_MM_THROTTLE_PERF=5`, `MATMUL_ITERS=100` |

Fallbacks run only after a FAIL or HANG that their `on` list names (default both), in config order, each in its own
`<dir>_<name>` folder.
Status values: `PENDING RUN PASS WARN FAIL HANG SKIP`. A step's status is its first attempt; fallbacks never change it.
A full-mesh pytest step that hangs after ND keeps `HANG`; its reason ends with `ND before the hang: <devices, cores>`.
The `status.json` fields are listed in [runner/CLAUDE.md](runner/CLAUDE.md).

### How chips run and fallbacks

| attempt | chips |
|---|---|
| pytest step (minimal, ff1, ...), first attempt | one pytest over the full 32-chip mesh |
| pytest step, `throttle` | the same, full mesh |
| pytest step, `pin_core` (daily) | the per-chip test on one failing chip; failing chips one after another |
| `each_chip` step (mcast-ack), first attempt | one pytest per chip, every chip at once |
| `each_chip` step, `throttle_hang` | the same, every chip at once |

| step type | fallback | runs after | knobs | reset before it |
|---|---|---|---|---|
| pytest | `throttle` | FAIL or HANG | `TT_MM_THROTTLE_PERF=5` | normal galaxy reset |
| pytest | `pin_core` | FAIL or HANG, per hung or ND device | that chip alone, twice the iterations, at least the first loop time | ND: normal; hang: `tt-smi -r` |
| `each_chip` | `throttle_hang` | HANG only; ND alone is FAIL with no fallback | `TT_MM_THROTTLE_PERF=5`, `MATMUL_ITERS=100` (first: 10) | normal galaxy reset |

`each_chip` steps have no `pin_core`: their first attempt already runs each chip in its own process.

| `throttle_hang` result | status | reason |
|---|---|---|
| every chip passes | PASS | `32/32 chips passed`: throttle cures the hang |
| ND on some chips, no hang | FAIL | `failed on k/32 chips`, ND device rows |
| any chip hangs | HANG | `hang persists at throttle 5`, hung device rows from each chip's triage |

| `pin_core` result (pytest steps) | status | reason |
|---|---|---|
| the chip hangs again | HANG | `triage <csv>`, hung device row |
| the chip shows ND again | FAIL | `ND reproduced on chip alone: k/c checks` |
| the chip passes | WARN | `not reproduced on chip alone` |
| another chip fails | adds | `WARNING failure on device N, outside the pinned chip` |

Gap: `throttle` on a pytest step gives one verdict for the whole mesh; only the first attempt's failing chips get a
`pin_core`.

#### weekly and install: throttle and VF-sweep fallbacks

weekly and install (the same file; the NOC integrity screens have `vf_sweep` only) run every pytest step on the full galaxy, the load that causes droop, and every
fallback keeps that load: a chip alone often does not reproduce what it did in the mesh. daily keeps `throttle` +
`pin_core`.

| attempt | chips |
|---|---|
| first | one pytest over the full 32-chip mesh; ND names chip and cores |
| `throttle` (HANG) | the same full-mesh test with `TT_MM_THROTTLE_PERF=5`; its ND is reported, not swept |
| `vf_sweep` (ND) | the same full-mesh test over the clocks, AICLK/VDD forced only on the first attempt's ND chips; the other chips run at the firmware's clock and voltage |
| `vf_sweep` margin | the same again at the failing clocks, VDD +0/+25/+50 mV, forced on the chips whose sweep failed |

Every attempt over more than two chips takes its reference outputs from the cross-device majority. Outside a sweep, an
outvoted reference counts as one ND output of its chip.

`vf_sweep` passes `--didt-vf-sweep=800,1000,1200,1350 --sweep-iterations=<the step's iterations>
--vf-sweep-devices=<ND chips>` (OpTestBase forces AICLK and VDD through ARC on those devices; reference outputs at the
lowest clock, taken from the cross-device majority so a chip that corrupted its own reference is still judged; only
for tests whose devices all get the same inputs, see `outputs_identical_across_devices` in OpTestBase, and outputs
compare bit for bit, so a deterministic NaN matches itself). A sweep needs determinism checks on. Clocks
with ND at +0 get a margin pass at the lowest clock plus those clocks with `--enable-vdd-offsets` (+0/+25/+50 mV; the
lowest clock keeps the reference clean). `"force": "all"` in the fallback forces every device instead.

A chip is swept once per run: an ND chip already swept in an earlier step gets a SKIP entry with `swept_in`.
`budget_s` (weekly: 3600 s) bounds all sweeping in a run: no pass starts with less than 600 s of it left (a reset and
a mesh open alone take minutes), and each pass's timeout is the fallback's `timeout` (3600 s) cut to what is left. Chips it leaves out get a SKIP entry with `budget`; a
margin pass it stops leaves `margin_skipped` and an `INCOMPLETE` verdict. A pass that reaches its timeout without a
triage CSV sets `no_summary` and is not a hang: a FAIL without any point, else judged on the points it finished. When triage names the hung devices, only those get the `HANG`
verdict; the other chips of the run are judged on the points they have.

Only ND in a first attempt that did not hang is swept: a throttled matmul takes more than twice as long, too slow for
the budget, and shows far less ND. After a hang `vf_sweep` is a SKIP entry. The reset before each pass can drop a chip and renumber `dev`: the runner finds each target by BDF in the
chip set after that reset, and `forced` lists the devs it passed to `--vf-sweep-devices` in that run.

| `vf_sweep` verdict | status | meaning |
|---|---|---|
| `MARGINAL` | FAIL | at a failing clock, +25/+50 mV pooled fail less often than +0 (one-sided Fisher exact p < 0.05) |
| `DEFECT` | FAIL | still fails at +25/+50 mV, no significant drop: more voltage does not help |
| `INCONCLUSIVE` | FAIL | no failure at +25/+50 mV, but too few checks for p < 0.05 |
| `NOT_REPRODUCED` | WARN | no ND on the chip at any clock of the sweep, or +0 did not fail again in the margin pass |
| `HANG` | HANG | the sweep hung at a forced point; `hung_at` names clock, offset and the devices triage named |
| `INCOMPLETE` | FAIL | the margin pass has no +0 or no offset point at a failing clock (VDD limit, early stop) |

Each `vf_sweep` entry in `status.json` carries `points[]` (`pass`, `mhz`, `offset`, `vcore`, `vcore_min`, `k`, `n`,
`result` PASS/ND/HANG), `margin` (clock -> verdict), `verdict`, `force` and `forced`. Each pass is one full-mesh run
after a galaxy reset; every swept chip of the step reads its own points from that run's log. The Python steps
log each point when it ends, so a pass that hangs or times out keeps the points it finished. The C++ NOC sweep logs its
points only when it stops: a killed one keeps none.

`maxutil:all-devices` runs `unit_tests_didt_max_util` (gtest runner, needs `--build-metal-tests`): full-grid compute
at 92 % FPU with active-ETH DRAM streaming on every chip. It checks FPU utilization and bandwidth, not outputs, so it
has no ND, no core and no sweep; `util_throttle` reruns it at `MAX_UTIL_FPU_UTILIZATION_PCT=50` after a FAIL or HANG.
It needs `TT_METAL_SLOW_DISPATCH_MODE=1` (fast dispatch to active ETH is unsupported), so the dispatch-timeout
triage hook does not fire: a hang ends as `timeout after 1200 s` (FAIL), not HANG.

`nd:mla-soak` (weekly and install) runs gwdt's `mla-soak`: Kimi K3 MLA chunked prefill of one 5k chunk after a 200k
prefix on the full 8x4 torus (`test_mla_chunked_prefill[...-deep-200k+5k-func-torus-xy-8x4]`, random weights), the
forward repeated `--mla-determinism-reps=2500` times and compared on device against the first run, then 10 trace
replays. Check `mla_determinism`: it passes only on the test's pass line with those 2500 eager runs; a failure names
each device whose output differed in `devices[]` (`differs`: eager runs, replays, traced vs eager), from the device ids
the test prints. A run that differs once and then matches again shows in the marker but not in the per-element diff,
which compares only the last run: syncing after every run to keep each diff would change the load. It is a
gate step: on failure, `ND localize` lines name the first differing op and, for plain matmuls, its cores. No sweep or
rerun, and a hang is reported as is. Its DRAM check is the GDDR EDC read from tt-smi after the step, as for every step.

The NOC steps are named `nd:noc-from-<eth|tensix|host>-<unicast|multicast>`: who sends, unicast or multicast. The two
unicast steps run every transaction type at burst 1 and then at burst 8 (how many writes are in flight before the
acks), their failure lines naming the burst. In `nd:noc-from-tensix-unicast`, 20 Tensix cores, two in every row on two
diagonals, write to every destination, and every other core to every Ethernet core and the next core in its row; with
the Ethernet step that exercises every router path that every Tensix core writing to every destination would, which
the tool's `NocSchedule` tests check on a model of Blackhole's NOC routing. `nd:noc-from-tensix-multicast`
adds launches in which one core per row, column or two-row band multicasts to it, so every router splits a multicast,
and both multicast steps run each pass one at a time and then again back to back (several in flight, one barrier per
chain); their failure lines say when a pair failed in one round only.
All five run one binary, `build/tools/diagnostics/noc_integrity/noc_integrity` (`tools/diagnostics/noc_integrity`, gtest runner,
check `nd_report`), one gtest per step (`NocIntegrity.FromEthUnicast` and so on). Every tt-metal build makes it, with
or without `--build-metal-tests`. It takes the `--didt-*` flags OpTestBase takes and prints the `Chip map` and
`ND summary` lines OpTestBase prints, so the runner treats its steps as it treats a pytest screen, `vf_sweep` included;
a wedged chip ends the run with its hang lines.

### Env knobs

All opt-in: unset, the test runs as before. The runner passes your shell environment to every step (except
`TT_VISIBLE_DEVICES`, `TT_METAL_VISIBLE_DEVICES`, `TT_MESH_GRAPH_DESC_PATH`, `TT_MM_THROTTLE_PERF`, the dispatch
timeout variables and the `pin_core` knobs `DIDT_DEVICE_ID`, `DIDT_MIN_LOOP_SECONDS`), so an exported knob changes
every step that reads it. A step that needs a mesh graph descriptor sets it in its config `env`.

| variable | read by | effect |
|---|---|---|
| `DIDT_DEVICE_ID=<dev>` | `didt_chip.py` (per-chip tests) | run on device `<dev>` instead of the test's own chip id (also a device id); `pin_core` sets it |
| `DIDT_MIN_LOOP_SECONDS=<s>` | `OpTestBase.run_op_test` | keep iterating until the loop has run `<s>` seconds; `pin_core` sets it |
| `DIDT_ND_QUEUE=<N>` | `OpTestBase.run_op_test` | Blackhole: queue `<N>` ops per device sync and check outputs by `ttnn.experimental.tile_hash` instead of reading them back. Much higher chip load and check rate; a failure names tiles and cores, not a PCC. A VF sweep queues and hashes too |
| `DIDT_MINIMAL_M=<M>` | `test_minimal_matmul.py` | override M (default 16384); M > N transposes the core grid |
| `DIDT_GRID_X=<x>`, `DIDT_GRID_Y=<y>` | `test_ff1_matmul.py` | shrink the compute grid, anchored at core (0,0) |
| `DIDT_MATH_FIDELITY=<name>` | `test_minimal_matmul.py`, `test_ff1_matmul.py` | `LoFi`, `HiFi2`, `HiFi3` or `HiFi4` |
| `DIDT_IN0_DTYPE`, `DIDT_IN1_DTYPE`, `DIDT_OUT_DTYPE` | `test_ff1_matmul.py` | `ttnn.DataType` name, e.g. `BFLOAT4_B`; defaults `BFLOAT16`, `BFLOAT8_B`, `BFLOAT16` |
| `MCAST_ACK_WORK_DIR=<dir>` | `test_mm_mcast_write_ack_failure.py` | per-chip logs dir of the standalone scan (default `/tmp/mm_mcast_write_ack_failure`) |
| `MCAST_ACK_CACHE_DIR=<dir>` | `test_mm_mcast_write_ack_failure.py` | kernel cache dir of the standalone scan (default: the work dir); keep it on local disk |

### Unit tests

No device needed:

```bash
python -m pytest -q --noconftest -p no:cacheprovider -p tests.perf.unit.expect tests/didt/runner \
  tests/didt/test_didt_chip.py tests/didt/test_mcast_ack_scan_dirs.py tests/didt/test_op_test_base_min_loop.py \
  tests/didt/test_nd_core_map.py
./build/tools/diagnostics/noc_integrity/noc_integrity --gtest_filter='NocSchedule.*'
```

Expected: every test passes, none skipped. `-p tests.perf.unit.expect` provides the repository's `expect_error`
fixture, which `--noconftest` leaves out.

### Changing the runner

Read [runner/CLAUDE.md](runner/CLAUDE.md) first: it has the rules, the `status.json` shape and where each change goes.
PR and commit rules: [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Analysis Tools

- **`process_profiler_output.py`**: Tool for processing profiler CSV output
- **`sync_analysis.py`**: Synchronization analysis utilities

## Usage Examples

```bash
# Matrix multiplication tests
pytest tests/didt/test_ff1_matmul.py::test_ff1_matmul -k "without_gelu and all" --didt-workload-iterations 100
pytest tests/didt/test_ff1_matmul.py::test_ff1_matmul -k "with_gelu and all" --didt-workload-iterations 100
pytest tests/didt/test_lm_head_matmul.py::test_lm_head_matmul -k "all" --didt-workload-iterations 100
pytest tests/didt/test_minimal_matmul.py::test_minimal_matmul -k "all" --didt-workload-iterations 100

# Convolution tests
pytest tests/didt/test_resnet_conv.py::test_resnet_conv -k "all" --didt-workload-iterations 100
pytest tests/didt/test_sdxl_conv.py::test_sdxl_conv -k "unet_resnet_1280x1280 and all" --didt-workload-iterations 100

# Attention operations
pytest tests/didt/test_sdpa_op.py::test_sdpa_op -k "bf16_HiFi2 and all" --didt-workload-iterations 100
pytest tests/didt/test_mla_sdpa.py::test_mla_sdpa -k "all" --didt-workload-iterations 100

# Power and performance analysis
pytest tests/didt/test_binary_mul.py::test_binary_mul -k "without_gelu and all" --didt-workload-iterations 100
pytest tests/didt/test_duty_cycle.py::test_duty_cycle -k "duty-3 and rep-1000x and all" --didt-workload-iterations 100

# Advanced model tests
pytest tests/didt/test_deepseek_v3_128k_matmul.py::test_deepseek_v3_mla_matmul -k "1chips" --didt-workload-iterations 100
pytest tests/didt/test_deepseek_v3_128k_matmul.py::test_deepseek_v3_gate_matmul -k "galaxy" --didt-workload-iterations 100
```

## System Support

Supported hardware configurations:
- **N150, N300**: Single and dual-chip systems
- **T3000**: 8-chip systems
- **6U Galaxy**: 32-chip systems (8×4 mesh)
- **Blackhole**: Single-chip and multi-chip configurations

Parametrization IDs: `1chips`, `2chips`, `8chips`, `galaxy`, `all`

Most tests support both Wormhole and Blackhole architectures. Some tests are Blackhole-specific.

## Configuration Options

```bash
# Custom iteration count (default: 100000)
pytest tests/didt/test_ff1_matmul.py::test_ff1_matmul -k "without_gelu and 2chips" --didt-workload-iterations 5000000

# Determinism checking (check every N iterations)
pytest tests/didt/test_ff1_matmul.py::test_ff1_matmul -k "without_gelu and 2chips" --didt-workload-iterations 5000 --determinism-check-interval 50

# Target specific device by ID
pytest tests/didt/test_ff1_matmul.py::test_specific_chip_ff1_matmul -k "8chips and 8chips_chip_3"

# Target specific board (T3000)
pytest tests/didt/test_ff1_matmul.py::test_specific_board_ff1_matmul -k "8chips and board_id_2"

# Submesh testing
pytest tests/didt/test_mla_sdpa.py::test_mesh_size_mla_sdpa -k "4x2 and 0-0"

# Duty cycle testing (adjust compute/non-compute ratio)
pytest tests/didt/test_duty_cycle.py -k "duty-3 and rep-1000x"  # 3 non-MM ops per MM op
pytest tests/didt/test_duty_cycle.py -k "duty-6 and rep-10000x"  # Lower duty cycle
```

Math fidelity levels: LoFi (faster), HiFi2/HiFi3/HiFi4 (higher precision).
Data types: BFLOAT16, BFLOAT8_B, BFLOAT4_B (support varies by test).

## Blackhole Features

Default compute grid: runs on full device grid (optimized for Blackhole architecture).
Supports single-chip (`1chips`) and Galaxy (`galaxy`) configurations.
Some tests require a full 11×10 grid (Deepseek V3, MLA SDPA).

```bash
# Reduced grid size testing (maintains compute per core)
pytest tests/didt/test_ff1_matmul.py::test_grid_size_ff1_matmul -k "2chips and 6x8"
```

## ND core attribution

When a determinism check fails, these tests name the Tensix core that computed and wrote the mismatching output:
the matmul tests (`minimal_matmul`, `mm_mcast_write_ack_failure`, `ff1`, `lm_head`, `sdxl_matmul`, `mm_after_non_mm`,
`duty_cycle`, `deepseek_v3_128k_matmul`), `binary_mul`, `sdpa_op`, `mla_sdpa` and the conv tests with a sharded output
(`resnet_conv`, `sdxl_conv_1280x1280_upsample`). `didt_runner` reads the end-of-run summary lines.
Each failing check logs the cores and how many elements differ on each, in device logical and translated coordinates,
and the run ends with a per-device summary that includes the chip's tray, ASIC, PCI device and board id:

```
ND device 22 logical core (11,0) translated=(14,2): 3 elements differ
ND summary device 22 [UBB4 ASIC7 /dev/tenstorrent/30 0000:87:00.0 board=0x...]: 81/200 checks; pattern single core (11,0); ...
```

The map from output to core comes from the op's own work split (`tt_py_test_utils_common/nd_core_map.py`):

| Op | Map |
|---|---|
| matmul 2D / 1D with a program config | one output block per core, from the config (1D: blocks row-major over the grid) |
| binary_ng (interleaved) | contiguous tile ranges per core |
| SDPA, flash MLA prefill (non-causal) | (batch, head, q-chunk) ranges per core |
| conv2d, sharded output | the output's shard spec |

`sdxl_conv` has no core map: conv2d picks its shard layout and DRAM slices at run time and writes a DRAM-interleaved
output, so its ND is reported per device. A layout that cannot be mapped is reported with the reason, never guessed.
For a 2D matmul block the summary also describes where the wrong elements sit inside it (row or column strips, whole
tiles, one face lane, scattered) and which bits flipped. A test opts in by declaring its layout (`nd_core_block`,
`nd_core_config`, `nd_core_owner` or `nd_core_from_shard_spec`, see `OpTestBase`); a test that declares nothing runs
exactly as before. Host-only tests for the maps: `pytest tests/didt/test_nd_core_map.py tests/didt/test_matmul_window.py`.

### Core-exclusion windows (DeepSeek matmuls)

`test_deepseek_v3_128k_matmul` can run each matmul on a window of its grid, with every core in the window computing
exactly the block it computes on the full grid (`tt_py_test_utils_common/matmul_window.py`): `--grid-size XxY` with
`--grid-origin XxY`. Excluding a suspect column or row and checking whether the ND goes away separates a bad core from
a bad forwarding path. Narrow down by core, not by chip: run the window on the full mesh, good chips included. A
single-chip rerun iterates faster and loads the chip differently from the multichip screen, and often does not
reproduce the ND. Every DeepSeek matmul passes its program config (the batched MLA ones the model's, from
`mla_config.py`), so the window is cut from that config. Other didt tests refuse `--grid-origin`.

```bash
pytest "tests/didt/test_deepseek_v3_128k_matmul.py::test_deepseek_v3_mla_matmul[blackhole-1chips-x_wq_a]" \
  --grid-size 4x10 --grid-origin 6x0 --didt-workload-iterations 200 --determinism-check-interval 10
```

## VF sweep

Any didt test can run as a voltage/frequency sweep, to tell a marginal core (fixed by more voltage or less clock)
from a defective one (fails at every point). AICLK and VDD are forced through ARC messages on every MMIO chip, the
reference outputs are taken at the lowest clock, and each point runs `--sweep-iterations` iterations:

```bash
pytest "tests/didt/test_mla_sdpa.py::test_mla_sdpa[blackhole-galaxy]" --didt-vf-sweep 800,900,1000,1100,1200,1350 \
  --enable-vdd-offsets --sweep-iterations 1000 --determinism-check-interval 50
```

Sweep the full mesh, as the screen ran it (see "Core-exclusion windows"). `DIDT_MIN_LOOP_SECONDS` does not apply: a sweep has
fixed steps, so scale `--sweep-iterations` instead. `--didt-vf-sweep` with no value runs 800,1000,1200,1350 MHz. `--enable-vdd-offsets` runs each clock at the firmware's
VCORE and at +25 and +50 mV. The run ends with a pass/fail grid per point (failed checks with a 95 % interval) and,
for tests with core attribution, the failing cores per clock, plus per-step telemetry: VCORE, temperature, TDC, TDP,
whether the clock held, and whether the firmware would have throttled.

FORCE_AICLK bypasses the firmware's power, current and thermal throttling. The sweep releases both forces and checks
THERM_TRIP_COUNT on every exit path; still, watch temperature and current on the first run on a new system. Faster
telemetry readback needs firmware 19.17+ and `pip install pyluwen` (optional).

## Analysis Tools

```bash
# Process Tracy profiler CSV output for timing analysis
python tests/didt/process_profiler_output.py --input-file <profiler-csv>
```

This generates per-core timing differences, standard deviation analysis, and synchronization statistics.
The `sync_analysis.py` tool provides utilities for analyzing device synchronization patterns.

## Creating New Tests

All DIDT tests inherit from `OpTestBase` which provides iteration management, memory management, determinism checking, device synchronization, and flexible configuration support.
To add a new test, create a new file under the same directory, and then either:
- instantiate object of the base class in case you don't need to change any behavior, just populate dimensions, configs etc (example in `test_ff1_matmul.py`)
- extend the base class to override any behavior that needs to be changed (for now we allow to change the way we generate activations & weights, and setting the seed), and then instantiate object of the new class

Simple test creation:
```python
from tests.didt.op_test_base import OpTestBase, OpParameter

test = OpTestBase(
    mesh_device,
    OpParameter(input_shape, dtype, layout, mem_config),  # activations
    [OpParameter(weight_shape, dtype, layout, mem_config)],  # inputs
    output_mem_config, output_dtype, program_config, compute_config
)
test.run_op_test()
```

Custom test with overrides:
```python
class CustomTest(OpTestBase):
    def run_device_operation(self):
        return custom_ttnn_operation(self.activations, self.inputs[0], ...)

    def generate_torch_activations(self, shape):
        return custom_tensor_generation(shape)
```

Available method overrides: `run_device_operation()`, `generate_torch_activations()`, `generate_torch_input()`, `set_seed()`, `deallocate_activations()`

## Legacy Commands

```bash
# Legacy FF1 with GELU
pytest tests/didt/test_sharded_ff1.py -k "test_reproduce_matmul_2d_hang and 8chips"
```
