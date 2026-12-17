# didt_runner: rules for extending it

Read before changing `tests/didt/didt_runner.py`, `tests/didt/runner_configs/` or anything in `tests/didt/runner/`.

## What it is

- One galaxy, one command, every configured DIDT ND/hang screen.
- `runner_configs/<tier>.json` (daily, weekly, install) says what runs, how, and which fallbacks.
- `status.json` is the only result. People and the sweep page read it.
- Its job: name the failing chip, then the core, by hardware identity.

## Component map

```
didt_runner.py               CLI: args, chip snapshot, run dir, exit code
 -> runner/config.py         strict loader of runner_configs/<tier>.json; all errors at once, before device work
 -> runner/steps.py          run loop: collect gate, reset, attempt, tt-smi, fallbacks (throttle, pin_core,
                             chip, vf_sweep); runners pytest, each_chip, gtest
     -> runner/checks.py     log parsers and verdicts (Status), GDDR errors from tt-smi, loop time
     -> runner/devices.py    failing devices[] of one attempt, identity joined from chips on `dev`
     -> runner/noc_hang.py   the NOC integrity test's wedged-chip lines -> hung devices (slow dispatch: no triage)
     -> runner/noc_report.py its `NOC link report` lines -> `noc_links`, `txn` of the nd_report devices
     -> runner/chips.py      sysfs snapshot `dev bdf tray asic asic_id kmd`; opens no device
     -> runner/status.py     status.json writer, atomic
```

Read by the tests the runner launches, never imported by `runner/`:

- `tests/didt/didt_chip.py`: `pick_submesh`, `DIDT_DEVICE_ID` picks a per-chip test's submesh by device id.
- `tt_py_test_utils_common/op_test_base.py`: writes the `Chip map`, `ND summary` and iteration lines the parsers read.
- `tests/didt/noc_eth/`: the C++ NOC test (the Ethernet cases); `didt_report.cpp` writes the same `Chip map` and
  `ND summary` lines, its other files the same NOC lines as `tests/didt/test_noc_integrity.py`.
- `tt_py_test_utils_common/nd_core_map.py`: per-core ND attribution (cores, pattern) inside those lines.

## Invariants (never break)

| rule | why |
|---|---|
| A FAIL/HANG never stops another step | one bad step must not hide others; only a failed reset inside `pin_core` aborts the run (user's rule) |
| Reset before every attempt, fallbacks included | each result starts from a clean chip state |
| Step status = first attempt; fallbacks never change it | the first result is the screen result |
| Every fallback whose `on` names the first attempt's status runs, in config order, own folder `<dir>_<name>` | each factor gets its own result; nothing overwritten |
| Exact node ids; no `-k`, no `-m` | substring ids pick wrong params (`iter2` matches `iter25`) |
| Every id passes the collect gate before device work | a stale id fails in seconds, not hours |
| HANG only from a non-empty triage CSV, or the NOC integrity test's own wedged-chip lines (slow dispatch, no triage) | FAIL and HANG must stay apart |
| A chip is never reported by number alone | `dev` is run-local; `bdf tray asic asic_id kmd` name hardware |
| Missing data is omitted, never guessed | a wrong chip is worse than none |
| `runner/` imports without ttnn | unit tests run anywhere, with `--noconftest` |
| Nothing from `models/demos/...` | tests must not depend on a model demo. One exception: `nd:mla-soak` runs the DeepSeek demo's own `test_mla.py` case, as gwdt did; the collect gate catches a renamed id first |
| `status.json` written atomically after every change | a killed run still leaves valid JSON |
| Commands run without a shell, and only `steps.PROGRAMS` (pytest, tt-smi) or a gtest under `build/test` | a config or test id is words, never a command line (Cycode) |

## Where things go

| change | where |
|---|---|
| new screen of an existing kind | config entry only |
| new pass/fail or device parser | `runner/checks.py` or `runner/devices.py`, + a `check` name |
| new way to launch | `runner/steps.py`, + a `runner` name |
| a test run once per chip, all chips at once | config entry with `"runner": "each_chip"` |
| new fallback | config `fallbacks{}` (`on`: which first-attempt status runs it); code only for a new fallback kind |
| new status field | `runner/status.py` + the `status.json` section below |

## status.json

- Top level: gwdt's keys (`tool host run mode commit run_dir`) + `config` (`path`, `sha256`), `chips`, `current`,
  `steps`. Never rename or drop a gwdt key: `build-gwdt-sweep` renders the file unchanged.
- `chips[]`: host snapshot before the run, `dev bdf tray asic asic_id kmd`; `dev` = BDF rank on the host.
- Step: `key status reason details log start end devices fallbacks[]`. A fallback adds `name env opts` in front,
  plus its own kind fields:
  - `pin_core`: `target trigger cores iterations loop`.
  - `chip`: `target trigger iterations`.
  - `vf_sweep`: `target trigger force forced freqs sweep_iterations points[] margin margin_clocks verdict`, plus
    `hung_at` (`pass mhz offset devices chips this_chip`) after a hang, `no_summary` (pass -> why) when a pass logged
    no summary and `margin_skipped` when the budget, or a failed reset, stopped the margin pass. `trigger`: `nd` (first attempt) or the
    fallback whose ND it is; `forced`: the devs passed to `--vf-sweep-devices` after that pass's reset.
    `points[]`: `pass mhz offset k n result`, with `vcore vcore_min` when the device has its own summary line.
  - A skipped `vf_sweep` entry: `target trigger` and `swept_in` (already swept in that step) or `budget`.
- `status`: `PENDING RUN PASS WARN FAIL HANG SKIP`. `details`: one line per failing device, then GDDR lines.
- `devices[]`: failing devices of that attempt only, empty on PASS. Fields the source does not give are left out.
- `noc_links[]` (NOC integrity steps): one entry per NOC the kernels ran on, `noc fail pairs mask types`, `dst` and
  `src` ({kind: `fail pairs mask types`}), `shape` (the same per multicast shape, the multicast steps
  only), `endpoints[]` (`side endpoint fail pairs mask types`, each with 2 or more
  failing pairs, most failing first; `fail` = `pairs`: it failed on every pair, else on some routes only) and
  `endpoints_failing` (listed or not). `txn`: `mask types` over both NOCs. `mask` is the OR of the
  failing transaction types (noc_integrity_types.hpp NOC_TXN_*), `types` the test's name for it.

| `devices[]` field | from |
|---|---|
| `dev bdf tray asic asic_id kmd` | `chips[]` joined on `dev`; if the log's `Chip map` (or NOC hang line) BDF differs, keep the log's + a `details` warning |
| `hung` | always |
| `failed_checks checks pattern` | `nd_report` (`ND summary device N` line) |
| `noc_links txn` | `nd_report`: the NOC integrity test's end-of-run `NOC link report` lines (`runner/noc_report.py`) |
| `op core_count` | HANG: triage CSV `dump_running_operations.py` (`each_chip`: the chip's own CSV) |
| `elements` | `core_sweep` |
| `differs` | `mla_determinism`: what differed on that device (`eager runs`, `replays`, `traced vs eager`), from the test's `differ on chips [..] (device ids [..])` lines |
| `cores[]` | up to 8, worst first: `x y`, `translated` if logged, then `failed_checks signature` or `elements` |

## Adding a screen

1. Confirm the exact node id collects: `pytest --collect-only -q '<id>'`.
2. Determinism check on (interval > 0) if the test uses `OpTestBase`: no ND lines otherwise.
3. Set `nd_core_block` / `nd_core_grid_size` in the test for per-core data.
4. Key: `nd:<short-name>`; folder follows the key.
5. Config entry, in every tier of `runner_configs/` that should run it, with `note` saying why it is there.
6. Unit test: shipped config builds the new step list in order.

## Adding a check or parser

- Test first, from REAL log text saved in `runner/testdata/` (cite the source run dir).
- Return the `devices[]` shape above; identity joined from the chip snapshot on `dev`.
- A per-chip child process sees itself as `device 0`: join on the parent's chip id.
- Log format comes from the test (`op_test_base.py`, test file). Change both together, never one. The NOC lines have
  two producers, `tests/didt/test_noc_integrity.py` and the C++ test in `tests/didt/noc_eth/`: change all of them.

## each_chip runner

- The step's ids once per chip, all chips at once, in `chips/chip<dev>/`: `pytest.log`, `crash_triage.csv` on a hang.
- Each process: `TT_VISIBLE_DEVICES=<dev>`, own kernel cache, own inspector port (`50100 + dev`) and log path.
  Without its own inspector, triage reads another chip's process or none.
- Hang handling as gwdt: dispatch timeout -> tt-triage into the chip's CSV -> `kill -9` of that pytest.
- A chip with a non-empty CSV is hung; step HANG if any chip hung, else FAIL if any failed. The attempt `log` has one
  line per chip.
- Check is always `nd_report`, joined on the chip (the child calls itself device 0).
- No `pin_core` (config rejects it): the first attempt already runs each chip in its own process.
- Fallback `throttle_hang`, `on: ["HANG"]`: every chip again at `TT_MM_THROTTLE_PERF=5`, `MATMUL_ITERS=100`. ND alone is
  FAIL with no fallback. A hang again keeps HANG, reason `hang persists at throttle 5`.

## Fallbacks and step two

- Today: daily `throttle` (`TT_MM_THROTTLE_PERF=5`), then `pin_core`; weekly and install `throttle` on a hang,
  then `vf_sweep` on every `nd_report` pytest step; `throttle_hang` on `each_chip` steps. `nd:mla-soak`
  (`mla_determinism`) has none: no OpTestBase ND lines to sweep, and config validation refuses fallbacks on it.
  install = weekly (a test keeps the files
  equal). Both end with the NOC integrity steps, named for who sends, unicast or multicast, and the burst
  (`nd:noc-from-eth-unicast`, which runs every type at burst 1 and at burst 8, `nd:noc-from-tensix-unicast-burst8`,
  `nd:noc-from-tensix-unicast-burst1`, `nd:noc-from-tensix-multicast`, `nd:noc-from-eth-multicast`,
  `nd:noc-from-host-multicast`): `vf_sweep` (throttle does not slow a NOC test), then
  diagnostic `env` reruns on a FAIL, except for the multicast steps, which already run all their types from every
  sender. The reruns never
  change the step's status: `noc_all_txns` (`NOC_TEST_TXN_MASK=0xffff`: all 16 transaction types at the step's own
  burst, for `nd:noc-from-tensix-unicast-burst8`, which runs one type) and `noc_every_tensix`
  (`NOC_TEST_EVERY_TENSIX=1`, 5 passes: every Tensix core as a source to every destination, for more routes into each
  tile; the Python steps only, as the C++ Ethernet steps run no Tensix sources). After the sweep, so it sweeps the
  screen's own load. In the weekly health check `vf_sweep` sweeps their ND (`nd:noc-from-tensix-unicast-burst8`); a
  hang (`nd:noc-from-eth-unicast`) is reported as HANG on its chip, not swept: slow dispatch runs no triage, so
  `runner/noc_hang.py` reads the test's own lines (`NOC integrity: chip N (...) timed out|failed pass`,
  `wedged chips: chip N (...)`), joins each named chip on the BDF in its parenthesis (else its metal id) as a `hung`
  device, reason `NOC hang on chip N (<bdf>)`.
  A Tensix source whose BRISC tt-metal's L1 ECC handler halted (an L1 defect, Blackhole) says so in its `NOC hang`
  line and in the wedged-chips line (`; L1 ECC halt on src ...`); the reason stays the same.
  `vf_sweep` then skips it (no device with ND). NOC mismatch lines alone stay ND/FAIL. A sweep pass reads the same
  lines: a NOC hang there is that pass's HANG, `hung_at` the sweep step it started last (the test releases its forced
  AICLK and VDD before it exits). The deployment suite runs
  them the same way (install config, no `--skip`).
- `pin_core`: each failing device of the first attempt (hung, or with ND data) reruns alone via the step's `pin_id`
  with `DIDT_DEVICE_ID=<dev>`, at twice the iterations and at least the original attempt's loop time
  (`DIDT_MIN_LOOP_SECONDS`, honoured by `op_test_base.run_op_test`; read from the original log's iteration debug
  lines). Hang or ND is per device, never from the step status. A per-chip test must pick its chip with
  `tests/didt/didt_chip.py` `pick_submesh`, never `submeshes[logical_chip_id]` alone: the submesh index is not the
  device id. A new per-chip test = a `pin_id` in the config, collected on a galaxy first.
- Not reproduced on the chip alone is WARN, not PASS. A reset failure inside `pin_core` aborts the run.
- Step two direction, in this order: galaxy -> chip -> core -> voltage/frequency.
  - `per_chip`: done as `pin_core`.
  - `per_core`: core sweep on that chip.
  - `vf_sweep`: done. The step's own full-mesh ids again with `--didt-vf-sweep` / `--sweep-iterations` /
    `--vf-sweep-devices=<ND chips>` (OpTestBase forces AICLK and VDD through ARC on those devices only; the workload
    still runs on every chip), then a VDD-margin pass (`--enable-vdd-offsets`) on the clocks that failed. Never a chip
    alone: one chip often does not reproduce the mesh's ND (c07u08 dev 21). `force: "all"` forces every device. A
    chip is swept once per run (`Runner.swept`). `budget_s` bounds the run's sweeping (`Runner.sweep_spent`): no pass
    starts with less than `MIN_SWEEP_PASS_S` (600 s) left, each pass's timeout is cut to what is left. One sweep per
    load (first attempt, or an `env`/`chip` fallback's env and opts; pin_core adds no load). Only one pytest id per
    step with a `vf_sweep` (one sweep summary per run). Targets are found by BDF after each reset (`SweepRun.dev_now`).
- `chip` kind: each hung device alone via `chip_id`, all at once, with the fallback's env. No shipped tier uses it.
- One galaxy reset before each parallel batch; no single-chip reset while other chips run.
- `gtest` runner: ids `<binary>::<gtest filter>`; the collect gate lists the binary; JSON report decides (skip or no
  test = FAIL). Hang = triage CSV, or the NOC integrity test's wedged-chip lines, as pytest (checked before the wall
  timeout and the JSON: a wedge exits without a report). Check `gtest` (max_util: no devices) or `nd_report` (the C++
  NOC test, `tests/didt/noc_eth`: devices from its `Chip map`, `ND summary` and `NOC link report` lines).
- A new fallback kind consumes `devices[]` of the attempt before it. Never re-parse logs for it.
- `TT_VISIBLE_DEVICES`: dropped from the caller's env (`DROPPED_ENV`), so `dev` = BDF rank. An `each_chip` child
  gets the rank: UMD maps an integer through its BDF-sorted device list, and the mcast test parses it as an integer.
  Never `TT_METAL_VISIBLE_DEVICES`.

## Don'ts

- No gating between steps.
- No CORE_CAP-style fallback without a stated question it answers.
- No new dependency in `runner/` (stdlib only).
- No `pkill`, no `kill_aliens`, no `recover.sh` from the runner.
- No writes outside the run dir, except `each_chip` kernel caches: local `/tmp/didt_runner_<run>/` (32 concurrent JIT
  builds fail on NFS), removed after each attempt.
- No device runs on slurm-login.

## Before you call it done

- Unit tests: `python_env/bin/python -m pytest -q --noconftest -p no:cacheprovider tests/didt/runner`
- `python tests/didt/didt_runner.py --co` on a galaxy: exit 0, all steps collect.
- This file updated if a rule or the `status.json` shape changed.
