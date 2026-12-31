# Health check Blackhole Galaxy diagnostic tool

In works

Pre-cluster hardware sanity check for Blackhole Galaxy 6U systems. Captures a
`tt-smi` snapshot, decodes per-chip telemetry, runs a reset stability loop,
invokes the `unit_tests_deployment` gtest binary, and on the longer tiers folds
in the pytest stress tests, the first-step triage tools, the QSFP tests and the
sys-triage bundle; `daily`, `weekly` and `full` end their tests with the galaxy
load (the bus-bar and links tests), longer on each. The
`flash` tier reads every on-host ETH link twice with tt-triage instead, with no
resets and no tests, then collects the sys-triage bundle. Every tier ends with
the ERISC debug dump of the ETH firmware on every ETH core. Emits a single JSON
report with per-check PASS/WARN/FAIL/SKIP status grouped by IP.

## Quick start

```bash
export TT_METAL_HOME=/path/to/tt-metal
cd $TT_METAL_HOME

# Quick ETH link health, the unit read as found (snapshot + two triage reads 30 s apart + sys-triage)
./tools/scaleout/exabox/health_check_test_suite/run_diag.sh flash

# Daily tier (2 resets + GDDR fast + eth link_up/bandwidth + triage + QSFP tests)
./tools/scaleout/exabox/health_check_test_suite/run_diag.sh daily

# Deployment qualification, by hand: every deployment test on 5 boots (replaces test_runner.sh)
./tools/scaleout/exabox/health_check_test_suite/run_diag.sh install --output ./deploy/diag_report.json

# Snapshot smoke: no resets, tests, triage or QSFP; the end fabric open still runs
./tools/scaleout/exabox/health_check_test_suite/run_diag.sh daily --skip-reset --skip-tests --skip-triage --skip-qsfp-tests

# Offline / dev iteration against a stored snapshot
./tools/scaleout/exabox/health_check_test_suite/run_diag.sh daily --dry-run \
    --input-snapshot snap.json --output /tmp/diag_report.json
```

Output goes to `./diag_report.json` by default; gtest logs to `./logs/<test>.log`.

### Running in Docker

`run_diag_docker.sh` runs the same suite inside the `exabox-tools` image (the one
the scheduled fleet run uses), so a host needs no build, and keeps the report,
the per-step logs and the console transcript on the host:

```bash
# Daily tier into ./test_output_<date>-<time>/
./tools/scaleout/exabox/health_check_test_suite/run_diag_docker.sh

# Quick ETH link health
./tools/scaleout/exabox/health_check_test_suite/run_diag_docker.sh flash

# Weekly tier with the QSFP phase, results in a named directory
./tools/scaleout/exabox/health_check_test_suite/run_diag_docker.sh weekly \
    --output-dir /data/hc-run-1 --gh-token "$GH_TOKEN"

# Data collection before a BMC reboot, with the sys-triage bundle
BMC_IP=... BMC_USER=... BMC_PASSWORD=... \
    ./tools/scaleout/exabox/health_check_test_suite/run_diag_docker.sh pre_bmc_reboot
```

- The tier defaults to `daily`; `--image` defaults to `exabox-tools:latest`,
  which is re-pulled on every run.
- The container runs the suite baked into the image, not the host checkout's, so
  a tier exists in docker only once the image is built from a commit that has
  it. `flash` also needs the image's venv to carry `tools/triage/requirements.txt`,
  which `dockerfile/exabox_tools/Dockerfile` installs and smoke-tests.
- `--gh-token` (default `$GH_TOKEN`) installs `tt-syseng-diag` from its private
  release (`tenstorrent/tt-syseng-diag-packages`, `--diag-pkg-version`, default
  `0.0.4`). Without it the QSFP and sys-triage phases report SKIP; every other
  check still runs. `flash` needs it for sys-triage only, as it runs no QSFP
  tests.
- `--bmc-ip` / `--bmc-user` / `--bmc-password` (default `$BMC_*`) feed the
  sys-triage phase, `flash`, `full`, `pre_bmc_reboot` and `post_bmc_reboot` only.
- `--bmc-api-url` / `--bmc-api-token` (default `$TT_BMC_API_URL` /
  `$TT_BMC_API_TOKEN`) feed the QSFP collector on every tier; without them it
  reads the FRU with ipmitool and collects no QSFP cages.
- `--erisc-elf-dir` (default `/usr/local/share/exabox/eth-fw-elf`) is the host
  directory of ETH FW release ELFs the [ERISC debug phase](#erisc-debug-phase)
  decodes through, mounted read-only at the same path. Without it the phase
  names the ELF each chip needs and reads nothing.
- Tokens and credentials reach the container through a 0600 `--env-file`, never
  a command line.
- While [recording telemetry](#telemetry-recording), the host's `/dev/shm` is
  mounted so the host's collector sees the suite holding a chip. An image whose
  suite predates the recording runs without its flags.
- `--output` is not forwardable — the wrapper owns the bind mount. Use
  `--output-dir`. Most flags in [Flags](#flags) are forwarded directly; pass
  `--tt-metal-path` after a `--` separator, using an in-container repo path.
  Host paths (`--input-snapshot`, `--qsfp-descriptor`, `--triage-dir`) supplied
  before the separator are mounted read-only for you. The galaxy load's
  overrides go after the separator too, e.g.
  `run_diag_docker.sh weekly -- --stage-config FILE`, with FILE and its
  `galaxy_dir` in-container paths (nothing after the separator is mounted).
- The exit code is the suite's own: `1` on FAIL, `0` on PASS/WARN.

## Tiers

| Tier | Resets | Tests | Triage | ETH status | QSFP tests | sys-triage | Duration | Use when |
|---|---|---|---|---|---|---|---|---|
| `flash` | none | — | — | 2 reads, 30 s apart | — | yes, if installed and BMC credentials set | snapshot + 2 triage reads + 30 s + sys-triage | Quick ETH link health, the unit read as found |
| `daily` | `tt-smi -glx_reset` × 2, then `-glx_reset` after the tests | eth_link_up + eth_bandwidth + gddr_fast (DRAM_TEST_FAST=1) + pcie_read + pcie_write + didt_runner_daily (~7 min) + the [galaxy load](#the-galaxy-load) at `daily`: `busbar` (two quiet bursts, CCL-mix chunks of 1, 2 and 3 min with math checks, the step load and the heavy chunk, about 14 min planned) + `links` (pair link test, sweep on a fault, fabric open/close) + HSC input-voltage and chip recount around the tests; ETH status after each reset | host_side + device_side, then the AER diff over the whole run (`pcie_aer`, the last phase) | — | yes, if installed | — | ~12 min + galaxy load (~24 min at `daily`, estimated) + triage + ~7 min (more when the DIDT screen fails; tier limit 120 min); over the 30-minute fleet wall | The scheduled fleet run |
| `weekly` | `tt-smi -glx_reset` × 3, then `-glx_reset` after the tests | eth_link_up + eth_bandwidth + eth_data_integrity + pcie_read + pcie_write + full gddr matrix (3 DramDeployment tests) + gddr_retention (pytest, ~42 s) + gddr_act_c3 (pytest, ~10.3 min) + fabric_all_gather_matmul_galaxy (pytest, ~1 min measured) + didt_runner_weekly (~49-50 min, up to its 120 min step timeout when ND chips get a VF sweep) + the galaxy load at `weekly` (~36 min planned) + HSC input-voltage and chip recount around the tests; ETH status after each reset; then `tt-smi -glx_reset`, a snapshot and the GDDR and eth tests that passed, again, then 3 more rounds of `tt-smi -glx_reset`, a snapshot and gddr_retention (~1.4 min each), so gddr_retention sees 5 boots | host_side + device_side, then the AER diff over the whole run (`pcie_aer`, the last phase) | — | yes, if installed | — | ~90 min + galaxy load (~46 min at `weekly`, estimated) + triage + ~7 min (up to ~3.5 h when DIDT screens fail; tier limit 240 min); over the 30-minute fleet wall | Every test, less often |
| `full` | as `weekly` | as `weekly`, with gddr_act_all (pytest, ~25.5 min) in place of gddr_act_c3, which the retest after the reset runs again too, and the galaxy load at `full` (~104 min planned) | host_side + device_side, then the AER diff over the whole run (`pcie_aer`, the last phase) | yes | yes, if installed | yes, if installed and BMC credentials set | `weekly`'s other tests + ~30 min + galaxy load (~114 min at `full`, estimated) + triage + ~7 min + ETH status + sys-triage | A unit with an issue: everything, for the logs on its bug report |
| `install` | `tt-smi -glx_reset`; `-glx_reset` and a snapshot before each further boot | full gddr matrix + gddr_retention + gddr_act_c3 (~10.3 min) + eth_link_up + eth_bandwidth (10 links per chip) + pcie_read_all + pcie_write_all (mem_bench, every MMIO chip), each on 5 boots (`--boots`), stopping at a failure; didt_runner_install (~49-50 min, the NOC data integrity screens `nd:noc-from-*` included) once, after the last boot | — | — | — | — | 5 × (gddr_act_c3 + the other per-boot tests + ~1.4 min reset and snapshot) + DIDT | Deployment qualification, by hand; see [The install tier](#the-install-tier) |
| `pre_bmc_reboot` | none | — | host_side + device_side | — | yes, if installed | yes, if installed and BMC credentials set | snapshot + triage + ~7 min + sys-triage | Collect data before a BMC reboot |
| `post_bmc_reboot` | none | — | host_side + device_side | — | yes, if installed | yes, if installed and BMC credentials set | snapshot + triage + ~7 min + sys-triage | Collect data after a BMC reboot; for now the same as `pre_bmc_reboot` |

The [sys-triage phase](#sys-triage-phase) runs last on `flash`, `full`,
`pre_bmc_reboot` and `post_bmc_reboot` only; it collects a bundle for the ticket
and never gates the run. The [ERISC debug phase](#erisc-debug-phase) follows it on
every tier, whatever the steps before it found, and never gates either. Every
tier also [records tt-telemetry](#telemetry-recording) for the length of the
run, which never gates either.

The old names still run, with a deprecation warning: `light` and
`medium` as `daily`, `deploy` as `weekly`, `pre_reboot` as `pre_bmc_reboot`. The
report records the new name.

`flash` is the quick look at the ETH links. It runs the snapshot, the
[ETH status phase](#eth-status-phase) and the sys-triage phase and nothing else:
no reset, so a fault is still there for whoever picks the ticket up, and no
tests, so nothing has retrained or reset a link before it is read. The other
phases are recorded as SKIP with the reason. Unlike the triage and QSFP phases,
the ETH status phase gates the run, since it is the whole of what `flash` checks.
`flash` is also the one tier that ends with a
[summary for the person who ran it](#the-summary).

What each tier runs is defined in one place, `TIERS` in
[`tiers.py`](tiers.py): per tier, the pre-test resets, the tests, the post-test
reset, the triage tools, and whether the ETH status read, the QSFP tests,
sys-triage and the ERISC debug dump run. To add a step to a tier, or drop one,
edit its entry there. The steps it can name are
defined beside the phase that runs them: gtests in `TESTS`, `mem_bench` runs in
`BENCHES`, pytests in `PYTESTS` and DIDT runner configs in `DIDT_RUNNERS`
(`diag/device_tests.py`; the DIDT runner follows the other device tests), the
galaxy load in `LOAD_TESTS` (`diag/busbar.py`; it goes last in a tier's tests),
triage tools in `TRIAGE_TOOLS` (`diag/triage.py`). An unknown name fails at import. The phase order is fixed in
`diag_runner.run_diag()` and is not a per-tier choice. A new tier also has to be
added to the tier lists in `run_diag.sh`, `run_diag_docker.sh` and
`test_infrastructure/run_health_check.py`, and to the table above;
`tools/scaleout/exabox/tests/test_diag_tiers.py` fails until they agree with
`TIERS`.

Every reset is `tt-smi -glx_reset`; `tt-smi -r` is not used on Galaxy units. After
each one the chips' PCIe root ports are rescanned (as root, or through `sudo -n tee` when sudo allows it; a failed
rescan is noted on the reset check) and the chips are recounted by BDF. A reset
that leaves a chip missing FAILs, names it by tray and ASIC and ends the reset loop.

`pre_bmc_reboot` collects data; it does not check the unit. It runs on a unit
that is about to be power cycled through the BMC, so it records the state first
and runs nothing that would change it. It never resets the unit: the snapshot, the
triage tools and the QSFP tests all read the unit as it was found. There are no
gtests or pytests either: a stress run on a unit that is already going to be
rebooted would change the state the later phases are meant to record. The reset
loop and test phases are recorded as SKIP with the reason, not left out; there
is no `post_test_reset` phase.

`post_bmc_reboot` runs after the reboot. For now it runs the same steps as
`pre_bmc_reboot`; it has its own entry in `tiers.py` so the two can change
independently.

### The install tier

`install` is the deployment test suite. It replaces
`tests/tt_metal/tt_metal/deployment/test_runner.sh`, which is now a shim that
runs it (see [Migrating from `test_runner.sh`](#migrating-from-test_runnersh)).
It runs tests only: no galaxy load, links stage, post-test reset, triage, ETH
status read, QSFP tests, firmware reads, AER diff, sys-triage or ERISC debug
dump. It is run by hand at deployment, so the fleet harness
(`run_health_check.py`) does not offer it (`MANUAL_ONLY_TIERS` in `tiers.py`).

- **Boots.** Each reset trains GDDR afresh, and some faults only show on some
  boots. So every per-boot test (the full GDDR matrix, gddr_retention,
  gddr_act_c3, eth_link_up, eth_bandwidth, pcie_read_all and pcie_write_all)
  runs on 5 boots: the first run, then 4 retest rounds (`Tier.retest_boots`, as
  for gddr_retention in `weekly`), each after `tt-smi -glx_reset` and a fresh
  snapshot. Any FAIL on the first boot (its reset or any of its tests), a
  round that fails, or a reset or snapshot that leaves the unit degraded ends
  the boots, as the deployment test stopped at its first failing iteration
  (`Tier.stop_at_failure`). `--boots N` changes the count; `--boots 1` runs
  each test once.
- **DIDT runs once,** after the last boot, whatever the boots found, as the
  deployment test ran it after all its iterations (`Tier.didt_last`): a
  `didt` phase of its own after the retest, with the HSC reads and chip
  recount [around the tests](#around-the-tests) around it again. It does not
  run once the reset gate refused a reset, since the runner resets outside
  the gate. `didt_runner_install` runs `tests/didt/didt_runner.py --config
  install`, which resets before each of its attempts. Its config is
  `weekly`'s, so it carries the NOC data integrity screens (`nd:noc-from-*`,
  `tools/diagnostics/noc_integrity`), which replaced the deployment test's
  C++ NOC test. `--skip-reset` skips it.
- **ETH links.** The ETH tests get `ETH_TEST_EXPECTED_LINKS=10`: every chip
  must have its 10 links up. A count the caller exported wins, and
  `--eth-expected-links N` over both; `0` turns the count off for a partly
  cabled system.
- **PCIe.** `pcie_read_all` and `pcie_write_all` are the deployment test's
  `mem_bench --full` runs: every MMIO chip reads (writes) host memory at once,
  1 GiB in 32 KiB pages, where `pcie_read`/`pcie_write` measure chip 0 alone.
  They are judged like `pcie_read`.
- **Skips fail.** A gtest step with any skipped testcase is a FAIL, as the
  deployment test graded it (`Tier.skipped_fails`), with `data.skipped_only`:
  it names no part and no fault row, and the repair is to read its details and
  log. The other tiers pass a step with at least one pass and no failure.
- **Every test must run.** A test that could not run (a setup error, such as
  `mem_bench` not built or a DIDT step that does not collect) fails the run,
  with exit code 1, and ends the boots (`Tier.incomplete_fails`). Its check
  stays a setup error, not a fault of the unit, and the report lists it under
  `incomplete`. The same goes for the resets: a reset the `--reset-gate`
  refuses before the first boot's tests, or before a repeat boot, fails the run
  (the reset's check, or `retest_reset_ok`, carries the setup error), since the
  boot it was to start never ran, and a rerun that could not run ends the
  boots. A FAIL in the snapshot after the first boot's reset ends them too. On the other tiers it is a WARN, and a refused retest reset a SKIP.
  Intended skips such as `--skip-reset`'s are not setup errors.
- **Mesh.** `--mgd PATH` names the mesh graph descriptor for every test and
  for the DIDT runner (as its `--mgd`). Without it the tests use the caller's
  `TT_MESH_GRAPH_DESC_PATH`, else the single BH galaxy descriptor, and the DIDT
  runner uses its config's. The `test_runner.sh` shim always passes one: the
  single BH galaxy descriptor unless given `--mgd`, as the old runner did.

#### Migrating from `test_runner.sh`

| `test_runner.sh` | `run_diag.sh install` |
|---|---|
| `--output DIR` (one log per run) | `--output RUN/diag_report.json`: the JSON report, the per-test logs in `RUN/logs/`. The shim makes `RUN` a new `DIR/deployment_<host>_<date>/` per run, and keeps the console in `DIR/deployment_<host>_<date>.log`. |
| `--iterations N` (default 5) | `--boots N` (default 5) |
| `--skip-reset` | `--skip-reset`: one boot, and no DIDT, since its runner resets |
| `--continue-on-failure` | not supported: a failing boot ends the rounds. The shim warns and ignores it. |
| `--no-eth-links` | `--eth-expected-links 0` |
| `--mgd PATH` | `--mgd PATH` |

Other differences:
- `eth_bandwidth` runs the unidirectional bandwidth test as well as the bidirectional one.
- The run starts with a validated tt-smi snapshot, and every later boot takes one as well.
- `--skip-reset` with `--iterations N` no longer repeats the tests without resets.

### The galaxy load

`daily`, `weekly` and `full` end their tests with the galaxy load: `busbar`,
then `links`, the last two names in their `tests` (`LOAD_TESTS` in
`diag/busbar.py`). They run in the tests phase after the gtests, pytests and
the DIDT runner (below), so the HSC reads and the chip recount
[around the tests](#around-the-tests) cover them too. On `daily`, `weekly` and `full`, a
`pcie_aer_delta` check counts the new PCIe AER errors per chip over the whole
run, from after the pre-test resets to the end, in a `pcie_aer` phase of its own
after every other phase. A reset can restart a chip's counters or keep them, so
the count is taken up to each reset and again from the counters as the reset
left them. The DIDT runner resets the galaxy before each of its attempts, so to
this count it is one reset: the errors while it runs are left out.

- `busbar` (`diag/busbar.py`): the tier's steps (table below), each a quiet and
  then one of metal's loads or a `galaxy/` program (`part`), with its own check
  (`busbar_part_qb`, ...). A step fails on a non-zero exit, a wrong output, a
  hang, a tray trip or a lost chip. A failed step does not stop the next ones
  (a lost chip does). A caller's own load programs run as `part` steps of its
  stage config (see [Stage config and hook events](#stage-config-and-hook-events)).
- `links` (`diag/links.py`): a 2-chip all-gather on every linked chip pair UMD
  finds (10 s per pair, in rounds: `links_pair`). The probes of a round run
  side by side, a round within its 10 s plus a 30 s op timeout and 60 s of
  compile. After a pair failure or hang here, or a hang or CCL failure in
  `busbar` (not a numeric fault or a tray trip alone), it runs
  `tt-smi -glx_reset`, asks UMD for the links again (the reset can bring back a
  tray that dropped under the load) and runs the pair test on them again at
  10 s per pair, with no new round of pairs started after 300 s in total (a round
  under way finishes) (`links_sweep`); pairs the cap does not reach are SKIP,
  never PASS, and so is a pair test with no linked pair found. A `busbar`
  hang or CCL failure runs the sweep even when the first UMD discovery failed,
  since the reset is what can bring the chips back. Under `--skip-reset` the
  sweep runs with no reset first, on the unit as it is. Each pair program sees
  only its two chips and runs without `TT_MESH_GRAPH_DESC_PATH`, so its 2-chip
  topology is discovered, not taken from a whole-box descriptor. The
  whole-box fabric open and close runs later, in the end stage (`end_fabric`,
  [The end open](#the-end-open)).

The [Bus-bar stage](#bus-bar-stage), [Links stage](#links-stage) and
[Stage config and hook events](#stage-config-and-hook-events) sections below give
the loads behind the steps, the HSC polling and hang handling around them, and the
`--stage-config` and `--hook` knobs.

Each program runs in a process group of its own, so that a hung one is stopped
with everything it started. The suite stops those groups on its way out too:
on an error, Ctrl-C, or the SIGTERM of `run_health_check.py`'s whole-run
timeout, which would otherwise not reach them.

Each tier runs the load at its own length, `load_mode` in `tiers.py`:

| Tier | Length | Bus-bar steps, planned | What runs |
|---|---|---|---|
| `daily` | `daily` | about 14 min | the six `galaxy/` parts: `part_qb` (two cycles of a 60 s clock-checked quiet and a 30 s matmul burst), `part_mix` (CCL-mix chunks of 1, 2 and 3 min, a math check on each), `part_step` (10 s quiet, then 90 s of step-load bursts, a math check every 500), `part_heavy` (90 s of DIDT ops plus 10 s of extra ops, math checked), `part_l1_read` (every core reads its whole L1, ECC counters checked), `part_math_same` (the same matmul on every core, results compared bit by bit) |
| `weekly` | `weekly` | about 36 min | metal's loads first: two DIDT bursts (60 s quiet, 30 s burst), max-util chunks of 1, 2, 3 and 4 min, the step load, the all-gather matmul (120 s) and PCIe bandwidth; then `daily`'s parts, `part_mix` with a 4 min chunk too |
| `full` | `full` | about 105 min | as `weekly`, with a 25 min max-util chunk and a 1 min one after it (60 s quiets) in place of the 4 min one, a 25 min `part_mix` chunk, and the heavy chunk and its extra ops 750 s each, `part_math_same` 60 s |
| any, under `smoke` | `smoke` | about 1 min | `weekly`'s steps at 1 s quiets and loads of a few seconds: checks that the loads run |

The daily list is the shortest that covers every fault the load has caught on
real boxes (the table is `CATCHES` in `tests/test_diag_busbar_plan.py`); none of them
fell in a max-util, CCL or PCIe bandwidth step alone.
The two core checks are newer than that table: the L1 read has found a known weak
L1 core, the math check so far only planted errors. Neither covers the cores that
metal keeps for dispatch. The max-util steps' math
check is a vote across chips: every worker core prints its output hash, and a
chip outvoted on a core that at least 3 chips report, by a majority of them, is
a numeric FAIL naming its BDF and tray. Before each step every chip's AICLK
must fall to 800 MHz (the idle-to-load jump), the tray HSCs are read every 2 s
and the chips are recounted after it.

A stage config's `busbar_steps` replaces the tier's steps, its `load_mode`
runs another length's steps in their place, and its `busbar_extra` adds a
caller's steps after them.

Mesh open, compile and the links test come on top, at every length: about
10 min more by estimate, not yet measured. The links test keeps its 10 s per
pair and the sweep its 300 s cap whatever the length, so a sweep after a fault
adds the same on every tier. `run_health_check.py` gives each of these tiers its own whole-run
timeout for that: 120 min for `daily`, 240 for `weekly`, 300 for `full` (30 for
the other tiers).

`--skip-tests` skips the load with the other tests. `--trays` (see
[Flags](#flags)) passes `--trays V` to each `part` step of the stage config's
`busbar_steps` and `busbar_extra`; with no `part` step, or on a tier without the load, it is an
error. Each step prints its plan line to stderr as it starts and
writes its log to `logs/galaxy/busbar/<step>/busbar_<step>.log`, the pair
tests theirs under `logs/galaxy/links/`. The steps `daily` runs:

```
part_qb    190 s  10 s quiet + 2 x (60 s clock-checked quiet + 30 s matmul burst)
part_mix   400 s  10 s quiet + CCL-mix chunks of 1, 2 and 3 min, 10 s apart, each math-checked
part_step  110 s  10 s quiet + 10 s quiet + 90 s step-load bursts, a math check every 500
part_heavy 120 s  10 s quiet + 90 s DIDT ops + 10 s extra ops, math-checked
part_l1_read 18 s  10 s quiet + 8 s: every core reads its whole L1 over and over and looks at its ECC counters
part_math_same 20 s 10 s quiet + 10 s: the same matmul on every core of every chip, all results compared bit by bit
```

The two core checks take about 65 s each in a daily run: opening the mesh, building the kernels and the checks around
a step come on top of the planned time.

The eth deployment tests are registered as `TensixDeploymentEthernet<NN><Name>`
(e.g. `TensixDeploymentEthernet00LinkUp`, `TensixDeploymentEthernet01Bandwidth`,
`TensixDeploymentEthernet02BandwidthBidir`), so the filters wildcard the
two-digit index: `eth_link_up` is `*TensixDeploymentEthernet*LinkUp` and
`eth_bandwidth` is `*TensixDeploymentEthernet*Bandwidth*`. The trailing wildcard
on `eth_bandwidth` means it runs both `Bandwidth` and `BandwidthBidir`, both of
which `tests/tt_metal/tt_metal/deployment/sources.cmake` now compiles. Both run
with `TT_METAL_SLOW_DISPATCH_MODE=1`: fast dispatch to active ethernet cores was
removed, and under fast dispatch each eth test skips itself and exits 0. Gtests
get the single-Galaxy `TT_MESH_GRAPH_DESC_PATH` unless set: without it every test skips.

The GDDR tests (`gddr_fast`, `gddr_full`) test 32 MB at offset 0 of each 4 GB
GDDR controller by default, about 0.8% of it. `--gddr-mbytes N` passes
`DRAM_TEST_MBYTES=N` to them to test more; the test clamps it to
4 GB - 16 MB - 2 KB, and run time grows with it. The other knobs the test reads
(`DRAM_TEST_LOOPS`, `DRAM_TEST_CHUNK_BYTES`, `DRAM_TEST_NOC_MODE`,
`DRAM_TEST_MAX_CHIPS`) are taken from the caller's environment. Each check's
`env_overrides` records every one of them that is set, so the report shows what
a GDDR check actually covered.

A gtest check passes only if at least one of its test cases passed, as a pytest
check does. A run that passed and failed nothing (no match, all skipped, suite
setup or conftest failed) is `not run: <reason>` with the counts, a FAIL (nothing was tested). The verdict names no part for it.
A test that started and never ended counts as failed.

Every gtest, pytest and `mem_bench` step has a wall-clock limit, far above a healthy run: 30 min (`STEP_TIMEOUT_S`, and
`MEM_BENCH_TIMEOUT_S` for `mem_bench`), 90 min for
`gddr_act_all` (above its own 60 min pytest timeout, so a slow screen still fails through pytest and writes its report),
and 90 min for the DramDeployment gtests at the default 32 MB and one loop, plus 3 min for each further 32 MB loop of
`--gddr-mbytes` (or `DRAM_TEST_MBYTES`, read and clamped as the test reads and clamps it) times `DRAM_TEST_LOOPS`. The
limit covers the whole step, including a process that keeps logging or closes its output without exiting. A process
wedged on a chip (a bus error on a PCIe read, a completion that never arrives) never ends by itself, and pytest's own
`--timeout` needs a live interpreter, so without the limit one stuck step held the rest of the run and its report. Each
step runs in a process group of its own; past its limit the group gets SIGTERM, then SIGKILL, so a child that holds the
chips goes with it. The step is a FAIL with `rc=124`, `timeout after N s` in `details` and `data.timed_out`; the
testcase it was in counts as failed, and the run goes on to the next step. Its details also say the chips are likely
still wedged: the steps after it ran on the same boards without a reset and are suspect. A process still there after
SIGKILL is stuck in the kernel: the check says so. A SIGTERM, SIGINT or SIGHUP to the suite (its own timeout, a cancel,
a Ctrl-C, a dropped session), or an error in the suite while a step runs, stops the running step's group first: SIGTERM,
then SIGKILL after 4 s. A Ctrl-C (SIGINT) reaches the step as SIGINT first, for up to 30 s or until a second Ctrl-C, so
the DRAM gtests stop after their current work and print what they have. A signal the suite ignores (under nohup) is
left alone. What the step prints while it is stopped still goes to its log. The verdict reports a timed-out step as F37
(test step hung, reset and re-run, capture tt-triage if it hangs again), not as the GDDR, ETH or NoC data fault its name
would map to.

A step whose log says tt-metal could not place its mesh on the live ETH links (`SAT placement: …`, ports down or a chip
missing) never reached the chips. Unless something in it passed, it is a FAIL graded `not run:`, whatever it counted as
failed or however it exited, and reports no fault row of its own (no GDDR or PCIe repair): the ETH link checks name the
links that are down.

`weekly`/`full` add `eth_data_integrity` (DRAM data sent over every link, compared
on the far side); NOC data integrity is the DIDT runner's `nd:noc-from-*` screens (below). `pcie_read` /
`pcie_write` run `mem_bench` and record GB/s in `data.gbps` (an error or a missing
binary FAILs; the rate is not judged). Failed eth tests name each link end (BDF,
UBB/ASIC, channel, port) in `details` and `data.links`, and the chips in `parts`.
`gddr_dbi_fw` WARNs on firmware older than 19.17.1 (GDDR DBI errors).

The ETH status read (below) also runs after each pre-test reset on `daily`,
`weekly` and `full` (`eth_status_after_r<n>_glx_reset`; `--skip-eth-status` skips it).

`weekly` and `full` also run `fabric_all_gather_matmul_galaxy`, the repo's
existing fused all-gather + matmul test on the (8, 4) mesh, once along each axis
(`galaxy/test_fabric_all_gather_matmul.py`: the `linear_tp` kda_input_projection
and `linear_sp` cases of `test_all_gather_minimal_matmul_fabric2d_bh.py`), via the
repo venv's pytest (`./create_venv.sh`): the Ethernet links carry all-gather
traffic while the Tensix cores run matmuls, so a link that only fails with the
chips drawing power shows up here, not in the link-only tests. Only the plain 2D
mesh fabric cases run, so it needs the standard mesh links and no wrap-around
cables: on torus-cabled units set `TT_MESH_GRAPH_DESC_PATH` to the matching
descriptor or fabric mesh mapping fails. The torus cases in the ccl file are
left out, since fabric init stops on a box whose cabling does not match the
torus. `--timeout 1200` overrides the repo-wide 300 s pytest-timeout while still
bounding a wedged run in standalone invocations, and a zero-collected run is
recorded as FAIL, the same trap as the zero-match gtest filters above.

**The DIDT runner.** `daily` then runs `didt_runner_daily`, and `weekly` and `full` `didt_runner_weekly`, the last device test before
the galaxy load: each runs [`tests/didt/didt_runner.py`](../../../../tests/didt/README.md) with that tier's config
from `tests/didt/runner_configs/`. `daily` is the minimal matmul screen (3000 iterations on the full galaxy mesh,
every output checked by tile hash); `weekly` is every DIDT ND/hang screen, then the NOC data integrity screens
(`nd:noc-from-*`, the gtests of the C++ tool `tools/diagnostics/noc_integrity`). A failing screen gets its
fallbacks: a rerun
at `TT_MM_THROTTLE_PERF=5`, and a rerun of each failing chip alone (or, for the per-chip multicast screens, a
throttled rerun after a hang; for the NOC screens only the VF sweep, which sweeps their non-determinism, while
a NOC hang is reported as HANG and not swept). A chip-alone rerun after a hang resets with `tt-smi -glx_reset`: the shipped daily
config says `tt-smi -r` (right on other systems), so the runner gets a copy of it in the logs dir with that one
command changed; the runner recounts the chips after every reset. The runner resets the galaxy before each of its
attempts, which is why it runs after the gtests and pytests, and why `--skip-reset` skips it (SKIP). Its output is
`<output dir>/didt_runner_<tier>/LOG_*/status.json`, naming each failing chip by BDF, tray and ASIC, and its hung or
non-deterministic cores; the check's `details` and `data.status_json` point there. The check passes only when the
runner exits 0, its `status.json` exists, at least one screen passed and none failed or hung; a run that wrote no
`status.json` or ran nothing is a FAIL. `passed` / `failed` count screens. The step has its own timeout (45 min
daily, 120 min weekly): the runner gets SIGTERM, which stops its workloads, then SIGKILL.

**Time.** Measured on BH galaxies: `didt_runner_daily` ~7 min when it passes; `didt_runner_weekly` ~49-50 min when
every screen passes, 22.6-23.3 min of it the 5 NOC screens with their resets (a Prefill galaxy, 18 Dec: `nd:noc-from-eth-unicast` ~2 min, `nd:noc-from-tensix-unicast` ~8.5 min, `nd:noc-from-tensix-multicast` ~6 min, `nd:noc-from-eth-multicast` ~1.8 min, `nd:noc-from-host-multicast` ~4.9 min). A NOC
hang adds up to ~5 min (the test's launch wait, or less when the chip stops answering MMIO), plus one full-mesh VF sweep per step with new ND chips (each chip is swept once per run, and all
sweeping in the run stops at 60 min, `budget_s`). `run_health_check.py`'s tier limits (`TIER_TIMEOUT_MINUTES`:
daily 120 min, weekly and deploy 270, full 360) cover the runner's whole step timeout and the galaxy load after it.
The fleet's 30-minute wall does not cover either: the fleet caller must raise its timeout, or a failing unit's
report is lost with the killed run.

**Around the tests** (any tier with tests, live runs only, `--skip-reset`
included): the eight tray HSCs' `STATUS_WORD` and `STATUS_INPUT` are read before
and after (after the galaxy load, on the tiers that run it), and the chips are recounted from a
fresh `tt-smi` snapshot. The reads
are `ipmitool raw 0x06 0x52` reads of those two registers only; nothing is
written and the latches are not cleared. A weak bus bar often does not fail the
test that sags it: the chip survives and the input under-voltage flag stays
latched, a tray trips off on over-current, or a chip drops off PCIe after the load. See `hsc_input_status` and
`pcie_enum_count_after_tests` in the checks below.
The [tray power phase](#tray-power-phase) reads the HSCs on every tier as well.

GDDR ACT screen (pytest, `tests/dram/test_dram_act_patterns.py`):

- Targets the lane-3 64 MB alias (address bit 26) that the DramDeployment patterns miss.
- SDPA-like read stream (row 0x200, GDDR bank 3) on every chip, matmul load on, 300 s per pass.
- `gddr_act_c3` (`weekly`): controller 3, then all 8 controllers at once.
- `gddr_act_all` (`full`): all 8 at once, then the corner controllers 7, 3, 4, 0 alone. Superset of `gddr_act_c3`.
- A hit skips the remaining passes. A self-test plants the alias first, so a decode bug fails.
- The alias is boot-dependent: a pass clears one boot. So a passing ACT test gets a `retest`, as do
  the GDDR and eth tests on `weekly` and `full` (a fault that only shows from a fresh reset):
  `tt-smi -glx_reset`, snapshot validation, rerun as `<check>_after_reset`. The last round's snapshot is the
  last `snapshot_after_*`, so the verdict uses it. `--skip-reset` / `--skip-tests` skip it;
  `Tier.retest` / `Tier.retest_reset` set the tests and the reset.
- `Tier.retest_boots` gives a retest test more boots than 2. Each extra boot is one more round: reset,
  snapshot validation, and a rerun of only the tests that want another boot, as `<check>_after_reset_<n>`.
  Rounds stop at a reset that leaves the unit degraded or that the reset gate refuses, and after a round whose
  snapshot or tests failed (for `install`, also after a rerun that could not run).
  `gddr_retention` gets 5 boots in `weekly` and `full`.

Output, per hit:

- `details`: `hits: chip <id> (UBB<n> ASIC<n> tray <serial> <bdf> ASIC ID <id>) <n> bad reads on <target>`
- `diag_report.json` `data.summary.hits`: same, plus alias bits and the first bad read.
- `logs/<check>.json`: full per-target results (the runner sets `DIAG_RESULT_JSON` for every pytest).

`weekly` and `full` also run `gddr_retention`
([`tests/dram/test_dram_retention.py`](../../../../tests/dram/test_dram_retention.py)), on 5 boots: the
first run, then 4 retest rounds, each after `tt-smi -glx_reset` and a validated
snapshot. The first round shares the ACT retest's reset and snapshot; the other
three take ~1.4 min each on a galaxy (the reset 33 s, the snapshot ~6 s and the
rerun ~42 s), so the 5 boots took 5.5 min of `weekly` through
`run_diag_docker.sh` (2026-11-27). The snapshot after a reset waits until every
ETH link has finished training, so it takes longer when a link to another galaxy
can't finish: 1.0, 5.8 and 31.5 s on three galaxies. With 1 s snapshots the 5
boots come to ~5.2 min; with 31.5 s ones they took 6.8 min.
Each boot trains GDDR afresh. The deployment runner runs it once per iteration
(5 by default); `daily` does not run it. It writes 99.9999% of each 4080 MiB
bank once (all but the 64 B barrier at the bottom and the test's kernel
binaries at the top), then reads all of it back and compares it 2, 4 and 6 s
later. `gddr_fast` and `gddr_full` read each chunk straight back and cover
32 MiB per bank, so they never test retention. A planted alias of address bit 26
checks the checker on every chip first. Failing words go to
`gddr_retention_<host>[_<Slurm job>]_<time>.json` in the logs directory, up to
112 a slice per read (the rest are counted), each with its chip, bank, address,
expected and read values, flipped bits, first failing read and classification:
stale, alias of an address bit, other, or undecoded once its slice has had 4096
bad pages in that read. On a 32-chip galaxy a run takes ~42 s, ~27 s of it
opening the chips and loading the kernel (`run_diag_docker.sh`, 2026-11-27).
`RETENTION_GAPS_S` sets the schedule (default `2,2,2`), `RETENTION_SECONDS=<s>`
keeps reading at the last gap for triage, and `RETENTION_PATTERNS=2` adds the
complement pattern so every cell holds both a 1 and a 0. The test overwrites the
reserved bottom of DRAM, so it refuses to run with the device profiler, device
print, watcher or DRAM-backed command queue enabled. Its kernel is
`retention_dm.cpp` next to the ACT kernels in
`ttnn/cpp/ttnn/operations/experimental/diagnostics/dram/kernels/`. By hand, with
its negative test (`test_gddr_retention_detects_changes`), on every chip unless
`RETENTION_CHIPS` lists some:

```bash
python_env/bin/pytest tests/dram/test_dram_retention.py
```

The reset cadence and test set per tier are in `tiers.py`; the gtest filters and
pytest invocations themselves are `TESTS` / `BENCHES` / `PYTESTS` in `diag/device_tests.py`.

## Bus-bar stage

After the tests, `daily`, `weekly` and `full` run `diag/busbar.py`, the steps of `BUSBAR_STEPS[load_mode]` in
`diag/busbar_plan.py` (smoke ~1 min, daily ~14, weekly ~36, full ~104), or a stage config's `busbar_steps`, then its
`busbar_extra`: the `galaxy/` parts with their math checks, metal's didt max-util (its output hashes voted across
chips) and didt matmul (the `diag.xchip` plugin names a chip whose output differs from the rest), the all-gather matmul, PCIe
bandwidth, a caller's `part` programs, and `hook:<name>` loads through `--hook` (else a SKIP). The bricks are read once at idle (under 12.1 V is a
WARN); a thread polls the tray HSCs every 2 s under the shared I2C lock (a trip not set before the stage is a FAIL).
Before each step every live chip gets the idle request (ARC 0x54, as `galaxy/quiet_clock.py` sends it: a step's closed
process leaves its chips at full clock) and AICLK must fall to 800 MHz within 5 min: each quiet is a `busbar_quiet_clock`
PASS with its settle time, or a WARN naming the chips still over it by BDF and tray. After it the chips are recounted (a loss FAILs and ends the
stage), PCIe links, wrong output and the SEL re-read; a reboot or new SEL power line is a FAIL. A load past its length
is a hang, unless its beat file (`--beat`) is under 5 min old: SEL and kernel log captured, the chip named, its process group stopped.

## Links stage

After the bus-bar stage, `daily`, `weekly` and `full` run `diag/links.py`:

- `links_pair`: UMD's chip-to-chip Ethernet links are read in a child process; each linked chip pair runs a 2-chip
  all-gather (`galaxy/fabric_repro.py`, `PAIR_S` 10 s, data checked bit for bit), the pairs in rounds with no chip in two
  pairs of a round. A pair that exits non-zero or outlasts its seconds plus 90 s is a FAIL naming the pair, its link ends
  and both chips (`data mismatch`, `hung`, `rc N`); a chip with no tt-kmd node is a FAIL for its pairs (F12).
  What a failed pair is judged as follows the port it is wired to. A built-in link (board trace, cable cartridge (CC)) is in the
  node type's fixed map: it FAILs, and when the same pair fails on every tray the advice names a layout or test-setup
  cause, not one tray's board. A built-in link down on a tray FAILs too, also when it is down on every tray (with all 32
  chips there; the advice then names a setup, firmware or layout cause). A QSFP-DD
  link FAILs only when the cabling descriptor given (`--qsfp-descriptor`, the factory system descriptor) lists it as
  cabled in this host; with none, or not listed, it is a WARN saying so (there is no one set of valid QSFP-DD cablings,
  only per-deployment descriptors). The stage prints the layout it found (trays, built-in links, QSFP-DD ports with a
  lane up, QSFP-DD ports with no partner on any tray: not cabled in this layout, a note, never a FAIL); the layout is in
  the check's `layout` and `layout_line` data.
- `links_sweep`: after a failed pair, a failed or hung bus-bar step (`busbar_link_fault`, `busbar_hang`), the stage runs
  `tt-smi -glx_reset` (check `reset_links_glx`) with its root-port rescan and recount, reads the links again, then runs
  the pair test again, no new round past `sweep_s` (default 300 s; the rest are reported not reached, a SKIP). With no
  tt-smi the sweep runs on the chips as they are; a refusing `--reset-gate`, or chips still missing after the reset,
  end it (a SKIP saying why).
- Ethernet bandwidth is judged once, by the tests' `eth_bandwidth`; the pair test does not judge it.

### Stage config and hook events

`--stage-config FILE` takes a caller's knobs as one JSON object, each key optional; an unknown key or bad value stops
the run before any stage (`diag/stage_config.py`):

- `busbar_steps`: a list of `{"name", "quiet_s", "load", "load_s", "env", "argv"}` that replaces the tier's bus-bar
  steps; `load` is a key of `busbar.LOADS` or `hook:<name>` (`[a-z0-9_]+`), a load the `--hook` runs; `env` is merged
  over that load's own environment. The load `part` runs the step's `argv` (a program in `galaxy_dir` and its args;
  `{out}` is the step's own directory under the logs) under ttnn's python, in its own process group. The step FAILs on
  a non-zero exit, a hang, or any `<WORD> FAIL` line in its log. A failed part is a link fault (`busbar_link_fault`,
  F12) when a CCL or hang error is in its last 40 log lines; a part that fails otherwise keeps `busbar_<name>`. Each
  part step writes `busbar_<name>.json` (`ok`, `hung`, `link_fault`, `fails`) before its `after` hook call.
- `busbar_extra`: steps of the same form that run after the tier's own (or after `busbar_steps`); a name may not
  repeat one of the plan's.
- `load_mode`: `daily`, `weekly`, `full` or `smoke`; runs the bus-bar steps of that length (the table in
  [The galaxy load](#the-galaxy-load)) in place of the tier's own, so a caller picks the load's length apart from the
  tier. `busbar_steps` still replaces them, `smoke` still wins, and a tier without the load refuses it.
- `smoke`: `true` shortens a run to seconds without dropping a code path: the tier's pre-test resets become its first
  one and the retest is not run (the end reset stays), each bus-bar step's wait for idle clocks is capped at
  `busbar_plan.SMOKE_S` (a chip still over the idle clock is logged, not a WARN), and the links stage's pair test and sweep
  run their first round only.
- `galaxy_dir`: a directory whose programs a caller's `part` steps run in place of `galaxy/`, for a caller that
  keeps its own; the tier's own parts name their `galaxy/` program by its full path and run from `galaxy/` still.
- `pair_s`, `sweep_s`: the links stage's seconds per pair test (default 10) and its sweep's cap (default 300, 0 turns
  the sweep off).
- `cable_layouts`: a list of the QSFP-DD cable layouts a box may have, each `{"name", "cables": {"<port>": [[tray, tray],
  ...]}, "ring": [<port>, ...], "confirmed": <bool>, "family": {"<port>": [[tray, tray], ...]}}`, each pair lower tray first
  (ports 9, 10, 13, 14 carry the cables the ETH channel checks do not judge; `ring` lists the ports whose cable closes a ring; `family`, optional,
  is the ports 1-6 lanes that identify the box family). With it the links stage adds `links_cables`: the layout closest to
  the lanes UMD found, one WARN per absent cable naming both ends by tray, port, ASIC and BDF, FAIL when that port is in
  `ring` (a WARN, not judged, on a layout with `"confirmed": false`: `ring` counts only on a confirmed layout), and
  "layout unknown" with the lanes seen when lanes are up that the closest layout does not expect. The first layout whose
  `family` holds every ports 1-6 lane the box has up (none up: no floor) is the family floor: no layout with fewer cables than it fits, and it
  wins a tie, so a box whose cables are all down is not matched to a layout with none. Without a `family` key no floor
  applies. Without `cable_layouts` nothing is judged. The layouts are the caller's data, not part of the suite.
- `end_delay_s`: seconds to wait after the end stage's `tt-smi -glx_reset`, before the tray power read.
- `end_dbi_wall_s`, `end_noc_wall_s`: seconds (default 10 each, 0 off) of the end open's DRAM and DRAM-to-L1-to-DRAM
  pattern walls. `end_noc_wall_s` also caps the per-core NOC walk that follows (`galaxy/noc_walk.py`: every Tensix core
  of every chip writes a partner core's L1 and a DRAM bank over NOC0 and NOC1 and compares on the core).
- `known_dropped_tray`: a tray (1-4) already known down; its chips are not counted missing.
- `i2c_lock`: the box-wide I2C lock file (else `$HSC_I2C_LOCK`).
- `start_clear_faults`: `true` to send CLEAR_FAULTS once per HSC (none when any reads OFF) with the run-start record, before
  the first stage; the before and after state is in the report.
- `hang_guard`: on by default; `false` turns it off (`--no-hang-guard`). A chip that hangs off PCIe has its config space
  and its upstream port's saved to `captures/hung_<bdf>.txt`, then it is taken off PCIe (as root or through `sudo -n tee`), so nothing reads the
  hung chip's BAR and stalls the CPU. It acts only on a chip already hung, and not during the suite's own resets. Not in hold mode (`HOLD_ACTIVE=1`): the chip
  stays reachable. Where it lacks the access (no root, or sysfs refuses the write) it skips with a WARN line naming the
  chip by BDF and tray, once a run, never a FAIL.
- `cpld_dump`: on by default, and a no-op until a caller provides a CPLD dump script: its path here, else
  `$HC_CPLD_DUMP`; with none (or a missing file) the log says "not installed". It runs once per drop event, as `DIAG`
  then `PSU`, before the drop's recovery, under the I2C lock, at most four times a run, with a BMC sensor snapshot saved
  beside its output in `captures/cpld/`. It needs root or a sudo rule for it; each tray CPLD's page index is written
  back after it.
- `ipmitool`: the ipmitool command as is for the capture reads (else `ipmitool`, or `sudo -n ipmitool`).

`--hook SCRIPT` is called as `SCRIPT <event> <step> <status> <outdir>` for each event of `HOOK_EVENTS` in
`diag/hooks.py`: `stage-start` and `stage-end` (status: the stage's worst check) around the reset, tests, didt (`install`),
busbar, links, end and eth stages; `before` each bus-bar step (exit 1 skips it), `load` for a step whose load is the hook's (`hook:<name>`; status: its seconds; env `HC_HOOK_LOAD`
the name, plus the step's `env`; exit 0 passes, else it fails; no `--hook`: a SKIP; the recount and power checks
still follow it), `after` each step
(status pass, fail, skip or stopped) and after a `tt-smi -glx_reset` that leaves chips missing.

The `load` event also fires, with the step's seconds, for a step whose load is a part, at the moment its load starts
(after its quiet). The power capture judges the load from it: a passed step's tray whose chips drew, at the 75th
percentile of their samples after the first 5 s, under 80% of the sum of their own power limits (read, never written) gets a
`LOAD LOW WARN tray N (BDFs)`: the planned load was not reached there, so that tray's result is not a clean pass (a WARN,
never a FAIL). `part_l1_read` and `part_math_same` are not judged: they plan no load. A tray with a chip whose limit cannot be read, or with fewer than 3 samples a chip, is not judged and the log says so.

## Triage phase

`daily`, `weekly` and `full` end with a post-test `tt-smi -glx_reset` followed by
the first-step triage tools — `host_side.sh` (host, PCIe and driver state, read from
sysfs) and `device_side.sh` (per-chip liveness, ARC scratch, telemetry and a NOC0
node sweep). `pre_bmc_reboot` and `post_bmc_reboot` run the same tools with no
reset before them. They live in `tools/scaleout/kmd_triage/`. Which tiers run
them, and the reset before them, is `post_test_resets` / `triage` in `tiers.py`;
the tools themselves are `TRIAGE_TOOLS` in `diag/triage.py`.

**What the two tools actually check, how to run them by hand, their exit codes
and their known gaps are documented in
[`tools/scaleout/kmd_triage/README.md`](../../kmd_triage/README.md).** The rest
of this section is about how the phase drives them and how their findings get
into the report.

Neither tool depends on tt_metal or UMD, which is what makes them useful when
the runtime will not load. `device_side.sh` drives `kmd_triage`, a standalone
binary built as a normal CMake target into `build/tools/scaleout/kmd_triage`. It
used to be compiled at run time; it is a build artefact now, so a host running
the health check needs no compiler, and a missing binary is reported as lost
coverage rather than silently skipped.

The reset sits between the tests and the triage for two reasons: the triage probes
open every chip read-write, so they must not overlap the gtests, and the tools have
no SIGBUS handler — tt-kmd zaps every mapping on reset, so a reset concurrent with a
probe kills it outright instead of reporting cleanly. A discrete reset that completes
first rules both out. It is a *bare* reset: no revalidation snapshot, so it stays
clear of the post-reset snapshot dedupe (which assumes one batch of
`snapshot_after_*` phases, judged by `normalize_health_report()` on `post[-1]`).

Because `reset_loop()` names its checks `reset_*` and `report.py` classifies those
as reset ops and drops them from the verdict, the phase adds a
`post_test_reset_ok` check — nothing runs after this reset, so a reset that broke
enumeration would otherwise leave no mark on the verdict.

### The end open

After the end reset (and `end_delay_s`) the `post_test_reset` phase opens the mesh once more, as serving does
(`diag/fabric_open.py`): fabric on, one all-gather on each mesh axis whose every chip must read back its row or column,
then the DRAM and NOC pattern walls and the per-core NOC walk (`end_dbi_wall_s`, `end_noc_wall_s`), then the close.
`end_fabric` is FAIL on a hang (killed after 360 s plus the walls and the per-core walk), a non-zero exit, or a
`<WORD> FAIL` line, with the chips named by BDF, tray and
ASIC; its log is `end_fabric.log`. It is SKIP when the end reset did not pass, chips are missing, or on a dry run.
`end_aer` reads the AER counters across the open. A failed open gets one more `tt-smi -glx_reset` and recount
(`reset_end`), so the unit is not left in the state that broke it. Under `--skip-reset`, or `--skip-triage` without
`--stage-order`, there is no end reset: the open runs on the unit as it is, with no reset after a failed open.

### The interface

The phase drives both scripts the same way — `<script> --json <path> -o <path>` —
and reads the JSON file back. Each check carries a `status` of
`PASS`/`WARN`/`FAIL`/`SKIP` and an `ip` from the `IP_ORDER` groups. The shape and
the emitter live in `kmd_triage/triage_json.sh`, which both scripts
source — one copy, because two would let the shape drift and the consumer would
have no way to tell which it was looking at. The `Phase` and its rollup are built
on ingest, not in the scripts, so FAIL > WARN > PASS stays computed in one place.

Each script emits **one check per class of finding, not per device**, so the
check names are the same on a 1-chip host and a 32-chip Galaxy; the offending
devices go in `details` and `data`. That matters because the dashboard keys its
routing on the check name, so a name that varied with chip count would fragment
the history.

`normalize_triage_check()` is defensive on ingest: names get a `triage_` prefix
(`CHECK_CATEGORY`, `EXCLUDED_CHECKS` and `_find_check()` in the analyzer are
keyed on the bare name across *all* phases, so an unprefixed `pcie_gen` would
inherit that check's routing), an unrecognised status becomes WARN rather than an
UNKNOWN severity in the CSV, and an unrecognised `ip` folds to `other` so it
can't vanish from the console summary.

### Failure modes are SKIP or WARN, never a silent PASS

- Script absent, tier doesn't ask for it, nothing to probe → **SKIP with the
  reason in `details`**. A check that silently disappears reads as coverage we had —
  the same trap as the zero-match gtest filters above.
- Timed out, wrote no JSON, or reported its own failure (`rc=3`) → **WARN**. That is
  lost coverage, not a statement about the hardware. A missing `kmd_triage` binary
  lands here; the tool's first line of stderr is appended to `details`, so the
  console says *why* rather than only that nothing came back.
- Findings from the tools' JSON → recorded as-is, except that **FAIL is held at WARN
  unless `--triage-gating` is passed**. Deliberate while the tools bed in: on the one
  32-chip Galaxy they were verified against, `host_side.sh` returned DEGRADED on five
  correctable-AER findings on a unit `device_side.sh` and the rest of the suite called
  healthy. Gating on that from day one would ticket the fleet.
- Two are held the other way: **`hostside_pcie_aer` and `hostside_kernel_log` record
  their WARN as PASS** (`TRIAGE_ADVISORY_WARN` in `diag/triage.py`). Both count host
  state accumulated over a boot, so they WARN on units everything else calls healthy,
  and one phase WARN is a run WARN. FAIL continues to follow `--triage-gating`; the
  finding still reaches `details` and `data`, annotated `[advisory: WARN recorded as PASS]`.

The text reports land in `<output_dir>/logs/triage_<tool>.txt`, so
`collect_run_artifacts()` attaches them to the JIRA ticket with no extra wiring.

### In-container caveats

The health check runs unprivileged in the tt-metal image, which is fine for most of
what these tools read — `/sys` is a real view of host sysfs, so PCIe link state, AER
counters, BAR assignment and the driver's `tt_*` telemetry all work. The
`kmd_triage` binary has to be in the image: `build/tools` is part of
`ARTIFACT_PATHS` in `build-artifact.yaml` and the image copies `build/`
wholesale, so a normal `build_metal.sh` puts it there. Three things degrade, all
for want of a capability rather than a mount:

- **Kernel-log scan** needs `CAP_SYSLOG` (or `kernel.dmesg_restrict=0` on the host).
  Without it the tool reports `NOT CHECKED` rather than a clean log.
- **`lspci -vvv` capability blocks** need `CAP_SYS_ADMIN` in the initial user
  namespace; without it config-space reads are clamped to 64 bytes. AER counters are
  unaffected — they are sysfs attributes, not config-space reads.
- **debugfs driver mappings** are absent: the container gets a fresh `sysfs` mount,
  which does not carry the `/sys/kernel/debug` submount.

Also note `/proc/driver/tenstorrent/<N>/pids` lists *host* PIDs, which don't resolve
in the container's PID namespace — the holder count is right, the names are not.

## ETH status phase

`flash` and `full` read every on-host ETH link twice with tt-triage's `check_eth_status`,
30 s apart, and judge the two reads against the BH Galaxy UBB port map. It is
`diag/eth_status.py`; whether a tier runs it is `eth_status` in `tiers.py`.

### What it runs

```bash
<python> tools/triage/triage.py --run=device_info --run=check_eth_status --dev=all --llm-output \
    --inspector-rpc-host=127.0.0.1 --inspector-rpc-port=0 --inspector-disable-rank \
    --inspector-log-path=<output_dir>/logs/eth_status_no_inspector
sleep 30
<python> tools/triage/triage.py --run=check_eth_status --dev=all --llm-output \
    --inspector-rpc-host=127.0.0.1 --inspector-rpc-port=0 --inspector-disable-rank \
    --inspector-log-path=<output_dir>/logs/eth_status_no_inspector
```

Triage runs from the tt-metal tree the suite runs from, the host checkout
(`run_diag.sh`) or the image's (`run_diag_docker.sh`); nothing is started in a
container of its own. `<python>` is `python_env/bin/python` where it exists
(`create_venv.sh` installs `tools/triage/requirements.txt` there), else the
python running the suite, which in the `exabox-tools` image is its venv. Before
the first read the phase checks that this python can import triage's
requirements, and WARNs naming the missing module if it cannot.

- **Inspector is kept out.** Triage asks a running Inspector RPC server
  (`localhost:50051`, reachable from the container through `--network host`)
  first and its saved logs (`/tmp/tt-metal/inspector`) second, and either would
  have it check the eth cores a metal run found trained rather than the links as
  they are now. Triage has no switch to turn Inspector off, so the RPC is aimed
  at TCP port 0, which nothing can listen on, and the log path at one that does
  not exist; `--inspector-disable-rank` stops an MPI rank from moving either.
- **`TT_METAL_VISIBLE_DEVICES` is dropped** from triage's environment, so every
  chip is read whatever the caller left visible to metal.
- **`device_info`** on the first read gives each triage chip id its PCI address,
  and from the bus byte its UBB and ASIC slot. If its table is missing or does
  not cover every chip, the phase falls back to `/dev/tenstorrent` order, which
  is how UMD numbers the chips; `eth_status_read` says which it used.

### PCIe first

Before any chip is opened, the phase reads each Tenstorrent PCI function's
config space from sysfs. A chip whose vendor ID reads `0xFFFF`, or whose
Command register has memory decoding off, has dropped off PCIe:
`eth_status_pcie_gate` FAILs naming it, and the links are **not read**. Opening
that chip could hang the read, and a reset to recover it wipes the evidence, so
the unit is left as it was found. A chip whose config space cannot be read at
all is not proof of anything, but it cannot be cleared either, so the gate
WARNs naming it and the links are not read. A chip that is simply missing is
`pcie_enum_count`'s finding; here it only means which links are there cannot be
judged, since the links to it cannot come up.

### What is judged and what is described

The link checks read `Port Status`, the live `Link` state and `Heartbeat` of
every eth core triage lists. The counter checks compare the two reads: the FEC,
CRC and retrain counters only go up until the chips are reset, so what they did
in 30 s is the reading, not their totals. A counter that went down means that
chip was reset between the reads, and its link is not rated.

The topology checks use `UBB_ETH_PORTS` in `diag/galaxy.py`, the UBB_BLACKHOLE
port map from tt-metal's `tools/scaleout/board/board.cpp`. Its **built-in**
links (20 board traces and 6 cable cartridge (CC) ports per UBB, 208 eth cores on a
Galaxy) exist whatever the cabling, so one that is not linked, or down, is a
FAIL. A QSFP port carries one cable, so a port with only one of its two lanes
linked points at a dead cable. QSFP-DD links (and channels with no port name,
which go off the host) are judged against the cabling descriptor when
`--qsfp-descriptor` gives one (an FSD): down, or linked in part, on a lane it
cables is a FAIL; with no descriptor, or a lane it does not cable, it is a WARN,
as there is no one set of valid cablings to hold a host to.

**The cabling itself is described, never judged.** It differs from host to host
and over time, and a QSFP port linked on no UBB has no cable, a cable to another
host or dead cables, which this phase cannot tell apart. `eth_status_cabling`
names what it finds where it has a name for it (tt-metal's mesh, Y, X and XY
torus, XY torus plus the Z ports, a Galaxy inside a sub-torus cluster) and
always PASSes. The one cabling finding is `eth_status_cable_trays_alike`: a port
linked on some UBBs and not on the others is a WARN, since UBBs are normally
cabled alike.

### Statuses

- **SKIP** — no reading: no chip is on PCIe, one dropped off it, or one's PCIe
  state could not be read. Triage not in the tree (`tools/triage/triage.py`) is
  a setup error: `eth_status_read` SKIPs, the phase is WARN, never PASS, and the
  verdict names it.
- **WARN on `eth_status_read`** — triage's requirements do not import, so the
  links were not read (the phase is WARN, never PASS, whatever the PCIe gate
  says), or triage ran but listed no eth core (its last
  output lines are in `details`; a chip that stopped answering shows up as a
  register timeout there), or only the first read did, and the counters were
  judged on one read. Lost coverage, not a statement about the links.
- Every other check is a finding about the links, at the thresholds below
  (module constants in `diag/eth_status.py`):

| Reading | WARN | FAIL |
|---|---|---|
| Uncorrected FEC codewords, per link | ≥ 10/s | ≥ 100/s: the link corrupts data |
| Same, when only one read came back | ≥ 1,000,000 since the last reset | — |
| CRC errors (bad frames), per link | ≥ 1/s | — |
| Retrains | ≥ 3 since the last reset | any during the check: the link is flapping |
| ERR_STAT | any latched bit | — |

### Not checked here

- Whether the cabling is the one the host is meant to have; only the people who
  cabled it know.
- Links to other hosts: `check_eth_status` lists on-host links only.
- Where each cable goes: the far end of a link is not read, so cables in the
  wrong ports can look healthy. The [QSFP tests](#qsfp-tests-phase) compare
  partners.
- Traffic: a fabric router can wedge on a link that still reads healthy. The
  `eth_link_up` and `eth_bandwidth` gtests push traffic.

The raw reads land in `<output_dir>/logs/eth_status_read_{1,2}.csv` (triage's
own CSV tables) beside `eth_status_read_{1,2}.log` (command, exit code and
stderr), so `collect_run_artifacts()` attaches them to the JIRA ticket with no
extra wiring.

### The summary

A tier with `eth_summary` (only `flash`) ends, after the `OVERALL` block, with
one screen for whoever ran it by hand, and keeps the same text in
`<output_dir>/logs/eth_status_summary.txt`. It is `diag/eth_summary.py`,
rendered from the report alone, so it says nothing the JSON does not:

- **VERDICT** — the run's overall status in words (`HEALTHY`, `WARNING`,
  `PROBLEM`, or `NOT CHECKED` when the links were not read), then every finding
  one per line, problems before warnings, eight at most with a count of the
  rest. ETH checks list each link at fault from their `data["findings"]`; any
  other failing check, the snapshot's among them, gets one line of its own.
- **LINKS** — the link counts and the cabling found.
- **CHECK table** — one row per reading with its result, what is expected and
  `OK` / `** WARNING **` / `** PROBLEM **` / `NOT CHECKED`, plus a row for the
  firmware across chips and one for the rest of the tt-smi snapshot.
- **CABLING FOUND** — each QSFP port group (Y torus, X torus, Z ports) and on
  which UBBs it is linked; described, never judged.
- **WORST LINKS** — the five links with the most uncorrected FEC errors.
- **NOT CHECKED HERE**, then where the report, the raw reads and the summary are.

It is skipped on `--dry-run`, which reads nothing. Rendering runs after the
report is written, so a fault in it costs the summary and nothing else.

## QSFP tests phase

Every tier finishes by collecting an ETH dump with
`tt-bh-glx-cluster-debug collect --parallelize`, when that binary is on PATH.

**It answers a question nothing else in this suite reaches.** The snapshot phase
reads `ETH_LIVE_STATUS` out of tt-smi telemetry — a bitmask per chip — and the
eth gtests push traffic over links that already came up. Neither can say *which
far end* a port is actually talking to. The dump carries the expected partner
and the firmware's own `remote_info` on each of the 448 port records, so a
miscabled or half-trained link becomes a comparison instead of an inference. Its
cage and module records are also the only inventory of what is physically
plugged in, which is what makes "this module has thrown errors in three
different cages" answerable later from stored runs.

### Where it comes from, and what happens without it

The tool ships in the syseng cluster-debug **.deb**, built with PyInstaller — one
binary on PATH, no repo, no venv, no import path to arrange. So the phase probes
for a *command* rather than for a checkout the way the triage phase probes for
its scripts, and a host that has not had the package installed simply **SKIPs
with that reason on the report**. Nothing needs configuring to turn it on:
install the package and the next run collects a dump.

The cage sweep reads the QSFP modules through the BMC API, so the collector also
needs `TT_BMC_API_URL` and `TT_BMC_API_TOKEN` in its environment
(`run_diag_docker.sh` forwards them from `--bmc-api-url` / `--bmc-api-token`).
Without them it reads the FRU with ipmitool and collects no cages: the ETH port
records are still there, but the cage and module records — and with them
`qsfp_cage_gaps` and `qsfp_modules` — are not.

It runs last, after the post-test `-glx_reset`, for the two reasons the triage
phase sits there — it opens every chip, so it must not overlap the gtests, and
it has no SIGBUS handler, so a concurrent reset would kill it outright rather
than being reported. Reading the links *after* that reset is also the reading
that matters: it is the state the machine is being left in.

### The conversion layer

The dump is an inventory, not a verdict. By design it states what the topology
expects and what the firmware found, side by side, and leaves the comparison to
the reader — nothing in it says PASS or FAIL, and its JSONL record shape looks
nothing like this suite's report.

`diag/qsfp_ingest.py` is that reader. Each fault class it derives is one of
the access patterns the dump was shaped to answer (`cluster_debug_spec.md`
§10.3, declared as SQL in the tool's own `visualizer/queries.py`), re-derived in
Python over a single dump so the health check needs neither the merge step nor
the SQLite database. It emits **the same shape the triage scripts emit** —
`{"checks": [{"name", "status", "details", "ip", "data"}]}` — so
`normalize_external_check()` folds it in on the same path, with the same
defences, and the checks reach the JSON report, the console summary and the
Superset CSVs with nothing downstream needing to know the phase exists.

That shared normalizer is why names carry a `qsfp_` prefix (the analyzer
keys `CHECK_CATEGORY`, `EXCLUDED_CHECKS` and `_find_check()` on the bare name
across *all* phases) and why an unrecognised status or `ip` is folded rather than
passed through. It also honours an optional `console_visible: false`, which is
how the store-only checks below stay out of the console without leaving the JSON
— the same treatment the snapshot phase gives its `gddr_info_*` counters.

The ingest module is separately runnable, with the triage scripts' interface, so
a dump collected on a sick machine is reviewable at a desk:

```bash
python3 diag/qsfp_ingest.py qsfp_dump_bh-glx-110-a07u02.jsonl --json out.json
```

### Coverage depends on the descriptor, and the checks say so

Internal links — the 104 soldered ones — always have an expected partner, from
the topology table built into the collector. Cage-attached links only get one
from a `factory_system_descriptor.textproto`, passed with
`--qsfp-descriptor`. **Both halves of "a descriptor applied" matter**: a
file that was supplied but does not name this host leaves the cabled links
exactly as undescribed as no file at all, so the ingest checks `PRESENT` *and*
`MATCHED_HOSTNAME`.

Without one, `qsfp_cage_gaps` SKIPs (an empty cage cannot be told from an
unused one) and an undescribed trained link is recorded without alerting rather
than reported as a surprise — otherwise every one of the ~36 cabled links inside
the chassis would be a finding on every run.

### Statuses: PASS or SKIP by default — never WARN, and not yet FAIL

The tool is still being validated against the fleet, so by default the phase
reports only two things:

- **SKIP** — no reading was taken: the tier doesn't ask for one, the package
  isn't installed, the ingest module is missing, the collect timed out, or the
  dump would not parse. Always with the reason attached, on the same reasoning
  as the triage phase: a check that silently disappears reads as coverage we had.
- **PASS** — a reading was taken. Whatever the dump found is recorded in the
  check's `details` and `data`, annotated `[advisory: FAIL recorded as PASS,
  --qsfp-gating off]` or `[advisory: WARN recorded as PASS]` so a PASS above a
  detail line that sounds like a problem doesn't read as a contradiction.

Nothing is lost by this — the finding, its offending port paths and its full
`data` all reach the JSON report and the CSVs exactly as the ingest produced
them. Only the status is held, and only because a tool nobody has yet confirmed
is right should not be the thing an operator's eye is drawn to when triaging a
rack. A held FAIL goes straight to PASS rather than sliding down through WARN,
since while the holds are on the phase has undertaken not to raise one.

**The ingest module is not subject to this policy.** Run standalone against a
stored dump it reports WARN and FAIL normally, so reviewing a dump by hand shows
the real assessment. The policy is applied on ingest by `normalize_qsfp_check()`,
which is the only place that knows it is feeding a fleet verdict.

### Turning the findings on

`--qsfp-gating` changes this completely and in one step: findings report at their
real severity and the phase gates the run like any other — `overall_status`, the
exit code, `has_actionable_failure()`, the JIRA ticket and the Slurm
reboot-and-requeue all respond to a QSFP FAIL.

Both holds lift together, FAIL and WARN. Restoring only FAIL would leave the five
WARN-capable checks mute — `qsfp_findings` among them, whose whole job is to stop
`collect`'s exit code 0 reading as a clean run.

`Phase.gates` in the JSON records which mode a run was in, and `report.py` plus
the CSV analyzer both read that one flag rather than each keeping a list of which
phases count. A phase with no `gates` key gates, so every other phase and every
report written before the flag existed is unaffected.

Turning it on is the decision to make once there is enough fleet history to say
the findings are right — which is why the phase records them from the first run
either way. In `checks.csv` a non-gating phase's rows carry `acknowledged=1`,
keeping them out of `top_fail_category` and `checks_warn_actionable` while
leaving the raw counts intact.

The check most likely to produce a false FAIL under gating is
`qsfp_link_training`, and it is already filtered for it: a port behind an empty
QSFP cage cannot train, so it is set aside rather than counted. See the note
under the check table below for what that filter does and does not cover.

The dump lands in `<output_dir>/logs/qsfp_dump_<host>.jsonl` (~3.4 MB with
cages) alongside `qsfp.txt` and `qsfp.log`, so
`collect_run_artifacts()` attaches all three to the JIRA ticket with no extra
wiring.

**Budget.** The cage sweep is the dominant cost and the tool self-bounds it at
its own 600 s `--qsfp-budget`; a full run measures ~7 min. The phase's own
timeout is 1200 s as a backstop. That has to stay well inside
`run_health_check.py`'s whole-run `--timeout-minutes` (30, or 120 daily, 240 weekly and deploy and 300 full, by default), which
kills the process group and takes the report with it — so raise it when running
any tier on a host that has the package.

## Captures phase

Every tier saves the BMC SEL and the kernel log since the run began (`logs/sel.log`, `logs/kernel_events.log`, `sudo
-n` when not root). Power, FRB, watchdog, AER, pciehp, link-down and machine-check lines WARN as evidence; the phase
does not gate, and a read that cannot run SKIPs with one line. The SEL is also read as the run begins: only records not in
that snapshot count, each named by the tray its sensor names (`UBB0`-`UBB3` are trays 1-4) or `host`; a kernel line
names its chip by BDF and tray.

## Tray power phase

Every tier reads each tray's two HSCs (VIN, IOUT, STATUS_WORD, STATUS_INPUT), the CPLD's VR power-good byte and the
power bricks through `ipmitool raw 0x06 0x52` (root or `sudo -n`) before the first `tt-smi -glx_reset` and after the
post-test one, under `$HSC_I2C_LOCK`, the lock a caller's tools use. `tray_power` FAILs `POWER` for an HSC OFF,
over-current or VIN under 11 V, FAILs `POWER-DOWNSTREAM` for 12 V good with a VR's power-good low, FAILs `POWER` for an under-voltage
latch set during the run, and WARNs for a latch already set before it or an HSC that did not answer; a lost chip on such
a tray takes that cause. With `--hsc-clear`, after a loaded run each HSC gets CLEAR_FAULTS once (`hsc_latch_clear`),
never when one reads OFF. With no route the phase is one `skipped: <why>` line.

## Verdict

The run ends with one fault per WARN/FAIL check of a gating phase, its cause and repair from `verdict.ROWS` (a check
no row names gets one by its IP block), the WARN captures (`stage_captures`, files in `<output_dir>/captures`) as `Evidence`, `Final verdict: PASS | FAIL |
INCOMPLETE | NOT RUN` and one `Repair recommendation:` line that names FAIL repairs only. A WARN's advice is a `Note:`
line, and a run with warnings only ends `PASS: no fault found during this run (N warning(s) above)`.
Each fault names the stage that found it and its chips (at most 10 per tray, then a count); one `Tray N:` line says PASS,
FAIL, INCOMPLETE (an unread HSC or an unfinished phase is never a PASS), KNOWN-DROP or NOT RUN.

A lost chip or tray gets its cause from its tray's HSC reads, else PCIE/LINK (a whole tray) or CHIP/BOARD (some chips). Repeated drops
of the same chips say `dropped N times`, a loss beside a tray's HSC trip takes that feed's repair, and the final line counts the FAILs per cause.
A check from outside the suite may carry its own `repair`. A SEL temperature trip since the run began is F33 (a WARN for every part, a power brick included). A bus-bar hang with no chip named (the whole box stalled together) is F34. A chip that read all ones over PCIe at the first snapshot and answered in every post-reset snapshot is F35 (cause PCIE/LINK, UNKNOWN when the error names no chip), not F06: F06 is a chip that answered before the reset and not after. An ETH test (eth_link_up, eth_bandwidth,
eth_data_integrity) that failed its link count, chips up with fewer links than `ETH_TEST_EXPECTED_LINKS`, is F36, not
F30: it measured no link's bandwidth. On a box without its QSFP cables (a single debug Galaxy) every chip misses its
QSFP links; the eth_links_up snapshot check, which leaves QSFP ports out, says whether an internal link is down too.

Not detected yet, so no row: F17 (numeric errors at a marginal Vmin; graded as F19), F23 (GDDR address alias; graded as F21) and F29 (NOC data errors; the DIDT runner's NOC screens find them, graded as F19).

## sys-triage phase

The last phase runs `sys-triage`, the syseng tool that collects a Blackhole
Galaxy triage bundle: a directory of text files covering the Quanta FW stack
(BMC, CPLD, Redfish device versions, KMD, ASIC FW bundle, UBB PHY), the full FRU,
MB/PDB and per-tray CPLD DIAG, `tt-smi -s`, `ipmitool sdr elist`, `lspci -vvv`,
`dmesg` and `journalctl -k`, each chip's reset-unit scratch registers and its
`tt-fw-terminal` vuart. It is forensics for whoever picks up the ticket, not
findings for this report to judge, so the phase **never gates** the run.

It runs on `flash`, `full`, `pre_bmc_reboot` and `post_bmc_reboot` only, as
their last step. On `pre_bmc_reboot` the bundle is the record of the unit's state
before the BMC power cycles it, and the vuart and scratch reads are worth most on
a unit nothing has reset since it misbehaved, as on `flash`; on `post_bmc_reboot`
it records the state the reboot left; on `full` it rounds out the logs for a bug report,
and it follows the ETH status read and the QSFP tests because it opens every
chip, so nothing may run beside it. The other tiers record it as **SKIP** with
the reason.

**Where it comes from.** `sys-triage` ships in the same syseng `.deb` as
`tt-bh-glx-cluster-debug` and is probed for on PATH the same way
(`--sys-triage-path` overrides). No package, or a package version that does not
ship it yet, means **SKIP** with the reason; nothing else in the run changes.

**BMC credentials are required.** `sys-triage` refuses to start without the BMC
address, user and password, so the phase reports **SKIP** naming whichever is
missing. Each comes from `--bmc-ip` / `--bmc-user` / `--bmc-password`, else from
`$BMC_IP` / `$BMC_USER` / `$BMC_PASSWORD` — the variables `sys-triage` itself
reads, so a launcher that already exports them needs no flags. They reach the
tool through its environment only: never its argv, the logged command or the
report, and the password is scrubbed from the captured output. Prefer the
variable over `--bmc-password`, which is visible in the process list.

| Status | Meaning |
|---|---|
| **PASS** | `triage.txt` written, nothing reported missing |
| **WARN** | The bundle was written, but `sys-triage` printed `warning:` lines for sections it could not collect. They are listed in `details` and kept in `data.warnings`. |
| **SKIP** | No bundle: the tier doesn't ask, the package or the credentials are missing, the run timed out (900 s backstop), or it exited without writing `triage.txt` |

The bundle lands in `<output_dir>/logs/sys_triage/` beside `sys_triage.log`, so
`collect_run_artifacts()` attaches it to the JIRA ticket with no extra wiring.

**In a container** (`run_diag_docker.sh`), on the sys-triage tiers only, a few host tools
and paths the image lacks are provided, each best-effort and after the packages
every tier needs, since a missing one costs a section of the bundle and nothing
else. Other tiers get the same container as before the phase existed. An image
whose baked-in suite predates the phase has the `--skip-sys-triage` and
`--sys-triage-path` flags dropped rather than rejected, and simply runs without it.

- `kmod` (`modinfo`, `lsmod`) for the KMD row. `sys-triage` builds the whole
  FW-stack table in one pass, so without `modinfo` it loses the entire table,
  not just that row (`warning: fw-version failed: ... 'modinfo'`).
- `curl` for the Redfish device versions.
- `systemd` for `journalctl`, with `/var/log/journal`, `/run/log/journal` and
  `/etc/machine-id` mounted read-only so it reads the host journal. Installed
  separately and best-effort; `dmesg` still covers the recent kernel log.
- The KMD **package** version still reads `none` in a container:
  `dpkg-query` sees the image's package database, not the host's. The
  `module=` version from `modinfo` is correct.

## ERISC debug phase

The last phase to open the chips on every tier (on `full` only the host-side AER
judgement follows it), whatever the phases before it found, dumps the ETH
base firmware's state on every ETH core. For each ETH core of each chip it reads,
with tt-exalens:

- whether the `.init`, `.fw_version`, `.text` and `.rodata` sections in L1 match
  the release ELF;
- the ERISC0 PC and the function it is in, read over the debug bus while the core
  keeps running;
- the ETH, SerDes and MAC/PCS postcodes in `boot_results`, decoded to their names.

It writes nothing to the chips and resets nothing, so it runs on `flash` and the
BMC-reboot tiers too. It opens every chip, so it runs after everything else, and
like the ETH status read it checks PCIe in sysfs first and opens no chip if one
has dropped off. It is `diag/erisc_debug.py`; whether a tier runs it is
`erisc_debug` in `tiers.py`. It never gates: what the cores were found doing is
recorded, not judged.

The dump runs as a child process, `python -m diag.erisc_debug`, under the same
python as the ETH status read: tt-exalens comes with
`tools/triage/requirements.txt`, which the `exabox-tools` image and
`./create_venv.sh` install. A crash or hang in it costs this phase, not the
report.

### The ELF

The dump decodes through the ELF published with the chip's ETH FW release,
`eth_init-vX.Y.Z.elf`. Nothing downloads it: the ELFs are provisioned
on the host, in `--erisc-elf-dir` (default `/usr/local/share/exabox/eth-fw-elf`). The
dump reads each chip's ETH FW version, looks for `eth_init-vX.Y.Z.elf` (or
`eth_init_vX.Y.Z.elf`) there, and uses it only if the ELF's own `.fw_version`
section says the same version. A chip whose ELF is not there is not inspected,
and the dump and the report say which file it needs:

```
ETH FW v1.14.0 on 32 device(s): needs eth_init-v1.14.0.elf, not found in /usr/local/share/exabox/eth-fw-elf; not inspected
```

To provision a host, copy the release's `eth_init-vX.Y.Z.elf` into that
directory; `run_diag_docker.sh` mounts it read-only at the same path. The fleet
launchers mount no ELF directory, so a scheduled run reports the phase as SKIP
with the ELF each host needs.

### Statuses

| Status | Meaning |
|---|---|
| **PASS** | Every ETH core of every chip was read |
| **WARN** | Some ETH cores were read, but not all: a chip's ELF is missing, or a core could not be read. `details` names what is missing. |
| **SKIP** | Nothing read: the tier doesn't ask, tt-exalens is not importable, a chip dropped off PCIe, no chip's ELF is in the directory (`details` names each ELF needed), or the dump timed out (600 s backstop) or wrote no result |

`details` also counts the cores whose FW sections in L1 differ from the ELF;
`data` carries the ELFs used and missing, the cores that differ or could not be
read, and a tally of the postcode names. The dump itself lands in
`<output_dir>/logs/erisc_debug.txt`, beside `erisc_debug.json` (what was found,
per core) and `erisc_debug.log` (command, exit code and stderr), so
`collect_run_artifacts()` attaches them to the JIRA ticket with no extra wiring.

## Telemetry recording

Unless `--no-telemetry-record` is given, every run records tt-telemetry into
`<output_dir>/telemetry/` from just before the first phase to just after the last
(`diag/telemetry_record.py`). The source is the deployed collector,
`deployed=localhost:18080`, unless `--telemetry-source` names others;
`run_health_check.py` passes its deployment's port.

- **Lease.** Each source is leased a 100 ms collection interval
  (`--telemetry-lease`) through tt-telemetry 0.9.0's `/api/collection-rate`,
  renewed every 20 s for 60 s at a time, so a run that dies leaves the collector
  at 100 ms for at most a minute.
- **Polling.** `/metrics` is polled once per collection cycle, half a cycle after
  the collector says the last one ended, and only what changed is kept.
- **Markers.** Phase, reset, snapshot and test boundaries go to `markers.jsonl`.
- **Chip locks.** UMD coordinates the processes on a host that open its chips
  through `/dev/shm`. `run_diag_docker.sh` mounts the host's while recording, so
  the collector sees the suite holding a chip; a launcher that gives the suite a
  private `/dev/shm` leaves the collector reading chips the suite holds, at the
  leased interval.

Only the raw recording is kept, about 60 MB an hour at 100 ms.
`run_health_check.py` keeps it off the JIRA ticket. It stays with the rest of the
results, which `--cleanup` deletes only when they are inside the log directory.
The CSVs, per-phase summaries and reset gaps are built on demand, with a
`README.md` describing each file:

```bash
cd tools/scaleout/exabox/health_check_test_suite
python3 -m diag.telemetry_files <output_dir>/telemetry
```

The `telemetry_recording` phase never gates the run:

| Check | PASS | WARN | SKIP |
|---|---|---|---|
| `telemetry_<source>` | Polled for the whole run | Polls failed, or the recording stopped | The collector never answered |
| `telemetry_lease_<source>` | Held from start to end, then ended | Refused, lost, failing, or left to run out | No collector answered, or it predates 0.9.0 |

Stalls (more than 3 intervals between collector cycles) are counted in `details`
but never WARN: at 100 ms the collector's own CPU limit causes dozens a run.

## Flags

| Flag | Default | Purpose |
|---|---|---|
| `--tier {flash,daily,weekly,full,install,pre_bmc_reboot,post_bmc_reboot}` | required | Selects reset cadence + gtest matrix |
| `--trays LIST` | every tray | [Galaxy load](#the-galaxy-load) (`daily`, `weekly`, `full`): trays 1-4, comma-separated, passed as `--trays LIST` to each `part` step of the stage config's `busbar_steps` and `busbar_extra`; an error with no `part` step. |
| `--dry-run` | off | Print intended subprocess calls; skip destructive steps |
| `--skip-reset` | off | Skip every reset, and so the retest: the reset loop, the post-test reset and the `tt-smi -glx_reset` before the links sweep. The sweep itself and the end open (`end_fabric`) still run, on the unit as it is. The DIDT runner, which resets the galaxy before every attempt, is SKIP. |
| `--skip-tests` | off | Skip the tests (the gtests, the pytests and the galaxy load) and the retest |
| `--skip-triage` | off | Skip the post-test reset and the triage phase entirely; the end open (`end_fabric`) still runs. `--skip-reset` also suppresses the post-test reset. |
| `--triage-dir PATH` | `$HC_TRIAGE_DIR`, else `<repo>/tools/scaleout/kmd_triage` | Directory holding the triage scripts. Override only to run a working copy against a deployed checkout. |
| `--triage-gating` | off | Let triage FAILs gate the run. Off holds them at WARN (noted in `details`); findings are recorded either way. |
| `--skip-eth-status` | off | Skip the ETH status read entirely |
| `--skip-qsfp-tests` | off | Skip the QSFP tests entirely. Named for the phase, not the collector's own `--skip-qsfp`, which drops the cage sweep but still collects ETH. |
| `--qsfp-tool-path PATH` | `tt-bh-glx-cluster-debug` on PATH | Override the collector binary. A path that doesn't resolve is reported as its own SKIP rather than silently ignored. |
| `--qsfp-descriptor PATH` | — | `factory_system_descriptor.textproto`, which gives the cage-attached links an expected partner and tells the links stage which QSFP-DD links are cabled (a failed one FAILs only then). Without it only the soldered internal links are compared against a topology. |
| `--qsfp-gating` | off | Report QSFP findings at their real severity and let them gate the run. Off records every finding in `details`/`data` but holds the status at PASS. |
| `--skip-sys-triage` | off | Skip the sys-triage bundle entirely |
| `--sys-triage-path PATH` | `sys-triage` on PATH | Override the sys-triage binary. A path that doesn't resolve is reported as its own SKIP. |
| `--bmc-ip IP` | `$BMC_IP` | BMC address for sys-triage |
| `--bmc-user USER` | `$BMC_USER` | BMC user for sys-triage |
| `--bmc-password PASS` | `$BMC_PASSWORD` | BMC password for sys-triage. Prefer the variable: a flag value is visible in the process list. |
| `--skip-erisc-debug` | off | Skip the ERISC debug dump entirely |
| `--erisc-elf-dir PATH` | `/usr/local/share/exabox/eth-fw-elf` | ETH FW release ELFs (`eth_init-vX.Y.Z.elf`) for the ERISC debug dump. A chip whose ELF is not there is not inspected, and the phase names the ELF it needs. |
| `--input-snapshot PATH` | — | Use a stored snapshot instead of calling tt-smi |
| `--tt-smi-path PATH` | `/opt/tt_metal_infra/.../tt-smi` else `tt-smi` on PATH | Override tt-smi binary or repo path |
| `--tt-metal-path PATH` | `$TT_METAL_HOME` | tt-metal repo root. The deployment-test binary is looked up under `build_Release/`, `build/`, `build_Debug/` and `build_RelWithDebInfo/`, in that order (`DEPLOYMENT_BIN_CANDIDATES`). |
| `--boots N` | the tier's (`install`: 5) | Boots every retest test runs on, counting the first run. `1` runs each test once, with no retest round. |
| `--eth-expected-links N` | the tier's (`install`: 10) | ETH links each chip must have up in the ETH tests (`ETH_TEST_EXPECTED_LINKS`). `0` turns the count off. |
| `--mgd PATH` | the caller's `TT_MESH_GRAPH_DESC_PATH`, else the single BH galaxy descriptor | Mesh graph descriptor every test and the DIDT runner (as its `--mgd`) open the mesh with. Relative to `--tt-metal-path`; checked before the run starts. |
| `--hsc-clear` | off | After a loaded run, PMBus CLEAR_FAULTS once per HSC, none when any reads OFF |
| `--output PATH` | `./diag_report.json` | Where to write the JSON report. Gtest logs go to `<output_dir>/logs/`. |
| `--snapshot-out PATH` | `$TMPDIR/diag_snapshot.json`, else `/tmp/diag_snapshot.json` | Where `tt-smi -f` writes the raw snapshot |
| `--no-telemetry-record` | off (recording on) | Do not [record tt-telemetry](#telemetry-recording) |
| `--telemetry-source NAME=HOST:PORT` | `deployed=localhost:18080` | A collector to record; repeatable |
| `--telemetry-lease MS` | `100` | Collection interval leased from each source for the run; `0` records at the collector's own interval. At least 20. |

## Checks (grouped by IP)

A check that finds chips at fault lists them in `parts` by BDF, tray and ASIC;
in `checks.csv` each WARN/FAIL row carries `part` (`UBBn (all 8 chips)` for a whole
tray) and `cause` by IP block. A missing chip is `UNKNOWN` until the
[tray power phase](#tray-power-phase) reads set `POWER`, `POWER-DOWNSTREAM` or
`PCIE/LINK`.

### Board
| Check | Rule | On fail |
|---|---|---|
| `board_rev` | Every chip's `board_info.board_id` carries a known prefix → `RevA/B` (`00000471…`), `RevC` (`00000473…`) or `UBB-rev4` (`00000474…`). Revisions that expect the same values may sit in one galaxy (the label joins them, e.g. `RevC + UBB-rev4`). Sets the per-rev expected values for `gddr_speed` and `pcie_gen` below. | **FAIL** if the revisions on one galaxy expect different values (e.g. `RevA/B` beside `RevC`), or a chip reports no board id. **WARN** with the raw prefix if a UBB prefix (`0000047x`) is newer than the table (a FAIL when a `RevA/B` chip sits beside it); any other prefix (all zeros, a corrupt read) is a FAIL. Downstream rev-dependent checks SKIP. |

Per-rev hardware expectations (the Confluence revision table):

| Rev | board_id prefix | GDDR speed | PCIe gen (U6 only) |
|---|---|---|---|
| RevA/B | `00000471…` | `14G` | Gen4 |
| RevC   | `00000473…` | `16G` | Gen5 |
| UBB-rev4 | `00000474…` | `16G` | Gen5 |

UBB-rev4 is not in that table: it is revision digit 4 of the UBB board id, which
`tools/scaleout/node/node.cpp` takes as Rev C (any digit >= 3), and such a galaxy runs
16G GDDR and Gen5. A galaxy that mixes 0x473 and 0x474 boards is normal and passes.

The detected rev is also recorded at the top of the JSON report as `detected_board_rev`.

### Host
| Check | Rule | On fail |
|---|---|---|
| `host_fru_info` | Store-only: BMC FRU inventory via `sudo -n ipmitool fru print`. UBB tray serials in the details; full field set in `data.devices`. | never alerts — **SKIP** when ipmitool/sudo/BMC is unavailable |

### PCIe
| Check | Rule | On fail |
|---|---|---|
| `pcie_enum_count` | All 32 chips enumerated | **FAIL** |
| `recount_N` (reset loop) | After reset N, `lspci` lists all 32 chips; each missing one is named by BDF, tray and ASIC (`data.missing`) | **FAIL** |
| `pcie_aer_delta` (`pcie_aer` phase, `daily`, `weekly` and `full`) | New AER errors per chip over the whole run, from after the pre-test resets to the end, counted up to each later reset and again from the counters as it left them. Any uncorrectable: **FAIL**. Correctable: **WARN** at 2 or more and 6 or more per hour. | **FAIL** / **WARN**. Also **WARN** naming the chips whose counters were not read at the start or the end (errors on them were not counted). **SKIP** when no chip's counters could be read (AER off in the kernel or BIOS). |
| `pcie_lane_width` | x8 on host-PCIe chips (`ASIC_LOCATION==0x6`); x1 elsewhere | **FAIL** |
| `pcie_aer_diff` | `daily`, `weekly` and `full`: each chip's and its root port's AER counters (sysfs, no root needed), read after the pre-test resets and before the post-test reset | **FAIL** if an uncorrectable count rose, **WARN** if a correctable one did, naming the chip by BDF, tray and ASIC. **SKIP** with no counters in sysfs |
| `pcie_gen` | Host-PCIe (U6) chips trained to at least the rev's expected gen (Gen4 on RevA/B, Gen5 on RevC). Above-spec is rendered with `(^)` but doesn't degrade status; under-spec is rendered with `(!)` and WARNs. | **WARN** (known: occasional Gen1 fallback). **SKIP** when `board_rev` is indeterminate. |

### Around the tests
| Check | Rule | On fail |
|---|---|---|
| `hsc_input_status` | The 8 tray HSCs' `VIN_UV_WARN`, `VIN_UV_FAULT`, `IOUT_OC_FAULT` and OFF flags, read before and after the tests (via `ipmitool raw`, as root or `sudo -n`). | **FAIL** on a flag newly set during the tests. **WARN** on a flag already set before them (cannot be told apart) or an HSC that did not answer. **SKIP** when none answered. |
| `pcie_enum_count_after_tests` | All 32 chips enumerated in a fresh snapshot taken after the tests. | **FAIL** |

### Galaxy load (daily, weekly, full)
| Check | Rule | On fail |
|---|---|---|
| `busbar_<step>` (`burst`, `chunk1m`, `ccl`, `pcie_bw`, or a stage config's steps) | The step's load exits 0 with right output and no hang, tray trip or lost chip; a `part` step also prints no `<WORD> FAIL` line | **FAIL** with the first FAIL line, or the exit code or hang and the last line of the log. **SKIP** on a dry run. |
| `links_pair` | Every linked chip pair passes a 2-chip all-gather, data checked bit for bit | **FAIL** naming the pairs and channels of a failed built-in link, or of a QSFP-DD link the descriptor lists as cabled, or a built-in link up on some trays and missing on others; each link end, by tray, ASIC, port and BDF, in `link_ends`; or when UMD discovery fails. **WARN** for a failed QSFP-DD link with no descriptor, or one it does not list. **SKIP** when UMD finds no linked pair (no link was tested). |
| `links_sweep` | After a pair failure or hang, or a bus-bar hang or CCL failure (also when the `links_pair` discovery failed): a `tt-smi -glx_reset` (none under `--skip-reset`), then the pair test again at 10 s per pair, no new round started after 300 s in total, on the links UMD finds after the reset | **FAIL** and **WARN** as `links_pair`, or when UMD discovery after the reset fails. **SKIP** when the reset failed, when UMD finds no linked pair, or when the cap left pairs not reached (listed in `not_reached`). |
| `end_fabric` | In the end stage, after the end reset (none under `--skip-reset`, or `--skip-triage` without `--stage-order`): one whole-box fabric open, CCLs, walls and close ([The end open](#the-end-open)) | **FAIL** on a non-zero exit, a FAIL line or a hang |

### GDDR
| Check | Rule | On fail |
|---|---|---|
| `dram_status` | `board_info.dram_status == True` per chip | **FAIL** |
| `enabled_gddr_full` | `ENABLED_GDDR == 0xff` per chip | **FAIL** |
| `gddr_training_per_channel` | All 256 channels (32 × 8) trained per `DDR_STATUS` | **FAIL** |
| `gddr_bist_per_channel` | All 256 channels BIST-passed per `DDR_STATUS` | **FAIL** |
| `gddr_speed` | `board_info.dram_speed` matches the rev's expected speed (`14G` on RevA/B, `16G` on RevC) | **FAIL**. **SKIP** when `board_rev` is indeterminate. |
| `gddr_info_*` (5.1+) | Store-only: per-pair GDDR temps, corr-err counts, `GDDR_UNCORR_ERRS`, `MAX_GDDR_TEMP` | never alerts — forensics only |

### ETH
| Check | Rule | On fail |
|---|---|---|
| `eth_links_up` | Per chip, every enabled internal (non-QSFP) port reports live. Expected mask = `(ETH_INTERNAL_BY_ASIC \| ETH_EXAMAX_BY_ASIC) & ENABLED_ETH`, with the topology tables indexed by *physical* `ASIC_LOCATION` (derived from the BDF, not FW telemetry). Compared against the link-up half of `ETH_LIVE_STATUS` (bits 16-31; bits 0-15 are port heartbeats, which stop while a workload owns the ports) masked to the same set. QSFP ports are `eth_status_cabling`'s. | **FAIL** if any expected port is down in a snapshot after a reset (reports OK chip count + first failing BDF and `down_ports`); **WARN** for the same in the first snapshot, read before any reset, where links a cold boot has not trained yet look dead. **WARN** if `ETH_LIVE_STATUS=0x0` on all chips despite FW ≥ 19.9. **SKIP** if the field is absent from the snapshot, or is all-zero on FW < 19.9 (the field is only populated by FW bundle ≥ 19.9, so a capability gap isn't misattributed to a real link fault). |
| `eth_speed` | (no field in current tt-smi schemas) | SKIP — pending future schema |

The `eth_link_up` gtest (test phase) is distinct from the snapshot-phase
`eth_links_up` check above: the gtest actively pushes traffic over each link,
while `eth_links_up` reads the `ETH_LIVE_STATUS` telemetry from the snapshot.

### ASIC
| Check | Rule | On fail |
|---|---|---|
| `asic_location_per_ubb` | Each UBB tray reports ASIC_LOCATION 1..8 | **FAIL** (reports `missing UBBs` / `missing ASICs` / expected BDFs) |
| `physical_vs_fw_location` | BDF low nibble matches firmware `ASIC_LOCATION` | **FAIL** |
| `harvesting_state` (JSON-only) | `HARVESTING_STATE` ∈ {0, 1} per chip | **FAIL** |

### FW
| Check | Rule | On fail |
|---|---|---|
| `fw_bundle_version_consistent` | Same `fw_bundle_version` on all 32 chips | **WARN** |
| `cm_fw_consistent` | Same `cm_fw` on all chips | **WARN** |
| `eth_fw_consistent` | Same `eth_fw` on all chips | **WARN** |
| `gddr_fw_consistent` (5.1+) | Same `gddr_fw` (M-RISC fw) on all chips | **WARN** |
| `dm_app_fw_consistent`, `dm_bl_fw_consistent` | — | always **SKIP** (DMC not applicable to Galaxy) |

### Thermal (JSON-only)
`asic_thermal_precheck` judges each chip against its own `thm_limit` (110 °C if missing): FAIL at or over it, WARN within 20 °C below it; readings outside 1–150 °C are ignored and counted, with a WARN naming the chip.

### ETH status (flash, full)

From the two `check_eth_status` reads; see [the phase section](#eth-status-phase)
for how they are taken and the thresholds. Links are named
`UBB<tray>/U<asic> ch<channel> (<port>, dev <triage chip id>)`, e.g.
`UBB2/U6 ch4 (TRACE P9, dev 13)`.

| Check | Rule | On fail |
|---|---|---|
| `eth_status_pcie_gate` | Every Tenstorrent PCI function answers in config space with memory decoding on. Read from sysfs before any chip is opened. | **FAIL**, naming the chips, and the links are not read. **WARN** when a chip's config space cannot be read, and the links are not read either. **SKIP** with no chip on PCIe. |
| `eth_status_read` | Both triage reads listed eth cores | **WARN** when triage listed none (with its last output lines) or only the first read did. **WARN** when triage's requirements are missing (nothing was read; the verdict names it a setup error, not a fault). **SKIP** when it could not start: triage absent (a setup error; the phase is WARN), or the PCIe gate stopped it. |
| `eth_status_links_down` | Every listed link not on an unused port is up and readable, and none went away between the reads | **FAIL**, naming the links |
| `eth_status_heartbeat` | No eth core's heartbeat stood still between triage's two samples (a core released to metal is fine) | **FAIL** — the core has stopped |
| `eth_status_port_state` | No port reports `Unknown`, `Invalid` or `Unsupported FW` | **WARN** |
| `eth_status_fec_uncorrected` | Uncorrected FEC codewords per link between the reads | **FAIL** ≥ 100/s, **WARN** ≥ 10/s; on one read, **WARN** ≥ 1,000,000 since the last reset |
| `eth_status_crc_errors` | CRC errors per link between the reads | **WARN** ≥ 1/s. **SKIP** on one read. |
| `eth_status_retrains` | No link retrained during the check | **FAIL** when one did; **WARN** at ≥ 3 since the last reset |
| `eth_status_err_stat` | No latched ETH_CTRL error | **WARN** |
| `eth_status_builtin_links` | All 208 built-in eth cores (board traces, cable cartridges (CC)) linked | **FAIL**, naming port and lane, and whether it is a trace or a linking board |
| `eth_status_cable_lanes` | No QSFP port with only part of its lanes linked | **FAIL** — the cable is there and part of it is dead |
| `eth_status_cable_trays_alike` | No QSFP port linked on some UBBs and not on the others | **WARN** |
| `eth_status_cabling` | Describes the QSFP ports linked on all 4 UBBs and the link counts | never alerts. The four topology checks **SKIP** when a chip is missing or the chips cannot be placed on 4 UBBs × 8 ASICs. |

### QSFP tests (every tier but flash, when the package is installed)

Derived from the ETH dump; see [the phase section](#qsfp-tests-phase) above
for how they get here. **The status column below is what the ingest assesses.**
Without `--qsfp-gating` the phase records every one of them as PASS, keeping the
finding in `details` and `data`. Checks marked
JSON-only are store-only forensics kept out of the console summary.

| Check | Rule | On fail |
|---|---|---|
| `qsfp_collect` | The collect run itself | **SKIP** on timeout, no dump, an unreadable one, or when the tier doesn't ask, the package isn't installed or the ingest module is missing — all of them mean no reading was taken. |
| `qsfp_inventory` | 4 UBBs, 32 ASICs, 14 ETH ports per ASIC. Reaches the chips over the collector's own PCI enumeration and BMC reads rather than tt-smi, so it deliberately overlaps `pcie_enum_count` — two paths agreeing is worth more than either alone, and the collector records a *reason* per absent slot. | **FAIL** on a short count or an absent slot. **WARN** on unparseable dump lines. |
| `qsfp_board_rev` | All UBBs report one `BOARD_REV`, and all 8 ASICs of each agree on `board_id`. The revision selects the internal topology table, so a bad read invalidates the partner checks below too, not just this one. | **FAIL** on mixed revisions or intra-UBB disagreement |
| `qsfp_board_rev_agrees` | The dump's revision against the snapshot phase's `detected_board_rev` — two reads of one register down independent paths | **FAIL** on disagreement. **SKIP** when either side didn't determine one. |
| `qsfp_findings` | The collector's own `FINDINGS` list (unreadable descriptor, unusable ipmitool, a cage sweep that fell over) | **WARN** — lost coverage. This is what stops `collect`'s exit code 0 reading as a clean run. |
| `qsfp_collection_failures` | No record is `READ_FAILED` / `UNREACHABLE` / `ABSENT` | **FAIL** — a part that did not answer |
| `qsfp_collection_partial` | No record is `PARTIAL` / `SKIPPED` | **WARN** — lost coverage, kept separate from the above so it doesn't read as a fault. JSON-only when clean. |
| `qsfp_link_training` | Every port that *should* have trained reports `TRAIN_STATUS == LINK_TRAIN_PASS`. Excluded: harvested tiles and `PCIE`/`UNCONNECTED`/`INVALID_LOCATION` types; ports that were not read (a failed read is not a failed link); and cage-attached ports whose cage holds no module or was not read (see below). | **FAIL**, naming the ports |
| `qsfp_link_asymmetry` | Both ends of a resolved link agree on `LINK_UP`. Reported once per link, not once per record. | **FAIL** — the asymmetry names the end at fault. JSON-only when clean. |
| `qsfp_missing_channel` | Every port with an expected partner saw one. A pair blind at both ends collapses to one row. | **FAIL**. **SKIP** when no port carries an expectation. |
| `qsfp_miscabled` | The partner the firmware found is the one expected | **FAIL** on a wrong end. **WARN** on a link nobody described, but only when a descriptor matched this host — otherwise recorded without alerting. |
| `qsfp_partner_disagreement` | A names B and B names A. Needs no expectation at all, so it holds without a descriptor. | **FAIL** — the hardware contradicting itself. JSON-only when clean. |
| `qsfp_outside_channel` | Trained links leading to hardware this dump didn't read | never alerts — one galaxy is collected, so every inter-galaxy cable lands here. JSON-only. |
| `qsfp_cage_gaps` | Cages match the expected cabling | **WARN**. **SKIP** without expected cabling, or when the sweep didn't run. |
| `qsfp_eth_counters` | Store-only: `RETRAIN_COUNT`, `CORR_CW`, `UNCORR_CW` totals plus the worst ports | never alerts — JSON-only, like `gddr_info_*` |
| `qsfp_modules` | Store-only: the transceiver inventory (vendor PN/SN, length, cage) | never alerts — JSON-only |

**An empty QSFP cage is not a dead link.** A partly populated Galaxy is a
supported configuration, and a port behind a cage with nothing plugged into it
can never train. Counting those made a healthy measured 6U — 24 of 56 cages
filled — report 256/320 ports trained, a deterministic 64-port FAIL that scales
with how little of the chassis is cabled and would have taken healthy nodes out
of service under `--qsfp-gating`. So `qsfp_link_training` judges a cage-attached
port only once its cage is known to hold a module, and the same machine now
reports `256/256 cabled and internal ports trained (64 behind an empty cage not
counted)`.

Three things keep that from becoming a blind spot. Cage attachment is decided by
`PORT_TYPE` (`CHIP_TO_QSFPDD`, `CHIP_TO_WARP400`), not by the port's cage
pointer, which is null on a dump collected with `--skip-qsfp` where the port is
just as cage-attached. The soldered links — `CHIP_TO_CHIP` and both EXAMAX
types, which train with nothing plugged in — always count, so the check keeps
its real subject. And a port behind a cage that was *not read* is set aside
separately from one behind a cage known to be empty, because "no cable here" and
"nobody looked" are different facts; both counts appear in `details` and `data`,
so what the check stopped looking at is never silent.

An all-zero `remote_info` is treated as **no answer, not an answer**: an
untrained port still carries a zero-filled one, and reading it as a partner
makes every untrained link look trained to the same imaginary far end. Measured
on `bh-glx6u-37`, 320 of 384 ports were in that state, and before the
collector's own query grew this guard it called all 208 internal links
miscabled.

## Manual runs in Snowflake

The scheduled health check uploads its CSVs itself. A manual `tt-diagnose` run can't: it runs on a
shared host that can't hold the Data team's SFTP key. `test_infrastructure/ship_manual_runs.py`
sends those instead, from wherever the key can be kept. Every few minutes it picks up finished runs
from the directory `tt-diagnose` writes to, writes their CSVs with `analyze()`, dated with the run's
own time and marked `discard=1, discard_reason=manual-run` so they stay out of the fleet dashboards,
and uploads them. Each run is sent once; a failed upload is retried. Dry runs are skipped. Its
settings (where the runs are, the SFTP server and key, where to keep its state) come from the
environment; the script's docstring lists them.

## Known issues

- **PCIe Gen1 fallback**: host-PCIe chips occasionally train down to Gen1 instead
  of the rev's expected gen. Surfaced as WARN by `pcie_gen` with `(!)` next to
  the offending chip. Real bug — investigate upstream when seen.
- **Above-spec PCIe gen on RevA/B**: bh-glx-110-d04u02 has some U6 chips training
  at Gen5 despite being RevA/B silicon (spec is Gen4). Surfaced as `(^)` in the
  `pcie_gen` listing with no status impact; flagged for visibility because the
  root cause (host BIOS, KMD, or firmware override) hasn't been confirmed.
- **DMC firmware fields N/A**: `dm_app_fw` and `dm_bl_fw` report `0.0.0.0` on Galaxy
  (DMC not used on this platform). Treated as SKIP, not a real signal.
- **`mrisc_fw` / `gddr_fw` only in tt-smi 5.1+**: 4.1.2 snapshots SKIP this check.
- **GDDR thermal + error counters only in tt-smi 5.1+**: 4.1.2 snapshots SKIP these.
- **Eth port muxing**: `ENABLED_ETH` reflects per-chip muxed enable bits; the wiring
  table in `diag/galaxy.py` (`ETH_*_BY_ASIC`) covers physical intent. Effective
  per-chip masks are the intersection.

## Sample healthy console output (5.1.1 unit, light tier, skip-reset)

```
[diag] using input snapshot: tt-smi-snapshot-5_1.json
[diag] wrote report: ./diag_report.json (overall=WARN)
  snapshot       WARN  (0.8s)
    board:  board_rev                        PASS   Rev: RevA/B (32/32 chips, board_id prefix 00000471)
    pcie:   pcie_enum_count                  PASS   32/32 chips enumerated
            pcie_lane_width                  PASS   32/32 chips at expected lane width (x8 on host ASIC_LOCATION=0x6, x1 elsewhere)
            pcie_gen                         WARN   U6 chips (expected Gen4 on RevA/B): 0000:06:00.0=Gen5(^), 0000:46:00.0=Gen1(!), 0000:86:00.0=Gen5(^), 0000:c6:00.0=Gen5(^); below: 0000:46:00.0; above-spec: 0000:06:00.0, 0000:86:00.0, 0000:c6:00.0
    gddr:   dram_status                      PASS   32/32 dram_status=True
            enabled_gddr_full                PASS   32/32 chips have ENABLED_GDDR=0xff
            gddr_training_per_channel        PASS   256/256 channels trained
            gddr_bist_per_channel            PASS   256/256 channels BIST passed
            gddr_speed                       PASS   32/32 chips at 14G (RevA/B)
            gddr_info_max_gddr_temp          PASS   MAX_GDDR_TEMP: 32 chips reporting
            ...
    eth:    eth_links_up                     SKIP   ETH_LIVE_STATUS requires FW bundle >= 19.9 (detected: 19.7.1.0) — firmware does not populate this field; cannot validate links
            eth_speed                        SKIP   no eth speed field in tt-smi snapshot schema
    asic:   asic_location_per_ubb            PASS   all UBBs complete
            physical_vs_fw_location          PASS   32/32 chips match
    fw:     fw_bundle_version_consistent     PASS   all chips: 19.7.1.0
            cm_fw_consistent                 PASS   all chips: 0.29.1.0
            eth_fw_consistent                PASS   all chips: 1.9.0
            gddr_fw_consistent               PASS   all chips: 2.13
            dm_app_fw_consistent             SKIP   not applicable to Galaxy
            dm_bl_fw_consistent              SKIP   not applicable to Galaxy
  tests          PASS  (25.2s)
    other:  eth_link_up                      PASS   filter=*TensixDeploymentEthernet*LinkUp rc=0 dur=25.2s passed=1 failed=0 skipped=0 log=./logs/eth_link_up.log
  OVERALL        WARN
```

Exit code: `1` on FAIL, `0` on PASS/WARN.

## Build prereqs

The `exabox-tools` image already carries the deployment-test binary (under
`build/`), so `run_diag_docker.sh` needs no build. On a host checkout, note it is
not in `build_metal.sh`'s default target list. Build with either:

```bash
./build_metal.sh --build-tests
# or, after configure (build_Release/ or build/, whichever your configure used):
ninja -C build_Release unit_tests_deployment
# the PCIe tests (pcie_read, pcie_write, and install's pcie_*_all) also need mem_bench:
ninja -C build_Release mem_bench
```

The `flash` tier needs no build, only triage's Python requirements, which
`./create_venv.sh` installs into `python_env/` (or, into another environment,
`uv pip install -r tools/triage/requirements.txt`). The ERISC debug dump runs on
the same requirements.

## Repo layout

```
tools/scaleout/exabox/health_check_test_suite/
├── run_diag.sh         # bash dispatcher (sets TT_METAL_HOME / PYTHONPATH / LD_LIBRARY_PATH, execs runner)
├── run_diag_docker.sh  # runs run_diag.sh inside the exabox-tools image; results land on the host
├── diag_runner.py      # CLI and the phase order. Also exposes run_diag() as a
│                       #   programmatic entry point returning (exit_code, report_dict).
├── tiers.py            # what each tier runs: resets, tests, triage, ETH status (+ summary), QSFP, sys-triage,
│                       #   ERISC debug
├── diag/               # the phases and what they share
│   ├── model.py            # Check / Phase result model
│   ├── common.py           # subprocess, console and path helpers
│   ├── galaxy.py           # BH Galaxy topology: BDF <-> UBB/ASIC, ETH wiring and UBB port map, board revs
│   ├── snapshot.py         # phase 1: tt-smi snapshot capture, BMC FRU inventory
│   ├── snapshot_checks.py  # phase 1: the checks over a snapshot
│   ├── resets.py           # phase 2: pre-test reset loop; phase 4: post-test reset
│   ├── device_tests.py     # phase 3: deployment gtests (TESTS), pytests (PYTESTS), DIDT runner (DIDT_RUNNERS)
│   ├── hsc.py              # phase 3: tray HSC input-voltage flags, read before and after the tests
│   ├── busbar.py           # the bus-bar stage: runs each step, polls the HSCs, judges the loads
│   ├── busbar_plan.py      # the bus-bar steps of each load_mode (BUSBAR_STEPS) and the galaxy/ programs' arguments
│   ├── stage_config.py     # --stage-config: the caller's JSON knobs, checked before any stage
│   ├── links.py            # phase 3: the galaxy load's links test: pair test, sweep, fabric open/close
│   ├── retest.py           # phase 3b: test -> reset -> snapshot -> test for Tier.retest, a round per extra boot
│   ├── aer.py              # phase 10: PCIe AER errors over the run (pcie_aer_delta)
│   ├── external.py         # ingesting checks written by external tools
│   ├── triage.py           # phase 5: kmd_triage tools (TRIAGE_TOOLS)
│   ├── eth_status.py       # phase 6: ETH status read: PCIe gate, two tt-triage reads, and the
│   │                       #   judgement of them (pure functions, tested at a desk)
│   ├── eth_summary.py      # the flash tier's end-of-run ETH link summary, rendered from the report
│   ├── qsfp.py             # phase 7: QSFP tests, collection
│   ├── qsfp_ingest.py      # phase 7: cluster-debug JSONL dump -> checks. No hardware in it: a stored
│   │                       #   dump is all it needs, so it is tested at a desk. Runnable standalone.
│   ├── sys_triage.py       # phase 8: sys-triage bundle
│   ├── erisc_debug.py      # phase 9: ERISC debug dump; the dump itself runs as `python -m diag.erisc_debug`
│   ├── telemetry_record.py # the run's tt-telemetry recording: /metrics pollers, markers, checks
│   ├── telemetry_prom.py   # Prometheus text -> what changed between two polls
│   ├── telemetry_lease.py  # the collection-rate lease held for the run
│   └── telemetry_files.py  # a recording -> CSVs and summaries, run as `python -m diag.telemetry_files`
├── galaxy/             # the device programs the galaxy load runs (see below)
├── HEALTH_CHECK.md     # this file
└── test_infrastructure/  # scheduled/CI harness around the diag suite
    ├── run_health_check.py              # entrypoint: run diag as a subprocess, then JIRA + CSV + SFTP
    ├── analyze_health_check_results.py  # diag_report.json -> runs/checks CSVs (Superset)
    ├── ship_manual_runs.py              # sends manual tt-diagnose runs to Snowflake, discarded (see below)
    ├── requirements.txt                 # runtime deps (requests, paramiko, prometheus_client)
    └── utils/                           # supporting modules
        ├── diag_execution.py            # invoke diag_runner.py as a subprocess (timeout/kill aware)
        ├── system_info.py               # tt-smi / kmd / fw version discovery
        ├── telemetry.py                 # tt-telemetry (Prometheus) collection + formatting
        ├── report.py                    # post-reset normalization + actionable-failure verdict
        ├── jira_client.py               # JIRA ticket create / update / close / attach
        ├── grafana.py                   # per-node tt-telemetry dashboard link for tickets
        ├── node_recovery.py             # Slurm reboot-and-requeue self-heal
        ├── sftp_upload.py               # CSV upload to the Data-team SFTP endpoint
        ├── secrets_loader.py            # JIRA / SFTP credential-file parsing
        └── health_check_models.py       # Pydantic schema for the CSV output
```

The unit tests for the parsers and the harness live outside this directory, in
`tools/scaleout/exabox/tests/` (e.g. `test_diag_runner_parsers.py`, `test_diag_tiers.py`,
`test_diag_eth_status.py`, `test_diag_erisc_debug.py`, `test_diag_telemetry_record.py`).

The `test_infrastructure/` harness previously lived in the `exabox-infra` repo and
spun up a nested Docker container to run the diag suite. Now that the harness ships
in the same image as the diag suite, `run_health_check.py` invokes `diag_runner.py`
directly as a subprocess (see `diag_execution.py`) instead of via docker-in-docker.

The triage tools are a sibling directory,
[`tools/scaleout/kmd_triage/`](../../kmd_triage/README.md), next to the other
compiled scaleout tools rather than under the health check, because the binary
is a CMake target and the tools are useful on their own when triaging a unit by
hand.

## Galaxy device programs

`galaxy/` holds the single-galaxy device programs the suite itself runs: the links stage's
pair all-gather (`fabric_repro.py`, with its data pattern `link_pattern.py` and stop flag
`stop_signal.py`), the end open's per-core NOC walk (`noc_walk.py` over `noc_a2a.py`), the
firmware reads (`fw_reads.py`) and the galaxy load's core checks (`l1_read.py` and
`math_same.py` with their kernels, over `mesh_check.py`).
Each runs as a script from `galaxy/` or imports by its flat name
with `galaxy/` on `sys.path`; imports stay inside `galaxy/`, the standard library and the
device stack, except `noc_walk.py`, which takes `parse_bdf_physical` from `diag/galaxy.py`. A
caller's own load programs live in its `galaxy_dir` (stage config) and run as `part` steps of
the galaxy load.
