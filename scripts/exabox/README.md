# Slurm cluster: build and run on the reserved node

Helper scripts for working on tt-metal from a Slurm login node that has no Tenstorrent devices. Nothing
here names a user or a machine: per-user paths come from `env.sh` (default `/data/$USER`) and every
setting can be overridden from the environment.

**Opt in once per user on the cluster:** `mkdir -p ~/.config/xrun && touch ~/.config/xrun/cluster` (or export
`XRUN_CLUSTER=1`). Without it every machine counts as a regular one, so a device-less machine that merely has the
Slurm client installed never routes its builds and tests anywhere.

| Script | Purpose |
|---|---|
| `xrun build\|test\|run\|mode` | one entry point; decides on every call where the work runs |
| `build-metal [branch]` | sbatch the tt-metal build to a build node (`XRUN_BUILDER=buildnode`; with a branch, plain sbatch fetches and checks it out first) |
| `build-wait <jobid>` | block until a build-node job ends; exit 0 only if its log says the build finished |
| `on-node "<cmd>"` | run one command string in the repo as a Slurm step inside your reservation job (`srun --jobid --overlap`), under the checkout lock |
| `build_tt_metal.sbatch` | the plain-sbatch build job (gcc-12 toolchain by default, ccache, `/tmp` free-space guard), used when `tt-sbatch` is not installed or `XRUN_BUILDER=sbatch` |
| `create_venv.sbatch` | create `python_env` on a build node with `HOME` on the shared filesystem |
| `env.sh` | the settings below, plus the eval DB and run dir on the shared filesystem; used only on the login node |

## Settings (`env.sh`)

| Variable | Default | Meaning |
|---|---|---|
| `XRUN_DATA` | `/data/$USER` | per-user dir on the shared filesystem: `logs/`, `tmp/`, `.ccache/`, `evaldb/`, `evalruns/`, `buildhome/` |
| `XRUN_REPO` | the checkout these scripts live in (always; `XRUN_REPO_OVERRIDE=<path>` picks another) | repo to build and run in; must be on the shared filesystem. An inherited value is ignored, so an eval clone builds and tests itself |
| `EVAL_CLONE_REFERENCE` | the git directory of the repository this checkout belongs to | a run's clone borrows its objects (`git clone --reference`, one branch + `origin/main`; submodules too), so a slow GitHub link only carries refs; empty = network only |
| `NODE_JOB` | found by `on-node` | the reservation job to run steps in |
| `XRUN_RESERVATION_NAME` | unset | find the reservation by job name instead (when you hold several jobs); also used when `NODE_JOB` has ended (without it, an ended `NODE_JOB` is an error) |
| `XRUN_RESERVATION_WAIT` | 900 | seconds `on-node` waits for a queued follow-on job named `XRUN_RESERVATION_NAME` to start |
| `XRUN_BUILDER` | `node` | where `xrun build` builds: `node` (the reserved node), `buildnode` (a build node, `tt-sbatch` if installed), `sbatch` (plain `build_tt_metal.sbatch` on a build node) |
| `XRUN_NODE_JOBS` | 24 | parallel build jobs on the reserved node |
| `XRUN_BUILD_PARTITION` | `cpu_only` | partition for build-node builds |
| `XRUN_BUILD_EXCLUDE` | empty | build nodes to avoid, comma-separated (e.g. ones with a full `/tmp`) |
| `XRUN_TOOLCHAIN` | `cmake/x86_64-linux-gcc-12-toolchain.cmake` | toolchain file for reserved-node builds and `build_tt_metal.sbatch` |
| `XRUN_PRECOMPILE_WORKERS` | `16` | precompile compile workers on the reserved node (exported as `PRECOMPILE_WORKERS`); not nproc, the node's per-user process limit (`ulimit -u` 512) counts every thread of yours there |
| `XRUN_PRECOMPILE` | `1` | `0` runs tests on the reserved node without precompile |
| `XRUN_REPO_LOCK` | `shared` | `on-node`'s checkout lock: `shared` (tests, commands), `exclusive` (set by `xrun build`), `none` |
| `XRUN_CWD` | `$XRUN_REPO` | directory `on-node` runs the command in |

Without `NODE_JOB` or `XRUN_RESERVATION_NAME`, `on-node` uses your only running job outside the build
partition, and stops with a message if there are none or several.

## One entry point: xrun

`scripts/exabox/xrun build|test|run` decides where to run on every call (`xrun mode` prints the decision):

| Where you are | `xrun build [args]` | `xrun test <args>` / `xrun run "<cmd>"` |
|---|---|---|
| Slurm login node: opted in (above), `sbatch` present, no `/dev/tenstorrent`, not inside a Slurm job | Slurm step on your reserved node (`on-node`) | Slurm step in your reservation (`on-node`) |
| Anywhere else (IRD container, dev box, device node, inside a job) | `./build_metal.sh <args>` | `scripts/run_safe_pytest.sh <args>` / the command, with nothing from `env.sh` |

`xrun run "<cmd>"` runs the command on the node in the directory you called from (so its relative paths mean the
same), or in the checkout if the node cannot see that directory. `run_safe_pytest.sh`, `tt-probe.sh` and
`eval_test_runner.sh` work from the checkout root on every machine: give them paths relative to the checkout.

Overrides: `XRUN_MODE=login|local`, `XRUN_DRY_RUN=1`, `XRUN_BYPASS=1` (skip the guards below). `build_metal.sh`,
`scripts/run_safe_pytest.sh`, `scripts/tt-probe.sh` and the eval harness's `eval/eval_test_runner.sh` carry a guard
that calls `xrun` when `xrun mode` says `login`, so the usual commands also work from the login node.

## Building (host C++ only)
- Never run `./build_metal.sh`, `cmake` or `ninja` on the login node.
- `scripts/exabox/xrun build` (or plain `./build_metal.sh`) builds on the reserved device node as a Slurm step
  (`on-node`), with the gcc toolchain (`XRUN_TOOLCHAIN`; the node's clang has no matching `ld.lld`) and
  `XRUN_NODE_JOBS` (default 24) jobs, kept low because the node's per-user process limit also covers the tests there,
  and node-local caches (`/tmp/$USER/{ccache,cpmcache,tmp}`, `XRUN_NODE_LOCAL`): CMake's dependency fetch into a
  checkout on the shared filesystem took over 50 minutes. It takes the checkout lock exclusively: it waits for running tests of the same
  checkout, and they wait for it. `xrun build --no-wait` runs it in the background with a log in `$XRUN_LOGS`.
  After a successful build, `xrun mirror-cpm` copies the CPM package versions the login node lacks to the same
  `/tmp/$USER/cpmcache` path there: the compile database names that path, and login-node tools that read it (the
  native-migrate clang-tidy gate) fail with `fmt/core.h` not found without it. Run it by hand after a manual node build.
- `XRUN_BUILDER=buildnode` sends the build to a build node instead: `xrun build` (waits), or
  `scripts/exabox/build-metal` (prints a job id) and then `scripts/exabox/build-wait <jobid>` in the background
  (exit 0 = built, `BUILD_OK`).
  - With `tt-sbatch` installed, the build is `tt-sbatch build` of the tree as it is (CI build image, synced back to
    `$XRUN_REPO`; build-wait then copies the fresh `_ttnn.so` into `ttnn/ttnn/`). Log: `$TT_SBATCH_JOBDIR/logs/<jobid>.log`
    (default `/data/$USER/jobs`). A build node with a full `/tmp` fails it in seconds: add it to `XRUN_BUILD_EXCLUDE`.
  - Without it (or with `XRUN_BUILDER=sbatch`), `build_tt_metal.sbatch` updates submodules and builds `$XRUN_REPO` in
    place as it is; log `$XRUN_DATA/logs/ttmetal-build-<jobid>.out`. Only `build-metal <branch>` fetches, checks out
    and fast-forwards that branch first.
- A build can take up to 1 hour.
- Kernel `.cpp` changes under `kernels/` need NO build (compiled at runtime); do not submit builds for them.

## Running tests / anything that touches a device
- Run it ONLY on the reserved node, as a Slurm step: `scripts/exabox/on-node "<command>"`, e.g.
  `scripts/exabox/on-node "scripts/run_safe_pytest.sh --dev tests/ttnn/unit_tests/operations/<op>/"`
  (runs in `$XRUN_REPO` through the reservation job).
- Never run `pytest`, `run_safe_pytest.sh`, `tt-smi` or `tt-probe.sh` directly on the login node.
- Never ssh to the reserved node (every login leaves a Slurm watcher thread). Never `tt-smi -r`.
- Splitting one box between jobs with `TT_VISIBLE_DEVICES`: `run_safe_pytest.sh`, `tt-probe.sh` and
  `eval_test_runner.sh` lock each chip, so overlapping chip sets wait for each other, and hold the whole-box lock
  shared, so a run without `TT_VISIBLE_DEVICES` (and its reset) waits for every split run (`scripts/tt-device-lock.sh`).
- If `on-node` says there is no running reservation, stop and tell the user; do not reserve nodes yourself.

## Limits
- 512 processes/threads per node: keep few test-running agents at once.
- Python env: `$XRUN_REPO/python_env`, built on a build node with `create_venv.sbatch` (`HOME` is `$XRUN_DATA/buildhome`).
