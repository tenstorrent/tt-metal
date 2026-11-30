# Exabox: build on a build node or the reserved node, run on the reserved node

Helper scripts for working from the Slurm login node. Every script works on the checkout it lives in (so several
checkouts can sit side by side under `/data/$USER`), and logs, ccache and temp files go to `/data/$USER`.

| Script | Purpose |
|---|---|
| xrun build\|test\|run | one entry point: decides where to run on every call (below) |
| build-metal [--venv] [branch] | sbatch the build of this checkout to a cpu_only node (fetch, checkout, submodules, build_metal.sh); `--venv` also queues python_env creation after it |
| build-wait <jobid> | block until the build job ends; exit 0 only if BUILD_DONE |
| build-on-node [build_metal.sh args] | build this checkout ON your reserved device node (build-here as a Slurm step); blocks, exit 0 = BUILD_OK |
| build-here [build_metal.sh args] | build this checkout on the machine you are on (a device node or a build node, not the login node), create python_env if missing, check `import ttnn` |
| on-node "<cmd>" | run a command as a Slurm step inside your reservation job (srun --jobid --overlap), in this checkout with its python_env |
| build_tt_metal.sbatch | the build-node job (gcc-12 toolchain, ccache, /tmp free-space guard) |
| create_venv.sbatch | create python_env on a build node with HOME on /data |

You are on the Slurm login node (`slurm-login-01`). It is shared and has NO Tenstorrent devices.

## One entry point: xrun

`scripts/exabox/xrun build|test|run` decides where to run on every call:

| Where you are | `xrun build [args]` | `xrun test <args>` / `xrun run "<cmd>"` |
|---|---|---|
| Exabox login node (slurm-login-0[1-3], sbatch present) | sbatch to a build node, waits for it; with `--on-node`: on the reserved node | Slurm step on the reserved node (on-node) |
| Anywhere else (IRD container, dev box, device node) | `./build_metal.sh <args>` | `scripts/run_safe_pytest.sh <args>` / the command |

Overrides: `XRUN_MODE=exabox|local`, `XRUN_DRY_RUN=1`, `XRUN_BUILD_ON=build-node|node`, `NODE_JOB=<jobid>`,
`NODE_NAME=<reservation job name>`. Agents should call `xrun` instead of `./build_metal.sh` and
`scripts/run_safe_pytest.sh`; the same call then works on both kinds of machine.

## Which reservation

`on-node` (and so `xrun test/run` and `build-on-node`) uses `NODE_JOB` if set; else the running job named
`NODE_NAME` (then each name in `NODE_FALLBACKS`); else your one running job. With several running and none
chosen, it lists them and stops. If `NODE_JOB` has ended and `NODE_NAME` is set, it waits up to 15 min for a
running job with that name (a reservation followed by a queued one on the same node).

## Building (host C++ only)
- Never run `./build_metal.sh`, `cmake` or `ninja` on the login node.
- On a build node: `scripts/exabox/build-metal [--venv] [branch]` (prints a job id), then wait for it in the
  background with `scripts/exabox/build-wait <jobid>` (exit 0 = built, BUILD_OK). Logs:
  `/data/$USER/logs/ttmetal-build-<jobid>.out`. A build can take up to 1 hour.
- On the reserved node: `scripts/exabox/xrun build --on-node` (or `build-on-node`). It also creates python_env if
  missing and checks `import ttnn`. Log: `/data/$USER/logs/build-node-<checkout>-<time>.log`.
- Directly on a device node or build node (e.g. inside an interactive allocation): `scripts/exabox/build-here`.
- Kernel `.cpp` changes under `kernels/` need NO build (compiled at runtime); do not submit builds for them.

## Running tests / anything that touches a device
- Run it ONLY on the reserved node, as a Slurm step: `scripts/exabox/on-node "<command>"`, e.g.
  `NODE_NAME=lb-a08u32-$USER scripts/exabox/on-node "scripts/run_safe_pytest.sh --dev tests/ttnn/unit_tests/operations/<op>/"`
  (runs in this checkout, with TT_METAL_HOME and PYTHONPATH set and python_env active; adds `--no-precompile`).
- Never run `pytest`, `run_safe_pytest.sh`, `tt-smi` or `tt-probe.sh` directly on the login node.
- Never ssh to the reserved node (every login leaves a Slurm watcher thread). Never `tt-smi -r`.
- If `on-node` says there is no running reservation, stop and tell the user; do not reserve nodes yourself.

## Limits
- 512 processes/threads per node by default: on-node raises the soft limit to the hard one (a cold firmware JIT
  build otherwise fails with "Cannot fork"); still keep few test-running agents at once.
- Python env: `<checkout>/python_env` (HOME for venv creation is `/data/$USER/buildhome`).
