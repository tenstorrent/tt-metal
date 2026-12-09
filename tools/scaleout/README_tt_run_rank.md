# tt-run-rank

`tt-run-rank` is the wrapper each MPI rank runs in. When one rank fails, every other rank gets one SIGTERM, closes its
devices and exits; the job returns the failing rank's own code and names it. It ships with the tt-metal build
(`build/tools/scaleout/tt-run-rank`) and needs no configuration. Your program does not change.

`tt-run` adds it to every rank for you. Use it directly only when you launch with `mpirun` yourself.

## Internal C++ interface

See the [C++ rank control interface](tt_run/README.md) for checkpoint types and the wrapper/guard report format.

## Quick start

Put `tt-run-rank --` in front of the program, and add `--mca mpi_ft_enable 1` to the mpirun line:

```bash
# before
mpirun -np 4 python run.py
# after
mpirun --mca mpi_ft_enable 1 -np 4 tt-run-rank -- python run.py
```

Without `mpi_ft_enable`, Open MPI aborts the surviving ranks on a dead peer's socket before the SIGTERM reaches them.

## Usage

| Launch | What to change |
|---|---|
| `tt-run ...` | Nothing: every rank already runs in the wrapper. tt-run is the only launch where Ctrl-C is graceful too. |
| `mpirun ...` (scripts, plm_k8s, the MPI Operator) | `--mca mpi_ft_enable 1` on the mpirun line and `tt-run-rank --` before the program. The image that runs the ranks carries the binary. |
| Kubernetes pods, Slurm `srun --mpi=pmix` | No wrapper: the launcher already sends SIGTERM with a grace. Set `OMPI_MCA_mpi_ft_enable=1` in the rank environment and a termination grace above 0. |

More launch lines:

```bash
# a pytest rank: pytest's exit code becomes the rank's
mpirun --mca mpi_ft_enable 1 ... tt-run-rank -- pytest tests/...

# a C++ rank
mpirun --host "$HOSTS" --mca mpi_ft_enable 1 ... ./build/tools/scaleout/tt-run-rank -- ./build/tools/scaleout/run_cluster_validation ...

# a rank that may take long to close: force it after 300 s instead of 120 s
mpirun --mca mpi_ft_enable 1 ... tt-run-rank --stop-grace 300 -- python run.py

# keep the job running when a rank fails; the others are told which rank (see --on-peer-exit)
mpirun --mca mpi_ft_enable 1 --mca mpi_ft_detector true --mca mpi_ft_detector_period 0.2 \
       --mca mpi_ft_detector_timeout 1 ... tt-run-rank --on-peer-exit notify -- python run.py
```

tt-run starts one `tt-run-guard` on the launch host and one `tt-run-rank` per rank.
For shutdown, pass `--stop-grace <seconds>` to tt-run or either native tool. The default is 120 seconds.
An explicit argument takes precedence. tt-run and a directly launched tt-run-rank also accept
`TT_RUN_STOP_GRACE_S` as a fallback. tt-run passes the full interval to the guard and a shorter interval
to the rank wrappers so they can report a stuck rank before the whole job is forced down.

## Behaviour

Once its program runs, the wrapper prints two lines, which tt-run reads:

```
[rank 1] up (on host1, pid 41212)
[rank 1] mpi: Open MPI v5.0.7rc2, PMIx OpenPMIx 5.0.5 (on host1)
```

tt-run relays program startup and MPI initialization checkpoints to the guard. One `--launch-timeout` budget
(120 seconds by default, `0` disables it) begins at launch and covers both starting every rank program and
finishing any MPI initialization reported as pending by the workload. If startup exceeds that budget, the guard reports the
affected ranks and tt-run stops the job with exit code 242. The job can keep running after startup completes.
A workload that calls MPI without reporting entry into initialization is covered only through program startup.

The second line names the host's own libmpi and PMIx. When `TT_RUN_LAUNCH_MPI` (the launch host's Open
MPI version, set by tt-run) differs from the wrapper's version, a third line warns that the mixed install is
unsupported. The job goes on. A failed exec produces a rank failure with exit code 127, such as
`cannot run PROGRAM: No such file or directory`.

When a rank fails, its wrapper prints one line, which tt-run reads:

```
[rank 1] was killed by signal 9 (SIGKILL) (on host1, pid 41212); stopping the job (exit 137)
```

Then every other rank gets SIGTERM, closes and exits (with whatever code it exits on SIGTERM, 143 by default); the job
returns 137. The host in every line is the kernel's hostname, or `RUNNER_NAME` when that is a generic container name
(`localhost`, `mpirun-host`), so a CI annotation names the runner. Under GitHub Actions tt-run also prints its verdict
as a workflow annotation (`::error title=tt-run: job failed (rank failure, rank 1 on host1)::...`, a `::warning` for
a stop or a mixed MPI install), so the failing rank, its host and the cause show on the run's summary page.

- **A failure** is a rank that dies (a signal: 128 + the signal), exits non-zero without a stop having reached it, or
  writes `failed <code> <reason>` to `TT_RUN_RANK_FD` (reported at once, before the rank has closed).
- **A stopped rank** is one that a stop (SIGTERM, SIGINT, SIGHUP) reached first: whatever its code, it is not a failure.
  The other ranks of a failed job exit 143.
- **The exit code** of the job is the failing rank's. A clean run returns 0.
- **No rank is killed mid-close**: the wrappers of the failed and the stopped ranks hold their exits until every rank
  has ended (up to the stop grace + 10 s), so the launcher's own kill finds nothing left to kill. This needs the PMIx
  tool connection; without it the launcher ends the job its own way.
- **A rank that never closes** is killed by its wrapper `--stop-grace` seconds after
  the stop or after it reported its own failure (exit 137, with a line saying the devices may need `tt-smi -r`).
- **A core dump** of a crashing rank is cut short after 10 s, at once when the job is already stopping.
- **A rank never outlives its daemon**: if the daemon that started it dies, the rank gets SIGTERM, then SIGKILL the
  stop grace later.
- **Ctrl-C at mpirun** is still prterun's kill (SIGTERM, then SIGKILL 250 ms later). Only tt-run makes it graceful.
- **Every rank checks its host, and every rank's result, before any program starts**: the wrapper runs the [host checks](src/tt_run_rank_checks.cpp)
  that apply to the job (today RoCE: with the UCX PML and an RDMA transport in `UCX_TLS`, as tt-run
  `--transport roce` sets them, an ACTIVE RDMA port with its own verbs device in `/dev/infiniband`, UCX, and the UCX PML
  in the Open MPI the rank loads, which may differ from the launcher's). It sends
  its result to every rank over PMIx and waits for theirs (up to 60 s); if any rank failed, no rank starts its program
  and the job exits 1. The failed rank prints `[rank R] E101 ROCE_NO_RDMA_PORT: <message> [<detail>] (on HOST, pid P);
  stopping the job (exit 1)`, and the lowest healthy rank one line naming every failed rank. A rank never heard is
  reported as E601, and so is a rank without a PMIx connection in a job of several ranks: it cannot take part, so it
  does not start.
- **Report codes**: [the private report definitions](tt_run/mpi_rank_report.hpp) define the
  shared C++ report structure and codes. The hundreds digit identifies the category (1 RoCE, 2 TCP, 3 system,
  4 dependency, 5 program, 6 launch, 7 checkpoint). The guard writes reports as JSON lines for tt-run.
- **A UCX rank gets its locked-memory limit**: with `UCX_TLS` set (tt-run `--transport roce`), the rank's soft
  `RLIMIT_MEMLOCK` is raised to the hard one, since RDMA buffers are registered in locked memory and Slurm hands ranks
  the submitting shell's soft limit (often 8 MB).
- **One more process per rank**: the rank is the wrapper's child. Tools that find a rank by its parent pid see the
  wrapper first.

## Options

```
tt-run-rank [--stop-grace <s>] [--on-peer-exit stop|notify] -- <program> [args...]
tt-run-guard <launcher pid> [<signal tool>] [--drain-fd <fd>] [--stop-grace <s>]
              [--expected-ranks <count> [--launch-timeout <s>]]
tt-run-guard --uri <prterun PMIx server URI> --signal <N>
```

| Option | Default | Meaning |
|---|---|---|
| `--stop-grace <s>` | 120 | How long the rank has to exit after a stop reached it before the wrapper kills it (137). tt-run passes `max(grace - 2, grace / 2)` of its resolved stop grace, so the wrapper forces first. |
| `--on-peer-exit stop` | yes | When another rank fails, write `exit <rank> <code> <signal> <reason>` to `TT_RUN_RANK_EVENTS_FD`, then send this rank SIGTERM: the job stops. |
| `--on-peer-exit notify` | | The same line, then SIGUSR1 and no SIGTERM: the job goes on and the rank decides. A program with no SIGUSR1 handler (it would die of it) gets the SIGTERM instead. MPI calls on the dead rank fail only with ULFM's heartbeat detector on (the `mpi_ft_detector` options above; tt-run adds them). A collective that included the dead rank returns an error, not data: recover with `MPIX_Comm_revoke` / `MPIX_Comm_shrink`. The failure line ends "the job goes on (exit N)" and the job still returns N. |
| `--launch-timeout <s>` | 120 | Startup deadline when the guard is given `--expected-ranks`. Set to `0` to disable it. |
| `tt-run-guard <launcher pid>` | | Started by tt-run next to the launcher: stops the job gracefully if tt-run itself is killed. |
| `--uri ... --signal N` | | Send signal N to every rank of a running prterun job through PRRTE job control (tt-run's stop). Exit 0 on success, 1 on a PMIx error, 2 on bad arguments, 3 without PMIx. |

The wrapper writes a peer's exit record before choosing a signal. In notify mode, a workload with a SIGUSR1 handler can read the record from its event pipe. The wrapper falls back to SIGTERM if it cannot deliver the notification. [C++ interface](tt_run/README.md)

| Variable | Set by | Meaning |
|---|---|---|
| `TT_RUN_RANK_FD` | the wrapper, for the rank | One versioned JSON report per line. Checkpoints carry a code and state. Application checkpoints may also carry a numeric `checkpoint_id`. The optional detail is for display. The wrapper supplies rank and host. It publishes application milestones to the guard over PMIx when available. The original `failed <code> <reason>` form is also supported. |
| `TT_RUN_RANK_EVENTS_FD` | the wrapper, for the rank | Read `exit <rank> <code> <signal> <reason>` lines here when another rank failed. |

The wrapper talks to its PMIx server as a tool (one connection per rank). Without PMIx in the build, or when it cannot
connect, it still forwards signals and names a failed rank, but the launcher ends the job its own way.
