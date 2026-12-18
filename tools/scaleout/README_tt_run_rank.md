# tt-run-rank

`tt-run-rank` supervises one MPI workload. When a rank fails, its wrapper publishes the rank and exit status to its peers.
A surviving workload can handle the peer exit and keep running. If a wrapper cannot notify its workload or the workload
requests shutdown, the wrappers stop the job with SIGTERM. The job returns the original failure code even when the
survivors recover. The wrapper ships at `build/tools/scaleout/tt-run-rank`.

`tt-run` adds it to every rank for you. Use it directly only when you launch with `mpirun` yourself.

On Linux the wrapper is a child subreaper. The running workload manages its own workers.
After the workload exits, the wrapper sends SIGTERM to orphaned workers on that host, escalates
to SIGKILL after two seconds, and reaps them. The reported status comes from the workload.
With bare `mpirun` and no wrapper, application workers remain the application's responsibility.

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

Without `mpi_ft_enable`, Open MPI aborts the surviving ranks on a dead peer's socket before their workload can handle the peer exit.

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

# a rank whose output a shell tags: put tt-run-rank first and let bash exec the program, so the launcher's
# signals reach the wrapper (the exabox scripts do this)
mpirun --mca mpi_ft_enable 1 ... tt-run-rank -- bash -c 'exec ./app > >(sed "s/^/[$(hostname)] /") 2>&1'

# a rank in a container (tools/scaleout/exabox/mpi-docker): the wrapper runs inside it, from the image
./tools/scaleout/exabox/mpi-docker --host host1,host2 --mca mpi_ft_enable 1 \
    ./build/tools/scaleout/tt-run-rank -- ./build/tools/scaleout/run_cluster_validation

# use ULFM to recover after a peer exits, including when its wrapper is still running
mpirun --mca mpi_ft_enable 1 --mca mpi_ft_detector true --mca mpi_ft_detector_period 0.2 \
       --mca mpi_ft_detector_timeout 1 ... tt-run-rank -- python run.py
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

tt-run relays program startup checkpoints to the guard. The `--launch-timeout` budget (120 seconds by default,
`0` disables it) begins at launch. If a rank program has yet to start when the deadline expires, the guard reports
the missing ranks and tt-run stops the job with exit code 242. The job can keep running after startup completes.

The second line names the host's own libmpi and PMIx. When `TT_RUN_LAUNCH_MPI` (the launch host's Open
MPI version, set by tt-run) differs from the wrapper's version, a third line warns that the mixed install is
unsupported. The job goes on. A failed exec produces a rank failure with exit code 127, such as
`cannot run PROGRAM: No such file or directory`.

When a rank fails, its wrapper prints one line, which tt-run reads:

```
[rank 1] was killed by signal 9 (SIGKILL) (on host1, pid 41212); the job goes on (exit 137)
```

The wrapper has notified the surviving ranks. Whether they recover or request shutdown, the job returns 137.
The host in every line is the kernel's hostname, or `RUNNER_NAME` when that is a generic container name
(`localhost`, `mpirun-host`), so a CI annotation names the runner. Under GitHub Actions tt-run also prints its verdict
as a workflow annotation (`::error title=tt-run: job failed (rank failure, rank 1 on host1)::...`, a `::warning` for
a stop or a mixed MPI install), so the failing rank, its host and the cause show on the run's summary page.

- **A failure** is a rank that dies (a signal: 128 + the signal), exits non-zero without a stop having reached it, or
  writes `failed <code> <reason>` to `TT_RUN_RANK_FD` (reported at once, before the rank has closed).
- **A stopped rank** is one that a stop (SIGTERM, SIGINT, SIGHUP) reached first: whatever its code, it is not a failure.
  A workload with the default SIGTERM disposition exits 143.
- **The exit code** of the job is the failing rank's. A clean run returns 0.
- **Wrapper lifetime.** After publishing a failure, the wrapper waits for surviving workloads so that they can finish or
  recover before the launcher observes its nonzero exit. During shutdown it waits up to the stop grace plus 10 seconds.
- **A rank that never closes** is killed by its wrapper `--stop-grace` seconds after
  the stop or after it reported its own failure (exit 137, with a line saying the devices may need `tt-smi -r`).
- **A core dump** of a crashing rank is cut short after 10 s, at once when the job is already stopping.
- **A rank never outlives its daemon**: if the daemon that started it dies, the rank gets SIGTERM, then SIGKILL the
  stop grace later. In a container, where the wrapper's parent is the container's init, the daemon is the one in
  `PMIX_SERVER_TMPDIR`, and its loss is seen as the PMIx connection dropping.
- **Ctrl-C at mpirun** is still prterun's kill (SIGTERM, then SIGKILL 250 ms later). Only tt-run makes it graceful.
- **Every rank checks its host, and every rank's result, before any program starts**: the wrapper runs the [host checks](tt_run/rank_host_checks.cpp)
  that apply to the job (today RoCE: with the UCT BTL on the line, or the UCX PML and an RDMA transport in `UCX_TLS`,
  as tt-run `--transport roce` sets them, an ACTIVE RDMA port with its own verbs device in `/dev/infiniband`, UCX, the
  UCT BTL or UCX PML in the Open MPI the rank loads, which may differ from the launcher's, and a hard locked-memory
  limit of at least 64 MiB, since RDMA buffers are registered in locked memory and an 8 MB default fails the first
  registration). The wrapper forks before connecting to PMIx.
  While the child waits on a pipe, the parent sends its result to every rank over PMIx and waits for theirs (up to 60 s); if any rank failed, no rank starts its program
  and the job exits 1. The failed rank prints `[rank R] E101 ROCE_NO_RDMA_PORT: <message> [<detail>] (on HOST, pid P);
  stopping the job (exit 1)`, and the lowest healthy rank one line naming every failed rank. A rank never heard is
  reported as E601, and so is a rank without a PMIx connection in a job of several ranks: it cannot take part, so it
  does not start. Only a successful preflight releases the child to execute the workload.
- **Report codes**: [the private report definitions](tt_run/mpi_rank_report.hpp) define the
  shared C++ report structure and codes. The hundreds digit identifies the category (1 RoCE, 2 TCP, 3 system,
  4 dependency, 5 program, 6 launch, 7 checkpoint). The guard writes reports as JSON lines for tt-run.
- **A RoCE rank gets its locked-memory limit and its RDMA device**: the rank's soft `RLIMIT_MEMLOCK` is raised to the
  hard one, since RDMA buffers are registered in locked memory and Slurm hands ranks the submitting shell's soft limit
  (often 8 MB); a hard limit below 64 MiB (a container without `CAP_SYS_RESOURCE` cannot raise it) is reported as E104
  `ROCE_MEMLOCK` by the host checks instead. With the UCT BTL on the line, the wrapper names the ACTIVE RDMA device its
  host check found as the BTL's memory domain (`OMPI_MCA_btl_uct_memory_domains`), unless the line or the environment
  already set one, since the device names differ between hosts.
- **One more process per rank**: the rank is the wrapper's child. Tools that find a rank by its parent pid see the
  wrapper first.

## Options

```
tt-run-rank [--stop-grace <s>] -- <program> [args...]
tt-run-guard <launcher pid> [<signal tool>] [--drain-fd <fd>] [--stop-grace <s>]
              [--expected-ranks <count> [--launch-timeout <s>]]
tt-run-guard --uri <prterun PMIx server URI> --signal <N>
```

| Option | Default | Meaning |
|---|---|---|
| `--stop-grace <s>` | 120 | How long the rank has to exit after a stop reached it before the wrapper kills it (137). tt-run passes `max(grace - 2, grace / 2)` of its resolved stop grace, so the wrapper forces first. |
| `--launch-timeout <s>` | 120 | Startup deadline when the guard is given `--expected-ranks`. Set to `0` to disable it. |
| `tt-run-guard <launcher pid>` | | Started by tt-run next to the launcher: stops the job gracefully if tt-run itself is killed. |
| `--uri ... --signal N` | | Send signal N to every rank of a running prterun job through PRRTE job control (tt-run's stop). Exit 0 on success, 1 on a PMIx error, 2 on bad arguments, 3 without PMIx. |

### Peer failure and job cancellation

| Event | What each wrapper does |
|---|---|
| A wrapper cannot start its workload | Report the failing executable, stop the incomplete launch, and return 127. |
| A peer fails | Write `exit <rank> <code> <signal> <reason>` to the workload event pipe, then send SIGUSR1 to a workload with a handler. The workload can read the record and recover. A failed write or missing handler requests job-wide STOP. |
| A workload abandons recovery | Accept a `JOB_STOP_REQUESTED` (503) report on its workload report pipe and request SIGTERM for all ranks. The original peer failure remains the job's exit status. |
| Ctrl-C or SIGTERM at tt-run | Send SIGTERM to all ranks and enforce the stop grace regardless of any recovery in progress. |

The event pipe carries the failed rank and reason. A signal alone carries neither. Workloads using ULFM can revoke
and shrink an affected communicator before resuming MPI work. tt-run enables ULFM on supported ob1 launches and leaves its detector settings to Open MPI or explicit
MPI arguments. Short heartbeat deadlines can declare paused or busy ranks dead. A workload that receives SIGUSR1 but blocks without checking for the event may need an operator stop or
an explicit job deadline. TT-Metal's language-specific exception handling lives in the distributed runtime.
[C++ interface](tt_run/README.md)

| Variable | Set by | Meaning |
|---|---|---|
| `TT_RUN_RANK_FD` | the wrapper, for the rank | One versioned JSON report per line. Checkpoints carry a code and state. Application checkpoints may also carry a numeric `checkpoint_id`. The optional detail is for display. The wrapper supplies rank and host. It publishes application milestones to the guard over PMIx when available. The original `failed <code> <reason>` form is also supported. |
| `TT_RUN_RANK_EVENTS_FD` | the wrapper, for the rank | Read `exit <rank> <code> <signal> <reason>` lines here when another rank failed. |

The wrapper talks to its PMIx server as a tool (one connection per rank). Without PMIx in the build, or when it cannot
connect, it still forwards signals and names a failed rank, but the launcher ends the job its own way.
