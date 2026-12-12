# Rank shutdown and peer notification

A wrapped workload reports failures to its local `tt-run-rank`. The wrappers coordinate across ranks.
Within each workload process, rank control receives signals, the MPI context interrupts waits or finalizes MPI,
and MetalContext cleans up local devices.

## Where to follow shutdown

Start with the three registration functions in [metal_context.cpp](../../impl/context/metal_context.cpp).
Each runs when the resource it protects becomes available.

| Registration | When it runs | Where to follow the callback |
|---|---|---|
| `register_rank_signal_handlers` | SIGTERM before `MPI_Init_thread` for a known multi-rank launch. SIGUSR1 once the multi-rank world and wrapper event pipe are available. Python can reattach the receiver after installing its hooks. | The STOP worker and peer-event reader live in [mpi_rank_control.cpp](../../../tools/scaleout/tt_run/mpi_rank_control.cpp). Python’s main-thread hook lives in [distributed.py](../../../ttnn/ttnn/distributed/distributed.py). |
| `register_mpi_exit_handlers` | After TT-Metal successfully initializes MPI. If the application initialized MPI, it owns finalization. | `handle_mpi_process_exit` handles process exit and `handle_mpi_terminate` handles uncaught C++ exceptions in [mpi_distributed_context.cpp](mpi_distributed_context.cpp). |
| `register_device_exit_handlers_locked` | Once, on first MetalContext creation. An MPI-only rank can run without creating one. | `destroy_contexts_at_exit` closes remaining local meshes on a stopping rank and destroys its contexts. The simulator exit guard runs before this cleanup and simulator termination runs after it. See [metal_context.cpp](../../impl/context/metal_context.cpp). |

Receiving SIGTERM and running process-exit callbacks are separate events. A cooperative owner can unwind and
close its mesh. If native code must exit immediately, `rank_process::exit_rank_immediately` uses `_exit`, which skips exit callbacks.

Target stack: Open MPI 5.0.7 (ULFM build), PRRTE 3.0.8, PMIx 5.0.5.

With an MPI-enabled build, `TT_METAL_MPI_INIT=auto` (the default) selects MPI for launched ranks
or reuses an already initialized MPI runtime. A standalone process otherwise gets the single-host
context. Set `TT_METAL_MPI_INIT=always` to exercise the MPI backend in a standalone process, for
example to test a real size-one MPI communicator. Open MPI manages its session files in the caller's
temporary directory. Version 5.0.7 can leave an `ompi.*` directory after an unlaunched singleton
exits. With `mpirun -np 1`, the launcher manages cleanup.

## Who ends the job

A job-wide STOP uses PRRTE job control to send SIGTERM across hosts.

| Who requests STOP | When |
|---|---|
| `tt-run` | Ctrl-C or SIGTERM at the launcher, a job timeout, or a launch timeout. |
| `tt-run-rank` | A workload explicitly requests STOP, or a peer failure notification cannot be delivered or handled. A peer failure that survivors handle can leave the job running. |

The wrappers of the failed and the stopped ranks hold their exits until every rank has exited, so the launcher never
kills a rank that is still closing. A rank still running `--stop-grace` seconds (120) after the stop is killed by its
wrapper. Under tt-run a second Ctrl-C forces the job at once. The wrapper also reaps orphaned workers after its workload exits. [Wrapper lifecycle](../../../tools/scaleout/README_tt_run_rank.md)

## Rank teardown and peer notification

In-tree Metal workloads include [`"tt_run/mpi_rank_control.hpp"`](../../../tools/scaleout/tt_run/mpi_rank_control.hpp)
for failure reports and STOP and NOTIFY delivery. Application code can catch `PeerExitError` through the public
`<tt-metalium/mesh/multihost/distributed_context.hpp>` header.
Each surviving rank’s [wrapper](../../../tools/scaleout/src/tt_run_rank.cpp) writes the peer’s exit record to
its local workload’s event pipe before signaling it. The [rank receiver](../../../tools/scaleout/tt_run/mpi_rank_control.cpp)
reads that record and keeps the first local failure for the exit status. The MPI wait checks whether the failed rank belongs to its communicator.

| Trigger | Workload action | Coordination |
|---|---|---|
| SIGTERM from the launcher or directly to a rank | Python's default rank hook raises `SystemExit(143)` on its main thread. A native main-thread barrier or cancellable point-to-point wait can unwind into its caller. A rank without a cooperative owner uses the native exit fallback. | Wrappers distribute the stop and hold their exits while peers finish, subject to the stop grace. An interrupted rank can exit independently of a missing peer. |
| Wrapped rank fails | Its wrapper reports the original rank and status. Each survivor with a working event pipe and SIGUSR1 handler receives the notification. An affected barrier or safely cancelled receive raises `PeerExitError`. | The survivors can collectively revoke and shrink. A missing handler, undeliverable event or unhandled peer exit requests job-wide STOP. |
| Explicit context abort | The initiating rank records its exit code and asks its wrapper for job-wide STOP. | With bare MPI it uses `MPI_Abort` for a multi-rank communicator. |

The workload owns graceful close. In C++, catch the interrupted wait at the boundary that owns the
mesh, close it or let its scope end, and return 143 on STOP. TTNN's mesh context manager runs the same
close from its `finally` block. A Python rank handling a direct Ctrl-C reports its
`KeyboardInterrupt` to the wrapper before closing, preserving exit code 130. The [mesh close](../mesh_device.cpp) skips or leaves its cross-rank
barrier after STOP and continues through the usual local device and runtime cleanup. A stopped rank
skips `MPI_Finalize`. Other uncaught C++ exceptions, a blocked native operation that still owns user buffers,
and a signal during MPI initialization or finalization can still require immediate exit.
A clean rank still enters its usual finalize fence. A job-wide stop can interrupt that fence.
ULFM can report a peer failure before the wrapper delivers its event. The MPI adapter gives the wrapper
up to two seconds, bounded by the operation deadline, and otherwise reports the world ranks MPI knows
have failed. Each asynchronous request remembers the first MPI failure across calls to `test()`; each poll
returns immediately while waiting for the wrapper report. If a peer exit interrupts a pending send or
receive, the rank confirms MPI has released the buffer before raising `PeerExitError`. If it cannot
establish completion, it requests STOP and exits with its storage intact. The same fallback protects a data-bearing collective whose pending request cannot be cancelled.

- A blocking context operation accepts an optional timeout. For example, C++ callers can use
  `ctx.barrier(std::chrono::seconds{5})` and Python callers can use `ttnn.distributed_context_barrier(timeout_seconds=5)`.
  Omitting the argument waits indefinitely. While a call is pending, SIGTERM and peer exit take precedence over the
  deadline. On expiry, the rank reports its own failure and requests STOP, so peers can release pending operations. The call raises when MPI can safely release its buffers. The Metal runtime's
  `TT_METAL_OPERATION_TIMEOUT_SECONDS` does not set a context deadline.
- TT-Metal sends `MPI_INITIALIZATION` checkpoints before and after `MPI_Init_thread`. The launcher guard uses
  one `--launch-timeout` budget from launch through program startup and pending MPI initialization.
- On the launcher's SIGTERM the rank exits 143, without `MPI_Finalize`. A SIGTERM that did not come
  through the wrapper (`kill`, `scancel` of one task) is reported as this rank's failure first, so the wrapper stops the
  job for it. A rank that exits 0 finalizes normally and starts nothing.
- No PMIx in the rank: it sees a pipe and a signal.

## Handling a peer exit in a workload

A wrapped rank failure automatically notifies the surviving workloads. With an ULFM-enabled
MPI build, each survivor can catch `PeerExitError` and collectively call `revoke_and_shrink()`
on the affected context. A barrier on that context can be interrupted even with no deadline.
After recovery, query its rank and size again. Existing meshes retain their original topology.

**C++** — this example uses only the public Metalium header.

```cpp
#include <tt-metalium/mesh/multihost/distributed_context.hpp>

namespace mh = tt::tt_metal::distributed::multihost;

void synchronize(mh::DistributedContext& context) {
    try {
        context.barrier();
    } catch (const mh::PeerExitError&) {
        context.revoke_and_shrink();
        context.barrier();
    }
}
```

**Python** — the equivalent calls operate on the current context.

```python
import ttnn

ttnn.init_distributed_context()
try:
    ttnn.distributed_context_barrier()
except ttnn.PeerExitError:
    ttnn.distributed_context_revoke_and_shrink()
    ttnn.distributed_context_barrier()
```

To end the workload, let the exception escape. TTNN unwinds its `create_mesh_device` context
manager and closes the mesh locally. A C++ exception escaping `main` can leave the mesh owner on
the stack. At process exit each MetalContext closes its remaining mesh handles locally, children first,
without waiting for other ranks. A remote-only child still releases its local reference to the parent. Both paths use the
ordinary mesh close and skip `MPI_Finalize` on the failing survivor. The top-level exception hook requests
job-wide STOP, including for a peer already in shrink. A native workload outside a polling wait may
never raise the pending notification. Use launcher cancellation or a job deadline to bound that case.
The launcher preserves the
original failed rank's status. Recovery requires the wrapper to report the lost workload. Losing
a host or its launcher daemon can end the job before that notification arrives.

## C++ checkpoints

For the C++ API, examples, and the difference between a snapshot and a cursor, see the
[rank control interface](../../../tools/scaleout/tt_run/README.md).

The [workload sender](../../../tools/scaleout/tt_run/mpi_rank_control.cpp), wrapper, and guard share the [JSON report format](../../../tools/scaleout/tt_run/rank_report_json.cpp).
Python readers can decode a guard report with `RankReport.from_json(frame)`. Dispatch on `code` for a built-in checkpoint such as `MPI_INITIALIZATION`. For
`APPLICATION_CHECKPOINT`, read `checkpoint_id` and `checkpoint_state`. Older application reports have no ID.
`rank` and `host` identify the sender. `detail` is optional text for people.

Python launchers can also pass `on_checkpoint` to `ttnn.distributed.ttrun.run_launcher` to receive each
decoded `RankReport` directly. The callback runs on the guard report reader thread and should return promptly.

```python
from ttnn.distributed.ttrun import ReportCode, run_launcher

def on_checkpoint(report):
    if report.code == ReportCode.APPLICATION_CHECKPOINT and report.checkpoint_id == 17:
        print(report.rank, report.checkpoint_state.name)

run_launcher(mpi_command, cwd, on_checkpoint=on_checkpoint)
```

During both online rank binding generation and workload execution, the MPI context calls the same API around
`MPI_Init_thread`. The checkpoint follows this path:

```text
MPI context → TT_RUN_RANK_FD → local tt-run-rank wrapper → launcher stderr → tt-run → guard stdin
```

The wrapper adds the rank and host. The guard applies the startup deadline and returns a timeout report to
`tt-run` if needed. Application milestones are informational. A connected wrapper sends them as discrete PMIx
events to the guard, which emits their JSON frames on stdout. If PMIx submission is unavailable, the wrapper uses the
startup checkpoint relay. A successful workload API call acknowledges the write to the local wrapper pipe. Under direct
`mpirun` with the wrapper, the wrapper still emits checkpoints on stderr. Without a wrapper the reporting call silently returns `false`.

## Tests

the teardown sanity in `tests/tt_metal/distributed/multiprocess/teardown_sanity` and
`tests/ttnn/distributed/teardown_sanity` (two ranks under tt-run on the CPU, one fault per row, every ending; level 1 on the
context alone, level 2 around a mock mesh, each from C++ and from Python), `tests/scripts/multihost/run_teardown_multihost_tests.sh --group teardown-sanity-ttmetal` (the same endings with the failing
rank on a remote host, SC4), and the raw-MPI gate `test_mpi_delivers_proc_failed_ulfm`. The table of endings is in
`tests/tt_metal/distributed/multiprocess/teardown_sanity/README.md` ("How a job stops").
