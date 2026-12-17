# Rank shutdown and peer notification

A wrapped workload reports failures to its local `tt-run-rank`. The wrappers coordinate across ranks.
Within each workload process, rank control receives signals, the MPI context interrupts waits or finalizes MPI,
and MetalContext cleans up local devices.

## Where to follow shutdown

The backend choice is made once, in `DistributedContext::create`. Each backend's `create()` then takes the same
steps: `rank_process::attach` (rank control) and `register_mpi_exit_handlers` (the exit hooks), so the code above
the backends never asks which one it has. A single-host process gets the same stop handling as a rank, with every
wrapper report a no-op.

| Registration | When it runs | Where to follow the callback |
|---|---|---|
| `rank_process::attach` | From `MPIContext::create` after `MPI_Init_thread`, and from `SingleHostContext::create`. Installs the SIGTERM handler (and SIGINT while its disposition is the default: a C++ process, not CPython) and starts the stop thread. Python installs its own SIGTERM hook first, so the native handler chains to it. | The handler, the stop thread and the event-pipe reader live in [mpi_rank_control.cpp](../../../tools/scaleout/tt_run/mpi_rank_control.cpp). Python’s main-thread hook lives in [distributed.py](../../../ttnn/ttnn/distributed/distributed.py). |
| `register_mpi_exit_handlers` | After TT-Metal successfully initializes MPI (if the application initialized MPI, it owns finalization), and from `SingleHostContext::create` with a hook that only logs. | `handle_mpi_process_exit` handles process exit and `handle_mpi_terminate` handles uncaught C++ exceptions in [mpi_distributed_context.cpp](mpi_distributed_context.cpp). |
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
for failure reports and the stop. Application code catches `DistributedException` through the public
`<tt-metalium/mesh/multihost/distributed_context.hpp>` header: its `peers()` names the ranks that ended a wait
(exited, reported failed by MPI, finalizing, or missing from a timed barrier), in the numbering of the context the
call was made on, and is empty when the job is stopping or an MPI call failed, so one catch decides between
shedding peers (for example on `create_sub_context()`) and rethrowing. The message keeps the wrapper's world-rank
wording.
The wrapper's one signal is SIGTERM. Before sending it, each surviving rank’s [wrapper](../../../tools/scaleout/src/tt_run_rank.cpp)
writes what it means to its local workload’s event pipe: the peer’s exit record (`exit <rank> <code> <signal>
<reason>`, with code 0 for a peer entering `MPI_Finalize`) or a `stop` line; a SIGTERM with no line (a launcher, a
`kill`) is a stop too. [Rank control](../../../tools/scaleout/tt_run/mpi_rank_control.cpp) reads the pipe after the
signal, records peer exits and marks a stop as requested. A stop is claimed once, by whoever unwinds first: the wait
that throws, the Python handler that raises, or `fail()` and `stop_job()`, which claim the echo of their own report.
A C++ process that claims nothing within 1 s (asleep outside any call) is exited by the stop thread with its
teardown line; a Python process is left to its interpreter until the interpreter is gone. The MPI wait checks
whether an exited peer belongs to its communicator.

| Trigger | Workload action | Coordination |
|---|---|---|
| SIGTERM from the launcher or directly to a rank | Python's rank hook claims the stop and raises `DistributedException` (no peers, code 143) on its main thread; its exception hook turns it into `SystemExit(143)` after the mesh closed. A native wait claims it and throws the same. A C++ rank with nothing to unwind is exited by the stop thread 1 s later. | Wrappers distribute the stop and hold their exits while peers finish, subject to the stop grace. An interrupted rank can exit independently of a missing peer. |
| Wrapped rank fails (a throw, `exit(n)`, a signal; a C++ rank that returns non-zero from `main` still closes its mesh on the way out) | Its wrapper reports the original rank and status. Each survivor's wrapper writes the exit record and sends SIGTERM. An affected barrier or safely cancelled receive throws `DistributedException` naming the peer. | The survivors can collectively revoke and shrink. An unhandled peer exit requests job-wide STOP; a program without rank control dies on the signal and its wrapper stops the job. |
| Wrapped rank exits 0 early | Its wrapper reports it finalizing. A survivor's wait that includes it gets 2 s to complete, then throws naming the peer (exit code 0); a wait begun after the report throws at once. | Nothing is logged and nothing stops unless the exception is left uncaught. |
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
up to two seconds, bounded by the operation deadline, and otherwise throws naming the world ranks MPI knows
have failed (`peers()` with exit code -1). Uncaught, that fails the rank: the dead peer's wrapper may be gone too,
so nobody else stops the job. Each asynchronous request remembers the first MPI failure across calls to `test()`; each poll
returns immediately while waiting for the wrapper report. If a peer exit interrupts a pending send or
receive, the rank confirms MPI has released the buffer before throwing. If it cannot
establish completion, it requests STOP and exits with its storage intact. The same fallback protects a data-bearing collective whose pending request cannot be cancelled, and an explicit `Request::cancel()`, which gives MPI the same bounded two seconds to release the buffer (Open MPI does not cancel a send in flight).

- A blocking context operation accepts an optional timeout. For example, C++ callers can use
  `ctx.barrier(std::chrono::seconds{5})` and Python callers can use `ttnn.distributed_context_barrier(timeout_seconds=5)`.
  Omitting the argument waits indefinitely. While a call is pending, SIGTERM and peer exit take precedence over the
  deadline. On expiry of a send, receive or data-bearing collective, the rank reports its own failure and requests
  STOP, so peers can release pending operations; the call raises when MPI can safely release its buffers. The Metal
  runtime's `TT_METAL_OPERATION_TIMEOUT_SECONDS` does not set a context deadline.
- A barrier's timeout names the ranks that never arrived. A timed barrier sends one arrival byte between every
  pair of ranks on a communicator reserved for it; a rank whose deadline passes raises `DistributedException`
  with the ranks it has not heard from in `peers()` (exit code `ETIMEDOUT`), reports its failure with their
  names and stops the job, like every other timed call. The ranks share no clock, so the names are that rank's
  view. A barrier without a timeout is `MPI_Ibarrier`, as before.
- TT-Metal sends `MPI_INITIALIZATION` checkpoints before and after `MPI_Init_thread`. The launcher guard uses
  one `--launch-timeout` budget from launch through program startup and pending MPI initialization.
- On the launcher's SIGTERM the rank exits 143, without `MPI_Finalize`. A SIGTERM that did not come
  through the wrapper (`kill`, `scancel` of one task) is a stop as well; the wrapper reports the exit and stops the
  job for it. A rank that exits 0 finalizes normally and starts nothing.
- No PMIx in the rank: it sees a pipe and one signal.
- Without a launcher (`SingleHostContext`) the same handler and thread are installed: SIGTERM, and Ctrl-C in a
  C++ process, unwind a Python workload through its `finally` (exit 143 or 130 with the teardown line) and exit a
  C++ process 1 s later with the line; `rank_control::stop_requested()` and `claim_stop()` let a C++ loop unwind
  itself. No wrapper is contacted.

## Handling a peer exit in a workload

A wrapped rank failure automatically notifies the surviving workloads. With an ULFM-enabled
MPI build, each survivor can catch `DistributedException` with non-empty `peers()` and collectively call `revoke_and_shrink()`
on the affected context. A barrier on that context can be interrupted even with no deadline.
After recovery, query its rank and size again. Existing meshes retain their original topology.

**C++** — this example uses only the public Metalium header.

```cpp
#include <tt-metalium/mesh/multihost/distributed_context.hpp>

namespace mh = tt::tt_metal::distributed::multihost;

void synchronize(mh::DistributedContext& context) {
    try {
        context.barrier();
    } catch (const mh::DistributedException& error) {
        if (error.peers().empty()) {
            throw;  // the job is stopping, or a bug: nothing to shed
        }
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
except ttnn.DistributedException as error:
    if not error.peers:
        raise
    ttnn.distributed_context_revoke_and_shrink()
    ttnn.distributed_context_barrier()
```

## Handling a peer exit in a workload

A peer that exited or that MPI reported failed is in `peers()`, and the ranks still running can continue on a
communicator without it. A rank that never reaches a timed barrier is alive, so the barrier's deadline is the
rank's own timeout: it names the late ranks, fails, and the job stops; a survivor cannot go on without a rank
that may arrive later still.

```cpp
#include <tt-metalium/mesh/multihost/distributed_context.hpp>

namespace mh = tt::tt_metal::distributed::multihost;

mh::ContextPtr synchronize_or_shed(const mh::ContextPtr& context, std::chrono::seconds timeout) {
    try {
        context->barrier();
        return context;
    } catch (const mh::DistributedException& error) {
        if (error.peers().empty()) {
            throw;
        }
        std::vector<int> survivors;
        for (int rank = 0; rank < *context->size(); ++rank) {
            const auto gone = [rank](const auto& peer) { return peer.rank == mh::Rank{rank}; };
            if (std::none_of(error.peers().begin(), error.peers().end(), gone)) {
                survivors.push_back(rank);
            }
        }
        return context->create_sub_context(survivors, timeout);  // the ranks still running, together
    }
}
```

In Python the exception is `ttnn.DistributedException`; its `peers` attribute is the same list, as dicts with
`rank`, `exit_code`, `signal` and `reason`. Closing a mesh while that exception is in flight reports it and
stops the job.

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
