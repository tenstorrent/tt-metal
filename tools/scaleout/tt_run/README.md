# C++ MPI rank control

## Which header should I include?

| In-tree C++ caller | Header | Typical use |
|---|---|---|
| A workload or MPI context acting on this rank | [`tt_run/mpi_rank_control.hpp`](mpi_rank_control.hpp) | Send a checkpoint, record a local failure, or read peer exits. |
| Code that needs the message fields, including TT-Metal distributed code | [`tt_run/mpi_rank_report.hpp`](mpi_rank_report.hpp) | Construct a `RankReport`, inspect its numeric `RankReportCode`, or encode the report for transport. |

Both headers are private to the source tree. The TT-Metal `distributed` target already has `tools/scaleout` on
its include path and builds the report codec. Other in-tree workloads using the control API add `tools/scaleout`
to their private include path and link to `TT::Metalium`.

Both the MPI context and application code report progress with `rank_control::checkpoint()`. The MPI context
passes `RuntimeCheckpoint::MPI_INITIALIZATION` with `ENTERED` before `MPI_Init_thread` and `COMPLETED` when the
call returns. Applications pass their own `ApplicationCheckpointId`.

Both overloads write to the workload's local `tt-run-rank` pipe. The wrapper adds the rank and host. For MPI
initialization, the wrapper emits the report on stderr and `tt-run` relays it to `tt-run-guard` on stdin. The
guard uses those states to identify ranks still initializing at the startup deadline. For application checkpoints,
the wrapper uses PMIx when available and the stderr relay as a fallback.

Constructing or encoding a `RankReport` only prepares a message. Rank control owns the workload's connection
to its wrapper. Each reader of peer exits can keep its own cursor.

## Report a checkpoint or a failure

```cpp
#include "tt_run/mpi_rank_control.hpp"

namespace rc = tt::tt_metal::distributed::multihost::rank_control;

void weights_ready() {
    constexpr rc::ApplicationCheckpointId weights_loaded{17};
    rc::checkpoint(weights_loaded, rc::CheckpointState::COMPLETED, "encoder weights");
}
```

Assign a stable numeric ID to each application milestone. Use the default state `REACHED` for a point in time, or
use `ENTERED` and `COMPLETED` for the start and end of an operation. Consumers can dispatch on the ID and state.
The detail string is for display. A return of `true` means the local pipe accepted the report. Without a wrapper,
`checkpoint()` returns `false` and the workload can continue.

Call `rc::fail(7, "weights file unreadable")` when the rank has decided to fail, then follow the application's
error-exit path. The first failure records the exit code and reason and reports them when a wrapper is present.
The return value tells you whether this call recorded the failure. A subsequent failure or a previously observed
STOP returns `false`. The wrapper notifies peers, and the workload follows its normal error-exit path.
When a peer exit escapes the application's outermost exception handler, `rc::request_job_stop(reason)`
records the local teardown reason and asks its wrapper to stop all ranks. This keeps the original peer
as the source of the failure. Explicit context abort also requests STOP after reporting its own failure.

## Read peer exits

For the application-level C++ and Python APIs, see
[handling a peer exit in a workload](../../../tt_metal/distributed/multihost/README.md#handling-a-peer-exit-in-a-workload).
The public C++ distributed-context header exposes the exception. The private rank-control API below
gives in-tree consumers access to the underlying notifications.

Use `rc::peer_exits()` for a snapshot of all recorded peer exits. For repeated polling, keep a cursor:

```cpp
rc::PeerExitCursor cursor;  // Keep this object across polls.

void poll_peer_exits(rc::PeerExitCursor& reader) {
    while (auto event = reader.next()) {
        // event->rank is the original world rank. exit_code, signal, and reason describe its exit.
    }
}
```

A fresh cursor starts at the oldest record. Each successful `next()` advances only that cursor. An empty result
means it has caught up and can be polled again later. Give each independent reader its own cursor.
MPI waits use this same class and filter events by communicator membership.

TT-Metal installs the process-wide stop callback when it starts a multi-rank MPI context. A standalone workload that provides its own
teardown can call `rc::install_stop_handler(on_stop)` during startup. SIGTERM wakes a thread that invokes the
first installed callback once. Reinstalling the handlers preserves that callback.

## Where changes belong

For registration timing and the callbacks that run inside TT-Metal, see the [rank shutdown guide](../../../tt_metal/distributed/multihost/README.md#where-to-follow-shutdown).

| Responsibility | Location |
|---|---|
| Workload operations, checkpoint types, peer-exit cursor, and catchable exception | [Workload interface](mpi_rank_control.hpp) |
| Process-wide stop state and the recorded local failure | [Rank control interface](mpi_rank_control.hpp) |
| Stable wire codes and report fields | [Rank reports](mpi_rank_report.hpp) |
| Delivering peer exits to the child and formatting its diagnostics | [Rank wrapper](../src/tt_run_rank.cpp) |
| Stop-grace parsing and PMIx tool connections shared by both executables | [Launcher helpers](../src/tt_run_common.cpp) |
| Reporting over the inherited pipe, signal dispatch, failure state, and peer history | [Rank control implementation](mpi_rank_control.cpp) |
| Encoding and decoding JSON frames | [Report codec](rank_report_json.cpp) |
| Registering rank signals, MPI process-exit callbacks, and device/simulator cleanup | [TT-Metal registration](../../../tt_metal/impl/context/metal_context.cpp) |
| Owning MPI finalization and deciding whether a departed rank interrupts a wait | [MPI context](../../../tt_metal/distributed/multihost/mpi_distributed_context.cpp) |
| Cleaning up a workload and exiting on STOP | [Rank STOP callback and exit path](mpi_rank_control.cpp) and [wrapper supervision of orphaned workers](../README_tt_run_rank.md) |
