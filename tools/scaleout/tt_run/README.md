# Private tt-run-rank interfaces

The rank wrapper and launcher guard exchange one JSON report per line. The wrapper records the rank and host.
The guard uses program startup checkpoints to enforce the launch deadline and forwards reports to tt-run.

| Component | Location |
|---|---|
| Checkpoint states and application milestone IDs | [Checkpoint types](mpi_rank_control.hpp) |
| Report codes, fields, and atomic pipe writes | [Rank reports](mpi_rank_report.hpp) |
| JSON encoding and decoding | [Report codec](rank_report_json.cpp) |
| Transport checks before workload startup | [Rank host checks](rank_host_checks.hpp) |
| Child signals and peer-exit delivery | [Rank wrapper](../src/tt_run_rank.cpp) |
| Startup deadline and launcher exit handling | [Launcher guard](../src/tt_run_guard.cpp) |
| Stop grace and PMIx connection helpers | [Launcher helpers](../src/tt_run_common.cpp) |

A workload that abandons recovery sends `JOB_STOP_REQUESTED` (503) on `TT_RUN_RANK_FD`.
Its wrapper requests job-wide SIGTERM and allows the reporting workload to finish its cleanup.
An ordinary workload failure identifies the failed rank and prompts a peer notification instead.
The wrapper owns delivery and escalation. Each workload decides when recovery has been abandoned.

These headers are private to the scaleout tools. See the [launcher guide](../README_tt_run_rank.md) for the child pipe protocol.
