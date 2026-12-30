# Programming Examples

Each example runs on one device of any arch, except these:

| Example | Hardware needed |
|---|---|
| `distributed/1_distributed_program_dispatch` | 2x4 mesh (8 devices, for example a T3K) |
| `distributed/2_distributed_buffer_rw` | 2x4 mesh (8 devices, for example a T3K) |
| `distributed/3_distributed_eltwise_add` | 2x4 mesh (8 devices, for example a T3K) |
| `distributed/4_distributed_trace_and_events` | 2x4 mesh with 2 command queues and ethernet dispatch (for example a T3K) |
| `profiler/test_streaming_profiler_zones` | Wormhole or Blackhole (the streaming profiler isn't supported on Quasar) |

On other hardware the `distributed/` examples print one line saying what they need and exit with code 77. The T3K CI
script (`tests/scripts/t3000/run_t3000_unit_tests.sh`) treats 77 as a failure, since a T3K should always be a 2x4 mesh. To mark a new in-tree example, call
`examples::require_hardware(...)` from `common/hardware_requirements.hpp` before opening the mesh (and after any fabric
setup), link `ProgrammingExamples::Common`, and add a row here. `common/` isn't installed, so the standalone
(installed) examples can't use it.
