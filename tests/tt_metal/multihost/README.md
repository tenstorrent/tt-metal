# Multihost Test Suite

This directory contains **all integration and fault‑tolerance tests** for the distributed runtime.  Tests are organised to make it clear **what host topology they expect** and **how they should be launched**.

---

## Folder layout

| Sub‑folder                   | Purpose                                                                                                                                                                                                                  | Typical launcher                                       |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------ |
| **common/**                  | Utility code shared by all tests.  Includes:<br>• **sync\_helpers.hpp** – rank‑synchronised GoogleTest wrappers<br>• tooling helpers and mock objects                                                                    | *Header‑only* (no launcher)                            |
| **fault\_tolerance\_tests/** | Tests that *deliberately* kill ranks/hosts and validate recovery logic (ULFM, communicator shrink, respawn, device hot‑plug).<br><br>All cases build into one `fault_tolerance_tests` binary; run each case with `--gtest_filter` in a fresh ` mpirun-ulfm --with-ft ulfm `. | ` mpirun-ulfm --with-ft ulfm  -np 8 ./fault_tolerance_tests --gtest_filter=FaultTolerance.<case>`                           |
| **multi\_host\_tests/**      | End‑to‑end tests that require **one process per host** and access to hardware devices (mesh, fabric, RDMA). They verify cross‑host barriers, collective latency, and multi‑device kernels.                               | ` mpirun-ulfm --with-ft ulfm  --hostfile hosts.txt -ppn 1 ./multi_host_tests` |
| **single\_host\_mp\_tests/** | Fast checks that need **multiple ranks** but run on a single box (no devices). Used to validate the distributed context, serializers, span wrappers, etc.                                                                | ` mpirun-ulfm --with-ft ulfm  -np 8 ./single_host_mp_tests`                     |
| **sockets/**                 | Multi-process socket handshaking tests (`multi_host_socket_tests`).                                                                                                                                                      | `run_multiprocess_socket_tests.sh`                     |
| **fabric\_tests/**           | Multi-host fabric routing and mesh socket tests (`multi_host_fabric_tests`, `test_mesh_socket_main`).                                                                                                                    | `tt-run --rank-binding <yaml> ./multi_host_fabric_tests` |
| **ttswitch\_tests/**         | Mesh device ttswitch tests (`multi_host_ttswitch_tests`).                                                                                                                                                               | `tt-run --rank-binding <yaml> ./multi_host_ttswitch_tests` |


---

## Building

```bash
CMake uses debian file in repository https://github.com/dmakoviichuk-tt/mpi-ulfm/tags.
It will be installed to the /opt/mpi-ulfm-v5.0.7 folder. Also symliln to the mpirun-ulfm will be created.
Make sure you don't use a system mpirun.
```

Targets created:

* `multi_host_tests`
* `single_host_mp_tests`
* `fault_tolerance_tests` - run each case separately
* `multi_host_socket_tests`
* `multi_host_fabric_tests`, `test_mesh_socket_main`
* `multi_host_ttswitch_tests`

Executables are written to `build/test/tt_metal/`.

---

## Running tests locally

### 1 · Single‑host, multi‑process

```bash
 mpirun-ulfm --with-ft ulfm  -np 8 ./single_host_mp_tests --gtest_output=xml:results_single.xml
```

### 2 · Multi‑host functional

```bash
 mpirun-ulfm --with-ft ulfm  --hostfile hosts.txt -ppn 1 ./multi_host_tests
```

*Tip:* pass `--bind-to none` if you oversubscribe CPUs in CI.

### 3 · Fault‑tolerance scenarios

Each case is launched **independently** so that a forced abort doesn’t kill the rest of the suite:

```bash
 mpirun-ulfm --with-ft ulfm  -np 8 ./fault_tolerance_tests --gtest_filter=FaultTolerance.ShrinkAfterRankFailure
 mpirun-ulfm --with-ft ulfm  -np 8 ./fault_tolerance_tests --gtest_filter=FaultTolerance.DisableBrokenBlock
```

The scripts `run_fault_tolerance_tests.sh`, `run_single_host_multi_process_tests.sh` and `run_multiprocess_socket_tests.sh` in this directory run these suites via `mpirun_wrapper.sh`.


---

## Adding a new test

1. Pick the right sub‑folder based on the topology you need.
2. Create a `*_test.cpp` file; include `<gtest/gtest.h>` **and** `common/sync_helpers.hpp`.
3. If it belongs to *fault\_tolerance\_tests*, add a new executable in the local `CMakeLists.txt` – one binary per disruption scenario.
4. Ensure any device allocation is wrapped in `ASSERT_EQ_ALL_RANKS` so missing devices cause a collective fail.

---



---

## MPI Wrapper Script

All test scripts use `mpirun_wrapper.sh` to automatically locate the correct MPI executable. The wrapper:
- First checks if `mpirun-ulfm` is available in PATH
- Then checks `/usr/local/bin/mpirun-ulfm`
- Falls back to `mpirun` with a warning if ULFM version is not found

You can also use the wrapper directly:
```bash
./mpirun_wrapper.sh --with-ft ulfm -np 4 ./your_test_binary
```

## Troubleshooting
1. If you run it manually please make sure to never use system mpi. Use  mpirun-ulfm --with-ft ulfm or the wrapper script.
2. Don't forget to turn on ULFM (`--with-ft ulfm`)

Questions or patches: open an issue or ping `@dmakoviichuk-tt`
