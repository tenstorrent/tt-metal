# MPI transport tests

*Does data arrive over each MPI transport?* Two gtest binaries, so a failure points at MPI itself or at tt-run and
tt-metal. Every rank checks every byte it receives, and a test passes only when every rank agrees.

| layer | binary | launched by | tests |
|---|---|---|---|
| 1, MPI alone | `mpi_transport_raw_tests` (`test_mpi_transport_raw.cpp`) | `mpirun` with the transport's line | a ring `MPI_Sendrecv` of 1 B .. 16 MiB, an `MPI_Alltoall` between every pair of ranks, an `MPI_Allreduce` |
| 2, tt-metal | `mpi_transport_distributed_context_tests` (`test_mpi_transport_distributed_context.cpp`) | `tt-run --transport tcp\|roce` | the DistributedContext's `all_gather`, a ring `isend`/`recv` of 1 B .. 16 MiB, `broadcast`, `all_reduce`, `barrier`; no device is opened |

The transports:

| transport | mpirun line (layer 1) | tt-run (layer 2) |
|---|---|---|
| `tcp` | `--mca pml ob1 --mca btl self,tcp` | `--transport tcp` |
| `ucx` (no RDMA needed) | `--mca pml ucx --mca pml_ucx_tls any --mca pml_ucx_devices any -x UCX_TLS=sm,self` | |
| `roce` | `--mca pml ucx -x UCX_TLS=rc,self`: only RDMA can carry it | `--transport roce` (`UCX_TLS=rc,sm,self`) |

tt-run's own transport logic (the `--transport` resolution, the launch line, the rank environment) is unit-tested in
tt-run's `test_ttrun.py` (`TestRoceTransport`).

## Running them

One script runs every case, on this host alone or one rank per host:
```
./tests/scripts/multihost/run_mpi_transport_tests.sh                       # this host: tcp, ucx (shared memory), roce
./tests/scripts/multihost/run_mpi_transport_tests.sh --hosts host1,host2   # across hosts: tcp, roce
```
`--dry-run` prints each case's command. Every case checks the transport it ran on, from MPI's own report: the PML its
ranks selected, and for roce that each send went over rc (`rc_mlx5`/`rc_verbs`). On one host each transport the host
has is tested, roce only with an ACTIVE RDMA port and an Open MPI with the UCX PML. Across hosts roce is required: a
host without RDMA or one the check cannot reach fails the run, and so does a rank whose own Open MPI has no UCX PML (the
launcher's Open MPI is not checked: on SC4 it differs from the workers'). roce takes the installed
Open MPI, or `TT_RUN_ROCE_HOME=<dir>` naming a separate install (`ompi-ucx/`, `ucx/`), which tt-run also takes as its
`--roce-home`. Only rank 0 writes a gtest report. tt-run's fallback to TCP is unit-tested in `test_ttrun.py`.

In CI, the fabric CPU-only lane's `mpi-transport` group (`run_fabric_cpu_only_unit_tests.sh`) runs it on one host
(tcp and ucx; it has no RDMA); the SC4 lane's "SC4 MPI transport tests" entry runs it across hosts with
`--roce-optional`, which reports hosts without RoCE as not tested, until the SC4 workers get RDMA
(tenstorrent/tt-orchestration#670); the entry keeps the roce-required command beside it, commented out.

The TM Fabric Docker smoke job runs the DistributedContext TCP tests between two SSH containers on a Docker
bridge. It pins one rank to each host. In addition to checking the received bytes, it requires Open MPI to report
both the ob1 PML and a TCP BTL send. Run this case on its own with
`run_mpi_transport_tests.sh --hosts node-a,node-b --case tt_metal_tcp`.

TM Fabric also runs `mpi_transport_raw_tests` with two local processes on a RoCE-capable runner when the GitHub
Actions configuration variable `TM_FABRIC_ROCE_RUNNER` contains its runner label. The runner must expose a usable
Ethernet RDMA port to the job container. The job pins UCX to active Ethernet RDMA ports and sets `UCX_TLS=rc,self`.
The job runs `run_mpi_transport_tests.sh --case raw_mpi_roce` and requires the UCX PML, an
`rc_mlx5` or `rc_verbs` protocol in the transfer log, and the gtest data checks to pass. It prints the matched
transport and test result. A missing port or failed transfer fails this job. An unset label skips this job. The multi-host test above verifies transfer between physical hosts.
