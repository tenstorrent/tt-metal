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

`check_roce_falls_back_to_tcp.sh` runs `tt-run --transport roce` on a host without RDMA (the CPU-only lane): each
rank's tt-run-rank reports E101, and tt-run warns and runs the job again over TCP, where it must pass.

## Running them

One host (`-np 3` for layer 1; the rank binding gives layer 2 its two ranks):
```
mpirun --oversubscribe -np 3 --mca pml ob1 --mca btl self,tcp ./build/test/tt_metal/multihost/mpi_transport_raw_tests
tt-run --transport tcp --rank-binding tests/tt_metal/distributed/config/dual_bh_galaxy_rank_binding.yaml \
  --mpi-args "--oversubscribe" ./build/test/tt_metal/multihost/mpi_transport_distributed_context_tests
```
Across hosts, one rank per host, tcp and roce: `tests/scripts/multihost/run_mpi_transport_multihost_tests.sh --hosts
host1,host2` (`--dry-run` prints the commands). roce runs over RDMA when every host has an ACTIVE port with its verbs
device (`/dev/infiniband`), and `tt_metal_roce` must stay on RoCE. Otherwise the roce cases check the fallback: the raw
job under tt-run-rank must stop with each such host's E101, and tt-run must warn and pass over TCP. They never skip; a
host the check cannot reach fails the run. With an Open MPI without the UCX PML, only tt-run's fallback to TCP is
checked (the raw roce case cannot load the PML). roce needs an Open MPI with the UCX PML: the installed one, or
`TT_RUN_ROCE_HOME=<dir>` naming a separate install (`ompi-ucx/`, `ucx/`), which tt-run also takes as its `--roce-home`.

In CI, the fabric CPU-only lane's `mpi-transport` group (`run_fabric_cpu_only_unit_tests.sh`) runs tcp and ucx on one
host (it has no RDMA); the SC4 lane's "SC4 MPI transport tests" entry runs the multi-host script.
