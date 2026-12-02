# MPI transport

*Does data arrive over each MPI transport?* Two layers, so a failure points at MPI itself or at tt-run and tt-metal.
Every rank sends 1 B .. 16 MiB and checks every byte it receives.

| layer | test | what runs |
|---|---|---|
| 1, raw MPI | `test_raw_mpi.py` | `mpirun <transport line>` runs `mpi_transport_probe.cpp` directly: no tt-run, no rank wrapper, no tt-metal. Three ranks send around a ring, then agree the job is intact. Transports: `tcp` (pml ob1, btl self,tcp), `ucx` (the UCX PML over shared memory), `roce` (the UCX PML over RC verbs only, `UCX_TLS=rc,self`, so a pass means the data crossed RDMA) |
| 2, tt-run + MPI context | `test_ttrun_mpi_context.py` | `tt-run --transport tcp|roce` runs two tt-metal ranks on the mock dual galaxy (`ttrun_transport_probe.py`): `allgather_int`, then send/recv through the distributed context, then a barrier |

`transport_common.py` holds the transport lines, the availability checks and the job runner. tt-run's own logic
(`--transport` resolution, the launch line, the rank environment) is unit-tested in `test_ttrun.py`
(`TestRoceTransport`); how a job ends over a transport is the teardown sanity suites'.

A transport the host cannot run is skipped with the reason. `roce` needs an RDMA device (`/dev/infiniband`, an ACTIVE
port) and an Open MPI with the UCX PML: the installed one, or `TT_RUN_ROCE_HOME=<dir>` naming a separate install
(`ompi-ucx/`, `ucx/`), which tt-run also takes as its `--roce-home`.

## Running it

Single host (both layers):
```
pytest tests/ttnn/distributed/mpi_transport -v -p no:cacheprovider
```
Across hosts, one rank per host (both layers, `tcp` and `roce`):
```
./tests/scripts/multihost/run_mpi_transport_multihost_tests.sh --hosts host1,host2 [--transports "tcp roce"]
```
It needs the repository and its build at the same path on every host and passwordless ssh between them
(`MPI_TRANSPORT_REMOTE_USER` for another account), or `MPI_TRANSPORT_REMOTE=srun` inside a Slurm allocation.

In CI the single-host tests are the `mpi-transport` group of `run_fabric_cpu_only_unit_tests.sh` (the fabric CPU-only
lane, which has no RDMA: `tcp` and `ucx` run, `roce` skips). The multi-host script is the "SC4 MPI transport tests"
entry of the SC4 lane.
