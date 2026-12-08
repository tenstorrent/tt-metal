# Inter-domain fabric tests

`test_inter_domain.cpp` runs two fabric domains in one `tt-run` MPI job, one MPI sub-context per domain, and sends
traffic between them over the cables that link the domains. `run_inter_domain_sanity.sh` is the only supported
launcher: it writes the rank bindings, starts the job, splits the output per rank and domain, and runs `tt-triage` on a
hang.

## Build

```bash
cmake --build build --target fabric_unit_tests
```

The launcher runs `$TT_METAL_HOME/build/test/tt_metal/tt_fabric/fabric_unit_tests`, so `TT_METAL_HOME` must be set and
`build` must point at the tree you built.

Running the binary directly (without `tt-run`) skips every `InterDomain.*` case with "needs two MPI sub-contexts".
gtest counts a skip as a pass, so a direct run proves nothing.

## Launch

```bash
./tests/tt_metal/tt_fabric/inter_domain/run_inter_domain_sanity.sh [--hosts <host,...>] <devices A> <devices B> [MGD A] [MGD B]
```

`<devices>` lists one domain's device ids. `,` separates devices of one rank, `:` meshes of one domain, `/` host ranks of
one mesh. The MGD for each domain must describe that shape. `MGD A` defaults to the P150 descriptor and `MGD B` to
`MGD A`. Relative MGD paths resolve against `TT_METAL_HOME`.

| Topology | Command |
| --- | --- |
| 2 chips, 1-chip domains | `run_inter_domain_sanity.sh 0 1` |
| 4 chips, two 1x2 domains | `run_inter_domain_sanity.sh 0,1 2,3 tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto` |
| 4 chips, two meshes per domain | `run_inter_domain_sanity.sh 0:1 2:3 tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/dual_1x1_domain.textproto` |
| 4 chips, one mesh over 2 host ranks | `run_inter_domain_sanity.sh 0/1 2:3 tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/one_2x1_two_hosts_domain.textproto tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/dual_1x1_domain.textproto` |
| 2 machines | `run_inter_domain_sanity.sh --hosts hostA,hostB 0 0` |

`--hosts` names one host per world rank: domain A's ranks, then domain B's, each in mesh then host-rank order. Device
ids are local to each rank's host, and `TT_METAL_HOME` and the MGDs must be at the same path on every host. The CI
invocations are in `tests/pipeline_reorg/fabric_tests.yaml` (`BH fabric inter-domain sanity`).

Before launching, check that the device ids exist and are linked as the MGD says (`tt-smi -ls`), and that no other job
holds them.

### Test cases

Select with `TEST` (a gtest pattern under `InterDomain.`, default `Sanity`; `TEST='*'` runs all three).

| Case | What it checks |
| --- | --- |
| `Sanity` | Every chip sends to every peer-domain chip, one program at a time; every payload arrives intact. |
| `AllPairs` | The same sends, launched together in waves. |
| `AllAtOnce` | Every cable's exit chip sends to every peer chip at once; also reads router telemetry and checks that each intra-domain link forwarded exactly the packets VC2's Y-then-X routing predicts. |

### Environment

| Variable | Default | Effect |
| --- | --- | --- |
| `TEST` | `Sanity` | gtest filter suffix. |
| `OUT` | `mktemp -d` | Log directory. |
| `TIMEOUT` | `600` | `tt-run --job-timeout`, seconds. `tt-triage` runs 30 s before it. |
| `TT_INTER_DOMAIN_FABRIC` | `FABRIC_2D` | `FabricConfig` name, e.g. a torus config. |
| `TT_INTER_DOMAIN_ROUNDS` | `2` | Connect / send / verify / disconnect rounds per case. |
| `TT_INTER_DOMAIN_DEADLINE_S` | `30` | Per-round wait for received data and idle routers. |
| `INTER_DOMAIN` | `1` | Value of `TT_METAL_FABRIC_INTER_DOMAIN`. |
| `TCP_INTERFACE` | unset | Passed to `tt-run --tcp-interface` for multi-host runs. |

CI also sets `TIMEOUT=150 TT_METAL_OPERATION_TIMEOUT_SECONDS=60` so a hang ends inside the CI job timeout with logs.

## Verify

A run passes only if all of these hold:

1. The script exits 0 and prints `domain 0 (...), domain 1 (...) rc=0, logs in <OUT>`.
2. Every `<OUT>/r<rank>.log` has `[  PASSED  ]` for each selected case and no `[  FAILED  ]` or `[  SKIPPED ]`.
3. Each round logs `domain <d> mesh <m> round <r>: checked <n> sends` with `n > 0` on every rank.
4. For `AllAtOnce` on a domain of more than one chip, each round logs `... <n> links match VC2's routes ...` with
   `n > 0`.

On failure the script prints the failing ranks (`failed rank <r>: domain .. mesh .. (host rank .., devices ..)`),
untagged `tt-run` output, and both domain logs. Files in `<OUT>`:

| File | Contents |
| --- | --- |
| `ttrun.log` | Raw `tt-run` output. |
| `r<rank>.log`, `d0.log`, `d1.log` | Output per world rank and per domain. |
| `triage.log` | `tt-triage` of this host's devices, written only if the job was still running 30 s before `TIMEOUT`. |
| `d0.yaml`, `d1.yaml`, `mapping.yaml`, `rankfile` | Generated rank bindings and MPI placement. |

Corrupt payloads log `chip <node> from asic <asic>: packet <i>: <kind>`. Report the command, the topology, `rc`, the
failing ranks, and the first error in each failing rank's log; attach `triage.log` for a hang.
