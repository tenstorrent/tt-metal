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
`build` must point at the tree you built. `tt-run` must be on `PATH` (the tt-metal Python environment).

Running the binary directly (without `tt-run`) skips every `InterDomain.*` case with "needs two MPI sub-contexts".
gtest counts a skip as a pass, so a direct run proves nothing.

### Host protocol tests

`domain_protocol.hpp` is shared by the fabric fixture and `InterDomainProtocol.*` in `single_host_mp_tests`.
Every connection attempt consumes a sequence starting at 1, including a retry with unchanged mesh epochs.
Lifecycle events carry the sequence and sender epoch. Record headers carry the sequence, both epochs in domain
order, record kind and count. Before traffic, mesh retirement or cleanup retry, both leaders confirm validation
of `Connected`, `Disconnected` or `Cleaned` on all local ranks. The job timeout bounds this acknowledgement.
The reopening side sends `Up` once before exchanging records, without waiting for a reply.

Run the MPI checks without opening devices. The four-rank suite includes the transport cancellation tests.
Together these runs cover every split of two, four and five ranks into two nonempty domains, including 1+1,
1+3, 2+2 and 3+2.

```bash
export TT_METAL_HOME="$PWD"
cmake --build build --target single_host_mp_tests
bash tests/tt_metal/multihost/run_single_host_multi_process_tests.sh
for ranks in 2 5; do
    tests/tt_metal/multihost/mpirun_wrapper.sh --with-ft ulfm -np "$ranks" \
        build/test/tt_metal/single_host_mp_tests --gtest_filter='InterDomainProtocol.*'
done
```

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

Set `TEST` to a pattern under `InterDomain.` (default `Sanity`) or one fully qualified recovery or cleanup case. `RelayingPlanes` skips unless one of its
knobs below is set.

| Case | What it checks |
| --- | --- |
| `Sanity` | Every chip sends to every peer-domain chip, one program at a time; every payload arrives intact. |
| `RepeatedReconnect` | Three Sanity connections on the same two open meshes, with fresh metadata and send plans and the original idle counts. |
| `PeerRestart` | Domain 0 leaves after the first disconnect. Domain 1 checks local traffic before permitting domain 0 to reopen. Both verify traffic again after rejoining. |
| `RepeatedPeerRestart` | Domain 0 reopens twice while domain 1 keeps its mesh. |
| `AlternatingRestarts` | Domains 0, 1 and 0 reopen in turn over four connections. |
| `BothReopen` | Both domains reopen twice, with a two-way `Up` on every connection. |
| `LateJoin` | Domain 1 waits for domain 0’s `Up` before opening its first mesh. |
| `PermanentLeave` | Domain 0 closes after one connection. Domain 1 checks local traffic without requesting a rejoin. |
| `AllPairs` | The same sends, launched together in waves. |
| `AllAtOnce` | Every cable's exit chip sends to every peer chip at once; also reads router telemetry and checks that each intra-domain link forwarded exactly the packets VC2's Y-then-X routing predicts. |
| `RelayingPlanes` | Routing plane mismatch: every routed port, live or relaying into a live one, carries streams into the peer domain intact; with bandwidth telemetry, a last round of single probes checks which plane each lands on. |

Append `Reverse` to each asymmetric case name to swap the roles, for example `TEST=LateJoinReverse`.
The lifecycle cases use fixed connection counts independent of `TT_INTER_DOMAIN_ROUNDS`.

On a multi-chip survivor, look for `received Down`, distinct endpoint IDs and `checked 1024 words` before
`sending Resume`. A permanent departure has no `Resume`. A single-chip survivor logs `no survivor transfer`.
Use devices `0,1 2,3` with the P300 descriptor for same-mesh traffic or `0:1 2:3` with the dual-mesh descriptor
for a transfer between meshes. Every rank must close each epoch once.

### Partial connection recovery

`TEST=InterDomainRecovery.PartialConnect` requires one rank per domain, one complete mesh on each rank and at
least two distinct pairs of chips connected by cables. For example, run

```bash
TEST=InterDomainRecovery.PartialConnect ./tests/tt_metal/tt_fabric/inter_domain/run_inter_domain_sanity.sh \
    0,1 2,3 tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto
```

The first cable connects. On the second cable, domain 0 supplies a mismatched layout fingerprint and domain 1
times out waiting for it. Both ranks must log zero submissions for sequence 1. On a multi-chip mesh, cleanup
must time out without the other chips' markers and a direct connect must refuse the pending wave. The retry
uses host-written marker counts to stand in for those chips. This checks the cleanup protocol, without proving
marker delivery over the fabric. Both domains must confirm idle ports, complete requests and unchanged drop
counts before sequence 2 exchanges fresh metadata and verifies bidirectional traffic at epochs (1,1).

For all ordinary traffic cases each rank stops connecting its local ports at the first error. After all port calls
return, `Connected` combines every rank's result across both domains before admitting traffic. The event deadline
allows an additional 35 seconds per selected cable for a peer's connect and abort calls. The job timeout still applies.

### Recovery after an idle failure

Run one of these cases with one rank and one full mesh per domain. Both sides first verify traffic and finish
all queued work. The MPI hosts remain alive. Domain 1 simulates the failure by default. Append `Reverse` to
make domain 0 fail instead.

| `TEST` | Failed domain before survivor cleanup |
| --- | --- |
| `InterDomainRecovery.IdleCrash` | Leaves the routers serving without sending a disconnect marker. |
| `InterDomainRecovery.IdleForce` | Invokes peer cleanup on its own mesh. |
| `InterDomainRecovery.IdleClose` | Closes its mesh without a graceful disconnect. |

The survivor checks cleanup on every selected port. On multi-chip meshes the host supplies the missing marker
counts. The failed side stays closed during the survivor transfer, then reopens for fresh bidirectional traffic
and graceful disconnect. A single-chip survivor checks recovery and reconnect only.

### Cleanup tests

Run one `InterDomainCleanup` case per job. These cases pause routers, inject requests or alter counters, so
`TEST='*'` under `InterDomain` excludes them. Check that the board is ready for use before each case.
Each domain requires one rank. Both ranks must select the same failed domain with `TT_INTER_DOMAIN_FAILED_ID`
(`0` or `1`, default `1`). The launcher defaults to a 300-second peer deadline for cleanup tests.

```bash
launcher=./tests/tt_metal/tt_fabric/inter_domain/run_inter_domain_sanity.sh
TEST=InterDomainCleanup.CleanupIdle "$launcher" 0 1
TT_INTER_DOMAIN_FAILED_ID=0 TEST=InterDomainCleanup.CleanupAfterReceiverHang \
    "$launcher" 0,1 2,3 tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto
```

| Layout | Cases |
| --- | --- |
| One or two chips per domain | `CleanupIdle`, `CleanupUnknownPeer`, `CleanupAfterHealthyDisconnect`, `CleanupAfterHealthyDisconnectTimesOut`, `CleanupRecoversARouterLeftConnecting`, `ConnectTimeoutRestoresThePeer`, `RequestsAreNumberedAndFinished`, `DisconnectInDrainLeavesThePortConnectable`, `DisconnectIgnoresAnOldSessionMarker`, `WorkerSenderIgnoresLowerCreditCount`, `WorkerSenderIgnoresHigherCreditCount` |
| At least two healthy chips | `CleanupAfterReceiverHang`, `ReconnectAfterStaleCredit`, `SenderIgnoresLowerCreditCount`, `SenderIgnoresHigherCreditCount`, `CleanupWaveTimeout` |
| At least two healthy chips and two cables | `CleanupStopsAtAStuckRouter`, `CleanupConfirmsSomeWaves` |
| At least two chips on the failed side | `CleanupCountsPacketsFromTheFailedDomain` |
| At least two chips on each side | `ReconnectWhileThePeerStillSends` |

The MPI hosts stay alive. A host can park routers with `PAUSE` while the peer exercises cleanup. Multi-chip
wave tests supply marker counts from the host unless the case explicitly delays or withholds them.
Backpressure uses 64 packets per sender. `CleanupAfterReceiverHang` checks that the healthy senders stall,
finish after cleanup, and that a transfer inside the healthy domain completes before the peer resumes.
Packet counts cover matching sender slots and per-batch router counter deltas. The sums assume fewer than
2³² increments without a reset, unrelated traffic or double counting. Sampling cannot detect a packet overwritten
between reads. A confirmed wave alone cannot establish worker delivery.

### Environment

| Variable | Default | Effect |
| --- | --- | --- |
| `TEST` | `Sanity` | gtest filter suffix or one `InterDomainRecovery.` or `InterDomainCleanup.` test name. |
| `OUT` | `mktemp -d` | Log directory. |
| `TIMEOUT` | `600` | `tt-run --job-timeout`, seconds. `tt-triage` runs 30 s before it. |
| `TT_INTER_DOMAIN_FABRIC` | `FABRIC_2D` | `FabricConfig` name, e.g. a torus config. |
| `TT_INTER_DOMAIN_ROUNDS` | `2` | Connect / send / verify / disconnect rounds for ordinary traffic cases. Lifecycle cases have fixed lengths. |
| `TT_INTER_DOMAIN_DEADLINE_S` | `30` (recovery and cleanup `300`) | Seconds per wait for received data, idle routers or a peer lifecycle event, including the wait for a mesh to reopen. |
| `INTER_DOMAIN` | `1` | Value of `TT_METAL_FABRIC_INTER_DOMAIN`. |
| `TCP_INTERFACE` | `lo` without `--hosts`, else unset | Passed to `tt-run --tcp-interface`. |
| `TT_METAL_CACHE` | `~/.cache/tt-metal-cache` | JIT cache root; each world rank builds in `<root>/r<rank>`, reused across runs. Two runs at once on one host need different roots, and with `--hosts` the root must be at the same path on every host. |
| `TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES` | unset | `RelayingPlanes`: planes whose inter-domain links are taken down, e.g. `2,3` with 4 links per chip pair. Each end numbers its planes in its own channel order, so the value names the same cable at both ends only where the wiring keeps that order (a Galaxy); a cross-wired P300 QuietBox reverses it. |
| `TT_INTER_DOMAIN_ROUTING_PLANES_<domain>` | unset | Every case: domain 0 or 1 routes on this many planes (1 to 255); `RelayingPlanes` runs scenarios 3 and 4 with it. |
| `TT_INTER_DOMAIN_AS_FOUND` | unset | `RelayingPlanes` with `1`: the topology's own mismatches, no knob. |
| `TT_INTER_DOMAIN_EXPECT_Z_AUX` | unset | `RelayingPlanes` with `1`: a Z aux link must relay a stream. |
| `TT_METAL_ENABLE_FABRIC_MESH_PASS_THROUGH` | unset | Set (any value): VC1 pass-through on any graph. |
| `TT_METAL_FABRIC_TELEMETRY` | `chips=all;eth=all;erisc=all;stats=BANDWIDTH` when `TEST` can select `AllAtOnce`, else unset | `AllAtOnce` and the `RelayingPlanes` probes read router bandwidth telemetry; the full set overflows the router binary. |

Without `TT_METAL_ENABLE_FABRIC_MESH_PASS_THROUGH`, the fabric builder selects VC1 pass-through only when an MGD's
meshes are more than one inter-mesh hop apart (the quad descriptors). With pass-through, `Sanity` and `AllPairs` send
from each mesh over every cable of its inter-mesh component, not only its own mesh's and its neighbours'.

CI also sets `TIMEOUT=150 TT_METAL_OPERATION_TIMEOUT_SECONDS=60` so a hang ends inside the CI job timeout with logs.

### On a Slurm cluster

The launcher has no Slurm logic: run it inside a batch job on hosts the job holds. Batch-only partitions (on Exabox,
`bh_110a_sc16`) refuse `salloc` and a standalone `srun`, and accept only `sbatch` with a topology request and a `--time`
within the partition's `MaxTime` (6 h). Commands inside the batch script, `srun` steps included, run normally.

Write a job script; the batch script runs on the job's first host:

```bash
#!/bin/bash
#SBATCH --output=inter_domain_%j.out
set -u
source "$TT_METAL_HOME/python_env/bin/activate"
cd "$TT_METAL_HOME"
export OUT=/data/$USER/inter_domain/$SLURM_JOB_ID TIMEOUT=1200
./tests/tt_metal/tt_fabric/inter_domain/run_inter_domain_sanity.sh <devices A> <devices B> [MGD A] [MGD B]
```

Submit it from the login node with `TT_METAL_HOME` exported (sbatch passes the submitting environment):

```bash
sbatch -p bh_110a_sc16 --tt-topo-type=<topology> --time=00:30:00 inter_domain.sbatch
```

- `<topology>` must be one Fabric Manager knows for the partition; it picks the hosts.
- Set `OUT` on shared storage. The default `mktemp -d` lands in `/tmp`, which the cluster cleans when the job ends.
- Keep `TIMEOUT` at least a few minutes under `--time`. At the time limit Slurm sends SIGTERM and SIGKILL 30 s later,
  so a run that reaches it loses `triage.log` and the per-rank logs.
- For ranks on more than one host, pass one host per world rank and the inter-host NIC. With one rank per host, that is
  the job's host list:
  `export TCP_INTERFACE=<nic>` and `--hosts "$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd,)"`.
  Ranks can only reach hosts the job holds. `tt-triage` runs on the first host's devices only.
- Do not reset one Galaxy with `tt-smi -r`; recover with `tools/scaleout/exabox/recover.sh`.
- `tt-sbatch test --mode single` runs a cmd file that calls the launcher the same way; pass
  `-p bh_110a_sc16 --topo-type <topology>` and set `OUT="$TEST_OUT_DIR"`.

Check the result with `sacct -j <jobid>`, `inter_domain_<jobid>.out`, and the files in `OUT` (see Verify).

## Verify

Each connection in `Sanity`, `AllPairs`, `AllAtOnce` and the lifecycle cases exchanges planned
transfers before dispatch. Each receiver compares the submissions with the plan and checks every payload against
the sequence, both epochs, round, sending domain and full 64-bit endpoint IDs. The first idle flow counts for each local ASIC and channel apply
until that mesh closes. For `TEST=RepeatedReconnect`, check sequences 1, 2 and 3 with both epochs fixed at 1.
A graceful disconnect throws on a missing marker. Only explicit peer cleanup may force a disconnect.

A run passes only if all of these hold:

1. The script exits 0 and prints `domain 0 (...), domain 1 (...) rc=0, logs in <OUT>`.
2. Every rank log has a matching `[       OK ]` for every selected case. The launcher rejects missing results,
   failures and unexpected skips. With `TEST='*'`, `RelayingPlanes` may skip when its prerequisites are absent.
3. Each ordinary or lifecycle traffic round logs `domain <d> mesh <m> round <r>: checked <n> sends` with `n > 0` on every rank.
4. For `AllAtOnce` on a domain of more than one chip, each round logs `... <n> links match VC2's routes ...` with
   `n > 0`.
5. For `TEST=PeerRestart`, each domain 0 rank logs mesh epochs 1 and 2. Domain 1 stays at epoch 1. Both domains
   check traffic in rounds 0 and 1 with sequences 1 and 2 respectively.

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
