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

`fabric_unit_tests` contains both the hardware fixture and the host-only `InterDomainProtocol.*` suite in
[`test_domain_protocol.cpp`](test_domain_protocol.cpp). Both use [`domain_protocol.hpp`](domain_protocol.hpp).
Every connection attempt consumes a sequence starting at 1, even when both mesh epochs stay unchanged.
Lifecycle events carry the sequence and sender epoch. Record headers carry the sequence, both epochs in domain
order, record kind and count. Before traffic or mesh retirement, both leaders confirm validation
of `Connected` or `Disconnected` on all local ranks. The job timeout bounds this acknowledgement.
The reopening side sends `Up` once before exchanging records, without waiting for a reply.

A missed lifecycle deadline stops the job. MPI may still own the receive buffer, so the rank cannot retry
or unwind safely.

The host tests run without opening devices. With one rank, the payload, idle-count and link protocol checks run
and the five MPI exchange tests skip. The link tests cover stale IDs and delayed write completion.

Both hosts pass the same nonzero 32-bit `connection_id` to `connect_inter_domain` for a link. The fixture
uses the sequence shared by the participating ranks. Allocate a fresh ID on every attempt, including retries
and router restarts. If the hosts lose that sequence, they must rule out stale traffic before reusing an ID.

Exchange port metadata after both routers initialize. Each router sends the ID once on each queue.
An ID can arrive before the local host calls `connect_inter_domain`, so the router leaves received IDs
intact when a call starts. It checks the sender queue before ending the receiver drain and the credit
queue before resetting credits. Each check requires a matching ID and committed writes. Both domains
must confirm success before releasing traffic. An Ethernet retry can still reread a changed ID from L1.

The commands below exercise every split of two, four and five ranks into two
nonempty domains, including 1+1, 1+3, 2+2 and 3+2.

```bash
export TT_METAL_HOME="$PWD"
cmake --build build --target fabric_unit_tests
for ranks in 2 4 5; do
    tests/tt_metal/multihost/mpirun_wrapper.sh --with-ft ulfm -np "$ranks" \
        build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter='InterDomainProtocol.*'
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
| 4 chips, one mesh over 2 host ranks | `run_inter_domain_sanity.sh 0/1 2/3 tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/one_2x1_two_hosts_domain.textproto` |
| 2 machines | `run_inter_domain_sanity.sh --hosts hostA,hostB 0 0` |

`--hosts` names one host per world rank: domain A's ranks, then domain B's, each in mesh then host-rank order. Device
ids are local to each rank's host, and `TT_METAL_HOME` and the MGDs must be at the same path on every host. The CI
invocations are in `tests/pipeline_reorg/fabric_tests.yaml`, run by the TM-Fabric workflow: `BH fabric inter-domain
sanity` on a P300 QuietBox, and `BH galaxy fabric inter-domain tests` through the Galaxy runner (see On a Galaxy).

Before launching, check that the device ids exist and are linked as the MGD says (`tt-smi -ls`), and that no other job
holds them.

### Test cases

Set `TEST` to a pattern under `InterDomain.` (default `Sanity`). `RelayingPlanes` skips unless one of its
knobs below is set, and where the host's wiring can't show the scenario the knob asks for: the two ends of a cable
number their planes differently (a cross-wired P300 QuietBox under `TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES`), no
domain has a router on the down planes, or no side builds aux routers. The skip says which; the launcher counts it as
a pass. `SplitCreditOrder` needs `TT_INTER_DOMAIN_ROUTING_PLANES_<domain>` or `TT_INTER_DOMAIN_AS_FOUND=1` and skips
unless an owner and its aux have live cables into the peer domain and the receiving mesh has an even and an odd chip.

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
| `PeerDropsAChipPastItsMesh` | Each exit sends to a chip one past the end of each peer mesh. Use multiple meshes (`0:1 2:3`) to exercise the per-mesh bound. |
| `PeerDropsALandingOutsideTheDomain` | Each exit sends to an invalid mesh. |
| `PeerDropsAMalformedPacket` | Each exit sends an unsupported send type and a scatter write whose first chunk exceeds its payload. |
| `ConnectTimeoutRestoresPeer` | Zero is rejected without changing the port. After an idle disconnect, each host tries to connect while its peer waits. The failed request is acknowledged, the old peer ID survives and a fresh round succeeds. |
| `RelayingPlanes` | Routing plane mismatch: every routed port, live or relaying into a live one, carries streams into the peer domain intact; with bandwidth telemetry, a last round of single probes checks which plane each lands on. |
| `SplitCreditOrder` | While the far router is paused, bandwidth telemetry must show exactly one packet sent on the owner's link and one on the aux link. The first packet stays in flight and the worker gets no credit. After the far router resumes, both packets land and earn their credits. An even/odd stream then wraps the worker's ring several times and checks delivery and credits. |

Append `Reverse` to each asymmetric case name to swap the roles, for example `TEST=LateJoinReverse`.
Each `PeerDrops*` case sends 64 packets per cable, invalid header and destination mesh in both directions.
The receiving domain sums `get_inter_domain_control(port).refused_packets` across its cable routers.
This 32-bit counter starts at router initialization and counts each refused VC2 slot once, including
landings rejected by a relay owner. A refused slot returns its normal credit without reporting an error
to the sender. The tests check the exact increase for each fault, an untouched receive region and no
additional refusals during a valid `AllPairs` round on the same links. The sender counts unsplittable
oversized packets separately in `oversized_drops`, reset by the sender at each connect attempt.
The lifecycle cases, `PeerDrops*` and `ConnectTimeoutRestoresPeer` use fixed connection counts independent of
`TT_INTER_DOMAIN_ROUNDS`.

On a multi-chip survivor, look for `received Down`, distinct endpoint IDs and `checked 1024 words` before
`sending Resume`. A permanent departure has no `Resume`. A single-chip survivor logs `no survivor transfer`.
Use devices `0,1 2,3` with the P300 descriptor for same-mesh traffic or `0:1 2:3` with the dual-mesh descriptor
for a transfer between meshes. Every rank must close each epoch once.

Before traffic starts, each rank reports whether its local connections succeeded. The two domains combine those
results and fail the case if any rank reports a failure. The connection result deadline allows an additional
35 seconds per selected cable for a peer’s connect and abort calls. The overall job timeout still applies.

### Environment

| Variable | Default | Effect |
| --- | --- | --- |
| `TEST` | `Sanity` | gtest filter suffix. |
| `OUT` | `mktemp -d` | Log directory. |
| `TIMEOUT` | `600` | `tt-run --job-timeout`, seconds. `tt-triage` runs 30 s before it. |
| `TT_INTER_DOMAIN_FABRIC` | `FABRIC_2D` | `FabricConfig` name, e.g. a torus config. |
| `TT_INTER_DOMAIN_ROUNDS` | `2` | Connect / send / verify / disconnect rounds for ordinary traffic cases. Lifecycle cases have fixed lengths. |
| `TT_INTER_DOMAIN_DEADLINE_S` | `30` | Seconds per wait for received data, idle routers or a peer lifecycle event, including the wait for a mesh to reopen. |
| `TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS` | `30000` | Router sync timeout (the fabric's default is 10000). Ranks compile their router kernels independently, so on a cold JIT cache a larger mesh's routers can start 12-20 s after its neighbours'. |
| `INTER_DOMAIN` | `1` | Value of `TT_METAL_FABRIC_INTER_DOMAIN`. |
| `TCP_INTERFACE` | `lo` without `--hosts`, else unset | Passed to `tt-run --tcp-interface`. |
| `TT_METAL_CACHE` | `~/.cache/tt-metal-cache` | JIT cache root; each world rank builds in `<root>/r<rank>`, reused across runs. Two runs at once on one host need different roots, and with `--hosts` the root must be at the same path on every host. |
| `TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES` | unset | `RelayingPlanes`: planes whose inter-domain links are taken down, e.g. `2,3` with 4 links per chip pair. Each end numbers its planes in its own channel order, so the value names the same cable at both ends only where the wiring keeps that order (a Galaxy); a cross-wired P300 QuietBox reverses it. |
| `TT_INTER_DOMAIN_ROUTING_PLANES_<domain>` | unset | Every case: domain 0 or 1 routes on this many planes (1 to 255); `RelayingPlanes` runs scenarios 3 and 4 with it, `SplitCreditOrder` scenario 3. |
| `PAYLOAD_A`, `PAYLOAD_B` | unset | Set `TT_INTER_DOMAIN_PAYLOAD_BYTES_0` and `_1`. |
| `TT_INTER_DOMAIN_PAYLOAD_BYTES_<domain>` | unset (the fabric's default) | Every case: domain 0 or 1's packet payload in bytes. Each domain sends packets of its own payload; where the peer's are smaller, the cable routers split them. |
| `FUSED` | `0` | Value of `TT_INTER_DOMAIN_FUSED`. |
| `TT_INTER_DOMAIN_FUSED` | `0` | Traffic cases and `RelayingPlanes` with `1`: each packet's write is fused with a semaphore increment, and the semaphore must equal the packets sent (with `0`, it must stay 0). |
| `TT_INTER_DOMAIN_AS_FOUND` | unset | `RelayingPlanes` and `SplitCreditOrder` with `1`: the topology's own mismatches, no knob. |
| `TT_INTER_DOMAIN_EXPECT_Z_AUX` | unset | `RelayingPlanes` with `1`: a Z aux link must relay a stream. |
| `TT_METAL_ENABLE_FABRIC_MESH_PASS_THROUGH` | unset | Set (any value): VC1 pass-through on any graph. |
| `TT_METAL_FABRIC_TELEMETRY` | `chips=all;eth=all;erisc=all;stats=BANDWIDTH` when `TEST` can select `AllAtOnce` or `SplitCreditOrder`, else unset | `AllAtOnce`, `SplitCreditOrder` and the `RelayingPlanes` probes read router bandwidth telemetry; the full set overflows the router binary. |

Without `TT_METAL_ENABLE_FABRIC_MESH_PASS_THROUGH`, the fabric builder selects VC1 pass-through only when an MGD's
meshes are more than one inter-mesh hop apart (the quad descriptors). With pass-through, `Sanity` and `AllPairs` send
from each mesh over every cable of its inter-mesh component, not only its own mesh's and its neighbours'.

CI also sets `TIMEOUT=150 TT_METAL_OPERATION_TIMEOUT_SECONDS=60` so a hang ends inside the CI job timeout with logs.

### On a Galaxy

```bash
./tests/tt_metal/tt_fabric/inter_domain/run_inter_domain_galaxy.sh [split] [relaying] [passthrough]
```

runs suites of launcher cases on one Blackhole Galaxy, two domains of half the Galaxy each, a long-edge tray pair
apiece (all three suites without arguments, about a minute a case):

| Suite | Cases |
| --- | --- |
| `split` | `dual_2x4` domains: equal packets, mismatched both ways and fused, uneven pieces, `AllAtOnce` with routes checked, and pieces smaller than the header within the peer's VC2 receiver slots. |
| `relaying` | `RelayingPlanes` on `dual_2x4`: the Galaxy's own 4-link sides build aux routers (scenario 3, `TT_INTER_DOMAIN_AS_FOUND=1`), and plane 1's links down (scenarios 1 and 2), each with split packets and a short final piece. |
| `passthrough` | VC1 pass-through: `quad_1x4` and `mixed_2x4_1x4_1x4`, `Sanity`, `AllPairs` and `AllAtOnce`, on long-edge domains and then on short-edge ones (the other tray pairing, which puts the A8-A8 pair inside each domain). |

It reads the Galaxy's links with `build/tools/umd/topology`, and `galaxy_layout.py` picks each layout's device lists
for the Galaxy's revision and orientation (the tray pairs on the long edge differ between Rev A/B and Rev C, and the
short edge pairs the others) and checks that every mesh and connection is linked as its descriptor needs. Each case's logs are in `OUT/<case>` and `OUT/summary.txt` has a line
per case. A failed bring-up leaves ethernet cores stuck until the Galaxy is reset, so it stops at the first failure.
`TIMEOUT` (default 600) applies to each case.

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

Each connection in `Sanity`, `AllPairs`, `AllAtOnce`, `PeerDrops*` and the lifecycle cases exchanges
planned transfers before dispatch. Each receiver compares the submissions with the plan and checks every payload against
the sequence, both epochs, round, sending domain and full 64-bit endpoint IDs. The first idle flow counts for
each local ASIC and channel apply until that mesh closes. For `TEST=RepeatedReconnect`, check sequences 1, 2 and 3 with both epochs fixed at 1.
The launcher fails if any rank logs `no disconnect from the peer, forcing`, even if gtest passes.

A run passes only if all of these hold:

1. The script exits 0 and prints `domain 0 (...), domain 1 (...) rc=0, logs in <OUT>`.
2. Every rank log has a matching `[       OK ]` for every selected case. The launcher rejects missing results,
   failures and unexpected skips. With `TEST='*'`, `RelayingPlanes` and `SplitCreditOrder` may skip when their
   prerequisites are absent.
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
