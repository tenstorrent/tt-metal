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

The `InterDomain` and `InterDomainCleanup` hardware fixtures and the host-only
[`InterDomainProtocol`](test_domain_protocol.cpp) suite share [`DomainProtocol`](domain_protocol.hpp).
In `InterDomain`, every connection attempt consumes a sequence starting at 1, even when both mesh epochs stay unchanged.
Lifecycle events carry the sequence and sender epoch. Record headers carry the sequence, both epochs in domain
order, record kind and count. Before traffic or mesh retirement, both leaders confirm validation
of `Connected` or `Disconnected` on all local ranks. The peer deadline bounds the acknowledgement exchange.
The reopening side sends `Up` once before exchanging records, without waiting for a reply.

A missed peer deadline stops the job. MPI can still own a send or receive buffer, so the rank cannot
retry or unwind safely. The job timeout also bounds local collectives.

The host tests run without opening devices. With one rank, the payload, idle-count and link protocol checks run
and the seven MPI exchange tests skip. The link tests cover stale IDs and delayed write completion. The source drop
tests cover its request numbering and check the ring test the routers answer by against a list of slots.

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
invocations are in `tests/pipeline_reorg/fabric_tests.yaml` (`BH fabric inter-domain sanity`).

Before launching, check that the device ids exist and are linked as the MGD says (`tt-smi -ls`), and that no other job
holds them.

### Test cases

Set `TEST` to a pattern under `InterDomain.` (default `Sanity`). `RelayingPlanes` skips unless one of its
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
| `PeerDropsAChipPastItsMesh` | Each exit sends to a chip one past the end of each peer mesh. Use multiple meshes (`0:1 2:3`) to exercise the per-mesh bound. |
| `PeerDropsALandingOutsideTheDomain` | Each exit sends to an invalid mesh. |
| `PeerDropsAMalformedPacket` | Each exit sends an unsupported send type and a scatter write whose first chunk exceeds its payload. |
| `ConnectTimeoutRestoresPeer` | Zero is rejected without changing the port. After an idle disconnect, each host tries to connect while its peer waits. The failed request is acknowledged, the old peer ID survives and a fresh round succeeds. |
| `DropsAFailedSource` | Between two connections that deliver everything, each domain drops all the other sends (`drop_inter_domain_source`): its senders finish, nothing lands, and `refused_packets` rises by the exact number of packets or pieces. Every rank of a domain takes part. Run it with several meshes (`0:1 2:3`), several host ranks (`0/1 2/3`) and unequal packet sizes (`PAYLOAD_B=1088`). |
| `RelayingPlanes` | Routing plane mismatch: every routed port, live or relaying into a live one, carries streams into the peer domain intact. In a first round each domain drops the other's streams, and in the others every router answers a drop of a third domain after relaying, splitting or scattering. With bandwidth telemetry, a last round of single probes checks which plane each lands on. |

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

### Multi-mesh drain

Run the two-mesh recovery case with one chip per mesh and two MPI ranks in each domain.

```bash
TEST=InterDomainRecovery.MultiMeshDrain \
  tests/tt_metal/tt_fabric/inter_domain/run_inter_domain_sanity.sh 0:1 2:3 \
  tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/dual_1x1_domain.textproto
```

The port owner counts the exit chip once. With the other mesh's marker withheld, the counter must stay
at 1 of 2 across a retry and reconnect must fail. The test releases an old request before its marker,
checks that the exit router drops it, then reconnects and verifies fresh payloads and exact semaphore counts.

For a coordinated drain, all ranks in the recovering domain stop new submissions and keep their
`InterDomainPeerDrain` objects through retries. `begin()` checks the full set of mesh and chip IDs and
shares the initialized port waves. Each rank calls `claim_marker` once for each local non-exit chip and
wave. Only a successful claim authorizes a marker on that producer's original connection and routing plane.
Retry `confirm()` on the same objects. A claim alone cannot complete a wave. The exit router must receive
the in-band markers. The peer domain does not participate in these collectives.

### InterDomainCleanup

Run a case from [test_inter_domain_cleanup.cpp](test_inter_domain_cleanup.cpp) with its suite name, for example
`TEST=InterDomainCleanup.WorkerKeepsItsConnection`. Use one mesh and one host rank per domain with a router.
Both ranks use the launcher's MPI sub-contexts. For cleanup, devices A have domain ID 1 and devices B
have domain ID 2. `TT_INTER_DOMAIN_FAILED_ID` selects the simulated failure (default 2).
The hosts exchange port and receive metadata, synchronize named steps and compare packet counts over MPI
even when a test pauses the fabric routers. Both peers check the attempt, epochs, step number and name.
A missing peer times out after five minutes per cleanup exchange. The overall job timeout still applies.

For delivery checks, the worker tests wait for the expected fused arrival count and verify the payloads.
Requests across a reset use separate regions. A pause in incoming traffic alone cannot establish completion.

`BlockedWorkerWithFragmentedWrites` sets both payload limits itself. The smaller limit follows
`TT_INTER_DOMAIN_FAILED_ID`. Run both directions with one chip or two chips per domain.

```bash
for failed in 1 2; do
    TT_INTER_DOMAIN_FAILED_ID=$failed TEST=InterDomainCleanup.BlockedWorkerWithFragmentedWrites \
        tests/tt_metal/tt_fabric/inter_domain/run_inter_domain_sanity.sh 0 1
done
```

| Case | What it checks |
| --- | --- |
| `CleanupAfterReceiverStall` | Forwarded sends finish while the peer routers are paused. In drain, every non-exit chip sends a batch immediately followed by its marker on the same connection. The test checks the marker readback, counts every drop and checks for stale traffic after reconnect. The healthy side needs at least two chips. |
| `BlockedWorkerKeepsItsConnection` | A direct worker exhausts its credits while the peer is paused. On one open connection it recovers all credits in drain, delivers a second request exactly once after reconnect and closes. |
| `BlockedWorkerWithFragmentedWrites` | With the peer paused, 1,024-byte fused writes split across two 512-byte slots each. Force must unblock the worker in drain. On the same open connection, 128 whole 512-byte writes must land after reconnect and return every credit. |
| `WorkerKeepsItsConnection` | A worker recovers all credits, stays open across a graceful reset and sends again. A worker blocked in `NOTIFY_HOST` closes after force. With a parked peer, blocked exit and forwarding workers also close. |
| `CallsInDrainChangeNothing` | Cleanup ignores an unknown peer before and during service. Cleanup and disconnect leave never-connected and gracefully disconnected ports unchanged. |
| `CleanupIdle` | Idle cleanup preserves drop counts. A coordinated drain checks the full target, rejects stale or foreign claims and preserves issued claims across a retry. |
| `CleanupRefusesASubmesh` | Passing a submesh fails before any port changes. |
| `InvalidSourceStopsLink` | The host edits announced slots on a paused receiver. It checks the first invalid ID, 255 and the highest valid ID, credits, fused writes, termination and traffic after recovery. Two chips on the sending side exercise two outstanding channels and an idle channel zero. |
| `DisconnectTimeoutNotifiesTheHost` | A missing peer marker puts the router in `NOTIFY_HOST`. A late marker cannot release it. |
| `CleanupConfirmsWithMarkers` | Reconnect stays blocked until all markers arrive and the host records the drain. A marker sent with a zero payload returns the count read before its increment. The healthy side needs at least two chips. |
| `CleanupCountsPacketsFromTheFailedDomain` | Incoming traffic in `DRAIN` raises the receiver drop count and blocks reconnect. The failed side needs at least two chips. |
| `ReconnectWhileThePeerStillSends` | The receiver counts old-session drops in `CONNECT` while it waits for the peer handshake. |
| `DisconnectWaitsForTheNewSessionsPeer` | After reconnect, the host injects the previous nonzero disconnect marker. The router times out while the peer withholds its current marker. |

### InterDomainSourceDrop

These cases, in the same file and with the same setup and `TT_INTER_DOMAIN_FAILED_ID`, have the failed domain send and
the healthy domain drop its packets with `drop_inter_domain_source`. Name one case per run: the launcher rejects a skip,
and a case skips, saying what it needs, on a layout that lacks its path.

```bash
TEST=InterDomainSourceDrop.StartsMidStream tests/tt_metal/tt_fabric/inter_domain/run_inter_domain_sanity.sh 0,1 2,3 \
    tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto
```

"Forwarding" below is a healthy domain of two chips or more with a cable into a chip other than its first.

| Case | What it proves | Layout |
| --- | --- | --- |
| `DropsUntilEnded` | A batch sent during the drop finishes at its senders and none of it lands. The batches before and after it land whole. | Forwarding |
| `SteadyTrafficFromAnotherDomainNeitherWaitsNorDelays` | Drops of a domain that sends nothing return repeatedly while the peer streams over the same hops. Every packet of the stream lands. | Forwarding |
| `StartsMidStream` | After a drop that starts during a stream has returned, nothing lands and no router inside the domain has a packet left to refuse. Arrivals and refusals add up to the packets sent. | Forwarding |
| `WaitsForPacketsHeldInside` | The landing router does not answer while the next router holds its packets. | Forwarding |
| `WaitsForPacketsHeldPastTheFirstHop` | Nor does a router without an inter-domain link that forwarded them on. | A cable two VC2 hops from the healthy domain's first chip: a 1x3, or a 2x2 with a cable at the far corner |
| `WaitsForPacketsHeldInTheReceiveRelay` | Nor does an auxiliary router while the owner of its plane holds what it relayed. | Two chips or more, `TT_INTER_DOMAIN_ROUTING_PLANES_<healthy domain>` below the cables on a side |
| `WaitsForPacketsHeldInTheScatterBank` | Nor does a landing router while its partner plane holds what it scattered. | Two chips or more, `TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES` with a live cable left on the side |
| `ReplacesAFailedDomain` | The peer's routers stop for good with packets held inside the healthy domain. A forced landing router waits for them in `DRAIN` too. After the drop the port refuses the same ID, and after its end it reconnects without a loss. | Forwarding |
| `SparesAnotherDomain` | A second cable carries traffic under another domain ID, all of which lands while the first cable's is dropped. | Two forwarding cables |
| `ConnectRefusesWhileAnotherRouterDrops` | After an end that one router did not finish, an idle port that did finish refuses the ID. | Two chips or more in the healthy domain |
| `RefusedCallsChangeNothing` | A submesh and a bad timeout change no router. Idle routers in `DRAIN` answer every call with its own number. | Any |

The `WaitsForPacketsHeld*` cases do not depend on timing. They pause the routers after the slots in question, and
require the call to throw and to name a running router before them that has seen the request (it refuses packets) and
not answered it. Then a retry, and in a second pass an end, must take no answer to that call. When the retry returns,
arrivals and refusals add up to the packets sent, so none is still held.

A drop counts in `refused_packets` on the router that dropped the packet, which need not have an inter-domain link.
The cases read the refusals as soon as a call returns and the arrivals 1 ms later: a NoC write that a router had
issued to its own chip before it answered can still be on its way at the return, by contract.

### Drains and faults

`BlockedWorkerKeepsItsConnection` uses one cable. The other chips in the healthy domain post their drain
markers while the exit worker holds its connection open with all credits returned.

Poll `get_inter_domain_control(port)` while traffic is active. An invalid peer source channel stops the
link in `NOTIFY_HOST` without acknowledging or crediting the slot. The first offending ID is in
`invalid_source_fault` (zero means none). A graceful disconnect reports that ID and the peer domain.
Run `force_disconnect_inter_domain_peer` on both hosts to release outstanding sends and confirm each drain
before reconnecting. The ID survives cleanup and clears at the receiver handoff of the next connect attempt.

On the exit chip, the final intra-mesh or inter-mesh router recognizes a drain marker by the live port's
reserved payload and count addresses, a 16-byte fused write and a flushed increment of one. It reads the
count on the same NoC and static VC as earlier forwards to that port. Only after the read completes does
it deliver the marker, with the sampled count in the first payload word. The read orders both posted data
and stream doorbells before the increment. The exit router can still be consuming the committed slots.

Drain confirmation covers outbound traffic. `drop_inter_domain_source` covers the packets the failed domain sent: once
it has returned on every rank, none is moving between two routers. Writes and increments a router had already issued to
its own chip can still land. Wait for separate evidence of completion before reusing those buffers or completion
counters. For a failed domain, force its ports, drop and drain its packets, end the drop on every rank, then reconnect.
A rank that still drops the ID loses the new peer's packets with no error, and a connect sees only its own rank's
routers.

A router in `DRAIN` that takes an auxiliary router's packets still lands and forwards them. They do not wait for its
next connection.

### Environment

| Variable | Default | Effect |
| --- | --- | --- |
| `TEST` | `Sanity` | gtest filter suffix under `InterDomain.`, or with a `.` the whole filter (`InterDomainCleanup.<case>`). |
| `OUT` | `mktemp -d` | Log directory. |
| `TIMEOUT` | `600` | `tt-run --job-timeout`, seconds. `tt-triage` runs 30 s before it. |
| `TT_INTER_DOMAIN_FABRIC` | `FABRIC_2D` | `FabricConfig` name, e.g. a torus config. |
| `TT_INTER_DOMAIN_ROUNDS` | `2` | Connect / send / verify / disconnect rounds for ordinary traffic cases. Lifecycle cases have fixed lengths. |
| `TT_INTER_DOMAIN_DEADLINE_S` | `30` | Seconds per `InterDomain` wait for data, idle routers or a peer exchange, including mesh reopen. |
| `TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS` | `30000` | Router sync timeout (the fabric's default is 10000). Ranks compile their router kernels independently, so on a cold JIT cache a larger mesh's routers can start 12-20 s after its neighbours'. |
| `TT_INTER_DOMAIN_FAILED_ID` | `2` | `InterDomainCleanup` and `InterDomainSourceDrop`: the domain (1 or 2) that plays the failed one. |
| `INTER_DOMAIN` | `1` | Value of `TT_METAL_FABRIC_INTER_DOMAIN`. |
| `TCP_INTERFACE` | `lo` without `--hosts`, else unset | Passed to `tt-run --tcp-interface`. |
| `TT_METAL_CACHE` | `~/.cache/tt-metal-cache` | JIT cache root; each world rank builds in `<root>/r<rank>`, reused across runs. Two runs at once on one host need different roots, and with `--hosts` the root must be at the same path on every host. |
| `TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES` | unset | `RelayingPlanes`: planes whose inter-domain links are taken down, e.g. `2,3` with 4 links per chip pair. Each end numbers its planes in its own channel order, so the value names the same cable at both ends only where the wiring keeps that order (a Galaxy); a cross-wired P300 QuietBox reverses it. |
| `TT_INTER_DOMAIN_ROUTING_PLANES_<domain>` | unset | Every case, the cleanup and source drop suites included: domain 0 or 1 routes on this many planes (1 to 255); `RelayingPlanes` runs scenarios 3 and 4 with it. |
| `PAYLOAD_A`, `PAYLOAD_B` | unset | Set `TT_INTER_DOMAIN_PAYLOAD_BYTES_0` and `_1`. |
| `TT_INTER_DOMAIN_PAYLOAD_BYTES_<domain>` | unset (the fabric's default) | For the traffic and recovery suites, domain 0 or 1's packet payload in bytes. Each domain sends packets of its own payload; where the peer's are smaller, the cable routers split them. |
| `FUSED` | `0` | Value of `TT_INTER_DOMAIN_FUSED`. |
| `TT_INTER_DOMAIN_FUSED` | `0` | Traffic cases and `RelayingPlanes` with `1`: each packet's write is fused with a semaphore increment, and the semaphore must equal the packets sent (with `0`, it must stay 0). |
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

Each connection in `Sanity`, `AllPairs`, `AllAtOnce`, `PeerDrops*` and the lifecycle cases exchanges
planned transfers before dispatch. Each receiver compares the submissions with the plan and checks every payload against
the sequence, both epochs, round, sending domain and full 64-bit endpoint IDs. The first idle flow counts for
each local ASIC and channel apply until that mesh closes. For `TEST=RepeatedReconnect`, check sequences 1, 2 and 3 with both epochs fixed at 1.
A disconnect that gets no marker from the peer does not force: `disconnect_inter_domain` throws with the router in
`NOTIFY_HOST`, so the case fails.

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
