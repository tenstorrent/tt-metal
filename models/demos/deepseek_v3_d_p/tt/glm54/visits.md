# GLM-5.4 loop placement

The reference schedule runs 78 physical layers in 106 positions. The second pass revisits layers 26 through 53. A visit is a consecutive range of positions on one owner. A transport hop has no positions. The existing unrolled placement gives the two passes separate owners and hands off KVPE. PP2 and PP8 reuse the same physical blocks and KV on the return.

| Launcher config | Placement | Stage order per chunk |
| --- | --- | --- |
| `sc1` | One 8×4 reference | 0 |
| `sc4` | Original 8×4 stages, optional `glm54_u4` | 0, 1, 2, 3 |
| `sc1_rr` | Single 4×4 ring mesh, first 26 layers only, MTP off | 0 |
| `sc1_4x4` | `glm54_pp2`, cut before layer 40 | 0, 1, 0, 1 |
| `sc4_4x4`, `sc4_rr` | `glm54_pp8`, cuts before 13, 26, 33, 40, 47, 54 and 66 | 0, 1, 2, 3, 4, 5, (4), (3), 2, 3, 4, 5, 6, 7 |

The parenthesized stages forward the return using adjacent links. RR has 12 processes for eight stages. The two hosts on each odd stage split the mesh rows, mirror the same device work and report layer completions only from the leader. Both terminal hosts must report finite output.

All meshes keep the branch's common SP axis 0 and TP axis 1, including the ring probe. The original plan assumed SP axis 1. A different orientation would require coordinated changes to the cache layout, D2D segment mappers and model tests.

## Ownership and order

The standalone producer requires a completion drain for visits. The launcher enables it. A short warm-up or rewind count aborts submission and sends shutdown when requested.

* The producer sends one H2D record per chunk. A group has at most `PREFILL_INFLIGHT_DEPTH` chunks (1–4, default 2). A zero-length record closes a partial group before waiting for warm-up, draining or rewinding a slot. A rewind waits for previous completions even across a full group boundary. Shutdown follows the last closed group.
* A lane belongs to a single (slot, start, end) until its return. The owner saves its local top-k sets and the gate-1 result when needed. Every visit has its own trace controller and metadata. Copies outside capture restore the lane into fixed addresses. The physical weights, KV and window history belong to the owner for the whole request.
* The first visit embeds. The original loop input travels to gate 1. The gate owner retains the input to gate 2. MTP chunk IDs, lookahead IDs and provided levels accompany the activation through the return. The last visit runs the coda and MTP. A cut within a reuse group also forwards its seed indices on the first traversal.
* Each directed service has one credit. A round schedules at most one send and one receive per stage. The rank stages operands before granting a receive. Receivers copy out to lane storage, then both ends reclaim their links before reuse. Ranks agree on input count and on preparation and drain failures. This conservative schedule fences every round and drains groups completely.
* `PREFILL_VISIT_INTERVAL` replaces groups with a stream. A chunk is admitted every that many rounds and each visit has a fixed round after its chunk's admission (`STREAM_STARTS`, or `PREFILL_VISIT_STARTS`). Every stage repeats its own order and waits only for its own links, without agreement between ranks. Lanes follow from the rounds. The producer's empty record travels the same path as a chunk and ends the epoch. A failed visit marks the records behind it, computing stops, every link still drains, and all ranks raise at the end of the epoch. This covers failures on the host. If one host of a two-host stage skips a collective its peer has dispatched, the peer's devices stop and the watchdog ends the run. The return needs its own routers, so stages of one host in PP8 reject a stream.
* A stream makes a chunk's later visits wait for the next chunk's input. The producer must close the epoch before it waits for completions. A producer that stops without closing leaves the later visits to the watchdog.
* Explicit completion IDs support interleaved records. The trunk uses its pass positions 0–105, with MTP at 106–109 for four decode levels sharing one physical cache. The producer expects 110 completions per real chunk in that configuration. Control records have none.

## Checks

Run `models/demos/deepseek_v3_d_p/tests/glm54/visit_transport.py` with tt-run on the target fabric before loading a model. Use the launcher's mesh graph, stage hosts and runner exports, including MTP, tracing, the proposed visit plan and depth 4. The probe sends synthetic shards through the same directed services for groups of 1, 2, 3, 4 and 1 chunks. Every receiving host checks the generation, lane, source visit and local chip coordinates. On four 2×4 meshes, use the intra-Galaxy chain graph with SP 2, TP 4, chunk size 1,280 and `glm54_pp2`. The probe replaces its cuts with 26, 33 and 47 to exercise a two-hop return.

Use the GLM-5.3 read-only trunk and MTP caches, fixed token trace and seeded synthetic gates. For one Blackhole Galaxy with a one-host tt-run hostfile, run from the checkout in its test environment.

```bash
launcher=models/demos/common/prefill/runners/ci/run_multirank_pcc.sh
export PREFILL_NUM_USERS=1 PREFILL_PRODUCER_NUM_USERS=1
export PREFILL_REQUEST_LEN=5507
dir=$(mktemp -d)
for d in 1 1 2 4; do
    f=$(mktemp -d "$dir/d$d.XXXXXX")
    PREFILL_GLM54_KV_SNAPSHOT="$f/kv.pt" PREFILL_INFLIGHT_DEPTH="$d" bash "$launcher" glm54 sc1_4x4 || exit 1
done
PREFILL_GLM54_KV_SNAPSHOT="$dir/reference.pt" bash "$launcher" glm54 sc1
```

Use a fresh output path on the terminal host for every run. Each file holds the valid token positions and decoded first and last 64 rows of the final trunk and physical MTP caches, in token order. Compare the depth-1 repetitions before interpreting depth differences. The reference uses 5,120 tokens per chunk and the split runs use 2,560. Cross-mesh numerics can differ. The finite check alone gives no measure of agreement.

Unset the length and snapshot overrides for the 1,044,480-token request. The runner reports the largest free DRAM block per bank after capture and host-observed compute and transfer times per visit. The transfer interval includes reclaim and can include an opposing send. Neither timing isolates link bandwidth. Qualify the return path on the target topology before loading SC4 weights. Single-Galaxy tests cannot establish inter-Galaxy routing or capacity.
