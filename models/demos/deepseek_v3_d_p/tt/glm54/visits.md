# GLM-5.4 loop placement

The reference schedule runs 78 physical layers in 106 positions. The second pass revisits layers 26 through 53. A visit is a consecutive range of positions on one stage. The unrolled `sc1` and `sc4` placements visit each stage once, and `sc4` gives the two passes separate stages. The two placements below use 4×4 stages, 2,560-token chunks, and visit the loop's stages twice per chunk.

| Launcher config | Plan | Layers per stage | Stage order per chunk |
| --- | --- | --- | --- |
| `sc1_4x4` | `glm54_pp2` | 0–39, 40–77 | 0, 1, 0, 1 |
| `sc4_rr` | `glm54_pp8` | 0–13, 14–26, 26–32, 33–38, 39–45, 46–53, 51–64, 65–77 | 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7 |

A loop layer's weights and KV serve both passes on its stage. The edges of the PP8 loop are the exception, which balances the stages: stage 1 runs pass 1 of layer 26 and stage 2 its pass 2, and stage 5 runs pass 1 of layers 51–53 and stage 6 their pass 2. Those layers have weights and KV on both stages, and the pass-1 KV rows travel with the chunk.

`sc4_rr` has 12 processes for eight stages. The two hosts of each odd stage split the mesh rows, run the same device work and report layer completions only from the leader. Both terminal hosts must report finite output.

```bash
models/demos/common/prefill/runners/ci/run_multirank_pcc.sh glm54 sc4_rr
```

## Loop return

PP2 returns over the fabric link between its two stages. PP8's return from stage 5 to stage 2 would cross two busy stages, so it goes through host memory instead: stage 5's hosts copy the activation from the device, send it over TCP (`host_return.py`, on `PREFILL_LOOP_RETURN_INTERFACE`), and stage 2 writes it to the device when the second visit is due. Stage 2 already holds the chunk's record from the first visit.

## Ownership and order

The standalone producer requires a completion drain for visits. The launcher enables it. A short warm-up or rewind count aborts submission and sends shutdown when requested.

* The producer sends one H2D record per chunk. A zero-length record closes the group or the stream before a wait for warm-up, draining or rewinding a slot. A rewind waits for all previous completions.
* A lane belongs to a single (slot, start, end) from a stage's first visit to its last. The stage saves its local top-k sets and the gate-1 result when needed. Every visit has its own trace controller and metadata. Copies outside capture restore the lane into fixed addresses. The physical weights, KV and window history belong to the stage for the whole request.
* The first visit embeds. The original loop input travels to gate 1. The gate's stage retains the input to gate 2. MTP chunk IDs, lookahead IDs and provided levels accompany the activation through the return. The last visit runs the coda and MTP. A cut within a reuse group also forwards its seed indices.
* Each directed service has one credit. A round schedules at most one send and one receive per stage. The rank stages operands before granting a receive. Receivers copy out to lane storage, then both ends reclaim their links before reuse.
* PP2 runs in groups of at most `PREFILL_INFLIGHT_DEPTH` chunks (1–4, default 2). Ranks agree on the input count and on failures in every round, and drain a group completely before the next.
* PP8 streams. It admits a chunk every two rounds, and each visit has a fixed round after its chunk's admission (`visit_plan.py`). Every stage repeats its own order and waits only for its own links, without agreement between ranks. The producer's empty record travels the same path as a chunk and ends the epoch. A failed visit marks the records behind it, computing stops, every link still drains, and all ranks raise at the end of the epoch. This covers failures on the host. If one host of a two-host stage skips a collective its peer has dispatched, the peer's devices stop and the watchdog ends the run.
* A stream makes a chunk's later visits wait for the next chunk's input. The producer must close the epoch before it waits for completions. A producer that stops without closing leaves the later visits to the watchdog.
* Completion IDs are explicit, so records of different chunks can interleave. The trunk uses its pass positions 0–105, with MTP at 106–109 for four decode levels sharing one physical cache. The producer expects 110 completions per chunk in that configuration. Control records have none.

## Differences from GLM-5.3 on 4×4 stages

* GLM-5.3 has no loop, so its stages are visited once and its plan is only a layer split (`glm53_4x4.json`).
* Visits ack layers from the host (`PREFILL_LAYER_ACK_D2H=0`), GLM-5.3 from the device. A D2H record has no layer ID, and its place in the chunk's sequence does not identify it when a stage's visits interleave chunks. The host acks split each trace at every layer. Their cost is not measured.
* These placements have no golden trace, so the launcher checks completions, throughput and finite output, not PCC.

## Checks

* `test_glm54_visits_on_device` compares every block of both passes with the undivided model, bit for bit, on one Galaxy with random weights.
* `tests/glm54/decode_via_prefill/run.sh --pingpong` generates answers with the released weights through the PP8 placement on four Galaxies.
