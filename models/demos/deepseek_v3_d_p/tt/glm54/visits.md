# GLM-5.4 on 4×4 stages that visit the loop twice

GLM-5.4 runs layers 26–53 twice, so its 78 layers make 106 layer passes. `sc1` runs the whole model on one 8×4 stage, and `sc4` gives each pass its own stage. `sc4_rr` splits the model over eight 4×4 stages and runs both passes of a loop layer on the same one, so its weights and KV are stored once. A chunk (2,560 tokens) then visits the loop's stages twice. A visit is a consecutive range of passes on one stage.

| Launcher config | Plan | Layers per stage | Stage order per chunk |
| --- | --- | --- | --- |
| `sc4_rr` | `glm54_pp8` | 0–12, 13–25, 26–32, 33–39, 40–46, 47–53, 54–65, 66–77 | 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7 |

It has 12 processes: each odd stage spans two hosts.

## Order

* The plan is in the GLM-5.4 adapter, the order in `visit_plan.py`. A chunk is admitted every two rounds, and each of its visits has a fixed round after that. Every stage repeats its own order and waits only for its own links, without agreement between ranks.
* A stage sends at most once and receives at most once per round. A received chunk waits in the input buffers of the visit that will run it.
* A chunk's second visits run after the first visits of the next two chunks. When input stops, stage 0 therefore sends up to two fillers behind the last chunk. A filler takes a chunk's place in the order, and every stage passes it on without compute, KV or acks. The driver may wait for a single chunk.
* Stage 0 sends a filler when no input has arrived for 2 ms. It compares the byte count of the H2D service on its first chip with what it has read. With no chunk in flight it blocks on the next input.
* An empty record from the driver ends the epoch. It follows the chunks through every visit.
* The driver must wait for all completions of a slot before it reuses the slot.

## State

* The stage owns the weights, KV and window history. Each visit has its own trace and metadata.
* What a chunk needs in its second visit is saved outside the trace, in a lane that belongs to the chunk from the first visit to the last: the stage's top-k sets and, on gate 1's stage, the input to gate 2.
* The activation travels with the MTP token IDs. The original loop input goes along up to gate 1, and top-k indices where a cut falls inside a reuse group. The last visit runs MTP.
* Layer completions carry the pass position 0–105, then MTP's seven decode levels 106–112. Records of different chunks can interleave.

## Return to the first loop stage

Over the fabric the return would cross two busy stages, so stage 5's hosts read the activation from the device and send it over TCP to stage 2's host (`host_return.py`, on `PREFILL_LOOP_RETURN_INTERFACE`).

## Failures

* A failed visit marks the records behind it. The ranks stop computing, keep every link moving, and all raise at the end of the epoch.
* On a stage with two hosts, a host whose visit fails exits at once, and the launcher stops the other ranks. Its peer would otherwise wait for it in the next collective.
* The return to the first loop stage waits at most `TT_PREFILL_LOOP_RETURN_TIMEOUT_SECONDS` (8) for a peer.
* A stopped device or a driver that never closes its stream is left to the launcher's stall watchdog. `TT_PREFILL_STAGE_HANG_DETECTION_ENABLED=1` also prints the stacks of a visit that takes too long.

## Differences from GLM-5.3 on 4×4 stages

* GLM-5.3 has no loop. Each stage is visited once and its plan is only a layer split (`glm53_4x4.json`).
* Visits ack layers from the host (`PREFILL_LAYER_ACK_D2H=0`), GLM-5.3 from the device. A device record has no layer ID, and its place in the sequence does not identify it when visits interleave chunks.
* The CI summary times each visit, not each stage.
* Media is refused.
* No golden trace exists for this placement. The launcher checks completions, finite output and speed (`perf_baselines.json` `glm54/sc4_rr`), not PCC.
