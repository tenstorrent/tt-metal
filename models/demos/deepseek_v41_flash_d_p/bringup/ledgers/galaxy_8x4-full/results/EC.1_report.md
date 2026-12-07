# EC.1: read a chunk's ids early for the engram chain (IV.1 fix 2): not built, no_gain

The pick: back to back, start a chunk's engram chain before the device reaches the chunk, by reading the engine
input's ids on a second command queue (or from the input write's own completion) instead of CQ 0 behind the
previous chunk (DS41-526, IV.1 section 3a). Switch named: IDS_READ_EARLY.

Result: no code change. Within the serving contract the idea cannot read the ids earlier than today in any case where
that would gain. In the one case where the read waits today, the b2b walls, an early read is correct only because of
how the test makes its inputs, so the gain would come from test traffic only (rule 20 d). No device run was made: the
facts below come from code and from recorded IV.1 numbers (rule 22).

## 1. There is no second command queue to read on

- The gate's mesh opens with the spec's `box.device_params` (testing/harness.py:open_mesh / the repo fixture). For
  galaxy_8x4 that is only `fabric_config` and `l1_small_size` (spec.yaml lines 23-60), so `num_command_queues` is 1.
- tt-d-gen's runner opens the mesh with `runner_utils.open_mesh_device` (runner_utils.py:113), with no
  `num_command_queues`. Serving has 1 CQ too.
- Both files are outside this step's paths, and the brief keeps the tt-d-gen contract unchanged. A second CQ also
  costs dispatch cores on every chip. That is an owner / spec decision, not a model change.

## 2. Even with a second CQ, the read cannot safely start earlier

- The contract gives the runtime a device tensor (`prefill_chunk` / `prefill_forward`, ADDING_A_PREFILL_MODEL.md).
  Its bytes are final in CQ 0 order. In serving, tt-d-gen's input is written by a device op on CQ 0:
  `inbound_socket_service_sync` (prefill_runner._h2d_drain_op).
- A read on CQ 1 must first wait for an event recorded on CQ 0 at the call. That event fires only after every program
  enqueued before it, which includes the previous chunk. So it completes exactly when today's CQ 0 read completes.
- Reading without that event is correct only if the caller wrote the input before it enqueued the previous chunk. The
  walls do: every engine input is made before the clock and synced
  (test_iv1_interleave / ladder_common.packed_b2b). The contract does not promise it, and serving does not do it.
  Taking the walls' order as a guarantee would make the gain test traffic only (rule 20 d).
- "The host side may already hold them": not in serving. tt-d-gen pushes the ids through the H2D socket into device
  DRAM. The model process gets only the device tensor (prefill_runner._socket_next). The ids are on the host only in
  the tests (make_input).

## 3. In serving, the ids read never waits behind a previous chunk

- `prefill_runner._socket_next` (prefill_runner.py:458-467) enqueues the drain op, then `_decode_metadata`
  (prefill_runner.py:324). That does a blocking `ttnn.to_torch` of the drained metadata, which waits for all earlier
  CQ 0 work: the previous forward and the drain.
- The sub-device manager is cleared (prefill_runner.py:1478), so the read stalls on every worker.
- There is no pipelining in the request loop (prefill_runner.py:1128-1226): one `_socket_next` and then one
  `_compute_and_send` per forward.
- So at every serving call CQ 0 is idle. The IDS_READ_ASYNC read completes in its own latency, and the chain starts
  at once. That is IV.1's "synced" shape:

| cell (IV.1 section 3a) | host in the L1 call, b2b / synced (ms) | device L1 -> L2, b2b / synced (ms) |
|---|---|---|
| 4x2k steady 51200 | 26.3 / 3.4 | 7.79 / 4.55 |
| 8x1k steady 131072 | 23.8 / 3.8 | 8.54 / 5.76 |
| single steady 131072 | 36.4 / 5.0 | 8.14 / 5.71 |
| 4x2k steady 262144 | 29.6 / 3.4 | 7.54 / 5.95 |
| 1x8k resumed 262144 | 41.1 / 5.2 | 8.27 / 6.23 |

- IV.1's line "This is also tt-d-gen's pattern, so it is a real serving cost" (IV.1_report.md section 3a) does not
  hold for today's runner. The layer-1 wait of DS41-526 exists only in the b2b walls, which queue chunk N+1 behind
  chunk N without the engine's blocking metadata read.
- What serving does pay instead is the whole host prologue with the device idle: IV.1's synced prologue, 1.8-3.5 ms
  a chunk. That is a runner property (the blocking metadata read), outside the model.

## Verdict

no_gain, with no on / off measurement. The change has no safe form that runs earlier than today, and in serving the
read already does not wait.

For the owner, if the b2b number is to become a serving number, two options:
- (a) the runner pipelines forwards: the next forward's metadata is read without blocking, or through a second CQ
  that tt-d-gen opens. With 2 CQs, the input's writer records an event right after its write, and the runtime
  receives that event (`prefill_chunk(..., input_ready=event)`). Then a CQ 1 read ordered on that event, not on the
  call point, is safe and starts early. Both are contract changes.
- (b) accept that the b2b walls overstate what the serving runner achieves by the prologue (1.8-3.5 ms a chunk),
  and gate on the synced shape.
