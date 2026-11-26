# Sparse Prefill Trace Status

## Implemented

- Persistent token-ID buffers for chunked prefill, including support for 2048-token input buffers.
- Optional persistent token input in the model prefill path.
- Persistent-input shape and metadata validation.
- Trace capture, replay, and release lifecycle helper.
- Conservative trace controller with eager fallback.
- Runtime QSA indexer key/block positions and persistent KV-cache write offsets.
- Trace-safe KV-cache write preparation and precomputed RoPE inputs for supported capture positions.
- PLE/n-gram host preprocessing and precomputed embeddings before capture.
- PLE convolution-history initialization and exact-path warmup before trace capture.
- Full-model sparse MoE prefill trace capture and replay on Galaxy Blackhole 8×4.
- Two-chunk trace continuity validation at positions 0 and 128 using separately prepared traces.
- Host-side controller, persistent-input validation, and Galaxy correctness/performance tests.

## Completed hardware validation

- Full-model sparse MoE trace capture and replay on Galaxy 8×4: **PASS**.
- Two-chunk trace continuity: **PASS**.
- Eager/traced output parity across 32 devices.
- Worst-row PCC: **0.999998** at position 0 and **0.999999** at position 128.
- Full-model benchmark: 10 successful replay iterations.
- Median traced replay latency: **15.516 ms**, compared with **145.755 ms** for the single eager baseline.
- Preliminary speedup: **9.39×**.
- Aggregate replay throughput: approximately **66K tokens/s** for 128-token chunks across 8 data-parallel rows.
- Stable replay performance: **15.540 ms p90**, **0.062 ms standard deviation**.

## Pending hardware validation

- Reusing a single captured full-model trace across changing runtime positions.
- Replay with changing expert routing and input contents.
- Repeated eager/traced parity after state resets and multiple replay cycles.
- Persistent device-buffer lifetime and allocator stability, including PLE, GDN, and KV-cache state.
- Trace region memory requirements and long-running resource stability.
- Full-model traced prefill with 2048-token chunks and 512-expert configurations.
- Multi-chunk traced execution across QSA budget boundaries and final padded-chunk replay.
- End-to-end TTFT and memory benchmarking across representative input lengths.

## Pending implementation and follow-up optimizations

- Generalized multi-position trace reuse with validated runtime position updates.
- Trace-safe recurrent-state reset and continuation across independent requests.
- Full integration of multi-chunk and final padded-chunk trace replay into the serving path.
- Double-buffered n-gram overlap.
- Trace memory optimization and broader performance benchmarking.

These remaining items do not block merging the currently validated, conservatively gated prefill trace functionality. Unsupported or unvalidated configurations continue to use the eager prefill path.

## Safety policy

The existing eager prefill path remains the reference implementation.

Full-model trace replay must not be enabled for unvalidated configurations until all relevant position-dependent operations, device-buffer lifetimes, and state transitions are verified.

Passing single-position and separately captured two-chunk tests does not establish correctness of generalized multi-position trace reuse.

A passing host-only test does not establish device trace correctness.
