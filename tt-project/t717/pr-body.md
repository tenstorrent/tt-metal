Every MiniMax-H3 request rebuilds the denoise preamble's RoPE tables and index tensors on the host and uploads them again, although they depend only on the request's shape. A server that gets the same shape over and over pays that cost on every request. This PR keeps those tensors on the devices and lets a request of the same shape reuse them.

### What changes

- `_BucketState` records the shape its tensors were last written for (`shape_key`). When the next request on that rung has the same key, `_denoise` skips the host build and the upload of the RoPE cos/sin tables, the AdaLN indices, the tile-row map pair, the timestep-slot indices and the assembly indices. The three shared index tensors (logical length, video and audio output indices) are reused the same way.
- The key is the packed layout's digest (new `MiniMaxH3PackedSequence.digest()`, a sha256 over every field), the rung, the conditioning spec, the caps, the video and audio targets and the mixed-tile limit. It hits only when canvas, frame count and prompt token count all repeat; any other request rebuilds exactly as before.
- `StateTensor.keeps_value` says whether a buffer can still be trusted. A trace replay may overwrite any buffer allocated after that trace's capture, so a tensor is reused only if it was bound while no trace was live (`Tracer._traces_live` all zero); otherwise it is rewritten as before.

No flag: the reuse is on by default, and the output does not change.

### Tests

`models/tt_dit/tests/unit/test_minimax_h3_shape_cache.py` (CPU, no device), 3 tests: the digest separates shapes, `keeps_value` is true only for a buffer bound before any trace, and a rung holds only its own shape. They pass, as do the existing `test_packing_minimax_h3.py` tests (39 passed, 5 skipped for the missing diffusers branch). These ran with this branch's Python against a ttnn build of the ltx-rt branch, since no build of this main commit was at hand.

### Evidence

Measured on FastH3's `ltx-rt` branch, not on main, on a Blackhole Galaxy (4x8), with the same 12 requests before and after the change:

- Output is bit-identical: the video and audio sha256 match on all 12 requests.
- On requests that reuse everything, the preamble drops from 0.298 s (0.20 to 0.39) to 0.129 s (0.12 to 0.14). Step time is unchanged.
- A request whose canvas, frame count or prompt token count differs from the last one on its rung gains nothing.

That measurement ran with the denoise traced. Main's 4x8 default runs the denoise untraced, so the gain there is not measured. Nothing in this PR ran on a device on main.

The port differs from the `ltx-rt` change in two places:

- `ltx-rt` asks its tracer registry whether a trace is live. Main has no such registry, so this PR reads main's own `Tracer._traces_live` count instead.
- `ltx-rt` drops the shape keys on a weight load. This PR leaves that out: on main the reused tensors belong to the pipeline, a DiT eviction frees only weights and nothing releases a `StateTensor`, so they are still correct after a reload. The drop would only switch the reuse off wherever the DiT is evicted per request.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

[authored by AI]
