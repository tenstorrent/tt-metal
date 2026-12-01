Every MiniMax-H3 request rebuilds the denoise preamble's RoPE tables and index tensors on the host and uploads them again, although they depend only on the request's shape. This PR keeps them on the devices for the next request of the same shape.

### What changes

- `_BucketState` records the shape its tensors were last written for. When the next request on that rung has the same key, `_denoise` skips the host build and the upload.
- The key is the packed layout's digest (new `MiniMaxH3PackedSequence.digest()`), rung, VSA grid, conditioning spec, caps, targets and mixed-tile limit.
- `StateTensor.keeps_value`: a trace replay may overwrite buffers allocated after its capture, so only a tensor bound while no trace was live is reused.

No flag; output unchanged. The head merges main at `6e05edfdd307`; the one conflict, in `pipeline_minimax_h3.py`, keeps main's VSA path and residency manager.

### Tests

On head `a428516beb69`:

- The 3 new tests in `test_minimax_h3_shape_cache.py` passed in CI on `[wh_n150]` (658 passed, 3755 skipped; main's same job: 655 passed) and on the development host (CPU).
- Tier 1 `minimax-h3` [CI](https://github.com/tenstorrent/tt-metal/actions/runs/46607724301): 9 jobs passed, 8 skipped, 0 failed.
- Tier 1 `dit-common` [CI](https://github.com/tenstorrent/tt-metal/actions/runs/46652176674) (`models/tt_dit/tests/unit/`), second attempt:
  - `[wh_n150]` passed. Its first attempt ran no test: the runner failed in "Set up runner".
  - `[bh_quietbox_2]` failed as on main: it hit its 115 min limit, with `test_group_norm[blackhole-8-input_shape5-1-fabric1d-mesh_device0]` failing (`TT_FATAL` at `groupnorm.cpp:322`), both as in main's newest [scheduled CI](https://github.com/tenstorrent/tt-metal/actions/runs/46573192284).
- Static checks passed; the PR gate skips drafts.

### Evidence

On `ltx-rt`, not main, on a Blackhole Galaxy (4x8) with the denoise traced: bit-identical output on 12 requests; the preamble drops from 0.298 s to 0.129 s on requests that reuse everything. Nothing here ran on a device on main; no speed was measured at this head.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

[Authored by AI]
