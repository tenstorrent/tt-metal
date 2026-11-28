A MiniMax-H3 call does its host torch work as many small ops (the denoise preamble's index and RoPE builders, pads, casts). Each one opens an OpenMP region on torch's default of one thread per CPU and waits for its slowest thread, so a single busy CPU stalls every op. This PR runs the call on at most 8 torch threads.

### What changes

- `cap_torch_threads(limit)` in `models/tt_dit/utils/torch_threads.py`: lowers torch's thread count to `limit` for a block or a decorated function and restores it afterwards. It never raises a count the caller set lower, so a single-threaded server worker stays at one thread. `cap_torch_threads_to_half_the_cpus` now wraps it and behaves as before.
- `MiniMaxH3Pipeline.__call__` is decorated with `@cap_torch_threads(8)`. The H3 Turbo, Fast and PDD pipelines call it through `super()`, so they are capped too.
- Why 8 and not the half-the-CPUs cap the LTX and Wan pipelines use: half of a 64-CPU host is still 32 threads, and on a loaded host the preamble builders took 188 to 241 ms there against 32 ms at 8. 8 is also what the H3 VAE decode already sets for itself.

No flag: the cap is on by default. It changes how many threads compute, not what they compute.

### Up to date with main

The branch merges main at `4212b8a95a88`. There was one conflict, in `pipeline_minimax_h3.py`: main made `MiniMaxH3Pipeline` a `PipelineAPIMixin` subclass on the line right after this PR's `_CALL_TORCH_THREADS` constant. Both are kept, and the PR's diff against main is unchanged (3 files, +33/-9).

Main has no thread setting of its own on the call. Since this PR was opened, main put the half-the-CPUs cap on two VSA helpers the call uses (`build_vsa_geometry` and `VSAPrepass.update`, #66767). They are left as they are: a cap only lowers the count, so inside the call they keep it at 8, and they still cover callers outside it.

### Tests

`models/tt_dit/tests/unit/test_torch_threads.py` (CPU, no device): one new test, a function decorated with `cap_torch_threads(8)` runs at 8 threads from 64 and the count is restored. The existing tests in that file cover the rest through the half-the-CPUs wrapper (a lower count is left alone, nesting, exceptions). 10 passed. The existing `models/tt_dit/tests/unit/test_minimax_h3_hyperflow.py`, which imports both pipelines, gives 24 passed. Both counts are from the merged head. These ran with this branch's Python against a ttnn build of the `ltx-rt` branch, since no build of this main commit was at hand.

### CI

On this head (`1b93111a0417`):

- PR Gate, started by hand because it skips on a draft: [passed](https://github.com/tenstorrent/tt-metal/actions/runs/46093259820).
- `(Tier 1) Models Unit Tests` with `model=minimax-h3`: [one job failed](https://github.com/tenstorrent/tt-metal/actions/runs/46093269520).
  - `TT-DiT MiniMax-H3 component unit tests [bh_sc1]`: passed.
  - `Minimax H3 Memory Test [wh_llmbox]`: failed, with the same error as on main's scheduled runs ([main at `698a59b165ad`](https://github.com/tenstorrent/tt-metal/actions/runs/46060941920/job/140718790712)). Both of its tests stop within two minutes on `OSError: [Errno 30] Read-only file system: '/mnt/MLPerf/huggingface/tt_dit_cache/MiniMaxAI/MiniMax-H3/minimax-h3/vision_tower'`: the shared weights cache has no entry for the vision tower, so the warm-up converts it and tries to write it to the read-only mount. This PR touches neither the cache nor the vision tower.

### Evidence

Measured on FastH3's `ltx-rt` branch, not on main, on a Blackhole Galaxy (4x8) host with 64 CPUs. The same 24 requests (shape and seed pairs) of 10Eros H3 (a pruned 4-step H3 checkpoint) ran with the call at 32 torch threads and at 8:

- Output is bit-identical: the video and audio sha256 match on 24 of 24 pairs.
- The denoise preamble drops from 0.2835 s to 0.1665 s per clip (lower on 19 of 24 pairs; when nothing stalls, 32 threads is about 0.02 s quicker).
- Wall time per clip drops from 11.102 s to 10.890 s (lower on 24 of 24 pairs). Steady step time is unchanged (2.261 s against 2.262 s).

Apart from the CI jobs above, nothing in this PR ran on a device on main, and no speed was measured on main. Without the cap, main runs the call at whatever thread count the process has, so the gain there may differ.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

[Authored by AI]
