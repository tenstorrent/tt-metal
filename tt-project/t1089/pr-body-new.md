A MiniMax-H3 call does its host torch work as many small ops. Each opens an OpenMP region on every CPU and waits for its slowest thread, so one busy CPU stalls every op. This PR runs the call on at most 8 torch threads.

### What changes

- `cap_torch_threads(limit)` in `models/tt_dit/utils/torch_threads.py` lowers torch's thread count for a block or decorated function, then restores it, never raising a lower count. `cap_torch_threads_to_half_the_cpus` now wraps it, unchanged.
- `MiniMaxH3Pipeline.__call__` gets `@cap_torch_threads(8)`; the Turbo, Fast and PDD pipelines call it through `super()`. Half of a 64-CPU host is still 32 threads: on a loaded host the preamble builders took 188 to 241 ms there, 32 ms at 8.

No flag: the cap changes how many threads compute, not what. Main is merged at `32bf00314244`; the diff is 3 files, +33/-9.

### Tests and CI

- CPU: `test_torch_threads.py` 10 passed, `test_minimax_h3_hyperflow.py` 24 passed, on the earlier head `1b93111a0417` against an `ltx-rt` ttnn build.
- On this head (`aee545deaf5a`), `(Tier 1) Models Unit Tests` with `model=minimax-h3` [passed](https://github.com/tenstorrent/tt-metal/actions/runs/46643011490): the component unit tests `[bh_sc1]` and the Memory Test `[wh_llmbox]`. The Memory Test [failed](https://github.com/tenstorrent/tt-metal/actions/runs/46093269520) on the earlier head, as on main then; main's #66945 fixed it. Static checks [passed](https://github.com/tenstorrent/tt-metal/actions/runs/46612112221).
- PR Gate skips on a draft; started by hand on the earlier head, it [passed](https://github.com/tenstorrent/tt-metal/actions/runs/46093259820).

### Evidence

Measured on `ltx-rt`, not main, on a 64-CPU Blackhole Galaxy (4x8): the same 24 requests of a pruned 4-step H3 checkpoint at 32 threads and at 8.

- Bit-identical output: video and audio sha256 match on all 24 pairs.
- Denoise preamble: 0.2835 s to 0.1665 s per clip. Wall time: 11.102 s to 10.890 s, lower on all 24 pairs. Steady step time: unchanged.

Only the CI jobs above ran on main; no speed was measured there, so the gain may differ.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

[Authored by AI]
