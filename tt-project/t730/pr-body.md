Adds an opt-in environment variable, `MINIMAX_H3_SDPA_MM_FIDELITY`, that sets the math fidelity of the two matmuls inside MiniMax H3's ring attention (QK^T and softmax @ V). Unset, the op keeps its HiFi2 and nothing changes. Set to `lofi`, a 10Eros H3 clip came out 12 to 13% faster in our measurements on the `ltx-rt` branch, with slightly softer frames.

### What changes

- `math_fidelity_from_env(var)` in `models/tt_dit/utils/tensor.py`: reads an environment variable as a `ttnn.MathFidelity` (`LoFi`, `HiFi2`, `HiFi3` or `HiFi4`, any case). It returns `None` when the variable is unset and raises on any other value.
- `MiniMaxH3Attention` reads `MINIMAX_H3_SDPA_MM_FIDELITY` once when it is built and passes it as `matmul_math_fidelity` in the `SDPAProgramConfig` of the ring joint SDPA op, at both places that build one. The non-ring configs still pass `None`.
- Only the ring joint SDPA path honours the flag. The exp ring path (`use_exp_ring_sdpa`) does not pass it.

No default changes. Making LoFi the default for pruned checkpoints comes later, after its own quality check.

### Tests

`models/tt_dit/tests/models/minimax_h3/test_sdpa_mm_fidelity_minimax_h3.py` (CPU, no device) is new: the parser maps the four names in any case, returns `None` when unset and rejects an unknown name, and the attention's program config carries the fidelity on the ring path and `None` off it. 8 passed. They ran with this branch's Python against a ttnn build of FastH3's tree, not a build of main. The repo's pre-commit hooks pass on the three files.

### Evidence

Measured on FastH3's `ltx-rt` branch, not on main, on a Blackhole Galaxy (4x8), with 10Eros H3 (a pruned H3 checkpoint) in text-to-video (t2v) and first/last-frame-to-video (fl2v). HiFi2 against LoFi, 5 seeds and 2 prompts per mode:

- Wall time per clip: t2v 11.15 s to 9.69 s, fl2v 13.40 s to 11.79 s.
- Step time, from an earlier run on the same box: t2v 2258 to 1901 ms per step, fl2v 2676 to 2256 ms per step.
- VBench: all 10 rows (5 dimensions in 2 modes) are within HiFi2's seed-to-seed spread.
- Audio: a LoFi clip is closer to the HiFi2 clip of the same seed than another HiFi2 seed is (log-mel distance), and 13 of 16 audio rows are within the seed spread.
- The output is not bit-identical. Frames are slightly softer in every clip, about what a 0.35 px blur does (Laplacian variance 9% lower in t2v, 14% in fl2v). That is inside the seed spread, and we saw no fault in whole frames or 1:1 crops.

Nothing in this PR ran on a device on main, and no speed was measured on main.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

[authored by AI]
