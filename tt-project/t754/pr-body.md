Adds an opt-in environment variable, `MINIMAX_H3_SDPA_MM_FIDELITY`, that sets the math fidelity of the two matmuls inside MiniMax H3's ring attention (QK^T and softmax @ V). Unset, the op keeps its HiFi2 and nothing changes. Set to `LoFi`, a 10Eros H3 clip came out 12 to 13% faster in our measurements on the `ltx-rt` branch, with slightly softer frames.

### What changes

- `MiniMaxH3Attention` reads `MINIMAX_H3_SDPA_MM_FIDELITY` once when it is built and passes it as `matmul_math_fidelity` in the `SDPAProgramConfig` of the ring joint SDPA op, at both places that build one. The non-ring configs still pass `None`.
- The value is the exact `ttnn.MathFidelity` name: `LoFi`, `HiFi2`, `HiFi3` or `HiFi4` (case matters). For example, `MINIMAX_H3_SDPA_MM_FIDELITY=LoFi`. Any other value raises an `AttributeError` when the model is built.
- Only the ring joint SDPA path honours the flag. The exp ring path (`use_exp_ring_sdpa`: Blackhole, TP=4, SP=32, fixed length) does not pass it.
- `models/tt_dit/models/MiniMaxH3.md` lists the flag under Precision.

No default changes. Making LoFi the default for pruned checkpoints comes later, after its own quality check.

### Tests

The flag has no CPU test. Its evidence is the device measurements below. The repo's pre-commit hooks pass on the two changed files.

### Evidence

Measured on FastH3's `ltx-rt` branch, not on main, on a Blackhole Galaxy (4x8), with 10Eros H3 (a pruned H3 checkpoint) in text-to-video (t2v) and first/last-frame-to-video (fl2v). HiFi2 against LoFi, 5 seeds and 2 prompts per mode:

- Wall time per clip: t2v 11.15 s to 9.69 s, fl2v 13.40 s to 11.79 s.
- Step time, from an earlier run on the same box (5-step schedule, 4 timed steps): t2v 2258 to 1901 ms per step, fl2v 2676 to 2256 ms per step.
- VBench: all 10 rows (5 dimensions in 2 modes) are within HiFi2's seed-to-seed spread.
- Audio: a LoFi clip is closer to the HiFi2 clip of the same seed than another HiFi2 seed is (log-mel distance), and 13 of 16 audio rows are within the seed spread.
- The output is not bit-identical. Frames are slightly softer in every clip, about what a 0.35 px blur does (Laplacian variance 9% lower in t2v, 14% in fl2v). That is inside the seed spread, and we saw no fault in whole frames or 1:1 crops.

Nothing in this PR ran on a device on main, and no speed was measured on main.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

[authored by AI]
