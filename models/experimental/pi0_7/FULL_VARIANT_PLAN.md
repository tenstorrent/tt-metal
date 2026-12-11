# π0.7 full variant: MEM history, subgoal images, RTC, CFG

Status 2026-12-11: torch reference and CPU tests are done (`full_variant/torch_pi07_full.py`,
`full_variant/test_torch_pi07_full.py`, 11 tests passing). On TT (16 chips, traced) the whole policy runs: 4 cameras ×
6 MEM history frames + 3 subgoal images + 6 history state tokens + training-time RTC + metadata CFG in **67.7 ms**
(46.2 ms per inference in throughput mode), actions PCC 0.99911 vs `sample_actions_full`
(`full_variant/test_pcc_pi07_full16.py`; post_mortem.md, 2026-12-11: 106.2 ms at first light, 88.0 ms with the MEM
frames on a row-0 chip pair). Each camera's MEM frames now run on 4 chips of the 16 (2 per row), the denoise chips
included: option C's vision split without its extra 16 chips (see Mappings).
Not yet: real π0.7 weights, the runtime loop, variable presence without rebuilds. This document gives the token and
FLOP budget, and a mapping proposal for the Galaxy.

The tt-opt hook blocks new files under `reference/` and `tests/`, so both files live in `full_variant/`. Run the
tests on CPU with:

```
PYTHONPATH=$PWD pytest -s --noconftest models/experimental/pi0_7/full_variant/test_torch_pi07_full.py
```

## 1. What the papers fix and what we assume

| Piece | Paper says | Reference implements | Assumption label |
|---|---|---|---|
| Cameras | up to 4 (front, 2 wrists, optional rear; the rear view is dropped with p = 0.3) | `images [B, N, K, 3, 448, 448]` | |
| History | up to 6 frames per camera, 1 s stride, "compressed to the same number of tokens as a single frame" | MEM encoder, only frame t = 0 leaves the tower | |
| MEM attention | every 4th ViT layer adds causal attention over time for the same patch; no new parameters; K = 1 equals the pre-trained ViT exactly | one softmax over {own frame's patches} ∪ {same patch, earlier frames} | MEM-ATTN (see below) |
| MEM time embedding | fixed sinusoid, e(0) = 0 | e(t) = PE(t) − PE(0), periods 0.2–100 s, added to the residual at temporal layers | MEM-PE, MEM-EMB |
| Past-frame drop | "in upper layers" | after the last temporal layer (layer 24 of 27, 1-based); configurable | MEM-DROP |
| Temporal layers | "every 4-th" | 1-based 4, 8, …, 24 → 6 layers | MEM-LAYERS |
| Subgoals | up to 3 (no rear), same encoder, 448 px, 256 tokens each | encoder with K = 1, after the observations | |
| Mask | obs bidirectional; subgoals bidirectional among themselves and attend obs; text causal after | `make_att_2d` with subgoals as a second block | |
| History states | one linear-projected token per history frame; masked when history is dropped | `states [B, Kh, 32]`, `state_valid` | STATE-CAUSAL: the states continue the causal stream |
| RTC | training-time action conditioning: the first d ≤ 12 tokens are clean committed actions with flow time "1" | per-token adaRMS time; RTC's τ = 1 (clean) = our t = 0; the prefix rows stay fixed | |
| CFG | ∇log π(a\|C) + β(∇log π(a\|C) − ∇log π(a\|C_uncond)), β ∈ {1.3, 1.7, 2.2}, on episode metadata | v = v_c + β(v_c − v_u) (`cfg_form="paper"`; `"standard"` = v_u + β(v_c − v_u)) | CFG-FORM: the equation is taken literally, so β = 0 is unguided |
| Prompt | `Task: …. Subtask: …. Speed: 8000. Quality: 5. Mistake: false. Control Mode: joint.` | `tokenize_prompt` returns cond / uncond ids and the shared head length | PROMPT-TOK: pieces are tokenized separately |

**MEM-ATTN.** App. C eq. 3 nests α(S = all, T = {}) around α(S = all, T = all). Neither literal reading works:

- Full space-time attention contradicts the stated O(Kn² + nK²) cost.
- Divided attention (a temporal step with its own residual, then a spatial step) breaks the K = 1 guarantee: with one
  frame the temporal step still adds out_proj(v).

The union of keys in one softmax is the only reading that meets all four constraints: the cost, the K = 1
guarantee, "additively adds attention over time", and no new parameters. `test_mem_k1_equals_siglip` checks the
K = 1 guarantee bit-exactly against HF SigLIP. AcastaPaloma made its own choices for the period range (0.2–100 s)
and for drop-after-the-last-temporal-layer; we reuse those two values as labelled assumptions (no code taken).

## 2. Tests (CPU, all passing)

| Test | Checks |
|---|---|
| `test_mem_k1_equals_siglip` | K = 1 MEM tower == stock SigLIP, `torch.equal`, real weights, 27 layers |
| `test_mem_attention_reduces_to_vit_attention` | the space-time attention kernel with one frame == HF attention (2e-5) |
| `test_mem_time_causal_and_history_used` | changing the newest frame leaves older frames bit-identical up to the drop; changing the oldest frame changes the output |
| `test_mem_dropped_frame_equals_shorter_history` | an invalid oldest frame == a history one frame shorter |
| `test_mem_full_size_timing` | 1 camera × 6 frames, 27 layers: CPU 4.19 s vs 0.69 s for K = 1 (6.0×; the frame-layer count predicts 5.4×) |
| `test_prefix_mask_blocks` | obs / subgoal / text / state block structure; a dropped subgoal is invisible |
| `test_rtc_delay0_matches_minimal_velocity_and_prefix_fixed` | per-token time with every token equal == minimal `velocity`; prefix rows exact; the postfix depends on the prefix |
| `test_cfg_neutral_weights` | paper form β = 0 and standard form β = 1 == unguided |
| `test_cond_uncond_share_image_and_head_rows` | obs + subgoal + pre-metadata text rows have identical K/V in every layer (1039 of 1065 rows in the test) |
| `test_prompt_token_counts` | real Gemma3 tokenizer |
| `test_cfg_one_pass_equals_two_prefixes` | **CFG in one prefix pass**: the 8 uncond tail rows appended to the cond sequence give the same K/V and the same cond / uncond velocities as two separate prefixes |

## 3. Token counts

Prompt (Gemma3 tokenizer, BOS included):

| Prompt | cond | uncond (no metadata) | shared head |
|---|---|---|---|
| paper example (peel vegetables) | 38 | 20 | 15 |
| long task + subtask | 53 | 35 | 30 |
| task + control mode only | 12 | 12 | 7 |

Metadata is 18 tokens. Our current TT runs pad text to 63 tokens, which is enough.

| Prefix | obs | subgoals | text | states | total |
|---|---|---|---|---|---|
| minimal, today on TT (4 cams) | 1024 | 0 | 63 | 1 | 1088 |
| paper minimal (3 cams) | 768 | 0 | ~40 | 1 | ~810 |
| **full** (4 cams + 3 subgoals + 6 states) | 1024 | 768 | ~40–53 | 6 | **~1840** |
| full + one-pass CFG | | | | + 8 uncond tail rows | ~1850 |

## 4. FLOPs per inference

One SigLIP layer on one 1024-patch frame: 15.2 M params × 2 × 1024 + attention 4.8 GF ≈ **36 GF**.

MEM frame-layers per camera = 6 × 24 (all frames through layer 24) + 3 (the current frame through 25–27) = **147**,
against 27 without history, i.e. 5.4×. This depends on MEM-DROP: dropping after layer L (0-based) costs
6(L + 1) + (26 − L) frame-layers. Dropping after layer 12 would give 92.

| | Vision | Subgoal encode | Prefix (7.8 GF/token) | Expert, 5 steps | Total |
|---|---|---|---|---|---|
| minimal, 4 cams (today) | 3.9 TF | — | 8.5 TF | 0.55 TF | 13 TF |
| full | 21.2 TF | 2.9 TF per refresh (≤ every 4 s; cacheable) | 14.3 TF | 0.55 TF | 36 TF |
| full + CFG (one pass, expert batch 2) | 21.2 TF | same | 14.4 TF | 1.1 TF | 37 TF |

The H100's 127 ms worst case works out to ~36 TF at ~290 TFLOP/s effective, which is consistent.

The subgoal tokens' prefix K/V cannot be cached, because subgoal rows attend the observations. Only the vision
encode of the subgoal images is cacheable.

## 5. TT cost projection (measured per-unit costs from post_mortem.md)

Units:

- **Vision:** 452 µs per frame-layer on one chip (1024 patches); 13.8 ms per camera today.
- **Prefix:** 21 ms at 1088 tokens, sequence parallel over 8 chips; it scales ~linearly in rows.
- **Expert:** 118 µs per layer at 64 rows; denoise 23.5 ms.
- **Sockets:** ~11 GB/s per socket (0.6 MB in 53.6 µs).

| Component | Full variant on TT | Notes |
|---|---|---|
| MEM vision, 1 chip per camera | 147 × 452 µs ≈ **66 ms** | too slow |
| MEM vision, 2 chips per camera (frames −5..−3 / −2..0) | 72–75 frame-layers ≈ **33–34 ms**, plus the K/V hand-off | chip A never waits (causal). Chip B needs A's K, V at the 6 temporal layers: 3 frames × 1024 × 1152 × 2 bf8 ≈ 7.5 MB ≈ 0.68 ms each. That is ≤ 4 ms if not overlapped; stream it per head / row chunk as A produces it |
| Temporal attention | small FLOPs, but needs a **custom kernel** | joint softmax over the 1024 spatial keys + ≤ 5 same-patch temporal keys. Stock SDPA with a dense mask over 6 × 1024 keys costs ~6× attention at those layers (~4.6 ms per camera); a fused kernel adds ~K extra keys per row (flash-style merge into the running max / sum) |
| Subgoal encode | 3 × 12.2 ms per refresh, ≤ every 4 s | cache the 768 × 2560 tokens on device. Run on idle chips, or spread layer by layer over several inferences: ≈ 0 amortized |
| Prefix | 1850 rows / 8 chips = 231 → 256 rows per chip (8 tiles vs 5) | ≈ **36–38 ms** |
| Row 0 → row 1 K/V | 1.7× bigger | stage-0 tail 0.65 → ~1.1 ms |
| Denoise, no CFG | unchanged | 23.5 ms |
| RTC | per-row adaRMS: 2 precomputed modulation vectors (t = 0 and the step's t) + a row mask (row < d) in the fused res_norm kernel; the x prefix rows are restored after each Euler step on stage 0 | ≈ 0. d and the prefix actions are per-inference inputs (trace-compatible: a [64, 1] mask tensor) |
| CFG | one prefix pass (+8 rows) + **expert batch 2** (128 rows) | the expert's 64-row matmuls are in0-path bound (time ∝ M·K); estimate 1.4–1.6× per layer → denoise **~33–37 ms** |

### Mappings

| Option | Chips | Layout | Latency | Throughput |
|---|---|---|---|---|
| A. today's layout | 16 | row 0: MEM vision 2 chips per camera (8 chips), then the prefix; row 1: 8 denoise stages | 36 + 37 + 23.5 ≈ **97 ms** (CFG ~108) | row 0 bound ≈ 73 ms |
| **B. three rows (recommended next)** | 24 | vision row (2 chips per camera) → prefix row (SP 8) → denoise row; all hand-offs row to row | ≈ 97 ms (CFG ~108) | ≈ 37 ms per inference (prefix / vision bound) |
| C. B + 4 chips per camera | 32 | 16 vision chips (frames split 2 / 2 / 1 / 1 + current; the causal chain feeds the chip holding t = 0) + prefix row + denoise row | ≈ 22 + 37 + 23.5 ≈ **83 ms** | ≈ 37 ms |
| C′. C with a 16-way SP prefix | 32 | vision overlaps; prefix over two rows | ≈ 65–70 ms | ≈ 25 ms |

For comparison: H100 127 ms (MEM + subgoals; the paper doesn't say whether CFG is included). Option A already
beats it on latency on paper. Measured (2026-12-11): A with the MEM frames on 4 chips per camera (the 2 row-0 chips
plus 2 denoise chips, which encode before each denoise pass) = 67.7 ms with CFG, 46.2 ms per inference in throughput
mode; row 0 43.2 ms, of which the MEM vision is ~18.5 ms. B / C turn the vision cost into pipeline depth instead of latency.

Row adjacency for B: vision row, prefix row and denoise row must be consecutive Galaxy rows, as the FABRIC_1D
socket lesson requires. Today's prefix row 0 / denoise row 1 would become e.g. vision 0 / prefix 1 / denoise 2.

### Suggested order

1. **MEM vision on TT, 1 chip, K = 6:**
   - reuse the SigLIP `forward_bs` path;
   - add the temporal attention kernel;
   - check PCC vs `encode_frames`.
2. **Frame-split MEM over a chip pair**, with the causal one-way K/V socket, streamed.
3. **Full prefix:**
   - subgoal block mask;
   - 6 state tokens;
   - runtime masks / RoPE tables. Today `pipeline_16` bakes them per prompt padding. Build at the max shape
     (4 cams, 3 subgoals, 6 states, 64 text) and switch blocks off with pad masks, so subgoal / history dropout
     needs no rebuild.
4. **RTC** in the expert (row mask + 2 modulation vectors).
5. **CFG:** one-pass prefix rows + expert batch 2.
6. **Re-layout to 24 / 32 chips.**

## 6. Still missing beyond MEM and subgoals

- **Real π0.7 weights and config.** Every size is still an assumption: expert 34 × 1216 / 4608, state / action dim
  32, MEM periods, drop layer, temporal layers. Actions PCC with a random expert is optimistic.
- **Runtime loop (Algorithm 1):**
  - async subgoal / subtask refresh (new subtask or every 4 s);
  - RTC delay bookkeeping (d = inference delay in 50 Hz steps, ≤ 12);
  - execute Ĥ ∈ {15, 25} of 50 actions;
  - a 1 s-stride history frame ring buffer per camera;
  - 448 px resize / normalization on the host.
- **Variable presence without rebuilds:** 0–3 subgoals, history dropped, rear camera dropped, variable prompt length.
- **Out of scope (inputs to the policy):**
  - the high-level subtask policy (a π0.7 fine-tune that decodes text autoregressively on the same backbone);
  - the BAGEL-14B world model that generates subgoals (1.25 s on 4× H100 in the paper).
- **Not needed at inference:**
  - FAST tokens / knowledge insulation (training only);
  - MEM's language memory (a high-level policy feature; π0.7's VLA does not take it).
