# π0.7 on Tenstorrent: post-mortem and running log

A running record of the π0.7 bring-up on Blackhole: what we are building, where each piece comes from,
what went wrong and how we fixed it. Newest entries at the bottom of the log. Written to be shared.

- Started: 2026-12-08
- Machine: 32-chip Blackhole Galaxy (BH GLX), single-chip runs use one chip as `MESH_DEVICE=P150`
- Code: tt-metal branch `sdawle/pi07_bh_glx`, cloned to `/home/user/sdawle/pi07`, branched from our 16-chip π0.5 branch
  `sdawle/pi05_tiny_tile_integration` at `bf6798b76e` so the socket pipeline code is there to reuse
- This file: `models/experimental/pi0_7/post_mortem.md`; benchmarks in `models/experimental/pi0_7/tests/perf/`
- Logs (not in git): `/home/user/sdawle/pi07_logs/`
- Reference code (not in git): `/home/user/sdawle/pi07/reference/acastapaloma_pi` — the repo has **no license**, so we
  read and run it locally but never copy it into tt-metal

---

## 1. What we are building

π0.7 (Physical Intelligence, arXiv 2604.15483v2) is the π0.5 layout scaled up and given a richer prompt.
We build **only the VLA policy**. The high-level subtask policy and the 14B world model that draws subgoal
images are out of scope; their outputs (subtask text, subgoal images) are treated as inputs.

| Block | π0.7 (paper) | Status (2026-12-08) | Where it comes from |
|---|---|---|---|
| Vision encoder | SigLIP So400m from Gemma3, 448×448, MEM history (≤6 frames, 1 s stride) | **on device**, no MEM history yet | our π0.5 TT SigLIP tower (`pi0_5/tt/ttnn_siglip.py`) with accuracy knobs |
| Projector | Gemma3 multimodal projector (pool → 256 tokens, RMSNorm, linear to 2560) | **on device** | ours (`tt/ttnn_pi07.py`), 2×2 pool as one matmul |
| Language model | Gemma3 4B text (34 layers, width 2560, 8 Q / 4 KV heads, 5 local : 1 global) | **on device**, prefill with block mask, tensor parallel on 1×4 | ours (`tt/ttnn_pi07.py`) |
| Action expert | 860M, flow matching, adaRMS, 50 action tokens, 5 steps | **on device**, sizes assumed, random weights | ours (`tt/ttnn_pi07.py`) |
| State tokens | linear projection, 1 token per history frame | **on device** (1 frame) | ours |
| Attention mask | block-causal + subgoal block, action tokens never see FAST | **done** for images / text / state / actions; no subgoal block yet | ours (`reference/torch_pi07.py`) |
| Torch reference | full model at paper sizes | **ours**, Apache-2.0, matches HF Gemma3 exactly | `reference/torch_pi07.py` |
| Weights | none official | — | Gemma3-4B public weights + seeded random expert until PI releases weights |

### Where things stand

4 cameras (π0.7 has 4; the first numbers below used 3, carried over from π0.5), 63 text tokens + state = 1,088 prefix tokens:

| | 1 chip (P150) | 1×8 mesh (row 0) | **16 chips, socket pipeline** |
|---|---|---|---|
| Vision, 4 cameras | — | 16.7 ms | same as 1×8 |
| Prefix, 1,088 tokens | — | 62.1 ms | same as 1×8 |
| Denoise, 5 steps | — | 5 × 13.5 ms | 5 × ~13.5 ms over 8 chips |
| **Full forward, traced** | **211.7 ms** | **104.8 ms** | **103.3 ms** |
| Actions PCC vs reference | 0.99953 | 0.99953 | 0.99921 |

Earlier 3-camera (832-token) numbers: 1 chip 185.4 ms, 1×4 mesh 131.7 ms, PCC 0.9994.

Paper (App. A-D), one H100: 38 ms for the minimal variant (3 cameras, 5 steps, training-time RTC); 127 ms worst case
with the MEM history encoder and subgoal images. Our runs use 4 cameras (1,088 tokens), so they are not the same
config as the 38 ms. Open items: MEM history frames, subgoal images, real weights, and
making the 16-chip layout pay off in latency (see the 16-chip entry in the log).

## 2. Sources

| Source | Used for | Trust |
|---|---|---|
| π0.7 paper, arXiv 2604.15483v2 (Sec. V–VII, App. A-B, A-D) | architecture, prompt, runtime, latency | ground truth |
| pi.website/blog/pi07, pi07.pdf | — | blocked by a Vercel bot check when fetched |
| AcastaPaloma/pi `pi_model/` + `docs/PI07_IMPLEMENTATION.md` | sizes the paper omits (expert 34 layers × 1216, MEM every 4th layer, 256 tokens/image) | assumption, label as such |
| tt-metal `models/demos/multimodal/gemma3/` | Gemma3 text + vision on TT | Tenstorrent code |
| Our π0.5 16-chip branch | prefill/denoise split, sockets, KV migration, adaRMS expert | our code |
| HF `unsloth/gemma-3-4b-it` | Gemma3-4B weights (official repo is gated) | mirror, file sizes match official |

## 3. Assumptions to revisit when official weights arrive

| Assumption | Value used | Source |
|---|---|---|
| Expert layers / width / MLP | 34 / 1216 / 4608 | AcastaPaloma |
| Tokens per image at 448 px | 256 (2×2 pool) | AcastaPaloma, Gemma3 projector math |
| MEM temporal layers | every 4th SigLIP layer, past frames dropped after layer 24 | AcastaPaloma |
| Action dim | 32 | π0.5 convention |
| Vision position embedding | Gemma3's 64×64 grid interpolated to 32×32 | AcastaPaloma `weights.py` |
| Expert norms | adaRMS with scale/shift/**gate** on input and pre-FFW norms (gated residual, as in π0.5); Gemma3 post-attn/post-FFW norms kept plain; final norm adaRMS without gate | π0.5 + Gemma3 layer layout (AcastaPaloma uses scale/shift without gate) |
| Expert attention | Per layer, action queries attend to the same layer's prefix K/V plus their own; same head layout as Gemma3 (8 Q / 4 KV / 256) | paper (shared attention), π0.5 |
| Time conditioning | sinusoidal (4e-3..4.0) → Linear → SiLU → Linear → SiLU, one condition per sample | π0.5 |
| Prefix mask | image tokens bidirectional; text and state causal; actions see the whole valid prefix and each other | paper (block-causal) |
| State | one token, `Linear(32 → 2560)`, placed after the text | paper ("linear projection") |
| Cameras | 4 (was 3 until the 16-chip entry; 3 was carried over from π0.5) | paper |
| Prompt | fixed 63 text tokens (so 4×256 + 63 + 1 = 1,088 = 34 tiles), right-padded | ours |
| Sliding window with a bidirectional image block | local layers see keys with \|pos_q − pos_k\| < 1024 (symmetric); global layers see the whole mask. Binds from 4 cameras on (1,088 + 50 > 1024) | ours; HF's Gemma3 window is causal-only, π0.7's mask is not public |
| Sampling | 5 Euler steps, t = 1 → 0 | paper (5 steps), π0.5 |
| Unreleased weights | expert, state projection, action/time heads and adaRMS dense layers are seeded random (`init_pi07_heads`, seed 0) | ours |

---

## 4. Log

### 2026-12-08: Is π0.7 already anywhere?

- **Searched:** all 13,534 tt-metal branches, GitHub, Hugging Face.
- **Found:** no π0.7 in tt-metal (only `sfpi-7.9x` false positives). No official weights; openpi has π0, π0-FAST, π0.5 only.
  Hugging Face "pi07" checkpoints are π0.5-shaped models trained with π0.7's prompt format.
- **Decision:** build from the paper; use AcastaPaloma/pi as the PyTorch reference for PCC.

### 2026-12-08: Is Gemma3-4B on Blackhole already done?

- **main:** `models/demos/multimodal/gemma3/` has text + vision. PERF.md lists Gemma3-4B **P150 accuracy only**
  (top-1 86 / top-5 97.6 performance mode); speed is "N/A"; no vision numbers on Blackhole.
  CI runs the 4B e2e and unit tests on WH N150 only; BH P150 runs only the seqlen sweep.
- **Branches:** 110 named gemma3, of which 101 (`mvasiljevic/gemma31b-*`) are Gemma **4** 31B. The real Gemma3 ones:
  - `gtobar/tt-opt-gemma3-p150-decode` (2026-10-02): decode matmul tuning on one P150, **12B** (dims 3840/15360).
  - `tvardhineni/gemma3_perf_handover` (2026-08-07): BH numbers for 12B/27B, e.g. 12B on 1× P150: TTFT 68.1 ms, 31.42 tok/s.
  - `tvardhineni/gemma3_optims` (2026-07-31): per-op profile; matmul is 60–75% of decode time.
- **Issue found in the handover notes:** Gemma3 **vision OOMs in L1 on Blackhole** in `nlp_concat_heads`
  (needs 786 KB/bank, 642 KB free). Not fixed on main as of 2026-12-08. Same encoder π0.7 needs.
- **Takeaway:** decode tuning doesn't help π0.7 (no token-by-token generation). Prefill and the 448 px vision encoder
  are what matter, and neither has Blackhole numbers.

### 2026-12-08: Gemma3-4B weights

- **Issue:** `google/gemma-3-4b-it` is gated (HTTP 401); no HF token on the box.
- **Resolution:** downloaded the public mirror `unsloth/gemma-3-4b-it` to `/home/user/hf_models/gemma-3-4b-it`
  (8.1 GB). Both safetensors shards match the official repo byte-for-byte in size (4,961,251,752 and 3,639,026,128);
  the official LFS hashes are hidden behind the gate, so verify hashes once a token is available.

### 2026-12-08: Gemma3-4B baseline on one BH chip

Setup: `TT_VISIBLE_DEVICES=0 MESH_DEVICE=P150`, Gemma3 code as of tt-metal `bf6bf0a240` (2026-07-02, inherited by our branch),
`performance` precision (BFP4 MLP, BFP8 attention). Runs were made with the pi05 tree's build (same commit) while the pi07
tree was still building, so eager (untraced) numbers carry some host noise; traced numbers are device-bound.

**Stock text demo** (`text_demo.py -k "performance and batch-1"`, 128-token prompt): TTFT 61.4 ms, decode 33.8 tok/s/user
(29.6 ms/token). PASSED. Decode is irrelevant for π0.7; TTFT here is untraced prefill and mostly host dispatch.

**Issue:** `-k long-context-1k` dies with `Fatal Python error: Floating point exception` in the decode warmup
(`attention.py:692 forward_decode`, page table shape `[1, 0]`). Prefill warmups at 1024 and 2048 finished first.
**Resolution:** not fixed (decode only, π0.7 never decodes). Wrote our own prefill benchmark instead:
`tests/perf/bench_gemma3_4b_prefill.py` (calls `Transformer.ttnn_prefill_forward` with `get_last_token=-1`, which returns
before the final norm and LM head, i.e. exactly the 34 layers π0.7 needs for its KV).

**Prefill, 34 layers, batch 1, median of 10:**

| Tokens | Eager | Traced | ≈ TFLOP/s |
|---|---|---|---|
| 128 | 44.2 ms | 29.6 ms | dispatch-bound |
| 1,024 | 68.8 ms | **68.3 ms** | ~97 |
| 2,048 | 143.0 ms | **142.7 ms** | ~92 |

π0.7's prefix is ~830 (minimal) to ~1,860 tokens (4 cams + 3 subgoals), so stock Gemma3-4B alone costs **~60–130 ms on one
chip**. For comparison our tuned π0.5 Gemma-2B prefill runs at roughly twice the FLOP rate, so the π0.5 prefill tricks
(tile-16 / fused MLP / matmul configs) should carry over.

**Vision encoder + projector** (`tests/perf/bench_gemma3_vision.py`, eager, includes host patch unfold + upload):

| Size | Batch | Time | Per image | Encoder PCC vs HF |
|---|---|---|---|---|
| 896 px (stock) | 1 | 369 ms | 369 ms | 0.979 |
| 896 px | 4 | 1,381 ms | 345 ms | — |
| 448 px (π0.7) | 1 | 47.5 ms | 47.5 ms | 0.949 |
| 448 px | 4 | 135.7 ms | 33.9 ms | — |

- **No L1 OOM on one P150**, at 896 or 448 px. The OOM in the handover notes was on a multi-chip (P300) config.
- **448 px works by config alone:** set `vision_chunk_size=448` and interpolate the 64×64 position embedding to 32×32
  (bicubic, as HF does); the projector then pools 2×2 and still emits 256 tokens per image.
- **Issue:** encoder PCC drops from 0.979 (896) to 0.949 (448).
  **Checked:** our interpolation is exact. On CPU, HF with our 32×32 table vs HF `interpolate_pos_encoding=True` gives
  PCC 1.000000, max abs diff 0.0 (the checkpoint stores the table in fp32). So the drop is on-device numerics, not the
  weights. **Open:** per-layer PCC at 448 px; the test also feeds `torch.rand` in [0, 1], not normalised [-1, 1] pixels.
- **Issue:** vision is far too slow for π0.7 (4 images ≈ 136 ms, untraced, host unfold). Needs the π0.5 SigLIP treatment:
  on-device patch embedding, trace, per-camera chips.

**Single-chip budget so far (stock code):** 3 cams × ~34 ms vision + ~60 ms prefill (830 tokens) + expert ≈ 170+ ms,
vs the paper's 38 ms on an H100. The model fits on one chip; speed is the problem, which is what the pipeline is for.

---

## 5. Design notes: reusing the π0.5 16-chip socket pipeline

### What π0.5 taught us (from `tt_bh_glx/TRACED_PIPELINE_JOURNEY.md` and the 16-chip work)

| Lesson | Consequence for π0.7 |
|---|---|
| One trace per **stage mesh**, not per chip; ops on 1×1 child submeshes record empty traces and deadlock at capture | keep the stage-mesh pattern: vision mesh, prefill mesh, denoise mesh |
| Inside a stage: `point_to_point`; between stages: `send_direct_async` sockets | same split |
| FABRIC_1D sockets only reach a **direct, collinear neighbour**; FABRIC_2D `point_to_point` hangs | lay stages out as adjacent rows/columns so every hand-off is one hop |
| On-device KV migration replaced a 265 ms host bounce with ~11 ms | essential: π0.7's KV is 6–14× bigger (below) |
| `point_to_point` doesn't take bf8_b: send bf16, typecast after | same constraint for the bigger KV |
| Production 16-chip: row 0 TP=8 prefill, row 1 8-stage `matmul_decode` denoise → 24 ms (π0.5, 3 cams, 5 steps) | the template to start from |

### Size of the job (rough FLOPs per inference, assumed sizes)

| | Vision | Language model prefill | Expert (5 steps) | Total | KV (bf16) |
|---|---|---|---|---|---|
| π0.5, 3 cams (our runs) | 0.7 TF | 4.0 TF | 0.3 TF (10 steps) | ~5 TF | 18 MB |
| π0.7 minimal, 3 cams, ~830 tokens | 2.9 TF | 5.5 TF | 0.4 TF | ~8.8 TF | 116 MB |
| π0.7 4 cams + 3 subgoals, ~1,860 tokens | 6.8 TF | 12.9 TF | 0.4 TF | ~20 TF | 259 MB |
| + MEM history (4 cams × 6 frames) | +~21 TF | | | ~41 TF | |

π0.5 ran ~5 TF in 33 ms on one chip. Scaling naively: π0.7 minimal ≈ 60 ms on one chip, full context with history ≈ 250+ ms.
This matches the paper's 38 ms → 127 ms spread on an H100 and says the full model needs the Galaxy.

### Structure that makes π0.7 a good fit for a pipeline

1. **Vision is independent per camera.** Each camera (with its history) can run on its own chip with no communication;
   only 256 tokens × 2560 per camera move on to the language model. π0.5 already has `vision_slice.SigLIPCameraSlice`.
2. **Subgoal images change at most every ~4 s** (world-model refresh), while the policy runs every ~0.3 s.
   Encode them once when they arrive, on spare chips, and keep the 3 × 256 tokens resident: removes ~40% of vision work
   from the per-inference path.
3. **The expert is memory-bound and small enough to live in L1 across 8 chips:** 0.86 GB bf8 / 8 ≈ 107 MB per chip, plus
   15–32 MB of KV per stage, against ~180 MB L1 per Blackhole chip (120 banks × 1.5 MB). Same trick as π0.5's 8-stage denoise,
   now 34 layers (~4–5 per stage) instead of 18.
4. **KV hand-off grows 6–14×.** Split over 8 adjacent row-to-row sockets it is 15–32 MB per link; at tens of GB/s per
   Ethernet link that is about a millisecond, if the on-device migration path from π0.5 is reused.
5. **Prefill TP=8 maps cleanly:** Gemma3-4B has 8 query heads (one per chip) and 4 KV heads (each replicated on 2 chips;
   π0.5's single KV head was replicated on all 8). MLP 10,240 / 8 = 1,280 per chip.
6. **MEM history is the expensive part and probably not cacheable:** in the reference, temporal attention is causal in time but
   the time code is relative to "now", and the frames slide each inference, so past-frame activations change every call.
   Confirm against the MEM paper before designing around it.

### Candidate layouts

| Option | Chips | Rows | Notes |
|---|---|---|---|
| A. π0.5 layout as is | 16 | row 0: vision + prefill TP=8; row 1: 8-stage expert | smallest change; vision serialised before prefill |
| B. Three-stage | 24 | row 0: vision, one camera per chip (+ async subgoal encode on spare chips); row 1: prefill TP=8; row 2: 8-stage expert | every hand-off is row-to-row adjacent, as FABRIC_1D sockets need |
| C. B + history on more chips | 32 | split each camera's 6-frame history across 2 chips | only if history turns out to dominate |

Plan: measure the single-chip pieces first (Gemma3-4B prefill at ~1k/2k tokens, SigLIP at 448 px), then build A, then B.

### 2026-12-08: Vision: reuse our π0.5 TT SigLIP at 448 px

**Why:** π0.5 (PaliGemma) and Gemma3 ship the same encoder, SigLIP So400m/14 (27 layers, width 1152); only the image size
differs. Our π0.5 version already runs patch embedding on device, block-shards the encoder and traces.
**Test:** `tests/pcc/test_pcc_siglip448_pi05tt.py` feeds Gemma3-4B's vision weights at 448 px, compares with HF
`SiglipVisionModel(interpolate_pos_encoding=True)` in fp32, on `dog.jpg` plus random [-1, 1] images.

**Speed (one P150, traced):** 9.5 ms/image at batch 3 with π0.5's settings, vs ~34 ms/image for Gemma3's own TT vision code.

**Issue 1: `SigLIPVisionTowerTTNN` can't resize its position table** (`fallback_ops.interpolate` returns an object without
`.permute`). **Fix:** pass it the already-resized 32×32 table (`pi0_7/common/vision.py:interp_pos`, identical to HF's).

**Issue 2: PCC 0.885 (dog) with π0.5's settings.** CPU bf16 on the same input reaches 0.993, so it isn't bf16 itself.
Localised with `tests/pcc/diag_siglip_layers.py` and `diag_siglip_sublayers.py`:
- Each layer alone is fine (isolated PCC ≥ 0.9988); the error compounds through layers 12–17 where Gemma3's SigLIP
  grows huge-norm tokens (residual max ~150–220, a 3,943 outlier at the last layer).
- Per sublayer, TT's relative error vs CPU bf16's: layernorm ~3×, attention ~5×, **MLP 6–42×**.
- Not the cause: block-sharded layout (`PI0_SIGLIP_BS=0` same), bf16 weights, bf16 activations, exact softmax exp,
  fp32 residual stream (each moved the end PCC by < 0.01 on its own).
- **Root cause of the MLP gap: the fused FC1 GELU runs in fast/approximate mode** (`(UnaryOpType.GELU, True)`).
  Exact GELU cuts layer-0 MLP error from 8.4% to 2.5%.

**Fix:** new opt-in env knobs in `pi0_5/tt/ttnn_siglip.py`, defaults unchanged for π0.5:

| Knob | π0.5 default | Effect on Gemma3 SigLIP @ 448, batch 3 |
|---|---|---|
| `PI0_SIGLIP_GELU_APPROX=0` | approximate | dog PCC 0.868 → 0.947 (12.1 ms/image) |
| + `PI0_SIGLIP_ACT_DTYPE=bf16` | bf8 | → 0.955 (14.0 ms/image) |
| + `PI0_SIGLIP_HIFI4=1` | HiFi2 | → 0.961 (17.9 ms/image) |
| `PI0_SIGLIP_W_DTYPE=bf16` | bf8 | needs `PI0_SIGLIP_BS=0` (L1 clash otherwise); ≈ same as act bf16 |

**Decision:** π0.7 runs SigLIP with `GELU_APPROX=0` and `ACT_DTYPE=bf16` (0.955, 14 ms/image) for now.
**Open:** the remaining ~3–5× gap in layernorm and attention; judge it by its effect on action PCC once the model runs.

### 2026-12-08: PyTorch reference (`reference/torch_pi07.py`)

Our own Apache-2.0 code, written from the paper and the Gemma3 config. Nothing is copied from AcastaPaloma (it has no license); we only read it to compare assumptions.

| Piece | How it is built | Check |
|---|---|---|
| SigLIP + projector | HF `SiglipVisionModel` with Gemma3 weights, 2×2 avg pool, Gemma RMSNorm (1+w), `x @ mm_input_projection_weight` | vs HF `Gemma3Model.get_image_features` at 896 px: **max diff 0** |
| Gemma3-4B backbone | own layer: 4 norms, q/k norm, scale 1/16, RoPE 1e4 local / 1e6÷8 global (every 6th layer), window 1024, tanh-GELU GeGLU | vs HF `Gemma3TextModel`, causal prompt: **max diff 0**; changing RoPE scale or window breaks it (24 / 77 max diff), so the check is real |
| Action expert | 34 layers, width 1216, adaRMS + gated residuals, joint attention over prefix K/V | runs; no external reference exists |
| End to end | 3 cameras + 63 text + state = 832 prefix tokens, 50×32 actions, 5 steps | 9.7 s on CPU (fp32) |

**Issue: the expert is 1.13 B params, not 860 M.** The 1216/4608 sizes give 826 M without the adaRMS dense layers (2 × 3 × 1216² per layer = 302 M). So either the paper's 860 M leaves out the modulation, or the modulation is smaller. Kept as is; it only changes speed, not structure.

**Issue: padding rows with no visible key.** A fully masked row can turn into NaN, and NaN values in padding K/V then leak into valid rows through `0 × NaN`. Fix: padding rows always see themselves; valid rows never see padding.

### 2026-12-08: First single-chip TT model (`tt/ttnn_pi07.py`)

Vision (π0.5 SigLIP tower, 3 cameras, 448 px) → 2×2 pool as one block-diagonal matmul → RMSNorm → 1152→2560 projection → Gemma3-4B prefix (832 tokens, mask and RoPE tables built on the host from the prompt padding, per-layer K/V kept on device) → 34 adaRMS expert layers on 64 rows (50 actions + pad) → 5 Euler steps on device. The adaRMS modulations are precomputed at init, because the time schedule is fixed (same idea as π0.5's bs1 path). Weights are bf8, except the embedding table, projector and action/state heads (bf16).

| Stage (vs reference) | PCC |
|---|---|
| Image tokens | 0.976 |
| Text + state tokens | 1.000 |
| Prefix K / V, layer 0 | 0.991 / 0.981 |
| Prefix K / V, layer 33 | 0.928 / 0.674 |
| Velocity, step 0 | 0.9955 |
| **Actions after 5 steps** | **0.9993** (traced: same) |

| Latency, one P150 | ms |
|---|---|
| Eager | 355 |
| **Traced** | **213** |

**Issue: the prefix K/V drift.** Diagnosis (`tests/pcc/diag_pi07_prefix.py`):

| Fed into TT backbone | Layer 33 hidden PCC | Layer 33 K / V PCC | Worst V PCC over layers |
|---|---|---|---|
| Reference embeddings (no vision error) | 0.993 | 0.984 / 0.912 | 0.906 |
| TT embeddings (vision error 0.976) | 0.972 | 0.928 / 0.674 | 0.640 |

- Each TT layer alone scores 0.99998, and bf8 vs bf16 weights makes no difference. So the error comes from compounding, not from any one op.
- Most of the drift comes in with the vision tokens. Closing the SigLIP gap is the first lever.
- Hidden-state PCC hides the problem: Gemma3's residual has outlier channels up to 2.8e5 against an rms of ~600. Judge by K/V PCC instead.
- The 0.9993 action PCC is flattered by a random expert that leans on the prefix only weakly. Don't treat it as final until real weights arrive.

Next: close the SigLIP gap, try a higher-precision residual in the backbone, then perf work and the 16-chip pipeline.

### 2026-12-08: Prefix K/V drift, resolved

**Fix 1: matmuls must accumulate in fp32.** With exact embeddings fed in, layer-33 K/V PCC by matmul compute config:

| Matmul config | K | V | Note |
|---|---|---|---|
| HiFi2, bf16 accumulation (first version) | 0.984 | 0.912 | |
| HiFi4, bf16 accumulation | 0.984 | 0.910 | fidelity does nothing |
| fp32 residual stream (HiFi2, bf16 acc.) | 0.981 | 0.898 | the residual is not the problem |
| **HiFi2, fp32 accumulation** (new default) | **0.993** | **0.961** | +5 ms end to end |
| HiFi4, fp32 accumulation | 0.993 | 0.964 | |
| CPU bf16 reference (floor) | 0.998 | 0.987 | |

K = 2560 and 10240 dot products lose too much when accumulated in bf16. Knobs: `PI07_MM_FIDELITY`, `PI07_MM_FP32ACC`.

**Fix 2: SigLIP tower settings.** New knob `PI0_SIGLIP_LN_FP32=1` (fp32 layernorm accumulation; π0.5 default unchanged), plus `PI0_SDPA_HIFI=4`. Batch 3, per image:

| Settings (on top of exact GELU + bf16 activations) | PCC (dog, rand, rand) | ms/image traced |
|---|---|---|
| none | 0.955, 0.947, 0.953 | 14.05 |
| LN fp32 | 0.959, 0.947, 0.945 | 14.65 |
| SDPA HiFi4 | 0.963, 0.953, 0.956 | 14.18 |
| **both** (π0.7 default) | **0.965, 0.971, 0.974** | 14.65 |
| + bf16 weights (batch 1 only; batch 3 hits an L1 CB clash) | 0.962–0.966 | 16.3–17.4 |

bf16 weights cut sublayer error (MLP 5× → 3× CPU-bf16) but don't move the end-to-end tower PCC, so they stay bf8.

**The rest is not a TT problem.** Adding random noise to the reference image tokens at PCC 0.98, in **fp32 on CPU**, gives layer-33 K/V of 0.939 / 0.707. TT gives 0.935 / 0.703 for the same 0.98 image-token PCC. Text-row K/V stay ≥ 0.998 either way. So Gemma3's image-token K/V are just very sensitive to small input changes, and the TT backbone adds almost nothing on top. K/V PCC on image rows is a harsh metric; action PCC with real weights is what will decide it.

| End to end, one P150 | Before | After |
|---|---|---|
| Image tokens | 0.976 | 0.981 |
| Prefix K / V, layer 33 | 0.928 / 0.674 | 0.935 / 0.703 |
| Actions | 0.9993 | **0.9994** |
| Traced latency | 213 ms | 221 ms |

### 2026-12-08: First multi-chip version: 1×4 mesh on the Galaxy

Same `TtPi07` class; when the device is a 1×N mesh (N = 2 or 4, so each chip owns whole KV heads):

| Part | How it is split | Collectives |
|---|---|---|
| Vision | one camera per chip (3 cameras padded to 4) | all-gather of 256 image tokens per chip |
| Prefix | tensor parallel: fused QKV laid out per chip (2 Q heads + 1 KV head), gate/up column-sharded, o/down row-sharded | all-reduce (reduce-scatter + all-gather, as in π0.5's `StagePrefillTP4`) after o and down; 68 per prefix |
| Prefix K/V | each chip computes its own KV head | all-gather over heads after each layer, so every chip has all 4 heads |
| Expert + denoise | replicated on every chip | none |

The expert stays replicated on purpose. Its 34 layers × 5 steps are op-count bound, so TP would add 340 all-reduces and save little compute.

Results (chips 0–3, FABRIC_1D, linear topology):

| | 1 chip | 1×4, 1 link | 1×4, 2 links |
|---|---|---|---|
| Vision tower (3 cams) | 44.0 | 16.2 | 16.3 |
| Prefix (34 layers, 832 tok) | 75.6 | 61.4 | 50.0 |
| One denoise step | 20.1 | 20.1 | 20.1 |
| **Full forward, traced (ms)** | **220.9** | 178.3 | **166.7** |
| Actions PCC | 0.99941 | 0.99943 | |

PCC is unchanged by the split (every stage within 0.0005 of one chip).

**Denoise profile (one step, one chip, Tracy):** 853 ops, 20.0 ms of device kernel time. That equals the traced time, so the step is device-bound, not dispatch-bound.

| Op | ms / step | Note |
|---|---|---|
| Matmul (172) | 6.8 | M = 64 rows; 30–77 µs each vs ~11 µs DRAM-bandwidth ideal (bf8 weights). Down-proj worst (77 µs, 38 cores) |
| SDPA (34) | 4.3 | ~130 µs for 64 query rows × 896 keys. Chunk sizes and fidelity (HiFi4/HiFi2/LoFi, fp32 acc on/off) change nothing: the op can't split keys across cores, so only 8–16 cores work |
| LayerNorm (205) | 3.0 | interleaved, 15 µs each |
| create_qkv_heads (34) | 1.8 | 53 µs each |
| RoPE (68), KV concat (68), concat_heads (34), eltwise (238) | 3.0 | |

Next: DRAM-sharded matmuls for the M = 64 expert, and a matmul-based expert attention (GQA heads stacked as rows) so it can use all cores.

### 2026-12-08: Expert matmuls and L1 activations

The DRAM-sharded matmul recipe (the usual decode trick) is out: it only supports M = 32 rows (`in0 tensor height of tile height`), and the expert has 64. Sweeping explicit `MatmulMultiCoreReuseMultiCast1DProgramConfig`s instead (M = 64, bf8 weights, µs):

| [64,K]×[K,N] | default, DRAM act. | best 1D, L1 act. | config |
|---|---|---|---|
| qkv 1216×4096 | 29.3 | 24.0 | per_core_N 4, in0_block_w 2, 32 cores |
| o 2048×1216 | 36.9 | **13.9** | per_core_N 1, in0_block_w 16, 38 cores |
| gate/up 1216×4608 | 30.9 | 24.6 | per_core_N 4, in0_block_w 2, 36 cores |
| down 4608×1216 | 78.2 | **26.9** | per_core_N 1, in0_block_w 16, 38 cores |

Rule used (`_pc64`): the widest in0 block that divides K (max 16 tiles), and the fewest cores along N with ≤ 40 cores. All 64-row expert activations now stay in L1.

| | before | after |
|---|---|---|
| One denoise step | 20.1 ms | **14.7 ms** |
| Full forward, 1 chip | 220.9 ms | **193.4 ms** |
| Full forward, 1×4 mesh (2 links, now default) | 166.7 ms | **139.6 ms** |
| Actions PCC | 0.99941 | 0.99941 |

### 2026-12-08: Expert attention as matmuls, fused GeGLU

- **SDPA → batched matmuls.** Each KV head's two query heads are stacked as 128 rows: `Q·Kᵀ` (`transpose_b`), then `attention_softmax_` (scale + mask + softmax in one op), then `·V`. Micro-benchmark: 114 µs (SDPA) → 80 µs, PCC 0.99978 vs 0.99972. Note: SDPA insists its mask lives in DRAM.
- **gate + up → one `[up | gate]` matmul + `ttnn.geglu`** (= `up * gelu(gate)`, PCC 0.99986 for the op alone).

| | before | after |
|---|---|---|
| Denoise step, device time | 14.7 ms | **12.9 ms** (923 ops) |
| Full forward, 1 chip | 193.4 ms | **185.4 ms** |
| Full forward, 1×4 mesh | 139.6 ms | **131.7 ms** |
| Actions PCC | 0.99941 | 0.99940 |

What's left per step: matmuls 5.3 ms, layernorms 2.8 (205 × 13 µs), create_qkv_heads 1.3, RoPE 0.9, concat_heads 0.65, softmax 0.65, KV concat 0.64. Mostly a floor of ~10–40 µs per op × 27 ops per layer.

Tried on the prefix and dropped (1×4 mesh):

| Try | Prefix | Full forward | Accuracy |
|---|---|---|---|
| baseline | 49.9 ms | 131.7 ms | V33 0.703, actions 0.99941 |
| fused GeGLU (per-chip `[up_c | gate_c]`) | — | 132.0 ms | V33 **0.665**, actions 0.99920: geglu's GELU is approximate |
| activations in L1 (K/V kept in DRAM) | 54.9 ms | 136.7 ms | — |

### 2026-12-08: 4 cameras, TP=8, and the 16-chip socket pipeline

**4 cameras.** π0.7 uses 4 camera views; we had 3 from π0.5. With 4, the prefix is 1,088 tokens, and prefix + 50 actions
passes Gemma3's 1,024-token sliding window, so local and global layers now get different masks (the reference already
built both; the TT model had asserted they were equal). Masks and RoPE tables are now built on the host as
`(local, global)` pairs (`TtPi07.host_inputs`). On one chip the SigLIP tower at batch 4 hits its known circular-buffer
clash, so it runs as 2 + 2 there.

**TP=8 prefix.** Gemma3-4B has 4 KV heads, so at 8 chips each pair of chips computes the same KV head
(chip c: Q head c, KV head c // 2). The per-layer K/V all-gather then holds every head twice; `_dedup_heads` keeps one copy
of each with a reshape + slice.

**16-chip layout** (`tt/pipeline_16.py`, test `tests/pcc/test_pcc_pi07_pipeline16.py`), same chips and mesh setup as π0.5's
16-chip pipeline (`open_decode_16_mesh`, FABRIC_2D, rows 0-1):

```
row 0 (1x8):  vision, one camera per chip -> prefix, TP=8 -> concat each stage's K and V -> socket send (0,c) -> (1,c)
row 1 (8x1x1): expert layers 4,4,5,5,4,4,4,4 per chip; hidden state socket c -> c+1; velocity socket 7 -> 0; Euler on chip 0
```

One trace on row 0 and one per row-1 chip (K/V receive + 5 steps); sockets get one eager round before capture.

| | Result |
|---|---|
| Actions PCC, eager / traced / traced with new noise | 0.99921 / 0.99921 / 0.99934 |
| Traced end to end | **146.1 ms** (1×8 mesh with a replicated expert: 145.8 ms) |
| K/V hand-off | bit-exact (max error 0) on all 8 chips |

**Bug: mesh hang after the K/V sends.** Issuing `concat` (a mesh-wide op) between the single-chip `send_direct_async`s on
the 1×8 mesh hung the mesh. Every K/V tensor still arrived bit-exact, but the prefix mesh never went idle (device timeout,
then a `tt-smi -glx_reset`). Socket-only repros (DRAM sources, 2 sockets per chip, CCLs before/after socket creation, no
sync between CCLs and sends) all passed. **Fix:** build all 16 concats first, then issue the sends. A killed hung run
leaves the Galaxy's ethernet cores down (`Timed out while waiting for active ethernet core`), so reset before the next
run. `TT_METAL_OPERATION_TIMEOUT_SECONDS=60` turns a hang into an exception instead of a stuck process.

**Why 16 chips are not faster yet.** Each Euler step still runs all 34 expert layers in sequence: splitting them over
8 chips adds 8 socket hops and removes nothing, because a step is bound by ~900 small ops (≈ 13.5 ms) rather than by
weight bandwidth. The layout pays off for throughput, with several inferences in flight (row 0 starts the next prefix
while row 1 denoises), or after the expert's per-op cost comes down (π0.5 got there with L1-resident weights and fused
decode kernels on each stage chip). The prefix (62 ms of 146) is the bigger latency target.

### 2026-12-08: L1-resident expert weights on the denoise chips

Each denoise chip holds 4-5 expert layers (~26 MB of bf8 weights per layer), so L1 residency is possible there, unlike on
one chip. First, a micro-benchmark of the expert's four weight matmuls at M = 64 (one chip, best 1D config each, µs):

| [64,K]×[K,N] | bf8 DRAM | bf8 L1 | bf8 L1 width-sharded | bf4 L1 |
|---|---|---|---|---|
| qkv 1216×4096 | 24.0 | 24.1 | 24.0 | 23.8 |
| o 2048×1216 | 13.9 | 14.2 | 13.9 | 13.9 |
| up\|gate 1216×9216 | 35.1 | **27.8** | 27.8 | 27.7 |
| down 4608×1216 | 27.0 | 27.1 | 26.3 | 26.4 |

These matmuls are not weight-bandwidth bound: each runs on 32–48 cores walking all of K, so the cores' compute is the
limit. Only up|gate (the largest weight, 11 MB) gains. bf4 buys nothing in time (same as π0.5 found).

π0.5 gets its win from L1-resident weights plus `ttnn.matmul_decode`, which also splits K across cores. At our 64 rows it
does not help (fastest config with PCC ≥ 0.99):

| | `linear`, current | `matmul_decode`, bf8 L1 |
|---|---|---|
| o | 13.9 | 20.0 |
| up\|gate | 27.8 (L1) | 23.7 |
| down | 26.3 | 35.8 |
| qkv | 24.0 | every fast config wrong (PCC ~0.82) |

Many of its configs also give wrong results at M = 64 (PCC 0.7–0.83): it is built for π0.5's 16–32 rows. So we did not
port π0.5's resident-weight path, and kept what measured as a win:

| 16-chip pipeline, traced | e2e | Actions PCC |
|---|---|---|
| baseline | 146.1 ms | 0.99921 |
| + up\|gate weights in L1 (`expert_l1_mlp`, 48 matmul cores) | 144.5 ms | 0.99921 |
| + prefix K/V copies in L1 (the per-step K/V concat reads L1) | **143.8 ms** | 0.99921 |

L1 per denoise chip: ~60 MB of up|gate weights + ~22 MB of K/V on the 5-layer chips. Switches: `Pi07Pipeline16(...,
l1_mlp=, l1_kv=)`, `PI07_L1_MLP` / `PI07_L1_KV` in the test (default on). The remaining per-step time is op count
(~900 ops per step), not weight placement.

### 2026-12-08: Cutting the expert's per-layer cost

Profile of one denoise chip (5 layers, pipeline settings): ~372 µs of device time per layer in 27 ops. The time is not
spread over the op count; a few ops dominate, mostly ones that get only 2 cores because 64 rows is 2 tile rows:

| Per layer | µs |
|---|---|
| PV matmul `[4,128,1152]·[4,1152,256]` (default config) | 48 |
| 4 RMSNorms on [64, 1216] (2 cores each) | 68 |
| `nlp_create_qkv_heads` (2 cores) | 38 |
| QKᵀ / softmax / `nlp_concat_heads` | 23 / 21 / 19.5 |
| 2 RoPE + 2 q/k norms | 38 |
| 4 weight matmuls | 87 |

Kept (both exact):

| Change | Effect |
|---|---|
| PV matmul with an explicit `MatmulMultiCoreReuseProgramConfig` (one core per 32 score rows, whole head_dim) | 49 → 20 µs |
| adaRMS gate folded into the plain post norm's weight: `x + g·(norm(a)·w)` = `x + norm(a)·(w∘g)`, precomputed per step and layer | 2 multiplies fewer per layer |
| Stage device time (5 layers) | 1.86 → 1.68 ms; 27 → 25 ops per layer |

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip pipeline | 143.8 ms | **137.7 ms** | 0.99921 (same) |
| 1 chip | 228.2 ms | **222.2 ms** | 0.99953 |

Tried and dropped (micro-benchmarked at M = 64 first, or measured in place):

| Try | Result |
|---|---|
| Width-sharded RMSNorm | sharded layernorm needs a rectangular core grid; 1216 = 38 tiles = 2 × 19 has no useful one |
| 16×32 tiles (pi0.5's tiny tiles) | head split/concat and RoPE unchanged (kernel-bound, not row-bound); RMSNorm rejects the weight tile |
| QKV as `repeat` + batched per-head matmul (no `create_heads`) | 53.6 vs 65.7 µs, but q/k/v slices eat most of it |
| o-proj as batched per-head matmul + sum (no `concat_heads`) | faster than untuned `linear` in isolation, but 37.6 vs 32 µs against our tuned o-proj in the real stage: reverted |
| `rotary_embedding_llama` with q/k dims permuted to interleaved pairs | 26.3 vs 12.1 µs and PCC 0.985 |
| `matmul_decode` (see the L1 entry) | slower or wrong at 64 rows |

What's left is mostly kernel-bound with stock ops: head split (38 µs on 2 cores), the six norms (~13 µs each on 2 cores),
softmax, RoPE. Going further means custom kernels (π0.5 wrote fused ones: create-heads + RoPE, norm emitting a sharded
layout, gated-residual epilogues) or a different row count per op.

### 2026-12-08: Vision tower: host patch unfold + tanh GELU

**Correction:** π0.7 already ran π0.5's tuned SigLIP tower (since the "reuse our π0.5 TT SigLIP" entry). It is slower per
camera than π0.5's because of the image size, not the code: 448 px gives 1,024 patches per camera vs π0.5's 256. That is
4× the matmul work and 16× the attention, so π0.5's per-camera vision time is out of reach on one chip per camera.

**Profile** (one camera, one chip, traced 16.2 ms; device kernels 15.8 ms over 363 ops):

| Op | Time | Note |
|---|---|---|
| Matmuls | 7.8 ms | FC1 159 µs vs 53 µs for QKV of the same size: the fused exact (erf) GELU costs ~2.9 ms over 27 layers |
| SDPA (16 heads, 1024², head_dim 72 padded to 96, HiFi4) | 3.4 ms | 128 µs/layer |
| Patch extraction (2 permutes + 2 reshapes) | 1.25 ms | pure data movement |
| Head split / concat | 1.7 ms | split on 32 cores |
| LayerNorm (fp32) | 0.9 ms | |

Kept:

| Change | Tower, traced | PCC vs HF (dog / rand / rand) |
|---|---|---|
| baseline | 16.17 ms | 0.9647 / 0.9458 / 0.9602 |
| + patches unfolded on the host (`PatchEmbeddingTTNN.host_patches`; `forward` takes `[N, 1024, 608]`) | 14.80 ms | bit-exact (max diff 0) |
| + fused `GELU_TANH` (`PI0_SIGLIP_GELU=tanh`): SigLIP's trained activation is `gelu_pytorch_tanh`; erf was only "closer" | **13.75 ms** | 0.9685 / 0.9431 / 0.9634 (mean 0.9569 → 0.9583) |

Tried and dropped: SDPA HiFi2 (−0.12 ms, PCC −0.005 to −0.01); SDPA chunks 128/256, 256/256, 64/512 (all slower than the
default 64/256).

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 1 chip | 222.2 ms | **213.6 ms** | 0.99952 (prefix K/V PCC slightly up at every checked layer) |
| 16-chip pipeline | 137.7 ms | **136.4 ms** | 0.99921 (same) |

**Open:** the 16-chip run gained 1.3 ms, not the ~2.4 ms the tower saved per chip; not yet profiled why.
Bigger vision cuts need either splitting each camera over the 4 idle row-0 chips (sequence-parallel with a per-layer
K/V exchange between chip pairs; needs pair-local collectives inside the 1×8 prefix trace) or fused SigLIP kernels.

### 2026-12-08: Measured stage split, and the 1×8 mesh caught up

`Pi07Pipeline16.replay_timed()` syncs row 0 before row 1, so the 16-chip test now prints when row 0 is done.
Row 0 (vision + prefix + K/V send) finishes at 77.6 ms; the 5 denoise steps take 58.9 ms after that (≈ 11.8 ms/step);
end to end 136.5 ms. `bench_pi07_stages.py` on the 1×8 row: vision 14.0, vision + embed 14.4, prefix 62.0, one denoise
step 12.3, full forward **137.5 ms** (was 145.8 before the expert fusions and vision changes).

**Finding:** the 16-chip pipeline is now only ~1 ms faster than one 8-chip row. The expert's cost per step is the same
34-layer chain either way (11.8 vs 12.3 ms), so spreading it over a second row buys nothing for latency; it would for
throughput, with inferences overlapped.

### 2026-12-08: Sequence-parallel prefix (62.1 -> 30.0 ms)

**Profile of the TP=8 prefix** (per chip, 34 layers, 60.9 ms of device time): CCL 26.5 ms (2 all-reduces per layer at
~275 us each + the K/V all-gathers), matmuls 13.8 ms (40-85 TFLOP/s), norms 7.0 ms (2560-wide norms on 34 cores),
SDPA 5.2 ms (one head per chip), adds 4.3 ms. The matmul FLOPs alone are ~5 ms.

**CCL tuning first, all dead ends:** only 2 ethernet links between neighbours (`num_links=4` -> "2 ethernet channels
available"); ring / torus are out on a carved row (π0.5's `RING_TORUS_PREFILL_INVESTIGATION.md`); π0.5's RS/AG worker
settings hung the device; CCL outputs in L1: -0.65 ms.

**Change of layout: sequence parallelism.** Each chip keeps a full copy of the backbone weights (3.4 GB bf8, DRAM has
32 GB) and owns 160 of the 1,088 prefix rows (tile-padded to 8 x 160 = 1,280). Per layer the only collective is the
K/V all-gather over the sequence, which the replicated expert needs anyway. Pieces:
- rows: the replicated embedding times a per-chip one-hot selection matrix (exact; rows past 1,088 are zero);
- masks / RoPE: padded to 1,280 on the host (pad keys hidden, pad query rows copy row 0) and sharded by query row;
- attention: SDPA on 8 local query heads x 160 rows against the gathered 4 KV heads x 1,280 keys;
- K/V for the expert: gathered tensors sliced back to 1,088 (replaces the TP path's head-dedup slices).
`PI07_PREFIX_PAR=tp` keeps the old layout.

| Step | Prefix, traced (1×8) | Note |
|---|---|---|
| TP=8 baseline | 62.1 ms | |
| sequence parallel | 46.9 ms | K/V PCC vs the TP run 0.97-0.99 (the usual image-token K/V sensitivity); vs reference: same as 1 chip |
| + tuned 1D matmul configs for 160 rows (`_SP_MM`) + fused tanh GELU in the gate matmul | 38.9 ms | qkv 76 -> 47 us, o 62 -> 32, down 274 -> 124; Gemma3's MLP is `gelu_pytorch_tanh`, we ran erf before |
| + K/V all-gather with 2 workers per link (`PI07_KV_WORKERS`) | 36.0 ms | 130 -> 85 us per gather, exact |
| + block-sharded RMSNorm (8×5 grid) | 33.6 ms | 32 -> 14.7 us per norm with both layout conversions |
| + 160-row activations in L1 (`PI07_SP_L1`) | 30.8 ms | head split 57 -> 41 us, merge 29 -> 21 us; gathered K/V stay in DRAM (~180 MB) |
| + residual stream / norm outputs in L1 | 30.0 ms | exact |
| + gathered K/V trimmed to 1,088 keys before SDPA (not after) | **29.2 ms** | SDPA skips the 192 padding keys; 1×8 104.8 ms, 16-chip 103.3 ms (row 0 at 44.5 ms), PCC unchanged |

Tried and dropped: merged K+V gather (time scales with bytes: bandwidth-bound) and bf8 K/V gather (no gain);
`all_gather_async` (same 85 us as `all_gather` with 2 workers); SDPA chunk sizes (q 32-160, k 64-512: none beats ~150 us);
batched-matmul attention (205 us, PCC 0.968); HiFi2 SDPA and LoFi gate/up (-0.13 / -0.15 ms, both cost accuracy);
`split_query_key_value_and_split_heads` (rejects this shape); a re-sweep of matmul configs with L1 activations (same picks).

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 1×8 full forward | 137.5 ms | **105.5 ms** | 0.99953 (K/V per layer equal to 1 chip) |
| 16-chip pipeline | 136.5 ms | **104.2 ms** | 0.99920 (new noise 0.99934); row 0 done at 45.4 ms (was 77.6) |
| 1 chip (only the GELU change applies) | 213.6 ms | 211.7 ms | 0.99953 |

**What's left in the prefix** (29.4 ms device per chip): matmuls 12.3 ms (~1.6-2× the DRAM floor with stock configs),
K/V gathers 5.5 ms (bandwidth-bound on 2 links), SDPA 5.1 ms, head split/merge 2.0, norms 1.9, RoPE 1.1, K/V trim
slices 0.9. Next levers: overlap the K/V gather with compute (CCL on its own sub-device, or ring attention), and the
denoise row (58.8 ms) is now the larger half of the 16-chip pipeline.

### 2026-12-09: gtobarTT/pi07-bh-glx-opt cherry-picked (16-chip 103.3 -> 79.1 ms)

Twelve commits from `gtobarTT/pi07-bh-glx-opt` (each verified on its own there), cherry-picked cleanly and re-checked
here on all three configs.

| Change | Stage effect (their measurement) |
|---|---|
| Expert norms HiFi4 -> HiFi2 | denoise step 12.26 -> 11.89 ms |
| Head split/merge over heads (`QWEN_NLP_*_HEAD_SPLIT`, `PI0_MQA_HEAD_SPLIT`, π0.5's settings) | 11.89 -> 10.34 ms |
| Fused q/k RoPE (`rotary_embedding_fused_qk`) | 10.34 -> 9.95 ms |
| Expert residual stream width-sharded on 8×5 (1216 zero-padded to 1280; RMSNorm eps × 1216/1280, weights × √(1216/1280) undo the pad exactly) | 9.95 -> 8.96 ms |
| Expert matmuls LoFi (`PI07_EX_MM_FIDELITY`, compute-bound at 64 rows) | 8.96 -> 8.80 ms |
| Prefix norms HiFi4 -> HiFi2 | prefix 29.20 -> 27.22 ms |
| K/V sockets over 2 fabric links (`PI07_KV_CONNS`: one link was ~7 GB/s, the K/V sends cost 2.5 ms at the end of row 0) | 16-chip 103.41 -> 81.11 ms |
| Per-layer K/V sends straight from the prefix K/V (no 8-chip concat, no receiver slice) | 81.11 -> 80.36 ms |
| Row 0 computes only the last prefix layer's K/V (`need_x=False`) | 80.36 -> 79.85 ms |
| SigLIP QKV writes L1 interleaved, O-proj reads concat heads directly (`PI0_SIGLIP_QKV_IL`, opt-in for π0.5) | vision 14.48 -> 13.33 ms |
| Expert K/V as `[prefix | suffix]` L1 buffers, `ttnn.fill_cache` of the 64 suffix rows per step (`PI07_KV_FILL`) | 16-chip 79.85 -> 79.18 ms |

Re-checked here (traced): 1 chip 211.7 -> 192.3 ms, 1×8 104.8 -> 84.4 ms, 16-chip 103.3 -> 79.1 ms (row 0 done at
39.1 ms, denoise 40.0 ms). Actions PCC 0.99951 / 0.99951 / 0.99921 (new noise 0.99933), vs 0.99953 / 0.99953 / 0.99921
before; the per-layer prefix K/V PCCs match the earlier runs to the third decimal. 1×8 stages: vision 12.8, vision +
embed 13.4, prefix 27.2, denoise step 8.8, forward 84.2 ms.

### 2026-12-09: Next round: expert ops, 2 chips per camera, bf4 prefix weights (16-chip 79.1 -> 77.0 ms)

Kept:

| Change | Effect |
|---|---|
| Expert attention: `scale_mask_softmax_in_place` instead of `attention_softmax_` (same math) | QKᵀ/softmax/PV block 62.4 -> 57.1 µs |
| qkv weights in L1 on the denoise chips (`PI07_L1_EXW`, default `qkv`) | qkv matmul 18 -> 12 µs |

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 79.1 ms (denoise 40.0) | **77.0 ms** (denoise 37.9) | 0.99920 (new noise 0.99932) |
| 1×8 | 84.4 ms | 83.3 ms | 0.99952 |
| 1 chip | 192.3 ms | 191.4 ms | 0.99951 |

Measured and dropped:

| Try | Result |
|---|---|
| qkv + o + down all in L1 (5-layer chips) | does not fit next to the L1 K/V (CB clash); down in L1 alone gains nothing |
| Expert matmuls with more cores (qkv 64, up\|gate 72/96) | flat or slower. Time scales with K (down 27, o 14, qkv 12.6 µs): the 1D multicast's in0 path is the limit, not cores or weight placement |
| in0 width-sharded 1D matmul | worse as shards grow (each core multicasts in turn); down at 8 shards 27.6 -> 23.1 µs alone, not worth the reshards |
| DRAM-sharded matmul | only supports a 32-row in0 (we have 64) |
| Fused SDPA for the expert (q32/64 × k64..576, LoFi/HiFi4) | 127-191 µs vs 57 µs |
| MLP: separate up/gate matmuls with fused GELU, or GELU fused into the multiply | within 2 µs of `geglu`; not worth it |
| **Vision on 2 chips per camera** (sequence parallel, K/V exchange between neighbour chips) | `ttnn.point_to_point` is 0.9 ms per pairwise exchange of 1.2 MB (1.8 ms for 2.4 MB; the L1 variant once returned wrong data). 27 exchanges would cost more than the ~6 ms the split saves. All-gather moves 4× the needed data; sockets (~14 GB/s) would leave ~1-2 ms net at large complexity |
| SigLIP fast-approximate GELU (`PI0_SIGLIP_GELU=erf PI0_SIGLIP_GELU_APPROX=1`) | FC1 94 -> 64 µs (−1.7 ms per camera), but image tokens PCC 0.981 -> 0.967, mid prefix K/V 0.83 -> 0.74-0.78, actions 0.99951 -> 0.99934 |
| SigLIP SDPA HiFi2 | 127 -> 123 µs |
| bf4 backbone MLP weights | prefix 27.18 -> 27.03 ms only (not weight-bandwidth bound), actions 0.99952 -> 0.99871 |

The prefix weights were already bf8 (the `w_dtype` default). With stock ops the denoise layer is now ~210 µs of kernel time
per layer; what's left needs custom fused kernels (π0.5-style), ring attention for the prefix K/V gather, or a
throughput-mode pipeline (row 0 and row 1 are balanced at 39 / 38 ms).

### 2026-12-09: Throughput mode on the 16-chip pipeline (41.7 ms per inference)

`Pi07Pipeline16.stream(inputs)`: row 0 runs inference N+1 while row 1 denoises N. Only host ordering changes; per
iteration: upload N+1's pixels / tokens / state and launch the row 0 trace, read N's actions (waits for row 1), reseed
`x_t` with N+1's noise, launch the row 1 traces. Row 0's K/V sends for N+1 wait until row 1 receives them, and each mesh
runs its queue in order, so nothing is overwritten while still read. Masks and RoPE are not re-uploaded (same prompt
padding as at build).

| 16-chip, traced | ms per inference | inferences/s | Actions PCC |
|---|---|---|---|
| one at a time (`replay`) | 77.0 | 13.0 | 0.99920 |
| throughput mode (`stream`, 20 inferences, alternating noise) | **41.7** | **24.0** | ≥ 0.99920 for all 20 |

The floor is the slower row (row 0, 39.1 ms); the other ~2.6 ms is the host turnaround between reading N's actions and
launching row 1 for N+1. Latency per inference is unchanged.

Also checked and dropped this round: ring attention for the prefix (`ring_joint_scaled_dot_product_attention` only does
non-causal attention with trailing padding, or fully causal attention; our prefix mixes bidirectional image tokens with
causal text + state and Gemma3's sliding window).

### 2026-12-09: First custom kernels: fused q/k norm + RoPE, fused geglu (16-chip 77.0 -> 70.8 ms)

Two `ttnn.generic_op` kernels (reader / compute / writer C++ in `tt/kernels/`, Python wrappers in `tt/`):

- **`fused_qk_norm_rope`**: from the qkv matmul output, one core per (head, 32-row tile row) does head split, RMSNorm over
  head_dim, × weight, and split-half RoPE (`sin` with its first half negated on the host, so `rotate_half` becomes a tile
  swap). v heads are copied. k and v can be written straight into the `[prefix | suffix]` K/V buffers at row 1088, which
  also replaces the two `fill_cache`. Replaces 6 ops per expert layer. The sequence-parallel prefix uses it too
  (16 heads × 5 tile rows = 80 cores); the 1-chip prefix (544 units) keeps the stock ops.
- **`fused_geglu`**: `up * gelu_tanh(gate)` from the `[up | gate]` matmul output, 3 output tiles per core. Replaces 2 slices +
  fast-approximate GELU + multiply, and uses the tanh GELU the expert is defined with.

| Micro-benchmark (traced, one chip) | stock | fused | PCC vs torch (stock / fused) |
|---|---|---|---|
| head split + q/k norm + RoPE + 2 fill_cache | 71.5 µs | 14.2 µs | 0.99998 / 0.99999 |
| geglu on [64, 9216] | 23.8 µs | 8.1 µs | 0.999978 / 0.999995 |

Lesson: build the kernel's core set with `ttnn.num_cores_to_corerangeset` (merged rectangles). With one `CoreRange` per
core, binaries and CB configs go out per core and cost ~0.43 µs per core (geglu on 96 cores: 41.7 vs 8.1 µs).

| Traced | before | + fused q/k (expert) | + prefix | + geglu | Actions PCC |
|---|---|---|---|---|---|
| 16-chip | 77.0 | 72.3 | 71.6 | **70.8 ms** (row 0 38.4, denoise 32.4) | 0.99919 |
| throughput mode | 41.7 | 40.2 | 39.5 | **39.5 ms** | 0.99919 |
| 1×8 | 83.3 | 79.6 | 79.0 | **78.4 ms** | 0.99953 |
| 1 chip | 191.4 | 187.7 | — | **187.1 ms** | 0.99952 |

In place the gains are ~1/3 to 1/2 of the micro-benchmark's (the stock chain overlaps better in the real trace).

Dropped: `[prefix | suffix]` K/V buffers on the 1×8 / 1-chip path (82.1 vs 79.0 ms: all 34 layers' buffers only fit in
DRAM, and QKᵀ / PV reading K/V from DRAM costs more than the concats into L1 save); K stored pre-transposed for QKᵀ
(23.5 vs 23.6 µs); 1D configs for QKᵀ (slower).

Denoise stage profile now: ~180 µs of kernels per layer (real ~190 µs incl. hops, so kernel-bound): weight matmuls 73,
attention (QKᵀ 22 + softmax 15 + PV 18) 55, 4 RMSNorms 27, the two fused kernels 20, misc 7 µs.

### 2026-12-09: Fused expert attention kernel (16-chip 70.8 -> 66.3 ms)

`tt/fused_ex_attn.py` + `kernels/ex_attn_{reader,writer,compute}.cpp`: QKᵀ + mask + softmax + PV + head concat for the
expert's 64 query rows in one `generic_op`, replacing 2 batched matmuls, `scale_mask_softmax_in_place` and
`nlp_concat_heads` (QKᵀ 22 + softmax 15 + PV 18 + concat 3 µs per layer).

Design (flash-decoding style, keys split into 12 chunks of 3 tiles):
- GQA: the 2 query heads of a kv head are stacked as 128 rows (4 query tile rows) sharing one K/V read.
- Each kv head gets a 6×2 block of cores (48 cores). Core (h, 0) reads the head's q and multicasts it over the block;
  every core reads its K / V / mask chunk.
- Per query tile row: s = q Kᵀ + mask, m = rowmax, P = exp(scale (s - m)) (approximate exp, scale folded in),
  l = rowsum P, O = P V unnormalized.
- Partials are written straight into the L1 circular buffers of the block's 8 combiner cores (one per query tile row
  and half of head_dim) with a semaphore count; each combiner rescales the 12 chunks to the global max, normalizes and
  writes the concatenated-heads layout the o projection reads.

What it took (each measured with in-kernel `DeviceZoneScopedN` zones):

| Step | partial + combine kernel time |
|---|---|
| First version: two ops (partials to an interleaved L1 tensor, then a combine op), 12 chunks × 4 rows | 44.7 + 30.1 µs |
| Approximate exp (exact exp with scale: 1.1 µs per tile) | 34.3 + 15.3 µs |
| Per-core rotated start page for the K / V reads (V chunk 22 -> 6.7 µs) | 32.5 + 15.2 µs |
| One op: q multicast over a head's block, partials pushed into the combiners' L1 | **30.3 µs** |

In the 5-layer denoise stage: 0.90 -> 0.78 ms of kernels (~24 µs saved per layer).

| Traced | before | fused attention | Actions PCC |
|---|---|---|---|
| 16-chip | 70.8 | **66.3 ms** (row 0 unchanged at 38.4) | 0.99921 |
| throughput mode | 39.5 | 39.5 ms (row 0 bound) | 0.99921 |
| 1×8 | 78.4 | **73.8 ms** (denoise step 7.8 -> 6.9 ms) | 0.99954 |
| 1 chip | 187.1 | **182.6 ms** | 0.99953 |

Things learned, for the next kernel:
- **Blackhole FPU ELWMUL accumulates into DST** (`Dst += A * B`; DST comes back zeroed after a pack). A chain of
  `mul_tiles` into the same DST tile is a free accumulator; writing a product into a DST tile that already holds one
  silently adds to it (our first combine summed chunk 1 three times).
- **Worker NoC columns on Blackhole jump 7 -> 10.** A multicast rectangle spanning the gap hangs the device; keep each
  multicast group inside logical columns 0-6 (or 7-11). With the sender inside the rectangle, use
  `noc_async_write_multicast_loopback_src` (linked) + `noc_semaphore_set_multicast_loopback_src`, and swap the
  rectangle corners when the kernel runs on NOC1.
- **Interleaved L1 reads collapse when many cores read contiguous page ranges in lockstep**: their start pages land on
  a few banks. Rotating each core's start page cut a 24-tile chunk read from 22 to 6.7 µs. Aggregate read bandwidth from
  interleaved L1 (or DRAM) with ~100 cores reading at once is only ~0.3-0.9 TB/s here (`rd_only` probe: 1 core reads
  24 tiles in 1 µs; 96 cores in 16 µs), so K/V traffic (4.7 MB per layer) sets the floor.
- Fill constant tiles (zeros, reduce scaler) with `Noc::async_write_zeros` + a few stores; a 512-store loop from a
  data-movement core costs ~4 µs per tile.
- The op's circular buffers must fit below the L1 K/V buffers of the 16-chip denoise chips: the first single-op version
  (436 KB) clashed; computing a_c in place and dropping the separate weight buffer brought it to ~380 KB.

Next for this kernel: the partial compute (~12 µs for 4 rows on 48 cores) and input arrival (~7 µs) are now the critical
path; options are matmul_block for QKᵀ / PV, more cores (2 blocks per head), and bf8 K/V (halves the K/V traffic, also
the socket transfer; accuracy untested).

pi0.5 -> pi0.7 audit (read-only, against the same tree): everything pi0.5 does is in pi0.7 as the same or a stronger
variant, or was dropped for a measured reason (accuracy or no gain), except: bf8 prefix K/V on the denoise chips,
prefix norm outputs kept block-sharded into the next matmul, bf8 prefix matmul outputs, fp32 accumulation off on the
expert LoFi matmuls / norms, RoPE tables in L1, and 2 command queues with persistent input buffers (the last one does not
change the measured latency; inputs are uploaded before the timer).

### 2026-12-09: bf8 K/V on the denoise chips, attention on 96 cores (16-chip 66.3 -> 65.1 ms)

| Change | Result |
|---|---|
| Fused attention: 2 core blocks of 12 per kv head (96 cores; each block takes 2 of the 4 stacked query tile rows), q read and multicast before the V reads, partial O sent as bf8, K/V read as bf8, suffix mask uploaded as bf4 (0 / -1e9 survive block floats) | traced micro-benchmark 34.9 -> 27.5 us (24.6 us device profiler) |
| `[prefix\|suffix]` K/V buffers on the denoise chips in bf8 (`PI07_KV_BF8`): received prefix K/V typecast once per inference, `fused_qk_norm_rope` writes the suffix rows as bf8 | 16-chip 66.3 -> **65.1 ms**, PCC 0.99920 (noise 0.99933) |

1 chip 182.6 ms (0.99952), 1×8 73.9 ms (0.99955): unchanged within noise (they run the stock path with bf16 K/V).

Kernel timeline now (device profiler, one layer): q lands at 3-9 µs, K at 4-7 µs, the 2 query tile rows take ~2.7 µs
each, partial sends end at 12-20 µs, the combine ends at ~24 µs. Dropped: LoFi in the kernel (no gain, PCC 0.99855);
more expert weights in L1 (`PI07_L1_EXW=qkv,o,down` clashes with the kernel's circular buffers; `qkv,o` no gain).
Notes: `ttnn.fill_cache` needs input and cache in the same dtype (typecast the received K/V in L1 first); bf8 tiles are
1088 B, bf4 576 B, so tile sizes come from the CB (`get_tile_size`) in every reader/writer.


### 2026-12-09: Fused residual norm pair for the expert (16-chip 65.1 -> 62.9 ms)

Audit item "prefix norms kept block-sharded into the next matmul" measured first, on the 160-row prefix shapes (1 chip,
traced): the norm with both layout conversions is 11.9 µs (each conversion ~3.7 µs). A 2D matmul that takes the
block-sharded norm output directly is far slower than the tuned 1D one (qkv 68 vs 41 µs, gate/up 128 vs 80, down 132
vs 120, o 37-41 vs 28.5); a width-sharded stream instead (1D matmul writing width-sharded, width-sharded norm, sharded
add) costs the same as now (norm alone 11.1-12.3 µs). Dropped: worth ~0 ms. bf8 activations into the expert matmuls:
0.2-1.5 µs per matmul (o already gets bf8 from the attention kernel), ~0.3 ms in total; not done.

The expert's half-layer tail on the width-sharded stream, `rms_norm(a)` -> `add` -> `rms_norm(x)` (adaRMS scale /
shift) -> `to_memory_config` (interleaved, for the next matmul), is 18.2 µs traced; each op is tiny (norm 7.1, add 6.2,
conversion 3.3 µs), so it is mostly per-op cost. `tt/fused_res_norm.py` does it in one `generic_op` on the stream's 40
cores (one tile column each), `PI07_FUSED_RESNORM` (default on):

- per norm: each core's row sums of squares as a row vector, `J @ (t²)ᵀ` (J: ones in row 0); the writer sends row 0
  (64 bytes per tile row) into row c of a reducer core's gather tiles; the reducer computes `Jw @ G` (Jw = 1/W in row 0;
  a spare gather row holds eps·W, so the matmul gives mean + eps), transposes it to a column, applies rsqrt to the
  column faces only (`VectorMode::C`) and multicasts it back (two rectangles: the NoC column gap); consumers broadcast
  column 0
- x' = x + a·r1·w1 written into the sharded output; h = x'·r2·w2 + b2 written interleaved; a stage's last layer runs
  only the first half

| Step | Traced µs |
|---|---|
| stock chain | 18.2 |
| first version (full-tile mul + add + rsqrt on the reducer, ones tiles read from DRAM) | 13.7 |
| 1/W and eps folded into the reducer matmul, rsqrt on the column faces only (reducer 2.6 -> 1.4 µs per norm) | 11.3 |
| J / Jw built in each core's L1 (40 cores reading one DRAM ones tile took up to 3 µs) | **10.2** (one half: 5.9) |

PCC vs torch fp32: x' 1.000000, h 0.999992 (stock chain 0.999988). Fast-approximate rsqrt: no gain.

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 65.1 ms (denoise 26.7) | **62.9 ms** (denoise 24.4) | 0.99921 (new noise 0.99933) |
| throughput mode | 39.5 | 39.6 ms (row 0 bound) | |
| 1×8 | 73.9 ms (step 6.86) | 71.7 ms (step 6.44) | 0.99954 |
| 1 chip | 182.6 ms | 180.5 ms | 0.99952 |


### 2026-12-09: Prefix attention on the expert's key-split kernel (16-chip 62.9 -> 61.0 ms, row 0 38.4 -> 36.5)

Fresh per-op profile of a prefix layer on the 1×8 row (device kernels, per chip, ~763 µs): matmuls ~360 (gate with
fused GELU 101, up 77, down 117, qkv 38, o 27), K and V all-gathers 2 × 80, SDPA 125, K/V trim slices 2 × 13.5,
norms 4 × 6 + 8 × 2 conversions, fused q/k norm + RoPE 22.

K/V all-gather, measured again (1×8, traced, `[1, h, 160, 256]` per chip, 2 links × 2 workers): 1 head 44 µs, 2 heads
48, 4 heads 84, 8 heads 157; bf8 79 vs bf16 84 µs at 4 heads; 1 worker or 1 link is slower. ~40 µs is fixed and the
rest does not follow bytes (bf8), so it looks per-packet bound; not pursued further.

`fused_ex_attn` generalized: q page index per kv head (`ROWS`) and mask rows shared by the stacked heads (`MR`) as
compile-time args, core blocks of any C cores per contiguous NoC column run, C / fidelity / exact-or-approximate exp
as arguments. On the prefix (1 chip, traced; q [8, 160, 256], gathered K/V [4, 1280, 256] in DRAM with the padding keys
masked, so no trim needed for attention; mask bf4, 160 rows shared by both stacked heads):

| Variant (C = 10 key chunks, 2 row blocks per kv head, 80 cores, nj = 4) | µs | PCC vs torch fp32 |
|---|---|---|
| stock SDPA (HiFi4, exact exp, q 32 / k 64 chunks) + `nlp_concat_heads`, 1088 keys | 151.6 | 0.99977 |
| fused, approximate exp, HiFi2, bf8 partials | 49.3 | 0.99944 |
| + bf16 partials | 49.5 | 0.99947 |
| + HiFi4 | 58.0 | 0.99951 |
| exact exp (HiFi2, bf8 partials): **used** (`PI07_FUSED_PATTN`, default on) | **73.8** | 0.99994 |
| exact exp + HiFi4 + bf16 partials | 82.8 | 0.99999 |

The approximate exp is nearly all of the error. C = 20 / split 1 (64.4 µs) and C = 5 / nj 8 (62-85 µs) were slower
than C = 10 at approximate exp. The trims stay (the expert reads the 1,088-key K/V).

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 62.9 ms (row 0 38.4) | **61.0 ms** (row 0 36.5) | 0.99925 (new noise 0.99935) |
| throughput mode | 39.6 | **37.7 ms** (26.5/s) | |
| 1×8 | 71.7 ms (prefix 26.6) | 69.7 ms (prefix 24.5) | 0.99951 |
| 1 chip (prefix not sequence parallel: unchanged) | 180.5 ms | 180.3 ms | 0.99952 |

Follow-ups (same day):

| Change | Result |
|---|---|
| Attend only the first 36 of the 40 gathered key tiles (the last 6 are padding): C = 12 chunks of 3, 96 cores (`kt` argument) | kernel 73.7 -> 69.0 µs; 1×8 prefix 24.49 -> 24.40 ms |
| K/V all-gather into L1 (the kernel reads L1, the trims write the expert's copies to DRAM; `PI07_KV_GATHER_L1`) | 1×8 prefix 24.40 -> 23.99 ms, full 69.1 ms (PCC 0.99952); 16-chip **60.3 ms** (row 0 35.9, PCC 0.99920, new noise 0.99932), throughput 37.1 ms (27/s) |

Profile of the kernel on the prefix (device zones, C = 12): q / K land at 6-22 µs (96 cores reading 4.6 MB of K/V from
DRAM), 5 query rows at ~6 µs each (exact exp), combine ~11 µs after the last chunk, of which ~6.5 µs is the exact exp
of the 12 chunk maxima. Measured and dropped:

| Try | Result |
|---|---|
| Approximate exp in the combine only | 69.0 -> 62.5 µs, PCC vs torch 0.99994 -> 0.99973 |
| GELU in the multiply instead of the gate matmul (`input_tensor_a_activations`) | MLP front 193.0 -> 191.2 µs |
| Merged [up \| gate] matmul + `fused_geglu` on 160 rows | 177 µs matmul + geglu = 211 µs, slower |
| fp32 accumulation off on the matmuls (`PI07_MM_FP32ACC=0`, audit item) | 1×8 69.7 -> 69.7 ms, actions PCC 0.99951 -> 0.99940 |

Remaining audit gaps: bf8 prefix matmul outputs, fp32 accumulation off on expert norms, RoPE tables in L1.

### 2026-12-09: bf8 prefix K/V (16-chip 60.3 -> 59.3 ms, 1×8 69.1 -> 66.8 ms)

The sequence-parallel prefix now writes its K/V in bf8 straight from the fused q/k norm + RoPE kernel
(`PI07_PREFIX_KV_BF8`, default on). The all-gather, the prefix attention's K/V reads, the trims and the 16-chip K/V
socket sends all move half the bytes, with no typecast anywhere: the denoise chips already kept K/V in bf8, and on the
1×8 mesh the expert writes its suffix K/V in the prefix's dtype before the concat.

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 60.3 ms (row 0 35.9) | **59.3 ms** (row 0 34.8) | 0.99920 -> 0.99921 (new noise 0.99932) |
| throughput mode | 37.1 ms | **35.9 ms** (27.9/s) | |
| 1×8 | 69.1 ms | **66.8 ms** | 0.99952 -> 0.99954 |

Per-layer prefix K/V PCC on the 1×8 mesh (bf16 -> bf8) moves by at most 0.004 either way (layer 16 V 0.8317 ->
0.8275, layer 33 V 0.7383 -> 0.7416); velocity step 0 is unchanged at 0.99711.

Measured and dropped this round:

| Try | Result |
|---|---|
| **Early K/V sends** (each stage's K/V sent right after the prefix computes that stage's last layer, so Euler step 1 runs during the prefix) | denoise after row 0 24.4 -> 20.4 ms as expected, but row 0 35.9 -> 44.0 ms (bf16) / 34.8 -> 41.1 ms (bf8): a send blocks its chip's queue, and the sequence-parallel prefix all-gathers every layer, so each stage's ~1 ms send stalls all 8 chips in turn (at the end, all 8 send at once). Needs the sends on their own sub-device so they overlap the prefix; the prefix and vision ops use the whole 12×10 grid, so that means shrinking every op's grid. Est. ~55 ms if it overlapped fully |
| More socket connections per K/V socket (`PI07_KV_CONNS=4`) | not possible: 2 fabric links between the rows (`num_cores <= num_available_links`) |
| Cheaper SigLIP tanh GELU (fused into FC1, ~58 µs of its 128 µs): x·sigmoid(2u) with the fp32-accurate exp + SFPARECIP and one Newton step | bf16-exact on [-6, 6] but no faster (127.5 vs 128.3 µs). With the fast `exp_21f` instead: 111.8 µs but 10-18% of outputs off by 1 bf16 ulp on [-3, 1] (its 2^f polynomial is ~1e-3). Not worth a shared LLK change plus a host rebuild to gate it |
| Width-sharded in0 for the expert down / o matmuls (the producer kernels could write it directly) | down 25.5 -> 23.8 µs, o 12.7 -> 11.9 µs alone: ~2.5 µs per layer, not worth the kernel changes |

SigLIP per layer at 1,024 tokens (tracy, one camera): FC1 + tanh GELU 121.5 µs, SDPA 127 µs, QKV 67 µs, FC2 57 µs,
O 21.5 µs, 2 layer norms 33 µs, head split 17.5 µs / merge 7.2 µs (the model's head-split knobs on); ≈ 12.4 ms per
camera. The SDPA chunk sizes and HiFi2 were swept before (post_mortem 2026-12-08).

Follow-up: **bank-grouped socket packets** (tt-metal change, `send_direct_async`). The sender sent one fabric packet
per tile page (1,088 B in bf8, each with a blocking header flush), although a packet holds 4,352 B: consecutive pages of
an interleaved tensor land in different DRAM banks, so they could not share a packet. Pages p, p + 8, p + 16, p + 24 do
sit back to back in one bank, so a new reader (`sender_direct_reader.cpp`) fills each CB entry in that order and the
writer sends the entry as one packet (4 bf8 / 2 bf16 tiles). The host only turns it on for interleaved tensors whose
per-core page ranges are whole groups; anything else takes the old path. Bit-exact on bf8 / bf16 DRAM, a shape that
falls back, and L1 interleaved, with 1 and 2 connections (prefix chip (0,0) -> denoise chip (1,0)).

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 59.3 ms (row 0 34.8) | **59.1 ms** (row 0 34.5) | 0.99921 (new noise 0.99932) |
| throughput mode | 35.9 ms | **35.6 ms** (28.1/s) | |

The K/V sends are now link-bound (~18 GB/s over the 2 links between the rows): early per-stage sends with grouped packets
still stall row 0 by ~0.56 ms per stage (row 0 39.0 ms, end to end 59.4 ms, throughput mode 46.4 ms), so they stay off.

Remaining audit gaps: bf8 prefix matmul outputs, fp32 accumulation off on expert norms, RoPE tables in L1.

### 2026-12-09: Fused expert up|gate matmul + geglu (16-chip 59.1 -> 57.9 ms)

The expert's [64, 1280] × [1280, 9216] up|gate matmul (26-30 µs) and the geglu after it (7.3 µs) are now one
`ttnn.generic_op` (`tt/fused_upgate_geglu.py`, `kernels/ugg_*.cpp`), used when the expert weights are in L1 (16-chip
denoise chips; `PI07_FUSED_UGG=0` turns it off):

- `shard_upgate` stores each core's weight columns (up j, j+1 and the matching gate columns) as its own L1 shard on
  72 cores: no scattered weight reads (72 cores reading interleaved L1 at once ran at ~7 GB/s each).
- h (64 × 1280, 160 KB) is multicast once, in K chunks of 8 tiles, from core 0 to two rectangles (split where the NoC
  columns jump). One semaphore per core counts chunks: no per-block handshakes, which is what bounds the stock 1D
  matmul at 64 rows. Core 0's writer kernel reads h on the other NoC while its reader multicasts.
- Each core accumulates its up and gate tiles in one fp32 DST block (`dst_full_sync_en`, 8 tiles), applies tanh GELU
  and the product there and packs [64, 64]: the [64, 9216] intermediate never exists.

| Traced micro-benchmark (1 chip) | µs | PCC vs torch |
|---|---|---|
| stock: 1D mcast matmul + fused geglu | 29.5 | 0.999803 |
| fused, h read by the multicasting reader | 18.9 | 0.999806 |
| fused, h read by the writer (other NoC) | **16.9** | 0.999806 |

Device profile of the fused kernel: matmul ≈ 4.5 µs of math but finishes at ~10 µs (waiting on the h chunks), GELU +
product 6.5 µs.

L1 cost: an L1 buffer takes the same address range on every core, so the 174 KB per layer shard costs 174 KB of address
space per core, where the interleaved weight cost ~104 KB. With qkv also in L1 the 4-layer chips came up 62 KB short
(`static circular buffer region ends at 329472`, L1 buffer at 267328). The fused kernel's default therefore keeps qkv in
DRAM (`PI07_L1_EXW` defaults to `none` with it): qkv 12 -> 18 µs per layer, still ~8 µs per layer net. Capping the
down matmul's in0 block at 8 or 12 tiles (to shrink its CBs instead) cost more than it saved.

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 59.1 ms (denoise 24.6) | **57.9 ms** (denoise 23.4) | 0.99920 (new noise 0.99932) |
| throughput mode | 35.6 ms | 35.6 ms | |

Bugs found on the way:

- **Semaphore source reuse.** The sender wrote `sem = c + 1` while the previous semaphore multicast could still be
  reading it as its source, so a receiver could see c + 2 before chunk c + 1 arrived (garbage on the far rectangle,
  first launch, 1-tile chunks). Fixed with `noc_async_writes_flushed()` before the update.
- **One sender per rectangle** (14.8 µs alone) hung when h was read on the multicast NoC, even on one chip. With the
  reads on the other NoC it passed repeated runs on 5 chips, but still hung inside the 16-chip pipeline (eager
  build, after `glx_reset`). Parked: worth ~0.36 ms end to end.

Also fixed: `fused_res_norm` at 160 rows (Mt = 5) overflowed DST and returned inf; its partial / reduce passes now run in
blocks of 4 tiles (only the prefix trial used that shape). The fused prefix residual norm itself measured 19.9 µs +
4.7 µs reshard vs 27.0 µs stock per call: marginal, parked.

### 2026-12-09: What bounds the 160-row prefix matmuls; bf8 o / down inputs (16-chip 57.9 -> 56.9 ms, row 0 34.5 -> 33.5)

Per chip on the 1×8 row, the prefix MLP is ~300 µs of a ~680 µs layer (gate + GELU 104, up 80, down 120). One chip,
traced, the model's 1D configs:

- **Not weights, not math.** bf4 weights: 0-3 µs faster; LoFi: 0-2 µs; fp32 accumulation off: ~0.
- **Not the per-block handshake.** in0_block_w past 2 (up) / 20 (down) does not help; 32-40 cores are slower, 107 not
  faster than 80.
- **Two limits.** Rows M = 32 .. 160 with weights in DRAM vs L1:

| µs | M 32 | 64 | 96 | 160 |
|---|---|---|---|---|
| up, weights DRAM | 74.1 | 74.8 | 76.1 | 79.9 |
| up, weights L1 | 55.1 | 60.3 | 66.4 | 79.1 |
| down, weights DRAM | 84.0 | 84.8 | 85.2 | 124.2 |
| down, weights L1 | 41.2 | 57.9 | 81.5 | 135.1 |

  With DRAM weights, gate / up sit on a weight-streaming floor (~75 µs for 28 MB, ~370 GB/s). The part that grows with
  M has the same slope for both shapes: ~27 GB/s of in0 (M × K activations multicast to every core). down's in0 is
  4× up's (K = 10,240), so at 160 rows it is in0-bound.
- Taller output subblocks (5×1 with `dst_full_sync_en`, 8 fp32 DST tiles) to reuse in1 across the 5 row tiles: no
  faster, and the stock matmul returns wrong results with it (PCC ~0.7).

So the in0 bytes matter: bf8 in0 (outlier-channel test input, PCC vs torch fp32):

| Matmul | bf16 in0 | bf8 in0 |
|---|---|---|
| down | 119.8 µs, 0.999968 | **98.5 µs**, 0.999922 |
| o | 28.6 µs, 0.999969 | **23.4 µs**, 0.999899 |
| qkv | 40.5 | 38.7 |
| up / gate + GELU | 79.9 / 104.3 | 80.8 / 105.8 (weight-bound) |

The producers now write bf8 directly (`PI07_SP_BF8_ACT`, default on, sequence-parallel prefix only): the prefix
attention kernel got an `out_dtype` (attention + o 96.5 -> 91.1 µs; attention PCC 0.999941 -> 0.999914), and the
gate · up multiply outputs bf8 for down.

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 1×8 | 66.8 ms | **65.8 ms** | 0.99954 -> 0.99949 (prefix K/V PCC within 0.004) |
| 16-chip | 57.9 ms (row 0 34.5) | **56.9 ms** (row 0 33.5) | 0.99920 -> 0.99918 (new noise 0.99930) |
| throughput mode | 35.6 ms | **34.6 ms** (28.9/s) | |

What is left in the prefix MLP: gate / up at the DRAM floor plus the 25 µs tanh GELU fused into gate (it runs after
the matmul, not under the weight stream). A fused gate|up kernel that streams both weights and applies the GELU while
the next weights arrive could reach ~150 µs for the pair (56 MB at ~370 GB/s) vs 184 µs + the multiply today.

### 2026-12-09: Fused prefix gate | up + geglu kernel: parity, not shipped

Goal: put the prefix MLP front (gate + GELU 104 µs, up 80 µs, bf8 multiply; 193 µs per layer on one chip) on one
DRAM weight stream (floor ~150 µs for the 56 MB of gate + up) with the GELU applied while the next weights arrive.
Kernel (archived outside the tree, `pi07_logs/fused_gate_up_2026-12-09/`): every core owns 2-3 output columns (one
(up, gate) weight column pair each), h (160 × 2560) is multicast once and stays resident (the expert kernel's reader),
weights stream in K chunks with fp32 partials in L1 (packer L1 accumulation), geglu on the previous pair, bf8 output.

| Step (1 chip, traced, stock 193 µs) | µs | What it showed |
|---|---|---|
| first version: 80 cores, weights read tile by tile on BRISC | 334-411 | streaming at ~190 GB/s |
| host tile layout: each core's K-chunk block contiguous in one DRAM bank, banks rotated per step (one read per block) | 271 | a [K, 2F] layout 640 tiles wide put every core on the same 2 banks at once |
| weight stream on NCRISC / NOC0 (the DRAM-read NoC) instead of BRISC / NOC1 | 223 | **1.4× on the same reads**; streaming alone now 157 µs (~357 GB/s, the stock matmul's rate) |
| h read on its own chunk size, right after the first weight blocks | 209 | device profile: h multicast (800 KB from one sender) 50-77 µs, ~16 GB/s; compute per pair ~30 µs (HiFi2 math ~21, epilogue 8.5) |
| all 120 cores (80 × 3 + 40 × 2 columns, per-core block lists) | **189** | parity |
| h in bf8 (80 cores) | 177 | gate·up PCC 0.99994 -> 0.99979 on an outlier test input |
| cores pinned to their nearest DRAM bank | 248 | loads the banks unevenly; rotating is better |
| several block reads in flight (transaction ids) | no change | waiting on transaction id 0 never returns: use ids ≥ 1 |

In the model: 1×8 65.8 -> 65.6 ms (actions 0.99949 -> 0.99952; bf8 h: 65.9 ms), 16-chip 56.9 -> 56.8 ms but throughput
mode 34.6 -> 34.9 ms. Not worth three kernel files and a custom weight layout: removed. What would make it pay: a
faster h distribution (several senders on separate paths: one sender per rectangle hung in the 16-chip pipeline, see
the up|gate entry) or LoFi math (dropped earlier for accuracy). The stock prefix MLP is within ~25% of its DRAM floor.

### 2026-12-09: K/V all-gather `chunks_per_sync=4` (16-chip 56.9 -> 56.0 ms, throughput 34.6 -> 33.7 ms)

Fresh device profile of 6 prefix layers on the 1×8 row (≈625 us per layer): matmuls 332 us, the two K/V all-gathers
143 us (23%), attention 58-68, fused q/k norm + RoPE 21, norms / reshards / adds ~50. The gathers move only
[1,4,160,256] bf8 per chip each, so I swept `ttnn.all_gather` alone on 1×8 (traced, 50 reps):

| [1,4,160,256] bf8, 2 links, Linear | us |
|---|---|
| default workers | 118 |
| 2 workers per link (shipped before) | 77 |
| 2 workers + `chunks_per_sync` 3..80 | **62.6** (1-2: 77-92) |
| 1 / 3 / 4 workers + `chunks_per_sync=4` | 81 / 73 / 87 |
| `num_buffers_per_channel` 2 / 4 / 8 | no change |
| merged K\|V [1,8,160,256] | 113 (vs 2 × 62.6) |
| `all_broadcast` | 63 (but every chip's slice comes back as a separate tensor) |

With chunks_per_sync=4 the gather costs ~22 us fixed plus ~0.25 us per bf8 tile (1 tile per chip 22.7 us, 40 tiles
35 us, 160 tiles 62.6, 320 tiles 107-113); bf16 now costs more than bf8 (88 vs 63 us), so the marginal part is the
link: the middle of the line carries 4 of the 8 slices each way, ~14 GB/s over the 2 links. Shipped as the default
for the K/V gather (`PI07_KV_CHUNKS`, 0 = op default).

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip end to end | 56.9 ms | **56.0 ms** | 0.99918 (new noise 0.99930), unchanged |
| 16-chip row 0 | 33.5 ms | **32.6 ms** | |
| 16-chip throughput mode | 34.6 ms | **33.7 ms** (29.6/s) | |
| 1×8 | 65.8 ms | **64.9 ms** | 0.99949, unchanged |

What's left in the gather: merging K and V into one gather would save ~12 us per layer (0.4 ms) but needs head
offsets in the fused q/k/RoPE kernel and the attention kernel. The bandwidth part can only be hidden, not cut, and
the layer's chain (qkv -> K/V -> attention -> MLP -> next layer's qkv) leaves nothing independent to overlap with.

### 2026-12-09: K and V in one all-gather (16-chip 56.0 -> 55.5 ms, row 0 32.6 -> 32.1)

The fused q/k norm + RoPE kernel can now write K and V into one [1, 8, 160, 256] tensor (V in heads 4-7; the host
just computes different destination pages), so the prefix gathers [K | V] in one all-gather (113 us vs 2 × 62.6 us
with `chunks_per_sync=4`, from the sweep above). The prefix attention kernel reads V from heads `v_head0..` of the same
tensor (one compile-time offset in `ex_attn_writer.cpp`); the expert's trimmed K / V for the 16-chip sends are the
same two DRAM slices as before, now taken from the merged tensor. `PI07_KV_MERGED=0` restores two gathers.

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip end to end | 56.0 ms | **55.5 ms** | 0.99918 (new noise 0.99930), unchanged |
| 16-chip row 0 | 32.6 ms | **32.1 ms** | |
| 16-chip throughput mode | 33.7 ms | 33.7 ms | |
| 1×8 | 64.9 ms | **64.5 ms** | 0.99949, per-layer K/V PCC identical |

Checked and dropped this round:

| Try | Result |
|---|---|
| **Vision on 2 chips per camera, revisited** with direct-write sockets inside the row-0 mesh (`SigLIPPairSP`, kept in `pi07_logs/vision_pair_sp_2026-12-09/`): chip i owns half i % 2 of camera i // 2 (512 patches), the pair swaps its bf8 LN1 output (0.6 MB) every layer, each chip attends 512 queries over [own \| partner] keys (key order is irrelevant without a position bias, so all chips run one program), 2×2 pooling stays inside each half and the image-token all-gather then yields the 4 cameras in order | correct and slightly more accurate than one camera per chip (image tokens vs HF 0.968-0.975 vs 0.952-0.969), but **14.0 vs 13.8 ms**: compute drops to 11.1 ms, the swap costs 2.9 ms (53.6 us per direction; only 2 fabric links between neighbours, 3 connections are refused). The two directions run one after the other because each send waits for its receiver's buffer advertisement and one mesh queue orders the ops (the reverse order deadlocks). At 512 rows the matmuls do not halve (FC2 57 -> 44 us, SDPA 127 -> 95). A combined send + receive op could overlap the directions (~1.2-1.5 ms net), but both directions would then share the fabric worker channels |
| Custom head split / concat (`generic_op` tile permutes on 120 cores) for SigLIP | exact, 47 -> 16 / 17 -> 7 us against the stock ops as π0.5 runs them, but pi0.7 already sets the head-split knobs (`QWEN_NLP_CREATE_HEADS_HEAD_SPLIT` ...): stock is 18 / 8 us there, so 3 us per layer. Archived next to the prototype above. (The earlier SigLIP profile without those knobs overstated the head split.) |
| SigLIP SDPA: fast exp; chunks 32 × {128, 256, 512, 1024}, 64 × {128, 1024} | exp no change (not exp-bound); every chunk choice slower than 64 / 256 (32-row chunks +3.5 ms) |
| Early K/V sends on their own sub-device (cores (0..3, 9)) | the first full-grid op already fails (`Programs must be executed on a single sub-device`: the vision position-embedding add, then many 120-core ops in shared π0.5 code). Events, which could order the send after its producer, are refused during trace capture, so the send kernel would also need a global-semaphore wait |

16-chip device profile (raw `cpp_device_perf_report.csv`; tracy's op report can't place the single-device socket ops):
the row-0 chips run 31.4 ms of kernels in a 32.3 ms span (kernel-bound); denoise stage 0 waits 32.3 ms for its first
K/V, then takes 8 more receives of ~70 us + `fill_cache` 10.5 us each (0.65 ms) before step 0; one expert layer is
~118 us of kernels; a hop between stages is ~80 us all in.

### 2026-12-09: Throughput mode: row 0's input upload off the critical path (33.7 -> 32.5 ms per inference)

Throughput mode stayed at 33.7 ms when row 0 dropped to 32.1 ms. Skipping the per-inference row-0 upload (pixels,
tokens, state) gave 32.0 ms: the upload sits in row 0's queue behind the running trace, so it is serial with it every
cycle. The pixel path was `from_torch(..., device=pmesh)` of the [8, 1024, 608] patches (padding cameras included)
plus a device copy. Now the patches go up row-major (`copy_host_to_device_tensor` into a preallocated buffer) and are
tilized on the device into the buffer the trace reads; tokens and state are written straight into theirs.

| Throughput mode (`stream`, 20 inferences) | ms per inference |
|---|---|
| before | 33.2-33.8 |
| no row-0 upload at all (bound) | 32.0 |
| upload on a second command queue (`num_command_queues=2`, events) | 32.9: the CQ1 write does not overlap the CQ0 trace |
| ... with only the 4 real cameras' shards | 32.9: not size-bound |
| **row-major write + device tilize, one queue** | **32.5** (16-chip test: 33.7 -> 32.5, 30.8/s; stream actions PCC 0.99918 unchanged) |

Host tilizing in `from_torch` (no device) is the trap here: 17.6 ms for the 8 sharded cameras (8.1 ms from bf16),
0.04 ms row-major.

### 2026-12-09: Expert down matmul split over K, weights prefetched by the up|gate kernel (16-chip 55.5 -> 53.7 ms)

The expert's [64, 4608] x [4608, 1280] down matmul took 25.5 us per layer (stock 1D multicast on 40 cores, weights
in DRAM). Now it is `tt/fused_down.py` (`kernels/down_*.cpp`), and `fused_upgate_geglu` reads its weights into L1
while it runs (`PI07_FUSED_DOWN=0` turns it off; 16-chip denoise chips only, where the fused up|gate kernel runs):

- **Split over K on the whole 12 x 10 grid:** three groups of 40 cores (group 0 = the 8 x 5 output grid). Core j of a
  group computes output column j over a third of K, so it needs a third of h. Groups 1 and 2 send fp32 partials to
  group 0, which adds them in DST (`binary_dest_reuse_tiles`) and packs straight into the width-sharded output.
- **h:** the up|gate kernel now leaves its output where it computes it (bf8, width-sharded on its 72 cores). One sender
  per group gathers the group's 24 shards and multicasts them in 4-shard chunks.
- **Weights:** `shard_down` lays the weight out so each core's 48 tiles are contiguous in one DRAM bank (round-robin
  over the 8 banks). The up|gate program lists a 52 KB "landing" CB first and reads those tiles into it; `fused_down`
  lists its weight CB first with the same size, so it sits at the same L1 address and the tiles are already there
  (nothing runs between the two programs). No L1 buffer is allocated for it.

What did not work, and the numbers that decided it:

| Try | Result |
|---|---|
| Every h source multicasts its own tiles to its group (72 senders, 2 KB multicasts into overlapping rectangles) | correct, 145 us: the multicasts serialize (per-sender 4.6 to 130 us) |
| Every core reads its group's 24 shards itself (8 KB reads) | 120 us: all shards live in rows 0-5, so ~23 MB crosses a few row links. Staggering the start source: no change |
| One sender per group (shipped) | in0 distribution done in 8-12 us (bf16), less with bf8 |
| Weights interleaved / bank-local, read in the down program | 30.8-34.5 us: the DRAM read alone is 20-28 us |
| ttnn's DRAM-sharded matmul at M = 32, as a bandwidth reference | 111-164 GB/s for the expert shapes, not a way out |

Raw DRAM read bandwidth, 120 cores x 52 KB each (one contiguous read per core):

| Bank mapping | NOC0 | NOC1 | half on each |
|---|---|---|---|
| round-robin (core index % 8) | 365 GB/s | 223 GB/s | **397 GB/s** |
| nearest bank to each core | 257 GB/s | 194 GB/s | |

So the stock expert matmuls with DRAM weights (qkv, o, down) ran at ~220-250 GB/s, about the NOC1 number. With the
prefetch split over both NoCs and started on the up|gate cores only once h has arrived (earlier, the reads slowed
the sender's h reads on NOC1 and the kernel went 17 -> 27 us), the 48 cores outside the up|gate kernel prefetch
from the start:

| Traced micro-benchmark (1 chip) | µs |
|---|---|
| up\|gate alone | 17.0 |
| up\|gate + prefetch (sharded bf8 output) | 21.2 |
| fused_down, weights already in L1: h bf16 / bf8 | 14.5 / 11.1 |
| **chain up\|gate + down: stock / fused** | **41.9 / 31.8** (PCC vs torch 0.999905 / 0.999853, the bf8 intermediate) |

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 55.5 ms (denoise 23.4) | **53.7 ms** (denoise 21.6) | 0.99918 (new noise 0.99931), unchanged |
| throughput mode | 32.5 ms | 32.5 ms (row 0 bound) | |

Next with the same trick: qkv (DRAM, ~19 us) prefetched by the previous kernel, and the group senders' gather (most
of fused_down's remaining 10.6 us).

Also checked: receiving all 8 K/V layers of a stage before any `fill_cache` (row 0's sends wait on each receiver)
changed nothing (55.5 ms).

### 2026-12-09: Expert qkv with its weights prefetched by fused_down and the norm after it, bf8 h into the MLP (16-chip 53.7 -> 53.0 ms)

`tt/fused_mm64.py`: the `[64, 1280] x [1280, 4096]` qkv of expert layers 1.. of each denoise chip on 64 cores (columns
8-11, rows 5-7 of columns 0-7: outside the 8 x 5 grid of the residual stream and its norm kernel), each core
accumulating its 2 output tiles over all of K in DST. It reuses the up|gate kernels with the geglu off. The weights
(`shard_cols`: one contiguous 80-tile block per core, round-robin over the banks) are read into a landing CB by the
programs before it: the first `PI07_QKV_PF_FRAC` (default 0.75) of each core's tiles by `fused_down` (on its
non-sender cores, after the h chunks arrive), the rest by `fused_res_norm` (two `dram_prefetch` kernels on the 64
cores, one per NoC). Every program lists the CBs ahead of the landing CB at the same sizes, so it lands at the same L1
address in all three. Layer 0 of each chip keeps the stock DRAM qkv, since no fused_down runs before it.
`PI07_FUSED_QKV=0` turns it off. Both norms now write bf8 h (`h_dtype`): the qkv kernel and the up|gate kernel
(`PI07_UGG_BF8_H`) multicast half the bytes.

Per layer in the model (device profile, 5-layer chip): qkv 18.9 -> 10.7 us. The norm that finishes the prefetch takes
10 -> 16 us at a 0.5 split: 2.8 MB of DRAM reads do not hide behind a 10 us norm. The split matters:

| 5-layer stage velocity, traced (1 chip) | µs |
|---|---|
| before | 613 |
| split 0.25 / 0.5 / 0.65 / 0.75 / 0.85 / 1.0 | 621 / 613 / 605 / 600-602 / 604 / 604 |
| split 0.75 + bf8 h into up\|gate | 592 |

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 53.7 ms (denoise 21.6) | **53.0 ms** (denoise 20.9) | 0.99919 (new noise 0.99931) |
| throughput mode | 32.5 ms | 32.5-33.1 ms (row 0 bound, run to run) | |

The isolated slice micro-benchmark (`up|gate -> down -> norm -> qkv`: 59.3 -> 53.5 us) promised more than the model
gave. DRAM is the limit: a layer reads ~15 MB of weights from DRAM (qkv 5.6, o 2.6, down 5.9), ~37 us at the 397 GB/s
ceiling, and only attention (25 us, K/V in L1) and qk norm + RoPE (13 us) leave DRAM idle. The next step is to move
reads into that window: the o weights during attention, which is the program right before o.

### 2026-12-09: q/k norm + RoPE kernel: x handed to compute before the DRAM reads, HiFi2 (16-chip 53.0 -> 52.0 ms)

A zone profile of `fused_qk_norm_rope` (24 q/k cores, 8 tiles each) showed compute waiting ~6 us for its input: the
reader held the 8 x tiles (L1, ~1 us) until the norm weight, cos and sin (DRAM) had also arrived, and filled the
reduce's ones tile with 512 scalar stores before issuing those reads. The reader now pushes x as soon as it lands and
fills the ones tile while the DRAM reads are in flight. HiFi4 -> HiFi2 on the elementwise products (bf16 inputs)
saves ~1 us more at the stock chain's PCC (0.99998 vs torch; LoFi drops to 0.99971).

| `fused_qk_norm_rope`, expert shape | kernel time (device) | traced (1 chip) |
|---|---|---|
| before | 13.2 us | 14.2 us |
| x pushed first | | 10.8 us |
| + HiFi2 | 8.4 us | 9.7 us |

Tried, no gain: cos / sin read by the idle writer RISC in parallel with x (8.9 us; compute-bound now), and RoPE in
2-tile blocks with one init per op type (the per-tile init switches were not the cost).

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 5-layer stage velocity (1 chip) | 592 us | 571.5 us | |
| 16-chip | 53.0 ms (denoise 20.9, row 0 32.1) | **52.0 ms** (denoise 20.1, row 0 31.9) | 0.99916 (new noise 0.99930) |
| throughput mode | 32.5-33.1 ms | 32.3 ms | |

### 2026-12-09: Layer 0's qkv weights prefetched while each denoise chip waits for its hop (16-chip 52.0 -> 51.7 ms)

The denoise chips run one after another within a step, so chips 1-7 sit idle until the previous stage's hidden state
arrives. `pipeline_16._step` now enqueues `fused_mm64.prefetch` (a program that only reads layer 0's qkv weights into
the landing CB on the 64 cores) right before each hop receive. The receive (cores (0,1), (1,1)) and the stage's first
norm (8 x 5 grid) do not touch those cores' L1, so layer 0 also runs `fused_mm64`. That norm now writes bf8 h
(`_ex_norm(dtype=)`, a free cast in its sharded-to-interleaved copy). Chip 0 keeps the stock qkv: it runs the action
input projection and time embedding first, whose cores are not checked. `PI07_QKV0_PF=0` turns it off.

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 52.0 ms (denoise 20.1) | **51.7 ms** (denoise 19.9) | 0.99915 (new noise 0.99930) |

Expert attention experiments (no gain, reverted). A zone profile of `fused_ex_attn` (96 cores, 24.6-25.3 us on the
slowest core, ~20 us median) shows q arriving late on some blocks (the multicast from each block's first core
completes at 7 us median, 9.6 us worst) and the K chunk reads taking 5-6.6 us:
- V reads issued only after q arrives (less contention during the q read): median 20.9 -> 19.5 us, slowest core
  24.7 -> 27.7 us.
- q height-sharded by `fused_qk_norm_rope` onto each block's first core: 27.2 -> 29.1 us. Reading 16 tiles from one
  core's L1 is slower than 16 pages spread over 16 banks. Multicasting straight from the shard (no read): 30.3 us.
So where q lives is not the lever. The K / V traffic (all 96 cores reading interleaved L1 at once) is.

### 2026-12-09: Prefix gate | up + GELU kernel again, epilogue on the pack thread (16-chip 51.7 -> 51.4 ms, row 0 31.9 -> 31.6)

The kernel from the "parity, not shipped" entry above, rebuilt (`tt/fused_pmlp.py`, `kernels/pmlp_*.cpp`). The new
pieces:
- **Weights:** each (gate column, up column) pair is one contiguous [K, 2 tiles] block in DRAM, pairs round-robin
  over the banks (`shard_gate_up`). The reader (NCRISC, NOC0) streams it in 8-row chunks into a two-pair ring, two
  chunks in flight.
- **x:** 160 × 2560 is multicast once by one sender, chunk by chunk, k-major, so a block's K loop follows the
  chunks as they land.
- **DST:** half-sync fp32 DST, 2-row blocks of 2 × 2 tiles. The math thread only issues matmuls. The pack thread
  runs the epilogue on the SFPU (the stock matmul's pack-thread fused activation: semaphore wait, dest offset flip,
  SFPU, stall, pack), so it overlaps the next block's K loop.
- **Fused epilogue** (`gelu_mul`): gelu_tanh(gate) * up in one SFPU pass, written as x · sigmoid(z) (0.5 (1 + tanh(z/2))
  is sigmoid(z)). exp(-|z|) uses an exponent split plus a degree-4 2^f polynomial (rel err 3e-6); the reciprocal is
  the hardware estimate plus one Newton step. It also zeroes the up tile: only gate tiles are packed, and the packer
  clears only what it packs. With half-sync, up tiles left unzeroed corrupt the next block (first attempt: PCC 0.80).

| Step (1 chip, traced; stock 193 µs) | µs | Note |
|---|---|---|
| full-sync DST, 4-row blocks, GELU-tanh + multiply on the math thread | 191.9 | parity again |
| same, `gelu_tile<true>` (LUT) | 175.5 | actions PCC 0.99915 -> 0.99857: not taken |
| same, sigmoid-form GELU on the math thread | 188.5 | as accurate as `gelu_tanh_tile` (identical error stats vs torch); SFPU dependency chains, not op count, set its cost |
| **half-sync, epilogue on the pack thread** | **180.8** | gate·up PCC vs torch 0.99994, same as stock |
| ring of 3 pairs, 4 chunks in flight, per-core depth by row, x chunk 8/16/40 K tiles | 191-213 | no gain or worse |
| 3-pair cores moved to the high-y rows (they read DRAM first) | 201.7 | the low-y rows then starve further |

Where the rest goes (device zones per core): the weights total 55.7 MB, about 153 µs at the 365 GB/s NOC0 rate, and the
reads do hit it. But NOC0 DRAM reads are not fair. The y = 9-11 rows get their first pair at 5-30 µs, some y = 2-6
cores at 100-124 µs. Those cores then receive all their pairs in the last ~50 µs and finish one pair's compute
(~21 µs) after the last byte lands. Splitting the stream over both NoCs (397 GB/s) is the next lever.
`PI07_FUSED_PMLP=0` restores the stock gate / up / multiply.

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 51.7 ms (row 0 31.9) | **51.4 ms** (row 0 31.6, denoise 19.9) | 0.99920 (new noise 0.99932) |
| 16-chip throughput mode | 32.5 ms | 32.0 ms | |

### 2026-12-09: Prefix attention prefetches the MLP's first gate | up weight pair (16-chip 51.4 -> 50.7 ms, row 0 31.6 -> 30.8)

The prefix attention kernel reads its K / V / q from L1 and leaves DRAM idle for ~66 µs. fused_pmlp, three programs
later, is DRAM-bound. Now the attention program also reads each core's first (gate, up) weight pair (174 KB, 21 MB
per chip) into a landing CB. It lists that CB right after a dummy CB the size of fused_pmlp's x CB, both first, so
the landing CB has the address of fused_pmlp's weight ring (CB-landing handoff as in fused_down / fused_mm64).
The o matmul and norms in between use less L1 than the 819 KB dummy, so they don't reach it.
- **attention cores (96):** after their own reads, the writer (NOC0) reads 40% of the block and the reader (NOC1)
  the rest. Both kernels are idle by then (the writer only writes partials; the reader is done).
- **other 24 cores:** they run `dram_prefetch.cpp`.
- **fused_pmlp:** its reader starts at the first chunk not landed (`pf_chunks`).

`fused_pmlp.prefetch_spec` gives the attention program what it needs. `_mlp` asserts that the dummy size matches the
x it gets. `PI07_PMLP_PF` sets the number of chunks of the 10 (0 = off).

| 1 chip, attention -> o -> rms_norm -> fused_pmlp (traced) | chain | attention alone |
|---|---|---|
| no prefetch | 333 µs | 66 µs |
| full pair, 50 / 50 writer / reader | 295.8 | 92.9 |
| full pair, 30 / 70 | **295.2** | 91.7 |
| full pair, 70 / 30 | 309.2 | 106.8 |
| full pair, all NOC1 / all NOC0 | 316.2 / 330.3 | 113.3 / 129.6 |
| 8 / 6 of 10 chunks | 307.1 / 318.1 | 87.8 / 84.9 |

The output is bit-identical with and without prefetch. The prefetch outlasts the attention (it ends ~26 µs later),
so a second pair would not overlap anything. The two NoCs together beat either alone: the NOC0 share also contends
with the writer's partial sends.

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 51.4 ms (row 0 31.6) | **50.7 ms** (row 0 30.8, denoise 19.9) | 0.99920 (new noise 0.99932), unchanged |
| 16-chip throughput mode | 32.0 ms | 31.6-32.4 ms (run to run) | |

### 2026-12-09: Prefix post norm + residual + pre norm fused, one reducer per tile row (16-chip 50.7 -> 50.0 ms)

**Prefix.** The sequence-parallel prefix ran each norm as interleaved -> block-sharded -> LayerNorm -> interleaved,
4 per layer plus 2 adds: ~52 µs per layer on row 0. With `PI07_SP_RESNORM` (default on, bf16 residual),
`_prefix_forward_rn` keeps the residual stream width-sharded ([160, 32] per core on 10 × 8). Each post norm +
residual add + next pre norm is now one `fused_res_norm`, the expert's kernel (zero bias for the pre norm). Its h comes
out interleaved for qkv / fused_pmlp. The o / down outputs are converted to the shard layout (~2-5 µs each).

**Reduction.** At 160 rows that kernel took 20 µs vs 10 at 64. Zone profile: each norm phase waited ~3 µs for the
reducer (core 0) to receive 80 cores × 5 tile rows × 2 32-byte writes, then ~3 µs for it to reduce 5 tile rows one
after another. Now core r reduces tile row r. Each reducer writes its rsqrt tile into core 0's slot, and core 0
multicasts all of them once. Letting the 5 reducers multicast themselves was 30.8 µs: concurrent multicasts into
the same rectangles serialize.

| fused_res_norm, 1 chip, traced | before | after |
|---|---|---|
| [160, 2560] (prefix) | 20.0 µs | **14.6 µs** |
| [64, 1280] (expert) | 10.2 µs | **9.8 µs** |

Outputs are identical: same PCC vs torch, 0.99999.

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 50.7 ms (row 0 30.8, denoise 19.9) | **50.0 ms** (row 0 30.2, denoise 19.7) | 0.99920 -> **0.99924** (new noise 0.99937) |
| 16-chip throughput mode | 31.6-32.4 ms | 30.7 ms | |

Follow-up: the prefix o and down matmuls now write the width-sharded stream directly: 1D multicast on a 10 × 8 grid,
one output column per core, in0 block 16. o: 25.0 -> 22.8 µs and down: 99.1 -> 93.7 µs (1 chip, against
80 / 40 cores interleaved + the layout conversion), bit-identical. In0 blocks 8 / 4 are slower (down 105 / 137 µs).
16-chip **50.0 -> 49.7 ms** (row 0 30.2 -> 30.0), PCC unchanged.

### 2026-12-09: Expert attention on 9 key chunks (16-chip 49.7 -> 49.0 ms, denoise 19.7 -> 19.0)

Sweep of `fused_ex_attn`'s shape at the denoise size: q [1, 8, 64, 256], bf8 K / V [1, 4, 1152, 256] in L1. Traced,
1 chip, PCC vs torch 0.99944 for every shape:

| key chunks C, split, output tiles per combiner nj | cores | µs |
|---|---|---|
| 12, 2, 2 (before) | 96 | 27.2 |
| 12, 2, 4 / 8 | 96 | 26.5 / 28.3 |
| 12, 1, 4 | 48 | 29.7 |
| 18, 1, 2 / 4 | 72 | 36.4 / 34.7 |
| 9, 2, 2 | 72 | 22.1 |
| **9, 2, 4** | **72** | **21.1** |
| 9, 1, 4 | 36 | 25.3 |
| 6, 2, 4 | 48 | 25.8 |
| 4, 2, 4 / 8 | 32 | 32.1 / 32.5 |
| 3, 2, 8 | 24 | 41.1 |

Fewer, bigger key chunks (4 tiles per core instead of 3) beat more cores: fewer partials go to the combiners, and
the K / V reads are no worse. The expert now uses C = 9, nj = 4.

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 49.7 ms (denoise 19.7) | **49.0 ms** (denoise 19.0) | 0.99924 (new noise 0.99937), unchanged |
| 16-chip throughput mode | 30.7 ms | 30.3 ms | |

### 2026-12-09: Front-light denoise split (16-chip 49.0 -> 48.7 ms)

A denoise step costs the sum of all 34 layers wherever they sit, so the split only matters for step 0's start. Stage 0
cannot start until it has received all of its K/V (one ~70 µs socket receive + 10.5 µs `fill_cache` per K or V tensor,
link-bound, ≈ 160 µs per layer), while the later stages receive theirs in parallel and need them only when step 0
reaches them. Stage k starts at max(start of stage k-1 + its layers × ~113 µs + ~80 µs hop, its own receives). With 2
layers on stage 0 and 3 on stage 1, nothing downstream stalls and step 0 starts ~0.3 ms earlier. The max stays 5 layers
per chip (L1 expert weights) and the last stage keeps 4 (it also runs the action heads). New knob `PI07_SPLITS`.

| Split | traced e2e | denoise after row 0 | throughput mode |
|---|---|---|---|
| 4,4,5,5,4,4,4,4 (before) | 49.0 ms | 19.0 | 30.3 |
| 2,3,4,5,5,5,5,5 | 48.7 | 18.7 | 31.0 |
| 3,3,4,5,5,5,5,4 | 48.8 | 18.9 | 30.4 |
| 2,4,4,5,5,5,5,4 | 48.8 | 18.8 | 30.4 |
| **2,3,5,5,5,5,5,4** | **48.7** | **18.7** | 30.4-30.6 |

Actions PCC 0.99924 (new noise 0.99936), unchanged.

Tried and dropped: bf8 input for the prefix up|gate kernel (`fused_res_norm` writes bf8 h, half the multicast bytes):
49.4 vs 49.0 ms, PCC 0.99919. The kernel is weight-stream bound; the bf8 unpack only costs.

### 2026-12-09: Expert qkv matmul + q/k norm + RoPE in one kernel (16-chip 48.7 -> 48.1 ms)

`fused_mm64` (the expert's [64, 1280] x [1280, 4096] qkv on 64 cores, weights prefetched into L1 by the program
before) and `fused_qk_norm_rope` (head split, q/k RMSNorm, split-half RoPE, K/V suffix rows written in place; 32
cores) are now one program: `fused_mm64.fused_mm64_qk` (`kernels/mmqk_*.cpp`; `PI07_FUSED_MMQK=0` turns it off).

- The weight columns are permuted on the host (`head_pair_perm`) so that core h * 4 + j owns tiles j and j + 4 of head
  h: the split-half RoPE partners sit on the same core, so the rotation stays local.
- RMSNorm needs the full 256-wide row: each core reduces x^2 over its 2 tiles to one partial tile per tile row, sends
  it to the head's 4 cores (slot j of a CB at the same address everywhere, semaphore count), and each adds the 4.
- rstd = (sum / d + eps)^-1/2 is a small in-kernel SFPU function on faces 0 and 2 only (column 0 is all the column
  broadcast reads): bit-trick estimate + 3 Newton steps. The stock mul/add-scalar + rsqrt on full tiles took 3.9 µs
  of the epilogue's math thread.
- HiFi2 for the whole kernel: at LoFi (the old qkv's fidelity) the norm / RoPE multiplies lost accuracy (q PCC vs
  torch 0.99961, max error 0.55); at HiFi2 0.99998 (old pair 0.99988), and the matmul is not slower (h-multicast bound).

| 1 chip, traced chain: up\|gate + down (with qkv prefetch) -> ... | µs |
|---|---|
| fused_mm64 + fused_qk_norm_rope (before) | 59.2 |
| fused_mm64_qk, stock rsqrt | 58.2 |
| **fused_mm64_qk** | **57.1** |
| fused_mm64_qk matmul only (no epilogue) | 51.4 |

| Traced | before | after | Actions PCC |
|---|---|---|---|
| 16-chip | 48.7 ms (denoise 18.7) | **48.1 ms** (denoise 18.1) | 0.99925 (new noise 0.99936) |
| 16-chip throughput mode | 30.4 ms | 30.4 ms | |

Follow-up: RoPE and the norm weight commute with the per-row rstd, so the kernel now computes y = RoPE(x * w) while
the partials are exchanged and ends with out = y * rstd (one column-broadcast multiply). Zones: matmul 13 µs (h
multicast bound), then x^2 + partials 0.6, x * w + RoPE 1.6, (exchange wait ~0), rstd 1.3, out 0.2 µs. Chain
57.1 -> 56.3 µs, q PCC vs torch 0.99997; 16-chip **48.1 -> 48.0 ms** (denoise 18.0), actions PCC 0.99924.

### 2026-12-09: Expert qkv kernel: h multicast to 2 rectangles instead of 4 (16-chip 48.0 -> 47.4 ms)

Zones in `fused_mm64_qk` showed the matmul phase bound by the h multicast, not compute (LoFi and HiFi2 equally fast):
the sender has read all of h after 4.2 µs, but the 64 cores get their last chunk at 12-15.8 µs. Its 64 cores
(columns 8-11 + rows 5-7 of columns 0-7) needed 4 multicast rectangles, because logical x 6 -> 7 is a NoC column
jump, so one core pushed each 160 KB h through its NoC interface 4 times. The cores are now columns 8-11 (rows 0-9) and
columns 0-5 of rows 5-8: 2 rectangles, still outside the residual-stream grid and the socket cores (row 9,
(0-1, 0-1)). `PI07_MM64_CORES2=0` restores the old set (also used by `fused_mm64` and the qkv prefetches).

| 1 chip, traced chain (up\|gate + down + qkv) | µs |
|---|---|
| fused_mm64_qk, 4 rectangles | 56.3 |
| + h multicast split over both NoCs of the sender (reader + writer) | 52.0 |
| 2 rectangles, both NoCs | 48.9 |

Both NoCs (`PI07_MM64_DUAL=1`) hung inside the 16-chip pipeline (the second multi-sender multicast to hang there
while passing alone), so the model uses 2 rectangles from one NoC: 16-chip **48.0 -> 47.4 ms** (denoise 18.0 ->
17.5), actions PCC 0.99924 (new noise 0.99936), throughput mode 30.4 ms.

Tried and dropped after this (1 chip, traced):

| Idea | Result |
|---|---|
| Fast SFPU GEGLU in the expert up\|gate kernel (the prefix kernel's up * gelu_tanh(gate) with range-reduced exp; the stock fp32 `gelu_tanh_tile` took 6.5 µs of its epilogue in zones) | kernel 17.0 -> 15.8 µs alone, but 16-chip unchanged (47.4 ms): in the model the kernel is bound by the down-weight prefetch it carries (6.3 MB from DRAM, ~17 µs) |
| All h chunks' reads in flight at once in the up\|gate sender (one transaction id per chunk) instead of a barrier per chunk | 15.8 -> 18.0 µs: worse |
| Expert o weights prefetched by the attention kernel (DRAM is idle there), o as an L1-weight kernel on columns 8-11 (one multicast rectangle) writing the sharded stream | attention 21.2 -> 28.3 µs with the prefetch (it is NoC-bound itself), and o still 12.6 µs (bound by reading + multicasting its 256 KB bf16 input): chain 35.8 -> 40.9 µs |

Per-layer weight bytes from DRAM on the denoise chips (qkv 5.6 + o 2.8 + down 6.3 MB, bf8) are now the floor for most
of the expert layer (~39 µs at ~380 GB/s of ~104 µs); the rest is attention and the norms.
| Denoise splits with a 1-layer first stage (1,4,4,5,5,5,5,5 / 1,3,5,5,5,5,5,5) | 47.6 / 47.5 ms vs 47.4: no better than 2,3,5,5,5,5,5,4 |
| Prefix K/V sent as one [K \| V] tensor per layer (one trim slice, send, receive and fill instead of two) into merged [K \| V] buffers on the denoise chips | 16-chip unchanged (47.4 ms) and actions PCC 0.99924 -> 0.99895 (not chased, since nothing to gain) |
| Prefix qkv / o (M = 160) as a plain variant of fused_pmlp's weight-streaming kernel (one x multicast sender, weights per core contiguous in one bank, NOC0) to lift their ~250-300 GB/s | qkv 40.0 -> 71-82 µs, o 27.5 -> 56-65 µs (1 chip, traced, PCC 0.99999): one core reading + multicasting 655-800 KB of x is ~30-40 µs, which fused_pmlp hides behind its 113 µs but these short matmuls cannot; the stock 1D matmul spreads in0 over all cores |
| SigLIP SDPA at 1,024 tokens, re-swept (q 32-256 × k 128-512, HiFi2 / HiFi4, fast exp; 1 chip, traced tower) | 64 / 256 / HiFi4 stays best (15.08 ms tower); HiFi2 -0.5% at image PCC 0.9550 vs 0.9685, fast exp no change: SDPA is neither matmul- nor exp-bound |
| Expert o projection inside the residual norm kernel after it (`fused_res_norm(o_w=)`, archived in `pi07_logs/fused_o_resnorm_2026-12-09/`): split over K on the 8×5 stream cores (core (lx, ly): K tiles lx/8 of the 8 output columns of row ly, fp32 partials sent to the column owners, no multicast of the 256 KB input), o weights bank-sharded per core block | exact (x' / h identical to stock). 1 chip 22.4 vs 22.8 µs for o + norm; in the 16-chip profile 21.7 vs 23.7 µs per layer, but the test 47.5 (min 47.4) vs 47.4 ms: inside noise, not kept. A first version multicasting the input from 8 senders was 40.9 µs (the senders serialize). The weight reads (2.8 MB, 40 cores, 5 per bank) end at 10-14 µs, ~200-280 GB/s |
| Both residual norms from one reduction (`ONEPASS`: mean(x'^2) = mean(x^2) + 2 r1 mean(x aw) + r1^2 mean(aw^2) with aw = a w1, 4 row-sum sets per core, one gather / multicast round trip) | exact on 1 chip, but no faster (the reducer's extra steps cost the saved round trip), prefix norm 14.4 -> 17 µs (Mt = 5), 16-chip 47.7 ms, PCC 0.99918: dropped |

### 2026-12-10: Prefix down matmul split over K; one kernel where a denoise stage starts (16-chip 47.4 -> 46.8 ms)

**Prefix down (`tt/fused_sp_down.py`, `kernels/sp_down_*.cpp`, `PI07_FUSED_SPDOWN`).** The 160-row
[160, 10240] x [10240, 2560] down matmul was 94 µs per layer (1D multicast on 10 × 8, one output column per core,
bound by multicasting all 1.7 MB of h to every core). Its bf8 weights (27.9 MB) need ~72 µs at the DRAM rate. Now:
- the 12 × 10 grid is three K groups of 40 cores (columns 0-3, 4-7, 8-11, K = 108 / 108 / 104 tiles); core i of a group
  computes output columns 2i and 2i + 1 over its group's K range, so a group needs only its third of h (~590 KB, kept
  in L1), gathered from interleaved L1 and multicast in 4-tile chunks by one sender;
- each core's weights (both columns, its K range) are one contiguous block in one DRAM bank, streamed through a ring
  (8 tiles per read, 2 in flight) on NOC0;
- groups 1 and 2 send fp32 partials to group 0's core, which adds them and writes each bf16 column into the shard of
  the core that owns it in the width-sharded residual stream.

| 1 chip, traced | µs | Note |
|---|---|---|
| stock 1D matmul (model config) | 94.3 | |
| first version, group senders in the top-left corner | 124-128 | zones: group 0's h gather ended at 112 µs, groups 1 / 2 at 56 / 75; the weights waited on it |
| h page addresses stepped per row instead of a divide by the 120 L1 banks per page | 122-124 | not the bottleneck |
| reads several chunks ahead with transaction ids | hang | (TensorAccessor page reads on BRISC) |
| **senders in each group's right column, bottom row** | **77.3** | h arrives by 34-49 µs; weights end at 44-72 µs (~387 GB/s, near the DRAM ceiling) |
| + partials added exactly (fp32 SFPU add, partial CB unpacked to fp32 DST) | 79.5 | the FPU add rounds both operands through 19-bit source registers |
| LoFi | 75.6 | not taken |

Two accuracy findings:
- **Converting the resharded weight layout to bf8 directly rounds worse** than converting the interleaved weight
  (relative weight error 7.6e-3 vs 7.0e-3), which showed up as 4× the output error against stock-quantized weights.
  `shard_sp_down` now rounds through an interleaved host conversion first; the rounded values then convert exactly
  (bit-identical to stock's weights). The other shard layouts (`shard_down`, `shard_gate_up`, `shard_upgate`,
  `shard_cols`) convert the same way and are worth the same fix.
- **The FPU partial add (DEST_TO_SRCA) cost actions PCC** on the real model (0.99924 -> 0.99917; on random data it
  looked harmless: output error 1.70e-3 vs stock 1.72e-3). The exact SFPU add restores 0.99923 for +2 µs per layer.

**Denoise stage start (`fused_res_norm(xi=..., mem=...)`, `NORM_ONLY` define, `PI07_FUSED_NORM_IN`).** Each stage
began with interleaved -> width-sharded, sharded RMSNorm, sharded -> interleaved (11.0 µs traced on [64, 1280]). The
residual-norm kernel now has a norm-only mode: its reader puts the received hidden state's tile column straight into
the sharded x' output, and only the second norm phase runs. 6.1 µs, x' exact, h PCC vs torch 0.999995 (stock 0.999988),
40 times per inference.

| Traced, 16 chips | e2e | row 0 | denoise after | throughput | Actions PCC (new noise) |
|---|---|---|---|---|---|
| before | 47.4 ms | 29.5-29.9 | 17.5 | 30.3 | 0.99923 (0.99936) |
| stage-start kernel only | 47.2 | 30.0 | 17.3 | 31.4 (run to run) | 0.99924 (0.99936) |
| + prefix down, FPU partial add | 46.7 | 29.4 | 17.3 | 29.8 | 0.99917 (0.99931) |
| **+ prefix down, exact partial add** | **46.8** | **29.5** | **17.3** | **29.9** | **0.99923 (0.99934)** |

### 2026-12-10: Subgoal images on the 16-chip pipeline (4 cameras + 3 subgoals: 59.7 ms)

π0.7 takes up to 3 subgoal images (paper VI-B; `FULL_VARIANT_PLAN.md` step 3). Now on the device:
- **Reference:** `torch_pi07.prefix_pad_ar` builds pad / ar for [cameras | subgoals | text | state]: the subgoals are
  a second bidirectional block (ar = 1 on its first token) that sees the cameras and is not seen by them; text and
  state stay causal; `subgoal_valid` hides dropped subgoals through the pad mask (same shapes, so no rebuild). It is
  the same rule as `full_variant/torch_pi07_full.py`. `embed_prefix` / `sample_actions` take `num_subgoals` (the
  subgoal views come after the cameras in `images`). CPU check: no-subgoal pad / ar identical to before; cameras do not
  see subgoals, subgoals see cameras, text sees both, a dropped subgoal is invisible.
- **TT:** `TtPi07(num_subgoals=)` / `Pi07Pipeline16(num_subgoals=)`. Vision encodes the subgoal views in row 0's
  padding slots (7 images on 8 chips: the vision time is unchanged), and the prefix is 7 × 256 + 63 + 1 = 1,856 tokens,
  256 rows per chip (8 tiles instead of 5). `PI07_SUBGOALS=3` runs the 16-chip test with them.
- **What had to change for 256 rows:** `fused_qk_norm_rope` ran one (head, tile row) unit per core (16 heads × 8 rows =
  128 > 120 cores): its kernels now loop over a per-core list of units (64 rows 9.7 µs, unchanged; 256 rows 22.3 µs,
  PCC as stock). `fused_res_norm` asserted that every tile row's reducer sits in the first run of NoC columns (tile
  row 7 does not); only core 0 multicasts, so the assertion is relaxed (256 rows 18.4 µs, h PCC 0.999988). The prefix
  attention kernel takes 256 rows with 8 output tiles per combiner; the expert attention picks 12 key chunks at
  1,920 keys (its 9-chunk shape needs a multiple of 9 tiles; the batched-matmul fallback clashed with the L1 K/V).
- **Not yet at 256 rows:** `fused_pmlp` keeps x (256 × 2560 bf16 = 1.31 MB) in L1 on every core, which does not fit,
  so it, its weight prefetch in the attention kernel, and `fused_sp_down` are off above 160 rows (stock matmuls).

| Traced, 16 chips | e2e | row 0 | denoise after | throughput | Actions PCC (new noise) |
|---|---|---|---|---|---|
| 4 cameras (1,088 tokens) | 46.8 ms | 29.5 | 17.3 | 29.9 | 0.99923 (0.99934) |
| **4 cameras + 3 subgoals (1,856 tokens)** | **59.7** | **40.0** | **19.7** | **40.4** | **0.99917 (0.99929)** |

Next: fit `fused_pmlp` / `fused_sp_down` at 256 rows (x as bf8, or streamed in row blocks), and cache the subgoal
encode (subgoals change every ~4 s; their prefix K/V cannot be cached, since subgoal rows attend the cameras).

### 2026-12-10: MEM history frames on one chip (6 frames, one camera: 78.5 ms traced)

π0.7's vision takes up to 6 frames per camera, 1 s apart (MEM: every 4th SigLIP layer also attends over time for the
same patch; past frames dropped after layer 24; `FULL_VARIANT_PLAN.md` step 1). Now on the device: `tt/mem_vision.py`
on the π0.5 tower's block-sharded path (frames in chunks of 2), checked by `full_variant/test_tt_mem_vision.py`.

**Temporal attention without a custom SDPA.** Query (p, t) softmaxes over its own frame's 1024 keys plus the same
patch in earlier valid frames (≤ 5 more keys, a different set per patch). Two steps:
- the head dim is padded 72 -> 96 anyway. In temporal layers the q bias is 1 in dim 95 (its weight column is zero), and
  32 keys are appended per frame: a marker (k = -85 e95, v = e82) and 31 pads (k = -30000 e95). The stock SDPA then
  returns, in dim 82, m = e^mu / (Z + e^mu) with mu = -85 · scale ≈ -10: the softmax normaliser, for free;
- `tt/mem_merge.py` (one generic_op, a core per (head, tile row)) computes w_j = valid_j · exp(scale · q·k_j - mu + ln m)
  for j < t and writes (o + Σ w_j v_j) / (1 - m + Σ w_j) over the SDPA output: the joint softmax exactly. mu ≈ -10
  keeps 1 - m precise (m ≪ 1 unless every spatial score < -5) and m in range (no underflow unless a score > ~77).

**First version: the same idea with ttnn ops** (the temporal scores written into q's padding as bf16 hi + lo, the
temporal values added back from the probabilities): correct, but 123.6 ms, i.e. 52 ms on top of the 71.3 ms the six
frames cost without the temporal step: ~20 small ops per chunk-layer on DRAM tensors. The kernel brings it to 78.5 ms
(+7 ms: the K/V concat, SDPA on DRAM inputs, e(t) add and the merge).

**Bug on the way:** the merge first came out right for frame 0 and wrong (half the rows exactly zero) for every later
frame. The row-sum reduce of the q·k products misbehaves on an fp32 source CB with a bf16 scaler: random rows came out
huge, exp overflowed and the normaliser went to inf. A bf16 product CB fixes it (score error ~0.004, below SDPA's own).

| One camera, 6 frames, 1 chip | traced | PCC after layer 4 / 8 (per frame) | end-to-end PCC vs MEM reference |
|---|---|---|---|
| temporal step off (6 frames as independent images) | 71.3 ms | — | — |
| temporal step with ttnn ops | 123.6 ms | 0.99945-0.99976 / 0.99923-0.99985 | 0.9467 |
| **temporal step with mem_merge** | **78.5 ms** | **0.99945-0.99976 / 0.99922-0.99985** | **0.9449** (K = 1 tower: ~0.94) |
| merge kernel alone vs exact joint softmax | — | 0.999997 | — |

Dropping the oldest frame (`set_frame_valid`, in place so a trace sees it): 0.9427. The end-to-end level is the stock
tower's (Gemma3 SigLIP outliers, vision entry above); the temporal layers themselves stay at ≥ 0.9992.

Next: split each camera's 6 frames over 2 chips (frames -5..-3 / -2..0; the second chip needs the first chip's K/V at
the 6 temporal layers), which with 4 cameras uses all 8 row-0 chips; the subgoal encode then moves off the per-inference
path (cached, refreshed every ~4 s).

### 2026-12-10: The 16-chip vision ran π0.5's SigLIP settings (46.8 -> 49.3 ms, actions PCC 0.99923 -> 0.99952)

`ttnn_siglip.py` reads its knobs (activation / weight dtype, GELU mode, matmul fidelity, layer-norm accumulation, QKV
layout) once, at import. `TtPi07._init_vision` sets π0.7's values with `os.environ.setdefault` and then imports the
module, which works on one chip. In the 16-chip test, `tt_bh_glx/mesh_setup.py` imports `ttnn_siglip` first, so every
16-chip run so far used π0.5's defaults: bf8 activations, approximate GELU, bf16 layer-norm accumulation. Found when
the MEM path's K/V came out bf8. `_init_vision` now applies the knobs to the module after importing it.

| Traced, 16 chips, 4 cameras | e2e | row 0 | denoise after | throughput | Actions PCC (new noise) |
|---|---|---|---|---|---|
| π0.5 SigLIP settings (all runs before) | 46.8 ms | 29.5 | 17.3 | 29.9 | 0.99923 (0.99934) |
| **π0.7 SigLIP settings** | **49.3** | **32.0** | **17.3** | **32.4** | **0.99952 (0.99962)** |

The 16-chip PCC now equals the 1-chip one (0.99951); the cost is 2.5 ms of vision on row 0. Every 16-chip latency in
this file before this entry used the faster, less accurate vision. The subgoal configuration moves 59.7 -> 62.2 ms
(PCC 0.99917 -> 0.99952).

### 2026-12-10: MEM history frames on 16 chips: each camera's 6 frames over a chip pair (88.8 ms; + subgoals 101.7 ms)

`FULL_VARIANT_PLAN.md` step 2. Row 0's 8 chips form 4 pairs: chip 2c runs frames -5..-3 of camera c, chip 2c+1 frames
-2..0. Both run the same program (row 0 is one SPMD mesh): every chip holds its 3 frames as window positions 3..5
with its own time embedding (a per-device tensor). At the 6 temporal layers the even chip sends its K/V to the odd
one over a device-direct socket inside the mesh; the merge kernel reads 6 frames (3 received + 3 local), and on the
even chips the received slots are zeros and masked off by a per-device validity tensor. After the drop layer only
the odd chip's newest frame matters (the even chip computes 3 throw-away layers in step). Camera c's tokens are taken
from chip 2c+1 after the image-token all-gather. The subgoal views no longer fit in vision slots, so
`TtPi07.encode_subgoals` encodes them apart (plain tower, one per chip) into a cached device tensor that the prefix
trace reads; the pipeline re-encodes them when they change (eager, outside the traces).

- **Merge kernel:** now takes a (tensor, batch index) per frame and writes only frames ≥ T0, so received frames just
  provide keys.
- **Batch:** 3 frames per chip as one tower batch clashes with L1 (the stock QKV matmul's buffers), so 2 + 1.
- **`ttnn.point_to_point` hung** (device timeout) even on a 32 × 7168 tensor on the 1×8 submesh; sockets with both ends
  in the same mesh (`create_socket_pair(m, m, ...)`) work: 17 GB/s per pair over 2 links (a 3rd connection is
  refused: 2 links between neighbours), all 4 pairs at once.
- **K/V in bf8 for the merge and the sends:** 48.3 -> 45.6 ms for the 4 cameras' encoders (sends ~1.3 -> ~0.8 ms per
  temporal layer). The send runs in the even chip's queue, so it is not hidden: the even chip falls behind by it at
  each temporal layer and the odd chip waits.
- **Socket FIFOs:** a socket's L1 FIFO is allocated at the same address on all 8 chips; 4 × 16 KB pushed a prefix
  kernel's circular buffers into an L1 tensor. 2 KB (direct-write sockets use it only for the handshake) fits.

| 4 cameras × 6 frames on row 0's 8 chips (encoder alone, traced) | ms |
|---|---|
| temporal step off (frames independent, no sends) | 37.1 |
| temporal step, no sends (merge over local frames only) | 40.3 |
| full, bf16 K/V sends | 48.3 |
| **full, bf8 K/V** | **45.6** |

Per frame after the first temporal layers, every camera matches the 1-chip encoder (0.99945-0.99985); camera 0's
end-to-end output is bit-identical to the 1-chip run with bf16 K/V (0.94486), 0.9413-0.9718 per camera with bf8.

| Traced, 16 chips | Prefix tokens | e2e | row 0 | denoise after | throughput | Actions PCC (new noise) |
|---|---|---|---|---|---|---|
| 4 cameras | 1,088 | 49.3 ms | 32.0 | 17.3 | 32.4 | 0.99952 (0.99962) |
| + 3 subgoals | 1,856 | 62.2 | 42.5 | 19.7 | 42.9 | 0.99952 (0.99960) |
| 4 cameras × 6 history frames | 1,088 | 88.8 | 71.5 | 17.3 | 73.4 | 0.99949 (0.99958) |
| **× 6 history frames + 3 subgoals** | 1,856 | **101.7** | **82.0** | **19.7** | **83.9** | **0.99952 (0.99960)** |

The paper's H100 takes 127 ms for history + subgoals. Row 0 is now 80% of the latency: the MEM encoder (~46 ms of it)
then the prefix. Next: the even chip's K/V send blocks its queue (~5 ms over 6 layers); the 6 history state tokens
(one per frame) are not in the prefix yet; `fused_pmlp` / `fused_sp_down` are still off at 256 rows.

### 2026-12-11: audit of the full-variant run

- Re-run of `PI07_HISTORY=6 PI07_SUBGOALS=3` on 16 chips reproduces 101.7 ms e2e, row 0 82.0 ms, throughput 83.9 ms,
  actions PCC 0.99952 (eager, traced, streamed; 0.99960 with new noise).
- Subgoal re-encode (eager, 3 views through the plain tower + projector + all_gather): **35.8 ms**, paid only when
  the subgoals change (the world model refreshes them every few seconds). PCC after a re-encode: 0.99952.
- Fix: `Pi07Pipeline16.set_inputs` re-encoded the subgoals on every call; it now compares the views with the last
  encoded ones. Timings were not affected (the encode ran outside the timed replays).
- Paper check (App. A-D): the 127 ms on one H100 is the policy only; the 14B world model runs on 4× H100 (1.25 s per
  subgoal set), asynchronously. Our 101.7 ms is the same scope.
- Still missing on the model: the 6 history state tokens (1 today), training-time RTC, metadata CFG, real π0.7
  weights (expert sizes assumed, random).

### 2026-12-11: history state tokens, training-time RTC and metadata CFG on 16 chips (106.2 ms)

All three on the 16-chip pipeline, checked against `full_variant/torch_pi07_full.py` (`sample_actions_full`) by the
new `full_variant/test_pcc_pi07_full16.py` (4 cameras × 6 MEM frames + 3 subgoals; paper example prompt):

| Added | e2e | Row 0 | Denoise | Throughput | Actions PCC (new noise) |
|---|---|---|---|---|---|
| — (1 state token) | 101.8 ms | 82.1 | 19.7 | 84.0 | 0.99952 (0.99960) |
| 6 state tokens + RTC, d = 5 | 101.9 ms | 82.0 | 19.9 | 83.9 | 0.99956 (0.99961) |
| + CFG, β = 1.7 | **106.2 ms** | 82.0 | 24.1 | 83.9 | **0.99917 (0.99924)** |

- **State tokens.** `TtPi07(num_states=6)`; the text region stays 64 rows (58 text + 6 states, or 42 + 6 + 16 with
  CFG), so the prefix keeps 1,088 / 1,856 rows and every kernel shape. `state_valid` hides dropped frames' states.
- **RTC.** The adaRMS modulations become per row ([64, W] instead of a broadcast row): rows < d get the clean time
  (t = 0). `fused_res_norm` reads Mt weight tiles per core and applies them elementwise (`PER_ROW`), no other kernel
  changes. The Euler step multiplies by a per-row dt that is 0 on the committed rows, and x_t starts with the
  committed actions there. `set_rtc(d, actions)` rewrites the modulations in place, so the traces stay valid.
  Cost: +0.2 ms (the norm reads 2 weight tiles per core instead of 1).
- **CFG, one prefix pass.** The uncond prompt drops the metadata, so it shares the cond prompt's head (cameras,
  subgoals, BOS / task / subtask). Only what follows the metadata differs (control mode, states). Those rows are
  appended as 16 extra rows, see the shared head + themselves, never the metadata, at their uncond positions
  (`TtPi07._layout`, checked on CPU against two separate reference prefixes: masks, positions, first action
  position all equal). Within the 64-row text region, so the prefix costs nothing extra; the prompt limit becomes
  42 tokens (paper example: 38).
  - Why not longer: the expert's key count (prefix + 64) must split into 9 / 10 / 12 chunks for the fused
    attention, and the prefix attention's key tiles must fit the gathered K/V; 1,120 or 1,952 rows break one or the
    other.
- **CFG, two expert passes that pipeline.** Each stage runs the cond pass, sends it on, then runs the uncond pass
  (own masks / RoPE / suffix K/V rows, same modulations). The uncond pass trails by one stage through the 8-chip
  pipeline, so CFG costs +4.3 ms over 5 steps instead of doubling the 19.7 ms. Stage 0 combines
  x += v_c (1 + β) dt + v_u (−β) dt with per-row weights (DRAM).
- **PCC with CFG is lower (0.99917), as expected.** v = 2.7 v_c − 1.7 v_u amplifies both passes' errors; at β = 0,
  d = 0 the same traces give 0.99951.
- **Bugs on the way:**
  - A `TT_THROW` (static CBs clash with L1 buffers) in the eager pass is raised on a worker thread and never
    reaches Python: the test just hangs. The test runs now watch the log and kill on `TT_THROW`.
  - The clash itself: with CFG, a stage's cond output (the 160 KB L1 hidden state for the next stage) stayed
    referenced through that stage's uncond pass. The busiest denoise chips have no L1 to spare. Fix: deallocate it
    right after its send is enqueued (the queue is in order).
  - `fused_res_norm` CBs 26 / 27 held one tile but were sized Mt: now 1 tile (−4 KB per norm program).

### 2026-12-11: fused prefix MLP kernels at 256 rows (full policy 106.2 -> 104.1 ms)

With subgoals the prefix runs 256 rows per chip, and `fused_pmlp` / `fused_sp_down` were off there (x did not fit in
L1). A row-0-only harness (traced) split row 0 of the full variant into **53.1 ms of image embedding (the MEM encoder
alone: 52.6 ms) and 27.6 ms of prefix**.
- **`fused_pmlp` at 256 rows:** x comes in bf8 (696 KB per core instead of 1.31 MB; `fused_res_norm(h_dtype=)` writes
  it). Its weight prefetch in the attention kernel stays off at 256 rows (the x-sized dummy CB + landing CB clash with
  the L1 buffers by 18 KB). Prefix 27.6 -> 26.5 ms.
- **`fused_sp_down` at 256 rows** fit in L1 but came out wrong (K/V PCC 0.52): group 0 accumulates Mt output tiles in
  fp32 DST (8 tiles, full sync) and used tile Mt as the scratch for the exact SFPU partial adds, i.e. tile 8 at
  Mt = 8. It now spills its sums to the fp32 partial-out CB (unused in group 0), reloads them exactly (unpack to
  fp32 DST) and adds in blocks of 7 rows. 160 rows keep the old path. Prefix 26.5 -> 25.5 ms.

| Full policy, 16 chips (4 cameras × 6 MEM frames + 3 subgoals, 6 states, RTC, CFG) | e2e | row 0 | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|
| before | 106.2 ms | 82.0 | 83.9 | 0.99917 (0.99924) | 0.99951 |
| fused_pmlp, bf8 x | 105.1 | 81.0 | 82.8 | 0.99909 (0.99922) | 0.99946 |
| **+ fused_sp_down** | **104.1** | **80.0** | **81.8** | **0.99916 (0.99921)** | **0.99952** |

The 4-camera regression (160 rows) is unchanged: 49.3 ms, 0.99952.

### 2026-12-11: MEM encoder: socket sends 3.4x faster, SDPA chunks per batch (full policy 104.1 -> 95.5 ms)

A device profile of row 0 (one traced replay, `python -m tracy`) split the MEM encoder's 52.5 ms per chip into
matmuls 19.5 ms, SDPA 11.6, **the even -> odd K/V transfers 11.0** (both chips of a pair sit in the send / receive),
layer norms 2.6, the merge kernel 2.0.
- **`send_direct_async` was latency-bound.** Each of its 2 sender cores read one fabric packet (4 bf8 pages, 4.3 KB)
  from DRAM, waited on the read barrier, handed it to the writer, and the CB held only 2 packets: ~2.8 GB/s per core,
  a 3.3 MB K chunk took 600 µs. The reader now reads 4 packets per barrier into an 8-packet CB: 272 µs (12 GB/s over
  the 2 links); a batch of 8 gives nothing more (the writer / fabric now bound it). Transfers 11.0 -> 5.0 ms; MEM
  encoder 52.5 -> 46.4 ms, output bit-identical. The same op carries row 0's prefix K/V to the denoise chips (row 0
  of the 4-camera pipeline 32.0 -> 31.6 ms).
- **SDPA chunk sizes per frames in the call.** 16 heads × 2 frames × 4 q chunks of 256 = 128 work units on 120
  cores: a second, nearly empty round. Traced one-chip sweep: plain 2-frame 64/256 364 µs -> 128/256 251 µs;
  temporal 2-frame 256/352 411 -> 128/352 318, 1-frame 256/352 204 -> 64/352 166. k chunks of 1,056 (296 µs) and
  q 256 / k 512 for 1 frame clash with L1 in the model (each such attempt hung the Galaxy: reset). The tower's
  `forward_bs` takes an optional `sdpa_chunks`; `PI07_MEM_SDPA_PLAIN` / `_TEMPORAL` override. Encoder 46.4 -> 44.3 ms.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| before | 104.1 ms | 80.0 | 24.1 | 81.8 | 0.99916 (0.99921) | 0.99952 |
| **socket reads batched + SDPA chunks** | **95.5** | **71.1** | 24.4 | **73.0** | **0.99916 (0.99921)** | **0.99952** |

4-camera regression: 49.3 -> 49.1 ms (row 0 31.6, denoise 17.4), PCC 0.99952. Denoise is 0.1-0.3 ms slower,
probably the hop sends (160 KB) waiting for 4-packet batches; to look at.

Row 0 now: MEM encoder ~44 ms (matmuls 19.5, SDPA ~9.5, transfers 5, fc1's fused GELU-tanh ~4 of the matmul
time), prefix 25.5 ms.

### 2026-12-11: the Galaxy rows are rings: ring K/V all-gather on row 0 (full policy 95.5 -> 94.9 ms)

The prefix spends ~740 µs per layer; the K/V all-gather is the largest piece (161 µs, 4.4 ms per inference). On a
line of 8 chips the links next to the end chips carry 7 of the 8 shards; a ring needs at most 4.
- **Topology:** UMD's cluster descriptor shows a full 2D torus (every chip has 4 neighbours, 4 Ethernet channels
  each), and row 0's 8 chips close into a ring (UMD ids 0-1-2-3-11-10-9-8-0).
- **Fabric:** with `FABRIC_2D` (what `open_decode_16_mesh` used) the fabric sees no wrap. `FABRIC_2D_TORUS_X` wraps
  the 2-long dimension of the (2, 8) mesh (logical degrees still {2: 4, 3: 12}; a ring gather then hung);
  `FABRIC_2D_TORUS_Y` gives {3: 16}: each row a ring. `open_decode_16_mesh(fabric_config=)` (or
  `PI0_DECODE16_FABRIC`) picks it; TtPi07's CCLs run as rings whenever the fabric is a torus.
- **Measured on row 0** (traced, bf8 [1, 8, 256, 256] per chip, 2 links): line 149 µs (`FABRIC_2D`) / 164
  (`TORUS_Y`), **ring 95 µs**. But the in-row sockets lose bandwidth under the torus fabric: 3.3 MB chip 0 -> 1
  276 -> 338 µs (the MEM K/V transfers). Larger fabric packets (`FabricRouterConfig.max_packet_payload_size_bytes`
  8704 / 15232 instead of 4352) are slower for both (socket 305 / 576 µs, gather 155 / 243).
- **Row 0:** prefix 25.5 -> 23.9 ms, MEM encoder 44.3 -> 45.4 ms.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) |
|---|---|---|---|---|---|
| line CCLs (`FABRIC_2D`) | 95.5 ms | 71.1 | 24.4 | 73.0 | 0.99916 (0.99921) |
| **ring CCLs (`FABRIC_2D_TORUS_Y`)** | **94.9** | **70.5** | 24.4 | **72.4** | 0.99916 (0.99921) |

`full_variant/test_pcc_pi07_full16.py` now opens the mesh with `FABRIC_2D_TORUS_Y` (`PI07_FABRIC=FABRIC_2D` for the
line). The pi0.5 mesh helper's default is unchanged.

### 2026-12-11: a cheaper GELU-tanh for the fused matmul epilogue (full policy 94.9 -> 93.1 ms)

The MEM encoder's fc1 (`[b*1024, 1152] x [1152, 4608]`, GELU-tanh fused) spends more on the activation than on the
matmul: traced on one chip at 2048 rows, 108 µs without activation, 243 µs with it (the matmul helper runs the SFPU
from the pack thread after each subblock, unoverlapped). With the SFPU loop stubbed to load/store it is 116 µs, so
it is the SFPU arithmetic, ~4 ms per inference over 28 fc1 calls.
- **Instruction count is not the whole cost.** The stock `calculate_gelu_tanh` (0.5 x (1 + tanh) through
  `_sfpu_tanh_fp32_accurate_`) is 55 SFPU instructions per row. A first sigmoid form at 46 instructions measured the
  same 243 µs: at ~56 cycles per row both are bound by issue plus stalls, and a serial Horner / Newton chain stalls
  on nearly every dependent MAD. Each fp32 constant that is not bf16-exact also costs two SFPLOADIs.
- **`calculate_gelu_tanh_sigmoid`** (BH `ckernel_sfpu_gelu.h`): x sigmoid(2u) with v = x (1 + K x^2) (sign(v) =
  sign(x)); t = min(|v|, 50) C1 log2 e; 2^t = 2^n 2^g, n = round(t), with a degree-5 fit of 2^g whose c4, c5 are
  bf16-exact and c1..c3 sit in the programmable constant registers; R = 1 / (2^t + 1) by `approx_recip` and two Newton
  steps (one leaves 3e-5); sigmoid = 1 - R or R by sign, so the tail does not cancel. 35 instructions, and two rows
  per pass, each statement over both rows (the compiler keeps two separate calls in source order). Max relative error
  1.4e-6 vs 7e-5 for the stock path (mean 5.6e-8 vs 3.5e-7). fc1: 243 -> **196 µs**.
- **Only in the matmul epilogue.** `test_gelu_fw_variants.py` pins the eltwise `ttnn.gelu(variant=Tanh)` bit-for-bit
  to torch's fp32 0.5 x (1 + tanh) rounded to bf16, cancellation included (tail tolerance 5e-7 against a bf16 ulp of
  1.5e-5 near 5e-3), and wants gelu(-inf) to be 0 or non-finite. The sigmoid form rounds to the exact value there
  and fails it. So `calculate_gelu_tanh` is unchanged, the new function has its own name and
  `gelu_tanh_sigmoid_tile_init_pack` / `_pack` (Blackhole only: the reciprocal estimate), and the matmul's fused
  `GELU_TANH` activation uses it (`bmm_fused_activation.hpp`). All 15 GELU variant tests and the 21 `test_linear`
  gelu tests pass. Two rows per pass is fp32-dest only: in the bf16 eltwise form the body no longer fits the replay
  buffer and was slower (151 vs 107 µs).

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| ring CCLs | 94.9 ms | 70.5 | 24.4 | 72.4 | 0.99916 (0.99921) | 0.99952 |
| **+ sigmoid-form fused GELU** | **93.1** | **68.7** | 24.4 | **70.6** | **0.99919 (0.99929)** | **0.99955** |

4-camera regression: 49.1 -> 48.5 ms (row 0 31.0, denoise 17.5), PCC 0.99952 -> 0.99956 (new noise 0.99965).

Tried on the way and not kept (2026-12-11):
- HiFi2 for the vision SDPA: -1 ms, but the MEM encoder output PCC (vs torch) drops 0.94486 -> 0.93569.
- Approximate (LUT) GELU in fc1: -4.7 ms, actions PCC 0.99916 -> 0.99903. The sigmoid form gets ~40% of that for free.
- fc1 without the fused activation plus a separate `ttnn.gelu`: 313 µs vs 247 fused.
- The prefix MLP's x prefetch (`pmlp_pf`) at 256 rows per chip: the landing CB at the bottom of L1 is overwritten by
  the o-matmul and residual-norm programs that run in between (K/V garbage); a dummy CB to reserve the range clashes
  with L1 by 37 KB. Prefetch stays at <= 160 rows.
- Fabric payloads of 8704 / 15232 B (above).

### 2026-12-11: MEM K/V sockets: 4 tiles per fabric packet (full policy 93.1 -> 88.6 ms)

A fresh row 0 profile (66.9 ms per chip): MEM encoder 42.4 ms (matmuls 17.7, SDPA 9.7, K/V transfers 6.0, layer
norms 2.7), prefix 24.5 ms. The even chips spent 7.0 ms in `send_direct_async`, all of it on their critical path
(the send blocks the queue; the odd chip's recv just waits for it), ~11 GB/s over 2 links.
- `send_direct_async` sizes its fabric packets as min(fabric max payload, socket FIFO size), although a direct-write
  socket's FIFO carries only the handshake. The MEM sockets had a 2 KB FIFO (kept small: the FIFOs of all sockets
  take L1 at the same address on every chip), so each packet held one 1,088 B bf8 tile and the bank-grouped packing
  (`0ce579f0ab9`) never kicked in.
- FIFO 4,352 B (`PI07_MEM_FIFO`): 4 tiles per packet. A 3.3 MB K chunk goes in ~87 µs (~38 GB/s) instead of
  ~290 µs; the sends total 2.5 ms, of which the first send of each temporal layer still waits ~50-100 µs for the
  odd chip. Row 0 66.9 -> 62.8 ms in the profile. The tt-metal side (not capping the payload by the FIFO for direct
  sockets) is the cleaner fix, left for upstream; the prefix K/V sockets already have 16 KB FIFOs.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| sigmoid-form fused GELU | 93.1 ms | 68.7 | 24.4 | 70.6 | 0.99919 (0.99929) | 0.99955 |
| **+ MEM socket FIFO 4,352 B** | **88.6** | **64.2** | 24.4 | **66.1** | **0.99919 (0.99929)** | **0.99955** |

4-camera regression (no MEM pairs): unchanged, 48.5 ms, PCC 0.99956 (new noise 0.99965).

### 2026-12-11: MEM: post the recvs before the local SDPA (full policy 88.6 -> 88.0 ms)

A send blocks until the receiving chip's recv runs. With the recvs after the local SDPA, the even chip's first send
of the first temporal layer waited out the odd chip's SDPA (725 µs) and the even chips stayed ~0.6 ms behind the
odd ones for the rest of the encoder; the image all-gather at its end absorbed the difference (749 µs on the odd
chips, 139 µs of transfer). With send, then recv, then SDPA, the pair meets at the transfer every temporal layer:
row 0 62.8 -> 61.9 ms in the profile, the gather 224-241 µs.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| MEM socket FIFO 4,352 B | 88.6 ms | 64.2 | 24.4 | 66.1 | 0.99919 (0.99929) | 0.99955 |
| **+ recvs before the SDPA** | **88.0** | **63.6** | 24.4 | **65.5** | **0.99919 (0.99929)** | **0.99955** |

Also measured (not kept): the SDPA streaming kernel (bf16 DST; the vision SDPA runs fp32 DST, i.e. the standard
kernel) on the MEM shapes, traced on one chip: 248 -> 228 µs (plain, 2 frames), 319 -> 261 (temporal, 2 frames),
167 -> 166 (1 frame), but output PCC vs fp32 0.99986 -> 0.99954, below HiFi2 with fp32 DST (0.99984), which already
cost MEM accuracy. And `in0_block_w` > the shard width (3) for fc1, to overlap the fused GELU with more matmul: the
block-sharded matmul requires in0_block_w to divide the shard width.

Note: `test_tt_mem_vision.py` (one chip, no sockets) now reads 0.94057 vs the MEM reference (K = 1: 0.93041),
0.94486 (0.93474) before the sigmoid-form GELU. That metric swings with any rounding change (bf16 residual with
outliers ~220); the actions PCC went up with the same change (0.99916 -> 0.99919).

### 2026-12-11: measured and not kept: bfp4 prefix MLP weights, SDPA approx exp, MEM on row 1 as is

- **bfp4 gate | up weights for the prefix MLP** (`PI07_PMLP_BF4=gate_up`, opt-in): the fused prefix MLP is DRAM-bound
  (55.7 MB of bf8 weights per layer per chip), bfp4 halves the bytes. Full policy 88.0 -> 85.8 ms (throughput 65.5 ->
  63.4) but actions PCC 0.99919 -> 0.99865 (d = 0, β = 0: 0.99955 -> 0.99905). `gate_up,down`: 85.7 ms, 0.99828.
  More accuracy than the LUT GELU cost, so off by default.
- **The vision SDPA is not exp-bound.** Same fp32-DST kernel, MEM shapes, one chip: `exp_approx_mode=True` 247 -> 251 µs
  (plain, 2 frames), 319 -> 329 (temporal); even LoFi only 247 -> 223. It is the kernel's own overhead (fp32 DST: 4-tile
  subblocks, intermediates through L1), not the SFPU or the FPU.
- **MEM frames on the denoise chips as they are:** a 2-frame `TtMemVision` on a denoise chip clashes with L1 (a
  static CB region to 594 KB vs L1 tensors from 272 KB per core): the 5-layer chips keep the expert's up|gate shards
  (~370 KB per core) and the prefix K/V (~175 KB) in L1. Without them (`l1_mlp=False, l1_kv=False`) it runs: 23.4 ms
  traced for 2 frames (vs ~37.5 ms for 3 frames on row 0). But in DRAM they cost the denoise +10.6 ms (up|gate) and
  +4.5 ms (K/V). Next: allocate them inside the denoise trace instead (see the next entry).

### 2026-12-11: MEM frames over 4 chips per camera, 2 of them denoise chips (full policy 88.0 -> 77.5 ms)

`PI07_MEM_R1=1` (default with history): camera c's 6 frames go to row-0 chip 2c (position 0), denoise chip 2c (1, 2),
denoise chip 2c+1 (3, 4) and row-0 chip 2c+1 (5, the newest, whose tokens feed the prefix), at most 2 frames per chip
instead of 3 (`MemLayout` in `tt/mem_vision.py`, `Pi07Pipeline16._init_mem_r1`). At each temporal layer every chip
sends its K/V to the chips with later frames (A -> C, D, B; C -> D, B; D -> B), in an order with no cycle. The denoise
chips stop at the drop layer. They copy the expert's up|gate shards (DRAM home) and the prefix K/V into L1 at the
start of each denoise pass and free them at the end, so the MEM frames have the L1 in between (the previous entry).
The denoise chips run 3 traces: MEM frames, K/V receive, denoise pass.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| MEM on a row-0 chip pair | 88.0 ms | 63.6 | 24.4 | 65.5 | 0.99919 (0.99929) | 0.99955 |
| **MEM over 4 chips (2 per row)** | **77.5** | **52.9** | 24.5 | 66.4 | 0.99912 (0.99924) | 0.99949 |
| **+ stream(): CPU input prep while the devices run** | 77.5 | 52.9 | 24.5 | **56.6** | 0.99912 (0.99924) | 0.99949 |

What it took:
- **Eager build deadlock.** `run_eager` enqueued row 0's whole prefix before row 1's MEM. Row 0 blocks at its first
  MEM send until row 1's recv runs, and the host blocked enqueuing row 0's prefix behind it (py-spy: in
  `_gather_kv_merged`, RSS growing to 176 GB). Enqueue row 1's MEM first.
- **L1 clash in step 0 on the 5-layer chips, by 3.8 KB.** The new MEM socket FIFOs (4,352 B on every core of the
  receiving chip: 1 on chip C, 2 on chip D) pushed the L1 tensors below a static CB region. `ttnn.dump_device_memory_state`
  showed three 16 KB FIFOs from the K/V, hop and wrap sockets. A direct-write socket uses its FIFO only for the
  handshake and a packet is min(4,352, FIFO), so 16 KB bought nothing: `_FIFO` 16384 -> 4352 frees 36 KB per core
  on every denoise chip (4-camera numbers unchanged). `send_direct_async` requires L1 FIFOs (no L1_SMALL / DRAM).
- **Throughput.** With row 1 also running MEM frames (29 ms, paced by row 0's exchange) plus the denoise (25 ms) per
  period, the CPU input prep (patch unfold for row 0 and the 8 denoise chips' frames, ~16 ms) sat on row 1's critical
  path: it ran before row 1's next traces were enqueued. `stream()` now builds the next inference's host tensors
  while waiting for the actions (`_prefix_host` / `_prefix_write`, `_r1_host` / `_r1_write`): 64.4 -> 54.5 ms in the
  quick run, 56.6 ms in the test (20 inputs).
- Building the 8 extra SigLIP towers takes ~5 s and ~0.5 GB of host memory each.

Regressions: 4-camera test unchanged (48.5 ms, 31.4 ms, PCC 0.99956); `test_tt_mem_vision.py` unchanged (0.94057,
70.0 ms). `PI07_MEM_R1=0` restores the row-0 chip-pair split.

### 2026-12-11: MEM exchange order, and no work past the drop layer on C / D (full policy 77.5 -> 76.3 ms)

A device profile of the full pipeline (one traced replay; the MEM FIFOs at 2 KB so the profiler's L1 fits, which
inflates the transfers) showed the exchange as a chain. Per temporal layer, C's first send to D waited ~650 µs for D
to finish receiving from A, and D's send to B waited ~670 µs for B to finish receiving from C. A and B (1 frame) reach
each temporal layer 2-3 ms early, so they have slack. Without any exchange (timing only, numerically wrong) row 1's
MEM ends at 24.4 ms instead of 28.9 and row 0 at 39.0 instead of 52.9 ms.
Socket costs measured alone, camera 0's chips: ~36 µs per transfer plus ~19 µs/MB (2 connections). Transfers on one
chip's queue run one after another (C -> B and D -> B together = their sum).
- **Order:** a chip's own sends need none of its receives. C: send D, recv A, send B; D: recv C, send B, recv A;
  B: recv A, recv D, recv C; A: send B, send C, send D. Full policy 77.4 -> 76.6 ms (quick run).
- **Drop layer (`MemLayout.plan_last`):** past frames are dropped after the last temporal layer, so C and D's own
  outputs of it are never read. There they compute q/k/v, send to B and stop; A sends only to B. This skips one
  layer's attention, merge and MLP on C / D, and the A -> C, A -> D, C -> D transfers. Row-1 MEM 28.1 -> 26.6 ms.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| MEM over 4 chips | 77.5 ms | 52.9 | 24.5 | 56.6 | 0.99912 (0.99924) | 0.99949 |
| **+ exchange order + drop-layer plan** | **76.3** | **51.8** | 24.6 | **55.0** | 0.99912 (0.99924) | 0.99949 |

Per layer on a 2-frame chip (one chip, traced): QKV 128 µs, heads 30 + 12, SDPA ~230, O 37, 2 layer norms 34 each,
fc1 + GELU 189, fc2 104; the matmuls run at 170-210 TFLOPS (head dim padded 72 -> 96, fc1 4304 -> 4608).

### 2026-12-11: MEM 2-frame chunks on the whole 12 x 10 grid (full policy 76.3 -> 74.9 ms, throughput 53.4)

The SigLIP block-sharded path pins its grid to 12 x 8 (96 cores): a frame is 32 tile rows, 8 core rows divide it.
At 2 frames (64 tile rows) 10 core rows with 7 tile rows each (the last row gets 1) also work: ttnn takes uneven
block shards when the ShardSpec is built by hand (`create_sharded_memory_config` refuses them), and the matmuls,
the sharded layer norm and the adds run on them unchanged. One chip, traced, outputs identical to 12 x 8: QKV
108 -> 97 us, fc1 + GELU 192 -> 172, fc2 112 -> 100, O 40 -> 36, layer norm 37 -> 29. `TtMemVision` now builds the
2-frame block itself on that grid (`PI07_MEM_GRID10`, default on); 1-frame chunks keep the tower's path (32 rows
over 10 core rows would still be 4 per core). One camera, 6 frames, one chip: 70.0 -> 65.4 ms.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| exchange order + drop-layer plan | 76.3 ms | 51.8 | 24.6 | 55.0 | 0.99912 (0.99924) | 0.99949 |
| **+ 12 x 10 grid for 2-frame chunks** | **74.9** | **50.3** | 24.5 | **53.4** | 0.99913 (0.99928) | 0.99953 |

`test_tt_mem_vision.py`: end to end 0.94182 vs the MEM reference (was 0.94057), per-layer PCC unchanged.

### 2026-12-11: MEM sends to the newest-frame chip carry h, not K / V (full policy 74.9 -> 74.5 ms, throughput 52.9)

B (the chip with the newest frame, 1 frame) receives every other position's K / V at each temporal layer, and the
2-frame chips C and D paid for those sends on their own queues (a send blocks its chip until the transfer is done).
The sends to B now carry each chunk's first layer norm output h instead (`("send_h", ...)` / `("recv_h", ...)` in
`MemLayout.plan`): bf8 [n, 1, 1024, 1152] is 2.7x fewer bytes than bf8 K and V ([n, 16, 1024, 96] each, the head dim
padded 72 -> 96), and one transfer instead of two. B (and A, which runs the same row-0 program) computes K | V from
it with the K | V columns of the qkv weights, and `mem_merge` reads that flat [n, 1, P, 2 * H * dp] output directly
(per-frame base and strides in the reader instead of a fixed heads layout). B has ~1.4 ms of slack per temporal
period, so the extra matmuls cost nothing there. The C / D transfers stay K / V (C and D are the critical chips,
recomputing K / V there would cost more than the bytes save).

In the profile (2 KB FIFOs) C's temporal period went 5.3 -> 4.8 ms and row 0 56.3 -> 53.5 ms. With the real 4,352 B
FIFOs the transfers were already ~3x faster, so the gain is smaller: row-1 MEM ends at ~24.7 ms, about where the
no-exchange timing run ended. The MEM is now compute-bound on C / D (~750 us per 2-frame layer: SDPA 231, fc1 167,
QKV 114, fc2 92).

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| 12 x 10 grid for 2-frame chunks | 74.9 ms | 50.3 | 24.5 | 53.4 | 0.99913 (0.99928) | 0.99953 |
| **+ h to B** | **74.5** (min 74.3) | **49.9** | 24.6 | **52.9** | **0.99921** (0.99928) | 0.99956 |

Also: the temporal layer's `typecast` to bf8 before the sends was a plain DRAM copy (the qkv output is already bf8
with the default SigLIP activations); skipped when the dtypes match. Measured and not kept: bfp4 K / V for the
exchange and the merge (82.1 ms: slower, the typecast and merge cost more than the bytes save).
`test_tt_mem_vision.py` unchanged (0.94182, 65.3 ms).

### 2026-12-11: MEM 2-frame layer norms with bf16 DST (full policy 74.5 -> 73.9 ms, throughput 52.1)

The 2-frame chunks' sharded layer norms ([2048, 1152] on 12 x 10) took ~30 us each, 2 per layer, on C / D's critical
path. Variants alone (one chip, traced, vs torch):

| [2048, 1152], 12 x 10 | us | PCC |
|---|---|---|
| HiFi4, fp32 DST (was) | 29.6 | 0.999985 |
| HiFi2, fp32 DST | 27.9 | 0.999997 |
| **HiFi4, bf16 DST** | **21.2** | 0.999990 |
| LoFi, bf16 DST | 18.7 | 0.999823 |
| `legacy_reduction` / `legacy_rsqrt` | 30.5 | same; `use_welford` needs a recip table input |

HiFi4 with bf16 DST is now the 2-frame default (`PI07_MEM_LN_FP32=1` restores fp32). `test_tt_mem_vision.py`: end to
end 0.94182 -> 0.95383 vs the MEM reference, 65.3 -> 63.5 ms for one camera. The 1-frame chunks keep the tower's
layer norm (fp32 DST).

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| h to B | 74.5 ms | 49.9 | 24.6 | 52.9 | 0.99921 (0.99928) | 0.99956 |
| **+ bf16-DST layer norms (2 frames)** | **73.9** (min 73.7) | **49.3** | 24.6 | **52.1** | **0.99923 (0.99932)** | 0.99957 |

### 2026-12-11: fast-approximate GELU on the chips holding only past frames (full policy 73.9 -> 72.4 ms)

The 2-frame fc1 is 96 us of matmul plus 78 us of fused GELU epilogue (the sigmoid-form tanh GELU, PACK thread,
unoverlapped). Alone, [2048, 1152] x [1152, 4608] on 12 x 10, traced:

| fc1 variant | us | PCC vs torch tanh GELU |
|---|---|---|
| fused tanh GELU, fp32 DST (was) | 175 | 1.000000 |
| fused tanh GELU, bf16 DST | 200 | 0.99991 |
| matmul, then `ttnn.gelu(variant=Tanh)` | 215 | 1.000000 |
| matmul, then `ttnn.gelu(variant=FastLut)` | 129 | 0.99941 |
| **fused GELU, fast approximate** | **110** | 0.99959 |
| fused GELU, exact erf | 282 | 1.000000 |
| matmul alone | 96 | |

The tower-wide fast GELU was rejected before (image tokens 0.981 -> 0.967). Here it runs only on the chips whose frames
are all past frames (`MemLayout.stop_at_drop`: C and D). Those frames reach the output only through their temporal K/V,
and C / D carry the MEM critical path. The newest frame (B), A and the single-chip layout keep the tanh GELU
(`PI07_MEM_GELU_PAST=0` restores it on C / D).

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| bf16-DST layer norms | 73.9 ms | 49.3 | 24.6 | 52.1 | 0.99923 (0.99932) | 0.99957 |
| **+ fast GELU on past-frame chips** | **72.4** (min 72.2) | **47.8** | 24.6 | **51.0** | 0.99916 (0.99920) | 0.99949 |

The PCC cost (-0.00007) is about the spread between runs of earlier changes (0.99913-0.99923).

### 2026-12-11: LoFi matmuls on the past-frame chips (full policy 72.4 -> 70.3 ms, throughput 48.6)

Same reasoning as the GELU: C and D only feed K/V of past frames, and they set the MEM pace. Their 2-frame matmuls
now run at LoFi (fp32 DST) instead of the tower's HiFi2 (`MemLayout.stop_at_drop` chips; `PI07_MEM_LOFI_PAST=0`
restores HiFi2). Alone, [2048, K] x [K, N] bf16 x bf8 on 12 x 10, traced (PCC vs fp32 torch, random data):

| | HiFi4 | HiFi2 (was) | **LoFi** | LoFi, bf16 DST |
|---|---|---|---|---|
| QKV 1152 -> 4608 | 175 us | 96 us, 0.99979 | **59 us, 0.99970** | 56 |
| fc1 1152 -> 4608 | 174 | 96, 0.99980 | **59, 0.99971** | 56 |
| fc2 4608 -> 1152 | 178 | 101, 0.99996 | **85, 0.99987** | 81 |
| O 1536 -> 1152 | 61 | 36, 0.99995 | **24, 0.99985** | 23 |

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| fast GELU on past-frame chips | 72.4 ms | 47.8 | 24.6 | 51.0 | 0.99916 (0.99920) | 0.99949 |
| **+ LoFi matmuls on past-frame chips** | **70.3** (min 70.1) | **45.7** | 24.5 | **48.6** | **0.99921 (0.99928)** | 0.99955 |

### 2026-12-11: bf8 attention on the past-frame chips (full policy 70.3 -> 67.7 ms, throughput 46.2)

The plain layers' SDPA was the largest op left on C / D (~231 us per 2-frame layer). Alone, [2, 16, 1024, 96]
(head dim 72 padded), traced, PCC vs torch:

| q / k / v, compute | 128 / 256 chunks | 256 / 256 | 128 / 512 | PCC |
|---|---|---|---|---|
| bf16, HiFi4, fp32 DST (was) | 238 us | 315 | 263 | 0.99979 |
| bf16, HiFi2, bf16 DST | 190 | 201 | 214 | 0.99975 |
| bf16, LoFi, bf16 DST | 189 | 184 | 212 | 0.99870 |
| bf8, HiFi2, fp32 DST | 168 | 217 | 156 | 0.99969 |
| **bf8, HiFi2, bf16 DST** | **125** | 164 | 134 | **0.99970** |
| bf8, LoFi, bf16 DST | 116 | 151 | 126 | 0.99884 |

On C / D the plain layers' qkv matmul now writes bf8 and the SDPA runs at HiFi2 with bf16 DST (`PI07_MEM_SDPA_PAST=0`
restores bf16 / HiFi4 / fp32). The temporal layers keep bf16 q / o (`mem_merge` reads them as bf16).

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| LoFi matmuls on past-frame chips | 70.3 ms | 45.7 | 24.5 | 48.6 | 0.99921 (0.99928) | 0.99955 |
| **+ bf8 attention on past-frame chips** | **67.7** (min 67.6) | **43.2** | 24.6 | **46.2** | 0.99911 (0.99924) | 0.99950 |

The three past-frame precision changes together (fast GELU, LoFi matmuls, bf8 attention): 73.9 -> 67.7 ms for actions
PCC 0.99923 -> 0.99911, back to this morning's level (0.99912 at 77.5 ms). Each has its own knob.

### 2026-12-11: every MEM transfer carries h; the received K | V at LoFi (full policy 67.7 -> 67.2 ms)

With C / D faster, all four chips of a camera now take about as long per temporal period (row-0 MEM ~18 ms, C / D
done at ~17.5 ms), so the exchange schedule sets the pace. Per temporal layer (alone: 1-frame h ~60 us, 2-frame h ~84,
1-frame K / V ~138, 2-frame K / V ~198), C and D each had ~420 us of transfers on their queue (C: CD, AC, CB;
D: CD, DB, AD) and the schedule ended at ~474 us. Now A -> C, A -> D and C -> D carry h as well
(`PI07_MEM_H_ALL=0` restores K / V there): C ~230 us of transfers + one 1-frame K | V linear, D ~230 + 1- and
2-frame linears. The K | V linears (received past frames only) run at LoFi on the 12 x 10 grid with the auto config:
1 frame 55 -> 41 us, 2 frames 107 -> 64 (alone; sharding the input first was no better).

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| bf8 attention on past-frame chips | 67.7 ms | 43.2 | 24.6 | 46.2 | 0.99911 (0.99924) | 0.99950 |
| + LoFi K \| V linears on B | 67.6 | 43.0 | 24.6 | 46.2 | 0.99916 (0.99925) | 0.99950 |
| **+ h on every transfer** | **67.2** (min 67.1) | **42.6** | 24.6 | **46.0** | 0.99913 (0.99928) | 0.99950 |

Not kept: B's 1-frame plain-layer SDPA at HiFi2 / bf16 DST / 128-256 chunks (132 -> 102 us alone, PCC 0.99974 vs
0.99982): full policy unchanged (67.6 ms), B's own layers are not what row 0 waits on.
Row 0 with no exchange at all (timing only): 41.4 ms vs 43.2 with it (before this change).

### 2026-12-11: the CFG uncond pass's suffix mask in bf4 too (full policy 67.2 -> 66.1 ms, denoise 24.6 -> 23.5)

A denoise-stage profile showed the expert attention at ~32 us per layer in the cond pass and ~45 us in the uncond
pass, every other op identical. `TtPi07.input_dtype` uploaded only `suffix_mask` as bf4 for the fused attention
(which is NoC-bound and reads the mask with K and V); the uncond pass's `suffix_mask_u` (added with CFG) stayed bf16,
4x the mask bytes. Both are bf4 now (0 and -1e9 are exact in bf4, outputs unchanged). With CFG the uncond chain trails
the cond chain by one stage, and a slower uncond stage (~65 us per 5 layers) outran the hop slack, so the uncond pass
set the step time: denoise -1.1 ms.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| h on every MEM transfer | 67.2 ms | 42.6 | 24.6 | 46.0 | 0.99913 (0.99928) | 0.99950 |
| **+ bf4 uncond mask** | **66.1** (min 66.0) | 42.6 | **23.5** | **44.7** | 0.99913 (0.99928) | 0.99950 |

### 2026-12-11: past-frame chips: bf8 fc1 output, bf16-DST LoFi; h only at the drop layer (66.1 -> 65.3 ms)

Where row 0's MEM ends now: LoFi on every MEM matmul including the newest frame (B) made B's layers ~1.7 ms faster
but the full policy only 0.2 ms (and failed `test_tt_mem_vision.py`'s per-layer check, 0.9985 < 0.999, so not
kept); posting B's receives after its local SDPA changed nothing. Row 0's MEM ends when C / D reach the drop layer
plus B's ~1.5 ms tail, so C / D still set the pace. Per 2-frame layer on C (profile): matmuls ~246 us (fc2 85, fc1 ~78,
QKV 59, O 24), SDPA ~120, 2 layer norms 42, head split 30.

- **fc1 writes bf8 on the past-frame chips** (`PI07_MEM_FC1_BF8=0` restores bf16): fc2 reads half the bytes. Alone,
  LoFi: fc2 90 -> 61 us with a bf8 input (QKV / fc1 / O barely move: bound elsewhere).
- **LoFi with bf16 DST** there instead of fp32 DST: 3-6 us less per matmul, PCC unchanged at this size.
- **The drop layer on C / D computes only h** (`TtMemVision._send_h_only`): with every transfer carrying h, C and D
  sent nothing else there but still ran the QKV matmul, head split and K/V typecasts (~200 us), right where B waits.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| bf4 uncond mask | 66.1 ms | 42.6 | 23.5 | 44.7 | 0.99913 (0.99928) | 0.99950 |
| **+ bf8 fc1, bf16-DST LoFi, h-only drop layer** | **65.3** (min 65.2) | **41.9** | 23.5 | **43.6** | **0.99925 (0.99934)** | 0.99959 |

Also measured, not kept: the expert attention on 10 key chunks at 1,920 keys instead of 12 (alone 33.3 -> 31.1 us,
full policy 66.3 vs 66.1 ms).

### 2026-12-11: bf8 temporal attention on the past-frame chips (65.3 -> 64.7 ms)

The temporal layers on C / D still ran bf16 q / k / v: HiFi4 fp32-DST SDPA over 1,056 keys (~310 us for 2 frames),
two K / V typecasts (50 us) and two bf16 marker-key concats (75 us). `mem_merge` read q / o as bf16 (fixed CB
formats). Now its q, o and output CBs follow the q / o dtype (the reader reads the bf16 validity tiles with their own
tile size), so on C / D the temporal qkv matmul writes bf8, the marker keys are bf8 (-85, -30000 and 1 are exact
enough), the SDPA uses the past-chip config (HiFi2, bf16 DST) and the K / V need no typecast
(`PI07_MEM_TEMPORAL_BF8=0` restores bf16 there). `test_tt_mem_vision.py` (bf16 path) unchanged: 0.95383.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| bf8 fc1, bf16-DST LoFi, h-only drop layer | 65.3 ms | 41.9 | 23.5 | 43.6 | 0.99925 (0.99934) | 0.99959 |
| **+ bf8 temporal attention on C / D** | **64.7** (min 64.6) | **41.2** | 23.5 | **43.2** | 0.99923 (0.99932) | 0.99959 |

### 2026-12-11: bf8 plain-layer attention on the newest frame's chips too (64.7 -> 63.5 ms)

A fresh profile showed the row-0 chips (A / B, 1 frame each) no longer waiting on C / D: B's 1-frame plain layer
(tower `forward_bs`: bf16 q / k / v, HiFi4 fp32-DST SDPA 128 us, tanh-GELU fc1 98 us, fp32-DST matmuls) took ~443 us,
C's 2-frame one ~403 us. Both sides meet at every temporal layer, so they share the pace: C / D cuts alone
(`in0_block_w` up to 12 and 8-tile subblocks with bf16 DST on the past-frame chips, fc2 55.5 -> 48.2 us alone, kept)
and B's SDPA config alone (-0.2 ms) barely moved the total.

Now the chips with the newest frame also write bf8 q / k / v from the plain layers' QKV matmul and run that SDPA at
HiFi2 with bf16 DST, through `TtMemVision._block` / `_mlp` instead of the tower's `forward_bs`
(`PI07_MEM_NEW_BF8=0` restores it). Their fc1 stays bf16 with the tanh GELU and the matmuls keep fp32 DST.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| bf8 temporal attention on C / D | 64.7 ms | 41.2 | 23.5 | 43.2 | 0.99923 (0.99932) | 0.99959 |
| **+ bf8 plain attention on A / B** | **63.5** (min 63.3) | **39.9** | 23.5 | **42.3** | **0.99931 (0.99933)** | 0.99959 |

`test_tt_mem_vision.py`: 0.95383 -> 0.95339 end to end, per-layer checks pass.

Measured, not kept:
- **The same for B's temporal layers** (`PI07_MEM_NEW_TBF8=1`, opt-in): 63.2 ms, actions 0.99932, but the
  one-chip MEM test drops to 0.94568.
- **B's fc1 output in bf8:** no change. **bf16 DST on B's matmuls:** the eager pass hung (L1 clash, likely).
- **Row-0 K/V ring all-gather knobs at [1, 8, 256, 256] bf8:** 2 workers per link are best (92 us; 1: 138, 4: 111);
  chunks_per_sync and buffers per channel change nothing. Already the defaults.
- **2-frame SDPA chunks / LoFi on C / D:** 128/256 at HiFi2 is the best (125 us); LoFi 116 us at PCC 0.9988.
- Exchange cost now: row 0 40.2 ms with no MEM transfers before the drop layer vs 41.1 with them.

### 2026-12-12: the gate | up weight prefetch at 256 rows too (full policy 63.5 -> 62.0 ms, row 0 39.9 -> 38.5)

The prefix attention kernel prefetches each core's first gate | up weight chunks into a landing CB at the address of
`fused_pmlp`'s weight ring, below a dummy CB the size of fused_pmlp's x CB. At 256 rows (subgoals) it was off: dummy +
landing + the attention's own CBs clashed with the L1 buffers (by 14 KB with only 4 of 10 chunks). The dummy only
reserves space, so the attention's own CBs now go first, inside it, and a filler takes the rest
(`fused_ex_attn`): the landing CB keeps its address and the program needs ~0.7 MB less L1. At 256 rows (bf8 x,
`PI07_PMLP_PF256`, default 6 of 10 chunks):

| Chunks prefetched (quick harness) | 0 | 3 | 4 | 5 | **6** | 10 |
|---|---|---|---|---|---|---|
| row 0 | 39.9 ms | 39.1 | 38.8 | 38.7 | **38.5** | 39.2 |

As at 160 rows, the whole pair outlasts the attention. Outputs are bit-identical.

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| bf8 plain attention on A / B | 63.5 ms | 39.9 | 23.5 | 42.3 | 0.99931 (0.99933) | 0.99959 |
| **+ gate \| up prefetch at 256 rows** | **62.0** (min 61.9) | **38.5** | 23.5 | **42.0** | 0.99931 (0.99933) | 0.99959 |

4-camera pipeline (160 rows, `test_pcc_pi07_pipeline16.py`): 49.3 -> 48.5 ms, actions 0.99956.

### 2026-12-13: the prefix attention writes the trimmed K / V; down's h sent by one sender per rectangle (62.0 -> 61.2 ms)

A device profile of the 34 prefix layers at 256 rows (row 0, traced) after the 256-row prefetch, per layer: gate | up
155 µs, down 105, attention (with the prefetch) 139, K / V all-gather 87-110, qkv 54, o 32, q/k norm + RoPE 20, two
residual norms 17.5 each, and **two slices of 10 µs** that copy the gathered K / V (L1) into the trimmed DRAM tensors
the denoise chips are sent.
- **Trimmed K / V written by the attention kernel** (`fused_ex_attn(kv_out=)`, `KVOUT` define, `PI07_ATTN_KVOUT`):
  every K / V tile below the prefix length already lands in some attention core's L1 (one block of 12 cores per kv
  head and query half, one key chunk per core). The first block of each head now also writes its K chunk (reader) and
  V chunk (writer, after its partials are sent) to the DRAM tensors. The slices are gone except on the last layer
  (K / V only). Same values, so actions are bit-identical.
- **Down (`fused_sp_down`) at 256 rows:** 110 µs alone; zones: weights alone 78 µs, + h multicast 98, + math 110. Each
  K group's single h sender gathered 944 KB from interleaved L1 (~32 µs of reads) and multicast it to the group, to two
  NoC rectangles where the group spans the worker column jump; h finished landing at 50-71 µs, and column 1's math
  (21 µs) only starts after it. Now one sender per rectangle (its bottom-right core; a group in one rectangle is split
  into top / bottom halves): h lands by 46-60 µs, 99 µs alone. Default above 160 rows (`split=`); no change at 160.

Measured, not kept:
- **Down h reads one chunk ahead of the multicast:** with transaction ids, the second launch hangs (BRISC, as before);
  without them (reads issued right after the multicast), no change. 3 or 4 senders per group: same as 2. Bigger weight
  rings (up to all 216 tiles per core): no change. LoFi: 102 µs.
- **qkv / o through the gate | up kernel's weight stream** (pairs of output columns per core, no epilogue): 92 / 74 µs
  vs stock 51 / 39 (one pair per core is compute-bound; there is no weight stream long enough to hide it). The stock
  qkv / o are not compute-bound either (LoFi: 62 vs 63 µs at [256, 2560] x [2560, 4096]).

| Full policy, 16 chips | e2e | row 0 | denoise | throughput | Actions PCC (new noise) | d = 0, β = 0 |
|---|---|---|---|---|---|---|
| before | 62.0 ms | 38.5 | 23.5 | 42.0 | 0.99931 (0.99933) | 0.99959 |
| down senders only (quick harness, same-run baseline 61.9 / 38.5) | 61.7 | 38.2 | | | | |
| **+ attention writes the trimmed K / V** | **61.2** | **37.7** | 23.5 | 42.2 | 0.99931 (0.99933) | 0.99959 |

4-camera pipeline (160 rows): 48.5 -> 48.3 ms, actions 0.99956.

### 2026-12-13: measured, not kept: prefix gate | up on both NoCs, expert K / V local to the attention cores

- **gate | up weights on both NoCs** (`DataMovementConfigDescriptor(noc=)`: on some rows the reader streams on NOC1
  and the writer uses NOC0): alone at 256 rows 215 -> 208 µs (rows 1, 3, 5; row 0 holds the x sender), but in the
  pipeline row 0 went 37.7 -> 38.3 ms. Alone the kernel is math-bound on the cores with 6 of the 640 pairs (no
  matmul: 156.6 µs, the NOC0 DRAM floor; LoFi: 180 µs at gate·up PCC 0.99966 vs 0.99983). In the model, the
  attention's prefetch makes it 155 µs.
- **Expert attention, K / V height-sharded onto the cores that read them** (shard (kv head, key chunk) on core c of
  the head's first block): alone at 1,920 keys 33.4 -> 27.8 µs, bit-identical (zones: each core's 40 K tiles from 40
  L1 banks took ~13 µs, ~3.6 GB/s per core, and gate the math; the math itself is ~8 µs). The prefix rows go in by a
  small fill kernel (8 µs per tensor; `fill_cache` rejects this layout). In the pipeline it does not fit: a sharded
  L1 buffer takes its shard size at one address on every core, so a layer's K + V cost 87 KB per core on all 120 cores
  instead of 35 KB. Even 2 sharded layers per chip left a C / D chip's MEM program 52 KB short (static CBs clash).
  Sharding onto random cores is slower (50.7 µs: one source core per shard).
- **bf4 K / V for the expert attention:** 27.7 µs but output PCC 0.98625 (bf4 V only: 0.99287) vs 0.99941.
- **Denoise layer splits** (`PI07_SPLITS` 2,4,5,5,5,5,5,3 / 3,4,5,5,5,5,5,2 vs 2,3,5,5,5,5,5,4): e2e 61.2 / 61.3 /
  61.2 ms. With CFG the uncond chain follows the cond chain through every stage, so a step is ~34 layers + stage 0
  whatever the split.

### 2026-12-16: measured, not kept: the expert attention's prefix K / V read elsewhere; more row-0 links

Ceilings first (full policy, quick harness, attention skipping reads, so wrong outputs): no prefix K / V reads
61.2 -> 58.9 ms, no prefix K reads 59.9 ms. In the pipeline the attention's reads cost ~13.5 µs per layer on the
critical path, more than alone (33.2 -> 25.0 µs at 1,920 keys without them).
- **K landed by the qkv program** (`fused_mm64_qk` reading each attention core's prefix K tiles into the start of
  its CB region, inside the 52 KB placeholder it keeps for the prefetched qkv weights; a small kernel on the
  attention cores it does not use; the attention lists its K CB first and reads only the suffix tiles). An L1
  landing buffer did not fit: the 5-layer denoise chips have ~43 KB free while the qkv program runs, K is 43.5 KB.
  4-camera profile: attention 20-28 -> 17 µs, qkv 12 -> 17-20 µs (~-4 µs per layer). Full policy: **64.1 ms**;
  profile (history off): qkv 12 -> 26-30 µs, attention 31-33 -> 28-37 µs. The reads are bound by the NoC / L1
  traffic of all cores at once, so moving them into the qkv program moves the cost with them. Reading after the h
  chunks instead of before: same (64.1 ms).
- **Other attention layouts at 1,920 keys** (alone): C = 10 chunks 31.0 µs vs 33.4 for C = 12, but the pipeline
  is unchanged (61.3 ms); one block per kv head (C = 12 / 15 / 20): 37.7 / 32.7 / 41.4 µs.
- **Row-0 K / V all-gather on more links:** the fabric offers 2 Ethernet channels per neighbour (`num_links` 3 / 4:
  "link index out of bounds"; `set_fabric_config(num_planes=4)` leaves 1). It was already seen to be neither
  bytes- nor link-bound (bf8 vs bf16, 1 vs 2 heads); what is left is overlapping it with compute, which needs the
  prefix ops off a sub-device of CCL cores.
