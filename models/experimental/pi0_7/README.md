# π0.7 on Blackhole (bring-up)

π0.7 VLA policy (Physical Intelligence, arXiv 2604.15483), minimal variant: 4 cameras at 448 px, prompt, state,
50×32 actions in 5 flow-matching steps. No official weights exist yet, so the Gemma3-4B parts use the public Gemma3
weights and the action expert / heads are seeded random. History, decisions and every number are in
[`post_mortem.md`](post_mortem.md).

| File | What |
|---|---|
| `reference/torch_pi07.py` | PyTorch reference (Gemma3-4B backbone, verified bit-exact against HF; adaRMS action expert) |
| `reference/inputs.py` | deterministic example inputs |
| `tt/ttnn_pi07.py` | TTNN model: one chip, or a 1×2 / 1×4 / 1×8 mesh (vision one camera per chip, tensor-parallel prefix) |
| `tt/pipeline_16.py` | 16-chip socket pipeline: row 0 vision + TP=8 prefix, row 1 the expert split over 8 chips |
| `tests/pcc/test_pcc_pi07_pipeline16.py` | 16-chip pipeline: actions PCC (eager, traced, new noise) and traced latency |
| `tests/pcc/test_pcc_pi07_tt.py` | stage-by-stage PCC vs the reference, then eager and traced latency |
| `tests/perf/bench_pi07_stages.py` | traced latency per stage |
| `tests/pcc/check_reference_vs_hf.py` | reference vs HF Gemma3 (CPU) |

## Run

Setup, from the tt-metal root with the python env active (`source python_env/bin/activate`):

```bash
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD ARCH_NAME=blackhole HF_MODEL=/path/to/gemma-3-4b-it
```

`HF_MODEL` is a Gemma3-4B checkpoint (the official repo is gated; `unsloth/gemma-3-4b-it` is a mirror with matching files).
On a Galaxy, run `tt-smi -glx_reset` after any killed or hung run before starting the next one.
The branch changes one tt-metal op on the host side (`send_direct_async` packs 4 bf8 tiles per fabric packet), so
build it (`./build_metal.sh`) rather than reusing an older build.

| To get | Command | Prints |
|---|---|---|
| 1-chip PCC + latency | `TT_VISIBLE_DEVICES=0 pytest -s models/experimental/pi0_7/tests/pcc/test_pcc_pi07_tt.py` | PCC per stage (image tokens, prefix K/V, velocity, actions), eager and traced ms |
| 1×8 PCC + latency | `PI07_TP=8 TT_VISIBLE_DEVICES=$ROW0 pytest -s models/experimental/pi0_7/tests/pcc/test_pcc_pi07_tt.py` | same, on one 8-chip row |
| Stage breakdown (1 chip or 1×8) | `PI07_TP=8 TT_VISIBLE_DEVICES=$ROW0 python models/experimental/pi0_7/tests/perf/bench_pi07_stages.py` | traced ms: vision tower, vision + embed, prefix, one denoise step, full forward |
| 16-chip PCC, latency and split | `TT_METAL_OPERATION_TIMEOUT_SECONDS=120 pytest -s models/experimental/pi0_7/tests/pcc/test_pcc_pi07_pipeline16.py` | actions PCC (eager / traced / new noise), traced e2e, when row 0 finishes, denoise time after it, throughput-mode ms per inference |

- **16 chips:** leave `TT_VISIBLE_DEVICES` unset. The test opens rows 0-1 of the Galaxy, picked as in π0.5's 16-chip
  pipeline (chip addresses cached in `~/.cache/tt-metal/pi05/decode16_visible_devices.json`).
- **`$ROW0`:** the first 8 chip addresses from that file:
  `ROW0=$(python3 -c "import json;print(','.join(json.load(open('$HOME/.cache/tt-metal/pi05/decode16_visible_devices.json'))['bdfs'][:8]))")`
  (the file is written by the first 16-chip run). For 1×2 / 1×4, use `PI07_TP=2|4` with that many chips.
- **Single process:** only one process can hold the chips; a second test silently waits on the device lock.

Knobs: `PI07_MM_FIDELITY` / `PI07_MM_FP32ACC` (matmul accuracy, default HiFi2 + fp32 accumulation),
`PI07_CCL_LINKS` (default 2), `PI07_RESID=fp32`, `PI07_L1_MLP` / `PI07_L1_KV` (16-chip: expert up|gate weights and
prefix K/V in L1, default on), `PI07_PREFIX_PAR=seq|tp` (prefix layout on a mesh, default sequence parallel),
`PI07_SP_L1` (sequence-parallel activations in L1, default on), `PI07_KV_WORKERS` (K/V gather workers per link, default 2),
`PI07_MLP_FIDELITY` / `PI07_SDPA_FIDELITY`, `PI07_EX_MM_FIDELITY` (expert matmuls, default LoFi), `PI07_EX_SHARD`
(width-sharded expert stream, default on), `PI07_KV_CONNS` (16-chip K/V socket links, default 2), `PI07_KV_FILL`
(16-chip `[prefix|suffix]` K/V buffers, default on), `PI07_L1_EXW` (16-chip: expert weights kept in L1 besides
up|gate, comma list of qkv,o,down, default qkv), `PI07_FUSED_QK` / `PI07_FUSED_GEGLU` / `PI07_FUSED_ATTN` /
`PI07_FUSED_PATTN` / `PI07_FUSED_RESNORM` (custom `generic_op` kernels in `tt/fused_qk_norm_rope.py`, `tt/fused_geglu.py`,
`tt/fused_ex_attn.py` and `tt/fused_res_norm.py`, default on), `PI07_FUSED_UGG` / `PI07_FUSED_DOWN` (16-chip
denoise chips: up|gate + geglu kernel, and the split-K down kernel whose weights it prefetches, `tt/fused_upgate_geglu.py`
and `tt/fused_down.py`, default on), `PI07_FUSED_QKV` / `PI07_QKV_PF_FRAC` / `PI07_UGG_BF8_H` (16-chip denoise
chips: qkv of layers 1.. on weights prefetched by fused_down and the norm after it, `tt/fused_mm64.py`, default on /
0.75 / on; bf8 h into the up|gate kernel), `PI07_QKV0_PF` (16-chip denoise chips 1-7: layer 0's qkv weights
prefetched while waiting for the hop, default on), `PI07_FUSED_PMLP` (sequence-parallel prefix: gate | up + GELU-tanh
+ multiply in one kernel, `tt/fused_pmlp.py`, default on), `PI07_PMLP_PF` (chunks of 10 of its first weight pair
prefetched by the prefix attention kernel, default 10), `PI07_SP_RESNORM` (sequence-parallel prefix: width-sharded
residual stream, fused post norm + add + pre norm, default on), `PI07_SPLITS` (16-chip: expert layers per denoise chip, default 2,3,5,5,5,5,5,4), `PI07_FUSED_MMQK` (expert qkv matmul + q/k norm + RoPE in one kernel, default on), `PI07_KV_BF8` (16-chip: bf8
`[prefix|suffix]` K/V on the denoise chips, default on), `PI07_KV_GATHER_L1` (prefix K/V gathered into L1 for the
fused prefix attention, trimmed copies in DRAM, default on), `PI07_PREFIX_KV_BF8` (sequence-parallel prefix K/V
in bf8, default on), `PI07_FUSED_SPDOWN` (sequence-parallel prefix: down matmul split over K on the whole grid,
`tt/fused_sp_down.py`, default on), `PI07_FUSED_NORM_IN` (expert: a stage's sharded copy of its input + first pre norm
in one kernel, default on). The SigLIP tower's knobs (`PI0_SIGLIP_*`) are set by the model.

## Results (traced, BH Galaxy, 2026-12-11; 1 chip / 1×8 columns from 2026-12-09)

4 cameras at 448 px + 63 text tokens + state = 1,088 prefix tokens; 50×32 actions, 5 denoise steps.
PCC is against `reference/torch_pi07.py` with the same weights (real Gemma3-4B, seeded random expert and heads).

| | 1 chip | 1×8 mesh | 16-chip socket pipeline |
|---|---|---|---|
| Full forward | 180.3 ms | 64.5 ms | 48.5 ms |
| Actions PCC vs reference | 0.99952 | 0.99949 | 0.99956 (new noise 0.99965) |

The 16-chip column was 46.8 ms / 0.99923 until 2026-12-10: its vision tower had silently run π0.5's SigLIP settings
(bf8 activations, approximate GELU; see post_mortem.md). With π0.7's settings it matches the 1-chip PCC.

Full variant on 16 chips (`test_pcc_pi07_pipeline16.py`, traced):

| Configuration | Knobs | Prefix tokens | e2e | Row 0 | Denoise | Throughput | Actions PCC (new noise) |
|---|---|---|---|---|---|---|---|
| 4 cameras | — | 1,088 | 48.5 ms | 31.0 | 17.5 | 31.4 | 0.99956 (0.99965) |
| + 3 subgoal images | `PI07_SUBGOALS=3` | 1,856 | 62.2 ms | 42.5 | 19.7 | 42.9 | 0.99952 (0.99960) |
| 4 cameras × 6 MEM history frames | `PI07_HISTORY=6` | 1,088 | 88.8 ms | 71.5 | 17.3 | 73.4 | 0.99949 (0.99958) |
| × 6 history frames + 3 subgoals | `PI07_HISTORY=6 PI07_SUBGOALS=3` | 1,856 | 101.7 ms | 82.0 | 19.7 | 83.9 | 0.99952 (0.99960) |
| + 6 history state tokens + RTC (d = 5) | `full_variant/test_pcc_pi07_full16.py`, `PI07_CFG=0` | 1,856 | 101.9 ms | 82.0 | 19.9 | 83.9 | 0.99956 (0.99961) |
| **+ CFG on the metadata (β = 1.7): the paper's full policy** | `full_variant/test_pcc_pi07_full16.py` | 1,856 | **62.0 ms** | 38.5 | 23.5 | 42.0 | **0.99931 (0.99933)** |

The first and last rows are from 2026-12-11 (after the row-0 work in post_mortem.md: 256-row MLP kernels, batched
socket reads, SDPA chunks, ring CCLs, sigmoid-form fused GELU, then the MEM frames over 4 chips per camera; the full
policy was 106.2 ms before that work, 88.0 ms / 65.5 ms throughput before the 4-chip MEM split; post_mortem.md has the steps since); the middle rows are
from 2026-12-10, before both (the history rows now also use the 4-chip MEM split). The last two rows compare against `full_variant/torch_pi07_full.py` (`sample_actions_full`: per-token RTC time, CFG
on two separate prompts). Prompt there: the paper's example (38 tokens) in a 64-row text region of 42 text tokens + 6
states + 16 uncond tail rows. Changing the delay or β reuses the same traces (PCC 0.99926 after d 5 -> 3, β 1.7 -> 1.3).

Paper (π0.7, one H100): 38 ms minimal, 127 ms with history and subgoals. With history, each camera's 6 frames are split
over 4 chips, two on row 0 and two on row 1 (`tt/mem_vision.py`, `MemLayout`; `Pi07Pipeline16._init_mem_r1`):
positions 0 / 1-2 / 3-4 / 5 on row-0 chip 2c / denoise chip 2c / denoise chip 2c+1 / row-0 chip 2c+1, temporal
attention as stock SDPA + one merge kernel (`tt/mem_merge.py`), each chip's K/V going to the chips with later frames
over 2 fabric links at the temporal layers; the denoise chips stop at the drop layer (only the newest frame goes on)
and copy their expert up|gate weights and prefix K/V into L1 per denoise pass, so the MEM frames have the L1 before
(`PI07_MEM_R1=0`: the row-0 chip-pair split, 88.0 ms). The subgoal views are encoded apart and cached (`TtPi07.encode_subgoals`, run when they change; π0.7 refreshes them every ~4 s).

On a mesh the language-model prefix is **sequence parallel**: every chip holds the full Gemma3-4B weights and 160 of
the prompt rows, and the only per-layer collective is the K/V all-gather the expert needs anyway (62.1 -> 29.2 ms vs
tensor parallel; details in `post_mortem.md`).

### Where the time goes

1×8 mesh (`bench_pi07_stages.py`, each stage traced alone):

| Stage | Time | How it runs |
|---|---|---|
| Vision tower | 12.9 ms | SigLIP So400m at 448 px (1,024 patches), one camera per chip; chips 4-7 run padding cameras |
| Vision + embed prefix | 13.4 ms | + 2×2 pool, projector, text embedding, state, all-gather of image tokens |
| Language-model prefix | ≈20.9 ms (23.2 measured alone, minus the 2.3 ms full-forward gains since) | Gemma3-4B, 34 layers, 1,088 tokens, sequence parallel (160 rows per chip, one [K \| V] all-gather per layer, `chunks_per_sync=4`); attention is the same custom key-split kernel as the expert's; bf8 inputs to the o / down matmuls |
| One denoise step | 6.1 ms | 34 expert layers on 64 rows (50 actions + pad), every chip; residual stream width-sharded (padded to 1280); attention is one custom key-split kernel; each post norm + residual add + next pre norm is one kernel |
| Full forward | 64.5 ms | vision + prefix + 5 steps |

16-chip pipeline (`test_pcc_pi07_pipeline16.py`, one traced run, timed per row):

| Stage | Time | How it runs |
|---|---|---|
| Row 0: vision + prefix + K/V send | 32.0 ms | as above on the 1×8 row, with the residual stream width-sharded and each post norm + add + pre norm one kernel (`tt/fused_res_norm.py`), plus the MLP's gate \| up + GELU as one kernel streaming both weights (`tt/fused_pmlp.py`), its first weight pair prefetched by the attention kernel, and the down matmul split over K on the whole grid (`tt/fused_sp_down.py`); per-layer bf8 K/V socket sends over 2 fabric links (4 tiles per packet) |
| Row 1: 5 denoise steps | ≈17.3 ms (end to end minus row 0) | 34 expert layers split (2,3,5,5,5,5,5,4; stage 0 light so step 0 starts after fewer K/V receives) over 8 chips, hidden state hops chip to chip, velocity wraps back to chip 0 (≈ 4.0 ms/step); up\|gate matmul + geglu is one kernel on per-core L1 weight shards, which also prefetches the down weights for a split-K down kernel and part of the next layer's qkv weights (the norm after it reads the rest); qkv + q/k norm + RoPE is one kernel; each stage's first norm (and the sharded copy of the received hidden state) is one kernel; K/V in bf8 |
| End to end | 48.5 ms (2026-12-12, PCC 0.99956) | |
| Throughput mode (`Pi07Pipeline16.stream`) | 32.4 ms per inference (30.9/s) | row 0 runs inference N+1 while row 1 denoises N; printed by the 16-chip test |

**Reading it:** the denoise step is a 34-layer chain whatever the chip count, and its ops are kernel-bound at 64 rows, so
moving the expert to its own row gives ~8.9 ms over the 1×8 mesh today. The 16-chip layout pays off for throughput:
`stream()` starts the next inference on row 0 while row 1 denoises (32.5 ms per inference). Row 0 (32.1 ms) is the slower row; see
`post_mortem.md` for the per-op profiles.
