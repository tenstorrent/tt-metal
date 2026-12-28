# Handover: GLM-5.3 prefill on Wormhole

For the agent on `UF-MN-B2-GWH01` (172.16.1.121). Written 2026-12-24 on `UF-MN-B1-GWH01` (172.16.1.117).
Paths are relative to `/home/smanoj/metal_1` unless they start with `/` or `~`.

## 1. The task and where it stands

**Goal:** a proper prefill for GLM-5.3 on Wormhole Galaxies that fills the KV and index-key caches of the existing
decode in `models/experimental/glm53/tt/decode/`. Today decode replays the prompt through its own step, at about
30 tok/s.

**Approach:** the DeepSeek V4.1 scheme. A prompt chunk of 5120 tokens is split over all 32 chips of a Galaxy, whole
experts are spread over all 32 chips, there is no pipeline inside a Galaxy, and the caches are handed to a separate
decode. The code to port already exists: `models/demos/deepseek_v3_d_p` runs this scheme for GLM-5.3, on Blackhole
only. Do not write a second model.

**Status: planning only.** No prefill code has been written, and no build, test or device program has been run for
this work, apart from one small CPU check (section 5, item 1). Everything below comes from reading code and from
arithmetic, unless it says "measured".

**Read next:** `models/experimental/glm53/PREFILL_PLAN.md`: layout, per-op blockers, phases with done-when criteria,
risks. This document does not repeat it. If it is missing on your host, see section 3.

## 2. Before you touch anything

**The user's decode server is running on both hosts and uses all 64 chips.** When last checked, your host ran rank 1
(layers 22-61) and `UF-MN-B1-GWH01` ran rank 0 (layers 0-21, 62-77, MTP 78). It was started from `/home/smanoj/metal_1`
on each host. Check whether it is still up:

```bash
pgrep -af "tt-run-rank|glm53.demo.server"
```

While it runs:

- Do not open a device, run a device test or reset the chips. Stopping the server is the user's decision.
- Do not edit, rebuild, pull or switch branches in your `/home/smanoj/metal_1`. The server runs from that tree, and
  tt-metal compiles kernels from its source files at run time.

**Your `metal_1` looks dirty, but it is a synced copy.** Its `HEAD` is `7f83dcb930f`, with 102 modified or untracked
entries. By checksum, all 120 files that differ between `7f83dcb930f` and `bf377af4108` (the first host's `HEAD`)
match `bf377af4108`, and nothing else is modified. Leave it as it is all the same: a reset would put old code under
the running server. It also has at least two git stashes that are the user's; do not drop them.

**Work in your own worktree,** with its own build. Suggested, not yet tried:

```bash
cd /home/smanoj/metal_1 && git worktree add -b smanoj/glm53_wh_prefill /home/smanoj/metal_1_prefill origin/smanoj/glm_5.3_flash
```

- The branch name is only a suggestion. The new tree still needs submodules, a build and a Python environment.
- This starts from `7794fa38a4b`. The four newer commits, up to `bf377af4108`, are not pushed. They change decode
  attention and add the ring fabric option; prefill does not need them to start.
- Host-only work does not need a build of its own unless it imports `ttnn`.
- Do not push, or commit to `smanoj/glm_5.3_flash`, unless the user asks.

## 3. What is on your host

| Item | State when checked |
|---|---|
| Checkpoint | All 141 shards, `~/.cache/huggingface/hub/models--zai-org--GLM-5.3` |
| Decode weight cache | `~/.cache/ttnn/models/glm53_pp`, 664 GB, in use by the server. Prefill needs a different layout, so give it its own directory |
| Free resources | 1.9 TB disk; about 416 GB of 566 GB RAM; 64 CPUs, shared with the server |
| DeepSeek reference code | `/home/smanoj/metal_2`, branch `smanoj/ds_v4_flash`, `d6d31851dea`, the same commit as the first host. No build or `python_env` there |
| Python | `python_env`: torch 2.11.0, transformers 5.12.1 |
| `/mnt/weka` (golden traces the shared prefill tests use) | Not mounted on either host |
| ssh to the first host | Failed with "Host key verification failed"; the first host can ssh to you |

Three documents are untracked files on the first host, so git will not bring them:

- `models/experimental/glm53/PREFILL_PLAN.md`
- `models/experimental/glm53/PREFILL_HANDOVER.md` (this file)
- `/home/smanoj/metal_2/models/experimental/deepseek_v41_flash/PREFILL_D_P_PARALLELISM.md`, the description of the
  DeepSeek scheme that the plan follows. Useful background, not required to start.

## 4. Model facts you will need

- 78 layers plus MTP layer 78. Hidden size 6144. Layers 0-2 are dense; the rest have 256 experts, 8 per token.
- Attention is MLA with DeepSeek sparse attention (DSA) on every layer: 64 heads over the top 2048 cached tokens.
- 21 of the 78 layers run their own indexer ("full"): 0, 1, 2, then every fourth from 6 to 74. The other 57 ("shared")
  reuse the picks of the previous full layer. Layer 78 has its own indexer.
- A KV row is 576 wide (512 latent, 64 RoPE). An index key is 128 wide.
- Every layer owns a KV cache, so prefill must run all of them. DeepSeek V4.1 prefills only layers 0-20.
- Wormhole, against the Blackhole the code targets: 8x9 worker cores a chip, 12.88 GB of DRAM a chip, no fp8 format,
  and a fabric packet limit of about 7.6 KB, less than one 12,288 B token row.

## 5. Traps already found

Most of these fail quietly: shapes match and the numbers are wrong.

1. **Do not use HF transformers as the indexer reference.** The checkpoint sets `indexer_rope_interleave: true`, and
   both decode and the shared prefill use interleaved RoPE. Transformers 5.12.1 ignores the flag and applies
   half-split RoPE in `GlmMoeDsaIndexer`. Measured on the CPU with layer 0's real weights and real text, the two
   conventions' top-2048 picks overlap 98.8% at 2080 tokens, 87% at 3001 and 85% at 4096. I take the checkpoint flag
   as right; that has not been proven independently.
   The decode test against HF (`tests/decode/test_attention.py`) does not settle it: at 2080 tokens any two
   selections of 2048 overlap by at least 98.4%, and its bar is 98%. Test top-k at 4096 tokens or more.
2. **A CPU reference already exists:** `glm_decoder_layer_reference` in
   `models/demos/deepseek_v3_d_p/reference/glm_5_3/block.py`, on top of `SparseMLAReference` in
   `reference/cpu_deepseek_v32/reference.py`. It exposes `kvpe_cache`, `index_cache` and `indexer_topk`.
3. **Shared layers have no indexer weights in the checkpoint,** and `SparseMLAReference` raises `KeyError` without
   them. Pass the previous full layer's indexer weights to satisfy it, and its picks through `indexer_topk`.
4. **Index keys are in different bases.** The shared prefill stores them Hadamard-rotated; decode in `glm53/tt` does
   not. Convert with `rotate_index_keys` (`tt/mla/indexer.py:97`, its own inverse). Do not set
   `index_hadamard = False` instead: `indexer.py` supports that only for indexers without RoPE.
5. **RoPE column order.** Decode's caches hold each interleaved pair rotated in place (docstring of
   `tt/decode/attention.py`). HF returns the same values de-interleaved. Check the 64 RoPE columns of a KV row, and
   the first 64 of an index key, before comparing or handing over.
6. **MoE dispatch silently drops tokens past its buffer capacity** (`tt/moe/tt_dispatch.py:87` in
   `deepseek_v3_d_p`). Hot experts take far more than the average of 160 tokens a chunk, so tests must check for it.
7. **`moe_block` and `dispatch_fabric2d` assume Blackhole:** the first is hand-placed for a 10-row grid, the second
   hard-codes 8 DRAM channels. Use `TtMoe` with the older `dispatch` / `combine`.

## 6. What to do first

Neither item needs a decision from the user, and most of the work needs no device.

**A. Reference generator** (plan, phase 0). Write `models/experimental/glm53/tools/make_prefill_reference.py`: run
layers 0-6 on a real 5120-token prompt with the reference from section 5, and save each layer's input, output, KV
rows, index keys and picks. Layers 0-6 cover dense, MoE, full and shared layers.
`glm53/reference/checkpoint.py` loads and dequantizes the weights (`default_snapshot_dir`, `load_layer_raw`).
- Start with a few hundred tokens: the CPU cost at 5120 has not been measured, and the server shares the CPUs. Prompts
  up to 2048 tokens select every cached token, so only clearly longer ones test the top-k.
- *Done when* the files load, and an independent check of the layer 2 picks agrees (for example, top-k recomputed from
  `indexer_logits`).

**B. Wormhole top-2048 select** (plan, section 3 and phase 1.2). This is the largest unknown: `topk_large_indices` is
gated to Blackhole, and so are the low-level kernels under it. The plan proposes a two-pass histogram select on the
RISC-V cores, with whole queries per core.
- Read `ttnn/cpp/ttnn/operations/experimental/topk_large_indices/` for the output order and sentinels to match, and
  `ttnn/cpp/ttnn/operations/experimental/deepseek/fused_lightning_select_kv/` for a radix select that already works
  on Wormhole.
- The code can be written now. Building it needs your worktree, and running it needs a free chip.
- *Done when* the picks equal a host top-k on the same scores (ties aside) for 160 queries at 32k and 128k keys, and
  the time is measured. The plan's estimate is 0.7 ms at 32k.

**C. Next, once a Galaxy is free:** dispatch / combine at 6144 hidden (phase 2.1), then `indexer_score` and
`sparse_sdpa` on one chip (phases 1.1 and 1.3).

## 7. Decisions that are the user's

1. **Hardware.** The experts are about 408 GB in bf4 and a Galaxy has 412 GB of DRAM, so prefill needs two Galaxies of
   its own besides the two decode uses. The user has not yet said whether two more are available. Without them it can
   be developed with decode stopped, but not served beside it.
2. **Target context.** The plan assumes 32k first, then 128k. Decode defaults to 4096 (`GLM53_MAX_SEQ`).
3. **When the decode server may be stopped** for device tests.

## 8. Numbers, and how far to trust them

| Number | Kind |
|---|---|
| Blackhole GLM-5.3 prefill: 0.229-0.243 s per 5120-token chunk, 78 layers, one Galaxy | Recorded CI baseline |
| `fused_experts_prefill` on Wormhole, TP4: 58.9 ms a layer at 2048 tokens | Measured earlier, recorded in the repo |
| Prompt replay today: about 30 tok/s | From the server's documentation |
| KV hand-off: about 97 KB a token in bf16 | Arithmetic |
| Wormhole target 0.4 s a chunk a Galaxy, perhaps 0.28 s reachable | Estimate |
| DRAM 9.0 / 10.1 GB a chip for the two ranks | Estimate |

## 9. Where things are

| What | Path |
|---|---|
| Shared prefill (GLM, Kimi, DeepSeek) | `models/demos/deepseek_v3_d_p` |
| Its GLM-5.3 adapter and config | `tt/runners/adapters/glm_5_3.py`, `reference/glm_5_3_config.py` in that folder |
| Adapter registry | `models/demos/common/prefill/adapter.py:405` |
| Attention, indexer, KV dispatch | `tt/mla/{mla,indexer,sparse_kv_dispatch}.py` in that folder |
| Sparse attention tests | `tests/sparse_mla/` and `tests/test_prefill_block.py` in that folder |
| Blackhole gates to lift | `ttnn/cpp/ttnn/operations/transformer/sdpa/device/sparse_sdpa_device_operation.cpp:113`, `ttnn/cpp/ttnn/operations/experimental/indexer_score/device/indexer_score_device_operation.cpp:495`, `ttnn/cpp/ttnn/operations/experimental/topk_large_indices/device/topk_large_indices_device_operation.cpp:31` |
| Op tests (skipped off Blackhole) | `tests/ttnn/nightly/unit_tests/operations/experimental/test_topk_large_indices.py`, `.../experimental/indexer_score/`, `.../sdpa/test_sparse_sdpa.py` |
| Decode caches to fill | `kv_cache` and `IndexerState.key_cache` in `models/experimental/glm53/tt/decode/attention.py` |
| Host code that fills those caches, in decode's conventions | `fill_attention_caches` in `models/experimental/glm53/tests/helpers.py` |
| Decode launcher | `models/experimental/glm53/demo/run_multihost_decode.sh` (run on the first host) |
| DeepSeek hand-off code | `/home/smanoj/metal_2/models/experimental/deepseek_v41_flash/tt/prefill/d_p_{wire,push,bridge}.py` and `demo/prefill_server.py` |
| DeepSeek fabric push op (not in `metal_1`) | `/home/smanoj/metal_2/ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/kv_fabric_push` |
