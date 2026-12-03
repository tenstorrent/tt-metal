# P3: full model, pooling and demo

The complete `perplexity-ai/pplx-embed-v2-context-0.6b` (revision
`6d1fddab0a18478acc0a51edd1e81333fe441095`, HF `PplxContextualModel`) on one Blackhole P150a:
token embedding, image features merged at the image-token rows, 3D MRoPE positions, the 12-layer
text stack (P1) with the vision tower (P2), final norm, chunk-span pooling, the 1024x1024 contextual
projection and int8 tanh quantization, all on device, behind a host wrapper with HF's public API
(`encode`, `encode_queries`, `encode_images`). Eager (no trace); optimization, trace and vLLM are
deferred by the person. This stage is an encoder: the plugin's autoregressive pieces (generator,
decode, KV cache, sampling, AIME teacher forcing) do not apply.

## What runs where

| Piece | File | Host / device |
|---|---|---|
| Input prep | HF `PplxContextualModel.prepare_inputs` / `prepare_images`, run unchanged by `demo/embedding_model.py` `HFInputPrep` (remote code from the checkpoint, no HF weights) | host |
| Padding, positions, pool plan, merge plan, upload | `tt/model.py` `PplxContextualModelTT.prepare` | host (input prep) |
| Vision tower | `tt/vision/` (P2) | device |
| Token embedding + image merge | `tt/model.py` `merge_image_features` (slice + concat of row-major fp32 rows, exact) | device |
| 3D MRoPE cos/sin | `tt/model.py` `half_step_rope` (device gather from bf16 tables, P1 `RotaryEmbedding`) | device |
| Text stack + final norm | `tt/text_model.py` (P1) | device |
| Span pooling, projection, quantization, L2 normalize | `tt/pooling.py` `EmbeddingHead` | device |
| Readback | `PplxContextualModelTT.to_torch`: the final [chunks, 1024] vectors only | host |
| HF API | `demo/embedding_model.py` `TtPplxContextualEmbedder` (same signatures, checks, batching and return shapes as HF) | host |

`forward` output: `[1, B, C_pad, 1024]` fp32 holding int8 values (`round(tanh(x) * 127)` clamped to
[-128, 127]), L2-normalized when `normalize_embeddings=True`. `return_projected=True` (tests only)
also returns the unquantized projected vectors.

### HF semantics reproduced (verified in modeling_pplx_contextual.py and transformers 5.12.1 qwen3_5)

- Query: `[Q] ` token + text; masked mean over every valid token (prefix included), then project.
- Document: `[D] ` + chunks joined by `<|chunk_sep|>`; mean over each chunk's token span (from the
  tokenizer's offsets), then project. Empty chunks give zero vectors (HF: zero sum / clamp_min(1)).
- Image: `[D] ` + vision_start + image_pad x N + vision_end per image, separators between row
  bands, positions from `ImageEncodingConfig.prepare` (passed as `position_ids`, so HF does not
  call `get_rope_index`); project every token first, then the band span mean (no second
  projection). Up to 8 bands, capped at the merged row count.
- Text-only positions: HF passes no `position_ids`, so `Qwen3_5TextModel` uses arange on all axes.
- Right padding everywhere; padded rows are masked as attention keys and in the GDN (P1).

### Two design points

1. Positions are not all integers. The separator between two bands sits at the midpoint of the
   adjacent rows (`row + 0.5`) and the horizontal centre of the image (can be `x.5`); measured on
   the README images: 13 half-integer positions in a 2-image batch. HF computes
   `cos(position * inv_freq)` in fp32. The P1 RoPE gathers integer rows of a table, so the full
   model builds the table at half-step resolution (row r = position r / 2, `POSITION_STEPS = 2`,
   2 x 262144 rows, 2 x 64 MiB bf16) and gathers row `2 * position`. Integer positions give
   bit-identical values to the P1 table. `test_half_step_rope_matches_hf` checks the device cos/sin
   at a page's real positions against HF's rotary module (max |diff| < 4e-3, bf16 tables).
   The text stack's own table is built with 32 rows and unused.
2. Image merge. HF `masked_scatter` gives the k-th image token (row-major) the k-th merged vision
   token. `plan_image_merge` turns that into contiguous pieces (text rows from the embedding, image
   rows from the tower output) and the device copies them with slice + concat, so the fp32 vision
   features enter the stack unrounded. `test_image_merge_plan_matches_masked_scatter` checks the
   plan against `masked_scatter` on a real 2-image batch.

### Precision of the head (measured, `$PPLX_RUN/p3/probe_ops.py`)

- `ttnn.tanh` fp32: max abs error 1.2e-7; `ttnn.round(decimals=0)` rounds half to even like
  `torch.round` (0 mismatches incl. 0.5, 1.5, 2.5, -0.5, 126.5, -127.5); quantize chain exact on
  random inputs (65536 values).
- Span sums by matmul (0/1 bf16 mask, fp32 accumulation): fp32 hidden directly 8.3e-4 relative
  error (the matmul truncates fp32 operands to ~10 bits); hidden in 2 bf16 parts 5.9e-5; 3 parts
  5.9e-5. Two parts are used (`POOL_PARTS`), then x 1/len in fp32.
- Projection: weight and input in 3 bf16 parts, 6 leading products (`PROJ_PARTS`).
- L2 normalize: squared norm summed as hi + lo parts (exact for int8 squares), sqrt, divide.

## Accuracy (measured 2026-12-02, real weights, TT vs HF fp32 CPU)

Metrics over every returned vector: min cosine of the projected float vectors (`_pool` output),
min cosine of the int8 vectors, fraction of int8 values exactly equal, max abs int8 difference.
Bar: both cosines >= 0.99. TT s = device forward time of the call (first call of a shape includes
program compile), HF s = HF CPU fp32 wall time of the same encode call. The page_800x1100 image is
rendered from frozen text (`reference/page_800x1100.txt`: the words this folder's README put on the
page at P3), so README edits no longer change the image, its HF cache keys or these numbers. The
table holds the P3 final run (`$PPLX_RUN/p3/logs/suite_final.log`), whose page image is
pixel-identical to the frozen one (fingerprint 9959c646c285).

| Case | vectors | min cos float | min cos int8 | int8 exact | max diff | ranking | TT s | HF s |
|---|---|---|---|---|---|---|---|---|
| README contextual docs (3 + 2 chunks) | 5 | 0.999991 | 0.999952 | 0.8854 | 1 | identical | 5.01 | 3.37 |
| README query | 1 | 0.999993 | 0.999963 | 0.7969 | 1 | - | 0.30 | 0.27 |
| README non-contextual (5 singletons) | 5 | 0.999990 | 0.999941 | 0.8598 | 1 | identical | 10.86 | 3.87 |
| padded batch 2 (1139 / 92 tokens, 5 + 2 chunks) | 7 | 0.999980 | 0.999918 | 0.8198 | 1 | - | 16.91 | 5.66 |
| image min_pixels (4 bands) | 4 | 0.999984 | 0.999904 | 0.8420 | 1 | - | 0.39 | 4.61 |
| image page 800x1100 (8 bands) | 8 | 0.999981 | 0.999928 | 0.8298 | 1 | - | 0.95 | 5.00 |
| image max_pixels (1734 tokens, 8 bands) | 8 | 0.999969 | 0.999878 | 0.8458 | 1 | - | 3.27 | 10.57 |
| 2-image batch (8 + 2 bands) | 10 | 0.999970 | 0.999848 | 0.8287 | 2 | - | 15.51 | 2.54 |
| cross-modal: 5 images (30 bands) | 30 | 0.999946 | 0.999837 | 0.8287 | 2 | page: identical | 26.72 | 2.48 |
| cross-modal: 5 queries | 5 | 0.999983 | 0.999945 | 0.7588 | 1 | top band: identical | 0.07 | 0.68 |
| document 8192 (8178 tok, 14 chunks) | 14 | 0.999932 | 0.999841 | 0.7526 | 2 | - | 3.72 | 10.57 |
| document 32768 (32754 tok, 52 chunks) | 52 | 0.999234 | 0.998674 | 0.6101 | 4 | - | 11.07 | 67.48 |
| document 131072 (131058 tok, 200 chunks) | 200 | 0.997928 | 0.997893 | 0.4894 | 9 | - | 121.63 | 947.75 |
| document 262144 (262130 tok, 404 chunks) | 404 | 0.992868 | 0.992716 | 0.4798 | 16 | - | 459.12 | 2528.17 |

Worst chunk per long document: 8192 chunk 8 (tokens [5647, 5695), 48 tokens); 32768 chunk 2
([721, 753), 32); 131072 chunk 186 ([120461, 120485), 24); 262144 chunk 354 ([230445, 230469), 24).
No chunk is below 0.99 at any length. The worst chunks are always short ones (24-48 tokens), and the
minimum falls with length (0.99993, 0.99923, 0.99793, 0.99287), the same trend as P1b's windowed
cosine of the text stack (inferred: the GDN kernel's position-growing error, P1b). HF times for the
long documents were measured while device jobs ran on the same host (CPU contention); HF max RSS at
262144: 32.8 GB.

Re-check after rebasing onto main 97dc437ab8 (measured 2026-12-02, `$PPLX_RUN/p3r/logs/model_long.log`):
min cos float / int8 = 0.999911 / 0.999846 (8192), 0.999384 / 0.998860 (32768), 0.996674 / 0.996000
(131072, worst chunk [23530, 23570)), 0.995910 / 0.995721 (262144, worst chunk [149267, 149283)).
The long documents are cut from a corpus that includes this repo's `tech_reports/*.md`
(`reference/hf_reference._corpus_text`); main changed some of those files, so the 262144 document
text differs from the one in the table above (its HF reference was regenerated; inferred from the
cache miss and the changed files), while 8192-131072 reused the cached references.

README scores (normalized int8, query "What drives scientific breakthroughs?"):
contextual TT [0.4681, 0.5234, 0.5567, 0.3512, 0.3832] vs HF [0.4677, 0.5230, 0.5563, 0.3507, 0.3829];
non-contextual TT [0.4123, 0.4831, 0.5573, 0.3571, 0.4669] vs HF [0.4118, 0.4822, 0.5558, 0.3562, 0.4671];
rankings identical ([2, 1, 0, 4, 3] and [2, 1, 4, 0, 3]).

Cross-modal (queries vs the 30 bands of dog_512, cat_640x480, ocr_248x76, min_pixels,
page_800x1100): page ranking (max band score, HF's documented page retrieval) identical for all 5
queries, top band identical for all 5. The complete 30-band order is not identical: 11 of 2175 band
pairs are ordered differently, every one with an HF score gap <= 0.00102, while |TT - HF| scores
reach 0.00221 (int8) and 0.00113 for the unquantized projected vectors (7 discordant pairs there).
(Final run, `suite_final.log`; an earlier run before the README edit, which re-renders the test
page, gave 13 and 6.)
These are near-ties between neighbouring bands of the same image within the model's residual error
(per-band cosine >= 0.99994). On main 97dc437ab8 (frozen page, same image): 8 of 2175 pairs
discordant, max HF gap 0.00102, max |TT - HF| 0.00169 int8 / 0.00149 projected float (6 discordant).

Cross-modal acceptance criterion (`test_model_cross_modal`), per query, on the normalized int8
vectors:
1. page ranking (max band score per page) identical to HF;
2. top band identical to HF;
3. every discordant band pair (TT orders the two bands differently from HF) has an HF score gap
   <= `BAND_TIE_GAP` = 0.005 (absolute cosine), about 2x the measured TT-HF band score error
   (0.0022 old base, 0.0017 current main).

The test logs the discordant pair count, the largest HF gap among them and the max |TT - HF| score
(int8 and projected float). A full 30-band order equal to HF's is not required: a pair whose HF
scores differ by less than the TT-HF score error is a tie at the model's precision, so its order
is noise. The unquantized projected float vectors also swap such pairs (6-7 of 2175), so the swaps
are not only int8 rounding, and identical order would need bit-identical vectors. Retrieval output
(the page ranking and the best band) is gated exactly. A pair swapped with an HF gap above 0.005
would be a real ranking error and fails the test (planted check: with the tolerance set to 0.0005,
below the measured 0.00102, the test fails; at 0.005 it passes; `$PPLX_RUN/p3r/logs/planted_0p0005.log`
and `restored_0p005.log`).

The long documents cycle chunk sizes 16, 700, 32, 1500, 64, 300, 24, 3000, 48, 120, 2000, 40 tokens
(short chunks every other chunk over the whole length); the worst chunk is logged per length.

## Other checks (measured)

- Fallback audit (`test_model_fallback_audit`): `PplxContextualModelTT.forward` incl. vision tower,
  merge, stack, pooling, projection, quantization and normalization: 0 torch calls, 0 host
  conversions, for a padded 2-document batch and a 2-image batch.
- Determinism (`test_model_determinism`): README documents and page_800x1100 twice in one process,
  int8 and projected vectors bit-identical.
- Watcher (`TT_METAL_WATCHER=10`, `$PPLX_RUN/p3/watcher_e2e.py`, log `$PPLX_RUN/p3/logs/watcher_p3.log`,
  watcher log under `tt-cache/pplx_embed_v2_context/watcher_p3`): README documents + query, padded
  batch 2, 2-image batch, normalized output; min cos float 0.999974-0.999992; `watcher.log` 2245
  lines, 0 matching `error|assert|exception|hang|stuck`. Run with `gdn_chunk=32`: the default chunk-64
  GDN kernels exceed the kernel config buffer once watcher-instrumented (P1b, unchanged).
- DRAM: peak allocated DRAM sampled at every deallocation (lower bound, weights included)
  5.41 / 6.07 / 8.14 / 10.99 GiB at 8192 / 32768 / 131072 / 262144 (text-only model, 31.83 GiB
  allocatable), so DRAM does not limit the 262144 context.

## Limits

- 262144 passes the 0.99 bar (min 0.992868 float, 0.992716 int8 over 404 chunks). P1b recorded
  (person waived, 2026-12-02) that the text stack's worst 64-token window cosine at 262144 is 0.987
  (tokens 246912-246975 of a different input), kernel-limited by
  `ttnn.transformer.chunk_gated_delta_rule`; the e2e document has short chunks around that region
  (cycle of 16-64 token chunks every other chunk) and none of them fell below 0.99. Margin at 262144
  is small (0.0029); other documents of that length may land closer to the bar (not measured).
- The int8 values are not bit-identical to HF (61-89% exact, max diff 1-4); cosine and retrieval
  order agree as above.
- Images: still images only (`t == 1`, the model's image path asserts it), up to max_pixels
  1800000 (7040 patches per image, P2).
- Batch: tested up to 5 texts per forward and 2 images per forward; batches beyond that run the same
  code path (HF default batch_size 32 for text, 1 for images).
- Eager only; TT times above include first-call compile. No trace, no perf work (deferred).

## Stage check (06-full-model.check.sh)

`MODEL_DIR=models/demos/pplx_embed_v2_context HF_MODEL=perplexity-ai/pplx-embed-v2-context-0.6b bash
$TT_MODEL_BRINGUP_ROOT/prompts/model_bringup_multigoal/06-full-model.check.sh` exits 2 at its first
script; the three scripts run one by one:

| Script | Exit | Result |
|---|---|---|
| `check_degenerate_output.py --scope autoregressive --missing-artifacts critical` | 2 | `[CRITICAL] missing_artifacts=0.0 ... No generation artifacts found (scope=autoregressive)`. Does not apply: the model is an encoder and generates no text; no `autoregressive_meta.json` was fabricated. |
| `check_context_contract.py --stage full-model --require-contract` | 0 | `Context contract OK ... target=262144, supported=262144 (full HF context).` |
| `check_serving_contract.py --require-contract` | 2 | `Missing serving contract: .../doc/full_model/serving_contract.json`. vLLM integration is deferred by the person; no serving contract was written. |

## How to run

```bash
source <env>   # tt-metal python_env, TT_METAL_HOME, PYTHONPATH
pytest models/demos/pplx_embed_v2_context/tests/pcc/test_model.py models/demos/pplx_embed_v2_context/tests/pcc/test_model_long.py
PPLX_LONG_CONTEXT=1 pytest models/demos/pplx_embed_v2_context/tests/pcc/test_model_long.py   # + 32768, 131072, 262144
python models/demos/pplx_embed_v2_context/demo/demo.py --hf
```

HF references are cached under `PPLX_REF_CACHE_DIR` (default `<checkout>/../tt-cache/pplx_embed_v2_context/reference`);
precompute the long ones with
`python -m models.demos.pplx_embed_v2_context.reference.hf_e2e_reference 8192 32768 131072 262144`.
