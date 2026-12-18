# CPU reference for Inkling 2 Mini

The fixed Transformers installation predates Inkling2Loop. This module adapts the text path of Hugging Face's [Inkling2Loop model](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py), [checkpoint mapping](https://github.com/huggingface/transformers/blob/main/src/transformers/conversion_mapping.py), [conversion operators](https://github.com/huggingface/transformers/blob/main/src/transformers/core_model_loading.py) and [activations](https://github.com/huggingface/transformers/blob/main/src/transformers/activations.py). The model source used for comparison had SHA-256 `8759faf20778a0936064ac242edd97d6d7f9c41327ed46e32d91c643ee49addb`.

Run from the checkout with the supplied Python environment. Choose a fresh output path for each run. The default input has 32 tokens. The chat includes a reasoning example, Python code and a tool invocation. Long chat inserts prior test results before the same user question.

```bash
source python_env/bin/activate
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
snapshot=../hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c
ref=models.autoports.thinkingmachines_inkling_2_mini.reference
python -m unittest "$ref.test_reference"
python -m "$ref.goldens" "$snapshot" micro --layers
python -m "$ref.goldens" "$snapshot" short --chat --layers
python -m "$ref.goldens" "$snapshot" long --chat --prefill 32768
python -m "$ref.goldens" "$snapshot" long131k --chat --prefill 131072
python -m "$ref.metrics" long candidate_logits.pt --bucket-size 128
```

The CPU processes one causal sequence in FP32, streaming layers and tiling attention over queries. All operations after dequantization, including router and expert activations, use FP32. This measures the effect of any additional quantization in a device path. Expert rows in `w13_weight` alternate gate and up. Stored NVFP4 nibbles run low to high, with a scale per 16 values and an expert factor. The MXFP8 layers use E8M0 scales per 32 input columns. The returned output distribution has 200058 logits.

Each run saves `ids.pt` (complete token sequence), `positions.pt` (zero-based absolute logit rows), `mask.pt` (scored rows), `hidden.pt` (final normalized states), `logits.pt`, and `manifest.json`. Position p predicts token p + 1. For a prefill of length N, the first saved position is N − 1 and the remainder follow the forced decode tokens. The CPU can compute these in a single causal pass. For a device comparison use the served chunked prefill and decode paths. The mask excludes predictions of tool messages. The scorer uses double precision for KL, averaging positions within each bucket.

`--layers` also saves `layer_00.pt` through `layer_47.pt`, indexed by execution order. Each includes the physical layer and pass index, input and output, completed blocks, previous-pass messages if present, projected and normalized Q/K/V, relative states, sinks, context, attention, residuals, router scores, selected experts and weights, expert sum, and both post-convolution activations. `w13`, `activation` and `w2` cover the first eight tokens in router slot order. Each layer file can be read with `torch.load(path, weights_only=True)`.

## CPU validation

Compared the 32-token sequence with the eager text forward functions from the Transformers source above, using its original expert conversion and activation functions. The local check supplied the configuration aliases, causal mask, explicit weight mapping and eager dispatch in place of the unavailable package integration. It loaded full FP32 weights once. All 48 hidden outputs and 6,401,856 logits matched bit-for-bit. The streamed implementation took 87.67 s at eight threads with 4.75 GiB peak RSS.

| Attempt | Estimate (agent h) | Actual (h) | Result |
|---|---:|---:|---|
| CPU reader, model and first short reference | 1.0 | 0.11 | 100% top-1, KL 4.99e−13, but 559 logits exceeded the strict comparison tolerance. The first difference arose in SiTU evaluated on strided columns. |
| Contiguous SiTU inputs and fresh comparison | 0.05 | 0.045 | Exact at every visit and every logit. Five unit tests passed. |

## Teacher-forced runs

These measurements come from the artifact manifests using eight CPU threads. The mask excludes predictions of tool messages. Scored rows include ordinary user and assistant content. Long prompts are followed by the same forced continuation.

| Input | Total tokens | Saved logit rows | Scored | Elapsed seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|
| Chat, layer snapshots | 579 | 579 | 553 | 98.18 | 4.87 |
| 32768-token prefix | 33229 | 462 | 436 | 1210.69 | 14.57 |
| 131072-token prefix | 131533 | 462 | 436 | 10124.98 | 44.44 |

### Very long prompts

Run the same FP32 reference with `--chunk 8192` to process attention residuals, controllers, convolution and projections in slices. The chunk length must be a positive multiple of 256 to preserve query tile boundaries. For a 524288-token prefill use the command below.

```bash
python -m "$ref.goldens" "$snapshot" long512k --chat --prefill 524288 --chunk 8192 --threads 8
```

Each physical-layer visit gets a fresh FP32 K/V cache and fresh convolution history. Queries use the absolute sequence position. Each softmax still includes the complete visible range and sink in a single FP32 operation. The score workspace covers one KV head and its query group. A 524288-token sequence uses 4 GiB of K/V and 1.5 GiB of score workspace in a global layer. The residual blocks, expert weights, routing and FFN intermediates add to this. Experts run once across the sequence so that the GEMM dimensions are unchanged. The chunked path saves final states and logits only.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Chunked 579-token CPU chat, 256-row chunks | 0.20 | 0.17 | KL 6.99e−5 and 100% top-1 with expert batches split by chunk. The largest differences were in the last 67 rows. |
| Full expert batches with chunked attention | 0.20 | 0.14 | KL mean 1.57e−12, p95 5.32e−12 and 100% top-1 against the original chat. Six CPU unit tests passed. |
| 131072-token unchunked teacher-forced reference | 3.0 | 2.81 | Mean NLL 1.86987. Saved the same 462 continuation rows as the 32768-token run. |
