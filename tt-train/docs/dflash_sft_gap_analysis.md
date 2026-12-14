# DFlash supervised training gap analysis

## Scope and baselines

This note compares `tt-train` at tt-metal commit `5285b13d773` with the
`vllm-project/speculators` DFlash training path at commit `ace3e4085557`.

The first implementation target should be a model-agnostic DFlash v1 trainer
with a configurable Qwen3-style draft backbone. DFlash2 and DSpark add
architecture and objective changes that are not needed for a DFlash v1 vertical
slice. Matching Speculators checkpoint files is explicitly out of scope;
Speculators is the behavioral reference for the algorithm and training recipe.

Although the requested workflow is described as supervised fine-tuning, DFlash
does not use the ordinary causal-language-model SFT contract. It trains an
anchored block-diffusion drafter against verifier outputs:

1. Pack tokenized documents and their verifier hidden states into a sequence.
2. Randomly select valid anchor positions.
3. Form one synthetic block per anchor: the anchor token followed by mask
   tokens.
4. Let every block query attend to the verifier prefix before its anchor and
   non-causally to its own synthetic block.
5. Predict all speculative positions in parallel.
6. Optimize against verifier logits or their argmax, with a position-dependent
   weight inside each block.

This distinction matters because the existing `SFTTrainer`'s default
`model(input_ids, mask) -> logits` plus shifted-token cross-entropy is not the
DFlash model or loss contract.

## What tt-train already has

### Reusable without architectural changes

- `SFTTrainer` already owns the core step loop, gradient accumulation,
  callbacks, evaluation cadence, optimizer/scheduler handling, gradient
  clipping, and checkpoint hooks. A `DFlashTrainer` subclass can override
  `_compute_loss` while reusing the rest of the loop.
- `TTMLDataloader` accepts an injected collate function, so the iteration shell
  can be reused with a DFlash-specific batch type.
- Qwen3 building blocks already provide biased or bias-free projections,
  QK-Norm, grouped-query attention, RMSNorm, SwiGLU, and a configurable number
  of decoder layers.
- The differentiable SDPA implementation accepts different query and KV
  sequence lengths through its composite path and supports GQA plus an
  arbitrary mask.
- Autograd-aware concat, split, slice, softmax, and layout conversion already
  exist in `ttml.models.deepseek.autograd_ops`. They should be promoted to a
  model-neutral module instead of reimplemented.
- The ordinary and vocab-parallel cross-entropy losses can supply the hard-label
  CE part of the current Speculators best-practices recipe.
- Qwen3 has Hugging Face weight-loading machinery that can be reused when a
  verifier supplies the drafter's frozen embedding or output projection.

### Existing algorithmic oracle

`models/demos/gpt_oss/reference/dflash.py` is a concise Torch definition of the
DFlash target-feature projection, attention topology, and output-row semantics.
Its architecture-specific checkpoint and YaRN details are not requirements for
the generic trainer. A new tiny, configurable Torch reference should be the
primary parity oracle for training tests.

## Missing pieces

### 1. DFlash data contract

The current `Batch` contains only `input_ids`, shifted `labels`, and
`loss_mask`. DFlash needs a separate batch carrying at least:

- packed `input_ids`;
- concatenated auxiliary verifier hidden states;
- verifier final hidden states or precomputed verifier target IDs/logits;
- `loss_mask`;
- document IDs or document lengths;
- selected anchor positions and validity, unless anchor selection stays in the
  model;
- position IDs or precomputed RoPE rows.

Speculators supports online, offline, and hybrid verifier-hidden-state
generation. The first TT implementation should consume a small TT-owned offline
format containing tokens, loss masks, selected verifier hidden states, and
either verifier final hidden states or target IDs/logits. Live verifier
extraction is an independent integration and should not block model
correctness.

### 2. Anchor selection and attention layout

There is no host utility for DFlash anchor sampling or document-aware block
masks. These need deterministic host tests covering:

- exclusion of the final `block_size` positions;
- prompt/padding masking;
- document-boundary isolation;
- invalid/padded anchors;
- `sample_from_anchor=False`, where block row zero is input-only.

Speculators flattens many synthetic blocks and relies on block-sparse Flex
Attention. Materializing its full `[anchors * block_size, sequence + anchors *
block_size]` mask is not viable on device. A functional TT implementation can
process anchors in configurable chunks, represent anchors as the batch
dimension, reuse each layer's projected verifier context, and run rectangular
composite SDPA with a `[anchor_chunk, 1, block_size, sequence + block_size]`
mask. A later fused/shared-context attention op will be needed for competitive
throughput.

### 3. DFlash model

A new model package is needed rather than modifying causal Qwen3 behavior in
place. It needs:

- frozen verifier token embeddings for `[anchor, mask, ...]` construction;
- `fc: num_target_layers * hidden_size -> hidden_size` and `hidden_norm`;
- draft decoder layers where Q comes from the synthetic block, while K and V
  come from `[projected verifier context, synthetic block]`;
- non-causal attention within each synthetic block and prefix-only attention to
  verifier context;
- final `norm` and a frozen verifier-derived output projection;
- configuration for block size, mask token, target layer IDs, draft vocabulary,
  and `sample_from_anchor`;
- an explicit freeze policy for borrowed verifier weights.

The ordinary `Qwen3Attention` cannot be reused unchanged because it derives Q,
K, and V from one causal hidden-state tensor.

### 4. Arbitrary-position RoPE

The current TTML RoPE API applies one contiguous position range shared across
the batch. DFlash block positions begin at each anchor, so anchor-chunked
training needs per-anchor positions. The implementation needs either:

- an autograd-aware RoPE path accepting supplied cosine/sine rows; or
- a generalized position-ID-aware TTML RoPE op.

The initial implementation can use the existing standard Qwen3 frequency
construction. Additional RoPE variants should be introduced only when a chosen
verifier/drafter family requires them.

### 5. DFlash loss and metrics

Current Speculators defaults for DFlash are five draft layers, block size 16,
hard-label CE, and D-PACE per-position weighting. The TT loss path needs:

- per-position unreduced CE;
- masking without the existing SFT mask-renormalization assumption;
- D-PACE weights (and fixed exponential decay for compatibility);
- normalization by valid speculative positions;
- per-position accuracy and expected accepted length.

KL distillation, TV, JSD, reverse KL, and the compound-loss syntax can follow
after the CE+D-PACE vertical slice. TTML already exposes differentiable
`log_softmax`, so KL does not require a new fundamental primitive.

### 6. Verifier-derived embedding and output weights

Speculators freezes the verifier embedding and LM head. It optionally prunes to
a draft vocabulary with `t2d`/`d2t` mappings. TT training needs explicit,
model-independent ownership rules for these borrowed weights.

The first implementation should require the drafter and verifier to share a
tokenizer and should support either a full vocabulary or a caller-provided draft
vocabulary mapping. Tensor-parallel vocab projection can be added when a chosen
model size requires it; it is not part of the correctness-first vertical slice.

### 7. Native checkpointing

The trainer needs a TT-owned checkpoint contract containing the DFlash config,
trainable draft parameters, borrowed-weight metadata, optimizer/scheduler
state, and dataloader/RNG state. The existing `SFTTrainer` checkpoint hooks and
`ttml.checkpointing` utilities are sufficient foundations.

Importing or exporting Speculators checkpoints is not required. Loading
verifier-owned embedding/output weights from an existing Hugging Face model is
an initialization concern rather than drafter checkpoint interoperability.

### 8. Entry point, configuration, and validation

There is no DFlash model adapter, training config, example, or test. Add a
dedicated entry point instead of adding DFlash conditionals to the generic
causal-LM example.

## Recommended implementation sequence

### Milestone 1: host contract

- Add `DFlashConfig`, `DFlashBatch`, offline dataset/collate code, anchor
  selection, masks, and position construction.
- Add Torch golden tests copied from the algorithmic contract, without device
  execution.

### Milestone 2: tiny single-device vertical slice

- Add full-attention DFlash layers using Qwen3 components.
- Process anchors in small chunks with rectangular composite SDPA.
- Implement hard-label CE plus fixed exponential weighting first, then D-PACE.
- Compare forward values and parameter gradients against a tiny Torch DFlash
  reference.
- Reuse `SFTTrainer` through a `DFlashTrainer` subclass.

### Milestone 3: native end-to-end training

- Add a TT-owned offline feature format and a small extraction/conversion
  utility.
- Save and resume native DFlash checkpoints, including optimizer and dataloader
  state.
- Run a short deterministic loss-decrease smoke test.

### Milestone 4: scale and distribution

- Add data parallelism first.
- Add tensor-parallel Qwen3/DFlash projections and vocab-parallel CE where
  model size requires it.
- Replace anchor-chunk repetition with a shared-context/block-sparse attention
  implementation if profiling shows the expected bottleneck.

Additional verifier families, RoPE variants, online feature generation, and
inference-runtime export should be separate follow-up milestones driven by a
specific model and deployment target.

## First coding slice

Start with Milestone 1 and a tiny version of Milestone 2. Keep the first patch
Python-only if the existing composite SDPA and model-neutralized autograd ops
cover the required shapes. This isolates algorithm correctness before adding a
new C++ attention kernel or distributed execution.
