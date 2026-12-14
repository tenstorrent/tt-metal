# AutoDebug: GQA KV-cache decode selects a square-only SDPA backend

## Headline finding

Audit finding #7 is valid on current `main` (`c3bc5740042c7d0101408dc88c82ebacdb45ff65`, 2026-09-08) for the stock C++ and Python Llama KV-cache paths.

The cache and mask first become rectangular for the decode step whose total token count is 33: the padded query remains 32 tokens, while the visible K/V cache and mask width grow from 32 to 64. That state is intentional and contains the current token. The earliest inconsistent calculation is the backend choice in `tt-train/sources/ttml/ops/scaled_dot_product_attention.cpp:241-265`: the public operation first accepts separate query and KV sequence lengths, but then unconditionally dispatches to `metal::sdpa_fw`, whose validator requires equal query, key, and value sequence lengths and a square `(1, 1, S, S)` mask.

This is therefore a dispatch/contract bug, not malformed cache slicing. The immediate failure is a deterministic host-side validation fatal before device work is enqueued. Removing the fused validator is unsafe: the program factory and kernels use a single query-derived tile count for Q, K, V, mask, group strides, and work partitioning, so a rectangular invocation would silently read the wrong extent and, for later KV groups, the wrong data.

Main has only partial, caller-local workarounds. Qwen3 and the GRPO Llama overrides select the composite implementation when `S_q != S_kv`; the stock C++ and Python Llama implementations still call the public, always-fused wrapper. Relevant files on this checkout are byte-identical to `origin/main`, so the general bug is not already fixed.

Although the observed caller is grouped-query attention, the fatal condition is not intrinsically GQA-specific. Any caller with a rectangular query/KV sequence shape reaches the same contradiction.

## Direct observations

### Live caller chains

The stock C++ generation path is:

1. `tt-train/sources/examples/nano_gpt/llama_inference.cpp:126-149` performs one-token incremental decode and passes the current processed-token count.
2. `tt-train/sources/ttml/models/llama.cpp:227-236` forwards the cache position and mask through the model.
3. `tt-train/sources/ttml/modules/llama_block.cpp:80-89` invokes grouped-query attention.
4. `tt-train/sources/ttml/modules/grouped_query_attention.cpp:83-104` updates K/V cache entries, slices both caches to the mask width, and unconditionally calls `ops::scaled_dot_product_attention`.
5. `tt-train/sources/ttml/ops/scaled_dot_product_attention.cpp:241-265` unconditionally invokes `metal::sdpa_fw`.

The stock Python generation path is parallel rather than independent:

1. `tt-train/sources/ttml/common/generate.py:113-134` performs one-token decode.
2. `tt-train/sources/ttml/models/llama/__init__.py:247-299` and `transformer.py:197-208` pass the cache position and mask.
3. `tt-train/sources/ttml/models/llama/gqattn.py:131-172` updates/slices the cache and calls the same nanobind-exposed C++ public operation.
4. The attention bindings are registered in `tt-train/sources/ttml/ops/nb_ops.cpp:350-382`.

Thus these are two live front ends to the same contradictory public backend choice.

### The first failing shape is total token 33

Both generation helpers construct an attention mask with logical shape

```text
[1, 1, round_up_32(query_len), round_up_32(prompt_len + query_len)]
```

at `llama_inference.cpp:30-48` and `common/generate.py:11-41`. A single decode token is likewise padded to a query extent of 32 at `llama_inference.cpp:69-82` and `common/generate.py:44-69`. Cache writes use only `new_tokens`, not all 32 padded query positions (`tt-train/sources/ttml/models/common/transformer_common.cpp:120-172`), and cache reads are sliced to the mask width (`transformer_common.cpp:175-200`). The unused padded query rows and future key columns are masked.

For a representative `B=1`, `H_q=4`, `H_kv=2`, `D=32` decode:

| Total visible tokens | Q | K and V | Mask | Current fused result |
| --- | --- | --- | --- | --- |
| 1 through 32 | `[1,4,32,32]` | `[1,2,32,32]` | `[1,1,32,32]` | admitted |
| 33 through 64 | `[1,4,32,32]` | `[1,2,64,32]` | `[1,1,32,64]` | rejected: sequence lengths differ |
| 65 through 96 | `[1,4,32,32]` | `[1,2,96,32]` | `[1,1,32,96]` | rejected likewise |

The transition is sudden at 33 because only the visible KV/mask extent crosses a tile boundary; the one-token query remains padded to 32. Prefill can exceed 32 without triggering this particular problem because its query and KV extents remain square.

The 33rd key must not be truncated to preserve squareness: it is the just-written current token and belongs in causal self-attention. The rectangular state is the intended representation.

### The public contract and selected backend disagree

`validate_qkv_shapes` in `scaled_dot_product_attention.cpp:91-135` independently extracts `S_q` and `S_kv`. It requires compatible batches, head dimensions, K/V shapes, and GQA divisibility, but intentionally does **not** require `S_q == S_kv`. The composite forward path at `scaled_dot_product_attention.cpp:140-186` implements that contract: the first grouped matmul creates `[B, H_q, S_q, S_kv]`, and the second produces `[B, H_q, S_q, D_v]`. Its backward path at `:189-229` likewise retains the separate extents.

The public forward wrapper at `:241-265` nevertheless always constructs a fused `sdpa_fw` call. No intervening canonicalization changes the shapes. `tt-train/sources/ttml/metal/ops/sdpa_fw/sdpa_fw.cpp:11-26` directly launches the fused device operation.

The actual fused contract in `tt-train/sources/ttml/metal/ops/sdpa_fw/device/sdpa_fw_device_operation.cpp` is narrower:

- `:22-62`: allocated device tensors, rank 4, TILE layout, BF16, interleaved memory.
- `:64-83`: tile-aligned logical sequence dimensions; Q and K head dimensions are tile-aligned.
- `:85-116`: positive head counts, `H_q % H_k == 0`, matching batches, `S_q == S_k == S_v`, `D_q == D_k`, and matching K/V head counts and sequence lengths. The first rectangular fatal is at `:102-109`.
- `:118-146`: an arbitrary mask must itself be allocated device TILE BF16 interleaved data and have exact logical shape `(1, 1, S, S)`.
- `:148-157`: arbitrary masking requires a mask, while `None`/`Causal` modes forbid one.
- `:184-191`: dropout must be exactly zero.

The generated output is `[B, H_q, S, D_v]` (`:214-245`), again expressing a single sequence extent.

### The fused validator protects real kernel assumptions

The fused program factory derives only one sequence tile count, `St`, from Q in `sdpa_fw_program_factory.cpp:272-287`. That one count drives chunking and worker allocation at `:284-294` and `:374-377`, and is passed to all reader, writer, and compute kernels at `:544-568` and `:594-635`.

The reader uses that same extent for Q row/head/batch indexing, K/V group strides, K/V tile counts, and mask row strides (`kernels/dataflow/sdpa_fw_reader_kernel.cpp:120-168`). The compute kernel uses it both for the Q row and the total K/V iteration count (`kernels/compute/sdpa_fw_compute_kernel.cpp:77-100`). The writer uses it for output/intermediate indexing (`kernels/dataflow/sdpa_fw_writer_kernel.cpp:110-133`). The program factory also requires DRAM buffers for the involved tensors at `sdpa_fw_program_factory.cpp:471-509`.

Instantiate the first failing case: Q has one sequence tile while K/V have two. If the equality check were merely deleted, `St` would still be 1. The program would process only the first KV tile. Worse, the computed next-group K/V stride would be one sequence tile although the physical group occupies two, so the second KV group would address the first group's second sequence tile. The mask row stride would also be one tile rather than two. Weakening validation converts the clean abort into truncation and wrong-group reads.

True fused decode support therefore requires separate query and KV extents throughout host setup and kernels, plus a query-position offset for implicit rectangular causal masking. It is not a validator-only change.

## Main status and historical divergence

Current main contains evidence of the intended controlled contrast:

- `tt-train/sources/ttml/ttml/models/qwen3/attention.py:120-128` uses fused attention only when query and key sequence lengths match and otherwise calls `scaled_dot_product_attention_composite`.
- `tt-train/sources/examples/qwen3/model_qwen3_distributed.py:285-292` uses the same condition.
- `tt-train/sources/examples/grpo/utils/llama_overrides.py:59-73` and `grpo_remote_rollout/utils/llama_overrides.py:64-78` call the composite implementation directly for Llama KV-cache attention.
- `tt-train/sources/ttml/modules/grouped_query_attention.cpp:89-104` and `tt-train/sources/ttml/ttml/models/llama/gqattn.py:153-172` do not have this dispatch.

History identifies the API change as the earliest source-level divergence:

- Commit `6944d3ec45e` (2026-01-09) added the C++ KV-cache path when the public scaled-dot-product-attention symbol still used the composite implementation.
- Commit `14db4942dc0` added the corresponding Python Llama cache path under the same effective contract.
- Commit `b970d9d2701` (2026-03-04) changed the public default to the fused implementation without updating these rectangular callers or adding shape-aware dispatch.

The cache becomes rectangular only later at runtime, but it was valid under the original public implementation. This history reinforces that cache construction is not the earliest ownership boundary to repair.

## Smallest robust fix

Put shape-aware backend selection in the public `ttml::ops::scaled_dot_product_attention` operation. This is the smallest ownership boundary that repairs both stock Llama callers and future public callers without duplicating policy.

For the reported path, the necessary rule is:

```text
explicit mask and S_q != S_kv  -> composite implementation
square fused-compatible input  -> fused implementation
```

A robust implementation should derive the choice from the complete effective contract rather than only sequence equality:

1. Use fused only for its supported square geometry and, when present, its exact `(1, 1, S, S)` mask contract.
2. Send rectangular explicit masks, and valid composite broadcast masks outside the fused mask shape, to composite attention after explicit broadcast-shape validation.
3. Reject rectangular calls with no mask. Fused no-mask mode is causal, but the current composite path applies no causal masking when a mask is absent; silently falling back would change semantics. Supporting this case requires constructing an offset-aware causal mask or extending the implementation contract.
4. Reject nonzero dropout before a fallback. Fused currently rejects dropout and composite has no dropout parameter, so a fallback must not silently omit it.
5. Retain the fused validator as the final lower-level invariant check.

Changing both Llama callers to copy Qwen3's conditional is textually smaller but less robust: it duplicates dispatch policy, leaves the public contract internally contradictory, and permits the next rectangular caller to fail identically. Expanding the fused kernel is substantially larger and unnecessary for correctness; it can be a later performance project after measurements.

## Discriminating regressions

### Host-only dispatch and boundary tests

Factor the production backend decision into a pure helper and test that exact helper, rather than copying its predicate into a test. The minimum table is:

| `S_q` | `S_kv` | Mask | Dropout | Expected route/result |
| ---: | ---: | --- | ---: | --- |
| 32 | 32 | `[1,1,32,32]` | 0 | fused |
| 32 | 64 | `[1,1,32,64]` | 0 | composite |
| 64 | 64 | `[1,1,64,64]` | 0 | fused |
| 32 | 96 | `[1,1,32,96]` | 0 | composite |
| 32 | 64 | absent | 0 | explicit unsupported/semantic error |
| 32 | 64 | rectangular | nonzero | explicit unsupported/dropout error |
| 32 | 32 | `[B,1,32,32]`, `B>1` | 0 | composite if accepted by the generalized mask contract |

Separately exercise the actual mask builder at the tile boundary:

- `query_len=1`, `prompt_len=31`: total 32, mask `[1,1,32,32]`, fused route.
- `query_len=1`, `prompt_len=32`: total 33, mask `[1,1,32,64]`, composite route.

Check that the first query row exposes 32 and 33 keys respectively and that padded query rows/future columns remain masked. These tests require no accelerator.

### Synthetic device correctness test

Use `Q=[1,4,32,32]`, `K=V=[1,2,64,32]`, and mask `[1,1,32,64]`. Set Q and K to zero so every allowed logit is equal. For mask row 0, allow keys 0 through 32 and mask keys 33 through 63. Set V keys 0 through 31 to zero; set key 32 to 33 in KV group 0 and 66 in KV group 1.

The first output row should then be approximately 1 for query heads 0-1 and 2 for heads 2-3: each is the uniform mean over 33 visible keys. Compare against an independent CPU golden, not only against the composite operation. This single construction proves that:

- the 33rd key was consumed rather than truncating to the first 32;
- the rectangular mask width was honored;
- GQA head-to-KV-group mapping did not use the wrong group stride.

Materialize output to the host before assertions and before device teardown (for example through the established `core::to_xtensor`/Python `to_numpy` path). Although the reported fatal is synchronous host validation, explicit readback makes the positive regression cover completion of enqueued device work rather than only successful enqueue.

### Negative fused-contract tests

Keep direct tests of the raw fused primitive, separate from public dispatch:

- The same Q32/KV64 rectangular invocation must continue to throw the sequence-length validation error.
- Square Q/K/V32 with a `[1,1,32,64]` mask must continue to throw the mask-shape validation error.

These distinguish a correct public fallback from the unsafe alternative of loosening fused validation.

### Live cache integration test

Run a minimal one-layer GQA Llama with gradients disabled through the production cache helpers. Prefill 31 logical tokens, then decode token 32 and token 33; extend to totals 64 and 65 to exercise another tile boundary. Assert that cache positions advance correctly, outputs are finite, and each boundary decode completes. Compare the current-token output at total 33 against a full, non-cache recomputation's corresponding row with an appropriate BF16 tolerance.

Use the production padding/mask builder or construct its exact logical shapes; a direct one-token unpadded query would test a different tile-alignment contract. Force host readback before declaring the test complete.

## Why existing tests miss the bug

- `tt-train/tests/ops/sdpa_fw_op_test.cpp:460-518` parameterizes one `sequence_length` shared by Q, K, V, and the square mask. It invokes raw `metal::sdpa_fw` at `:534-545`, so it neither creates a rectangle nor tests public fallback policy.
- The only located public-wrapper use, `tt-train/tests/utils/memory_utils_test.cpp:167-196`, is a square, no-mask memory test rather than a numerical or cache-boundary test.
- `tt-train/tests/python/test_llama.py` does not exercise `KvCache` incremental decode.
- Nearby Qwen sample tests use `kv_cache=False`, while production Qwen code already carries its own rectangle fallback.

Consequently the fused unit suite accurately tests its narrow square contract, but no test connects the public API's broader shape validation to live KV-cache decode across token 32.

## Claim review against the reported symptom

The headline diagnosis predicts all important observations:

- **Why generation initially works:** total token counts through 32 produce padded square Q/K/V/mask extents.
- **Why it fails abruptly rather than drifting numerically:** the KV/mask allocation expands to 64 at total 33 while Q remains 32, and the host validator aborts before execution.
- **Why cache mode matters:** full-sequence prefill has equal query and KV extents; incremental cache decode does not after the first tile.
- **Why the Qwen/GRPO workarounds work:** they change only backend selection for the same rectangular state and reuse the pre-existing composite implementation.
- **Why validator removal is not a fix:** concrete reader, compute, writer, and group-stride calculations still consume the query-derived extent.

Static inspection proves reachability and the validation failure. Numerical parity and performance of the composite fallback on supported devices remain hardware questions; no accelerator-dependent result is claimed here.

## Other potential issues and reproduction caveats

The checked-in C++ nano-GPT example defaults to `./tt-train/configs/model_configs/tinyllama.yaml` at `llama_inference.cpp:283-297`, but that file is absent on current main; available nearby names include `tinyllama_char.yaml`, `tinyllama_bpe.yaml`, and `tinyllama3.yaml`. An unmodified invocation can therefore fail during configuration loading before reaching SDPA. This is a separate reproducibility issue, not evidence against the library/Python call-chain bug.

That example's default prompt is five explicit token IDs (`llama_inference.cpp:20-27` and `:344-354`). If configuration is supplied and no earlier issue intervenes, total token 33 occurs on zero-based decode loop iteration 28. Reports based on a different tokenizer/prompt must derive the runtime token count rather than infer the iteration from the displayed text.

## Verification performed

This was an inspection-only investigation. I traced the C++ and Python callers through the public wrapper, fused operation validator, program factory, and reader/compute/writer kernels; inspected the cache and mask preparation paths; compared the Qwen and GRPO sibling callers; examined relevant git history; and reviewed the existing tests. No production source was edited, no hardware-dependent reproduction was attempted, and no build was required for this Markdown-only report.
