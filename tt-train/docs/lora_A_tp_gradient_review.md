# `lora_A` gradient is never summed across TP ranks in `LoraColumnParallelLinear`

- **Found while reviewing:** PR #52820, "[tt-train] Add Megatron sequence parallelism". The bug is older than the PR, but the PR's `sum_sp_gradients` is the natural place to fix it.
- **Code references:** PR head `7d5c019cd7a5` (`imichalak/llama-sp/5-seq-parallelism`).
- **Severity:** low to medium. Training doesn't crash, but it is silently wrong: the adapter copies on different TP ranks drift apart, and every rank takes a too-small step in a direction that doesn't match the true gradient.
- **Status:** the diagnosis comes from reading the code. I have not run the tests below, because this machine has no TT devices.

## The problem

`tt-train/sources/ttml/ttml/modules/lora.py:117-169`

```python
self.lora_A = Parameter(_create_lora_A(self.in_features, config.rank))           # replicated on every tp rank
self.lora_B = Parameter(_create_lora_B(config.rank, self.out_features,
                        mapper=ttml.mesh().axis_mapper(self.axis_name, tdim=2)))  # column-sharded
...
x = column_parallel_input(x, self.cluster_axis, self.sequence_parallel)          # broadcast (TP) / all_gather (SP)
h = linear(lora_input, lora_A)            # (.., S, rank)       identical on every rank
lora_update = linear(h, lora_B)           # (.., S, out/tp)     this rank's column slice
```

Say rank `r` holds column slice `B_r`, and its output-gradient slice is `dY_r`. Then:

| quantity | true value | what rank `r` computes |
| --- | --- | --- |
| `dh` | `Σ_r dY_r · B_r` | `dY_r · B_r` (only its own term) |
| `d lora_A` | `s · dhᵀ · x` = `Σ_r s · (dY_r B_r)ᵀ x` | `s · (dY_r B_r)ᵀ x` |

Here `s` is the LoRA scaling. Each rank holds only its own term of the sum, so the true gradient is the sum of the per-rank gradients over the `tp` axis. Nothing performs that sum:

- **The backward of `column_parallel_input`** (`modules/linear.py:19-25`) only reduces the gradient of the *input* `x`. In TP that's the backward of `broadcast`, an all-reduce. In SP it's the backward of `all_gather`, a reduce-scatter. That is correct for `dx`, but it never touches `d lora_A`.
- **`ttml.sync_gradients`** (`ttml/_mesh.py:235`) averages over `dp`/`fsdp` only.
- **`sum_sp_gradients`** (`ttml/_mesh.py:292`) sums over `tp`, but only for parameters flagged by `mark_sequence_parallel` (`ttml/parallel.py:58`). `lora_A` in the column-parallel wrapper is never flagged.

For contrast, `LoraRowParallelLinear` is correct. Its `lora_A` is sharded, and its replicated `lora_B` is already flagged under SP (`lora.py:203-205`).

The base Llama model has no equivalent problem. Its only tp-replicated parameters (the norm gammas, and `ln_fc`) sit *outside* the column/row-parallel region. So they receive a fully reduced `dx` in TP, and they're already flagged in SP. `lora_A` is the only tp-replicated parameter that sits *inside* the region, after the broadcast or all-gather.

### Why it has gone unnoticed

1. **`lora_B` starts at zero** (`_create_lora_B`). On the first step `dh = 0`, so `d lora_A = 0` on every rank, which happens to be correct. The error only appears from the second step onward, once `lora_B` is nonzero.
2. **`TestMatchesTensorParallel.test_lora`** (`tests/python/test_sequence_parallel.py:161`) compares SP against TP. Both have the same bug, so they agree. The test also takes a single backward pass with `lora_B == 0`, so `d lora_A` is zero in both models anyway.
3. **The loss still goes down.** The per-rank gradient is a partial, but correlated, estimate of the true gradient.

### Who is affected

Anything that applies LoRA to a `ColumnParallelLinear` on a mesh whose `tp` axis is larger than 1, in either TP or TP+SP:

- **`sources/examples/lora_llama/train_lora_llama.py`:** the default `LORA_TARGET_MODULES = ["qkv_linear", "out_linear"]` includes a column-parallel layer. On top of the missing tag, this script calls `ttml.sync_gradients` only `if use_ddp:` (line 409). A TP-only run never reaches the sync at all, so tagging `lora_A` alone would not fix this script.
- **`train_lora_llama_sft.py` and anything else using `SFTTrainer`:** `sft_trainer.py:262` calls `sync_gradients` unconditionally, so the tag fix alone is enough here.
- **`sources/examples/qwen3/utils/lora.py:133-163` (`LoRAColumnParallelLinear`):** the same pattern appears here independently (a replicated `lora_A` after a `broadcast`). It should get the same fix, or at least a tracking issue.

## Recommended fix

### 1. Sum `lora_A`'s gradient over `tp` in both TP and TP+SP

`sum_sp_gradients` already does exactly what's needed. It all-reduces any flagged parameter over `tp` when the axis size is larger than 1, and it doesn't care which strategy is active. So the minimal fix is to flag `lora_A` unconditionally:

```python
# lora.py, LoraColumnParallelLinear.__init__
self.lora_A = Parameter(_create_lora_A(self.in_features, config.rank))
# lora_A is replicated but sees only this rank's column slice of the output gradient, so its grad is a
# per-rank partial in both TP and SP and must be summed over tp.
mark_sequence_parallel(self.lora_A)
```

That fix is correct, but the name is now misleading, because the flag no longer means "sequence parallel". I recommend renaming the concept while the PR is still open, since nothing outside the PR depends on it yet:

- `mark_sequence_parallel` → `mark_tp_partial_grad` (or `mark_tp_summed_grad`). Update the docstring: "this parameter is replicated across `tp`, but each rank computes only a partial gradient; `sync_gradients` sums it over `tp`."
- `is_sequence_parallel` → `is_tp_partial_grad`, and `sum_sp_gradients` → `sum_tp_partial_gradients`.
- The attribute `_sequence_parallel` → `_tp_partial_grad`.

The existing callers (the norms, the row-parallel bias, and the row `lora_B` under SP) keep their current conditions. Only the new `lora_A` call is unconditional.

I don't recommend fixing it in the forward graph instead, for example by putting a `broadcast` (identity forward, all-reduce backward) on `h` before `lora_B`. That would make `dh` fully reduced on every rank. But the `dx` coming out of the LoRA branch would then already be full, and the backward of `column_parallel_input` (all-reduce in TP, reduce-scatter in SP) would sum it again. The LoRA branch's contribution to `dx` would come out `tp` times too large. Summing the gradient in `sync_gradients` has no such interaction.

### 2. Always call `sync_gradients` in `train_lora_llama.py`

```python
# was: if use_ddp:
ttml.sync_gradients(model.parameters())
```

`sync_gradients` is already a no-op for axes that are absent or have size 1 (`average_gradients` skips `scaler == 1`, and `sum_sp_gradients` returns early). So calling it unconditionally costs nothing on a single device. Also check the other `if use_ddp:` branches (lines 347 and 394) to make sure none of them assumes the sync happens only under DDP.

### 3. Update the test that currently hides the bug

After the fix, `test_marks_the_parameters_of_the_sequence_sharded_region` still passes unchanged, because it inspects the base model, not a LoRA-wrapped one. `test_lora`, however, should be strengthened as described below. Otherwise it goes on proving nothing about `lora_A`.

## How to show the current behavior is wrong

All of the tests below fit in `tt-train/tests/python/test_sequence_parallel.py` and reuse its helpers (`paired_models`, `config`, `adamw`, `token_ids`, `causal_mask`, `per_rank`, `backward`, and the `tp_mesh` fixture, which is a `[1, 2]` `("dp", "tp")` mesh). They need two devices on the `tp` axis. On a single-chip machine they are skipped.

The key trick is to **make `lora_B` nonzero first**. Taking one optimizer step is the easiest way, because `d lora_B = s · hᵀ dY_r` is nonzero from the start.

### Repro test: `lora_A` gradients disagree across TP ranks

Before the fix, this test **fails** on the assertion that the ranks agree. After the fix, it passes.

```python
def _lora_A_names(model):
    return [n for n in model.parameters() if n.endswith("lora_A") and ("qkv_linear" in n or "w_gate_up" in n)]


@pytest.mark.parametrize("strategy", [TP, SP], ids=lambda s: s.name)
def test_column_lora_A_grad_is_identical_on_every_tp_rank(strategy):
    ttml.manual_seed(0)
    np.random.seed(0)
    model = LoraModel(Llama(config(strategy)), LoraConfig(rank=8, target_modules=["qkv_linear", "w_gate_up"]))
    optimizer = adamw(model)
    mask = causal_mask(SEQ_LEN)

    # Step 1: lora_B == 0, so d lora_A == 0; this step only moves lora_B off zero.
    optimizer.zero_grad()
    backward(model, token_ids(1, SEQ_LEN, seed=1), mask)
    ttml.sync_gradients(model.parameters())
    optimizer.step()

    # Step 2: now d lora_A is nonzero, and partial on each rank unless summed.
    optimizer.zero_grad()
    backward(model, token_ids(1, SEQ_LEN, seed=2), mask)
    ttml.sync_gradients(model.parameters())

    names = _lora_A_names(model)
    assert names, "no column-parallel lora_A found"
    for name in names:
        g = per_rank(model.parameters()[name].get_grad_tensor())  # ranks stacked on dim 1
        assert np.abs(g).max() > 0, f"{name}: grad is zero; lora_B was not moved off zero"
        assert_within_bf16_ulp(g[:, 1:2], g[:, 0:1], f"{name} rank1 vs rank0", MAX_ULP)
```

Two other quick ways to see the problem, if you'd rather not add a test:

- **Parameter drift:** run `train_lora_llama.py` on a mesh with `tp=2` for a few steps. Then read any `.../qkv_linear/lora_A` with `per_rank(param.tensor)` and compare the two rank slices. At step 0 they're identical. After step 2 they're different.
- **Show the grads are partial:** after the second backward pass, *before* calling `sync_gradients`, save `g0` and `g1` (the per-rank `lora_A` grads). The true gradient is `g0 + g1`, and today each rank applies only its own `g_r`.

## How to test that the fix is correct

Rank agreement alone isn't enough. It would also pass if the fix averaged instead of summing, or if it zeroed the gradient. So also check the **value**.

### Test 1: the synced gradient equals the sum of the per-rank partials

This proves the operation is a sum over `tp`, not an average and not a no-op:

```python
@pytest.mark.parametrize("strategy", [TP, SP], ids=lambda s: s.name)
def test_column_lora_A_grad_is_summed_over_tp(strategy):
    ...same setup and step 1 as above...
    optimizer.zero_grad()
    backward(model, token_ids(1, SEQ_LEN, seed=2), mask)

    names = _lora_A_names(model)
    before = {n: per_rank(model.parameters()[n].get_grad_tensor()) for n in names}
    ttml.sync_gradients(model.parameters())

    for n in names:
        partial = before[n]
        assert not np.allclose(partial[:, 0:1], partial[:, 1:2]), f"{n}: partials already equal; test is vacuous"
        expected = partial.sum(axis=1, keepdims=True)
        after = per_rank(model.parameters()[n].get_grad_tensor())
        for r in range(TP_AXIS_SIZE):
            assert_within_bf16_ulp(after[:, r : r + 1], expected, f"{n} rank{r}", MAX_ULP)
```

### Test 2 (strongest): compare against a ground truth computed with numpy

This checks a standalone `LoraColumnParallelLinear` against a closed-form answer, independent of any collective.

1. **Build the layer.** Construct a `ColumnParallelLinear(in_features=64, out_features=128, has_bias=False, axis_name="tp")` on `tp_mesh` and wrap it: `LoraColumnParallelLinear(base, LoraConfig(rank=8))`.
2. **Give `lora_B` known nonzero values.** Assign random values to `lora_B` with the same `axis_mapper("tp", tdim=2)` it was created with (`Parameter.assign`, as used by the safetensors loader). Use a single random `x` of shape `(1, 1, 32, 64)`, replicated.
3. **Run forward and backward.** Run `y = layer(x)` with `gather_output=False`, then `y.backward()`. Backward on a non-scalar seeds ones, so every rank's shard gets `dY_r = 1`. That's equivalent to `loss = Σ(all elements of global y)`. Then call `ttml.sync_gradients(layer.parameters())`.
4. **Compare with numpy.** Read back the full `B` (compose along dim 2), `A` and `x`. The expected result is `dA = s · (ones(32, 128) @ B)ᵀ @ x`, with shape `(8, 64)`. Assert that every rank's `lora_A` grad matches it within bf16 tolerance.

Before the fix, rank `r` will instead match `s · (ones(32, 64) @ B_r)ᵀ @ x`, where `B_r` is that rank's row block of `B`. That's a second, independent confirmation of the diagnosis. For the SP variant, also pass `sequence_parallel=True` and shard `x` on dim 2. The expected `dA` is the same.

### Test 3: make `test_lora` meaningful

In the existing `test_lora`, take one AdamW step on both models before the compared backward pass (so that `lora_B != 0`), and call `ttml.sync_gradients` on **both** `tp_lora` and `sp_lora`. The TP model now needs the sum too, so the TP oracle is no longer "whatever TP computes without a sync". Keep the SP≡TP comparison, but it only proves that SP and TP agree. The correctness checks are Test 1 and Test 2.

### End-to-end sanity check (optional, on hardware)

Run `train_lora_llama.py` with `tp=2` for about 50 steps, with and without the fix:

- Assert that `lora_A` is bit-identical across the two TP ranks at the end (by the same `per_rank` comparison).
- Compare the loss curve against a `tp=1` run with the same seed and data. With the fix, the TP curve should track the `tp=1` curve to within bf16 noise. Without it, the TP curve drifts from it once the adapters start learning.
