# Fully Sharded Data Parallel (FSDP) in TTML

`ttml.fsdp` provides a torch-style FSDP implementation that shards model
parameters, gradients, and optimizer state across a mesh axis. It is the
memory-efficient sibling of DDP: same per-rank batch slicing for compute,
but each device only stores `1/N` of every wrapped parameter at rest, with
weights gathered on-the-fly during forward/backward.

If you've used PyTorch's [FSDP2](https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)
(`torch.distributed.fsdp.fully_shard`), the API is intentionally familiar:

```python
for block in model.blocks:
    ttml.fsdp.fully_shard(block)
ttml.fsdp.fully_shard(model)  # root: wraps only params not owned by a block
```

For a refresher on TTML's other parallelism strategies (DDP, TP, CP, PP) and
the underlying `Mesh` / MGD machinery, see
[DISTRIBUTED_TRAINING.md](./DISTRIBUTED_TRAINING.md).

---

## Quick Start

### 1. Configure the mesh in YAML

To enable fsdp in [the training example](/tt-train/sources/examples/train/train.py), add `enable_fsdp: true` to your training config's `device_config`. The
non-trivial axis of `mesh_shape` will be named `"fsdp"`:

```yaml
# configs/training_configs/training_my_model_fsdp.yaml

training_config:
# ...

device_config:
  enable_fsdp: true
  mesh_shape: [32, 1]
```

`enable_fsdp` and `enable_ddp` are mutually exclusive on a 1D / line
mesh — pick one. On a 2D mesh, they can coexist (HSDP, see
[Hybrid FSDP+DDP (HSDP)](#hybrid-fsdpddp-hsdp)). `enable_fsdp` can also
coexist with `enable_tp` on a 2D mesh (see
[Combining with TP](#combining-with-tp)).

### 2. Wrap the model before creating the optimizer

In your training script (`train.py` does this for you, gated on
`device_config.enable_fsdp`):

```python
# After model creation, BEFORE create_optimizer.
if device_config.enable_fsdp:
    for block in model.blocks:
        ttml.fsdp.fully_shard(block)
    ttml.fsdp.fully_shard(model)

# Optimizer state is now allocated against the sharded parameter shapes.
optimizer = create_optimizer(model, yaml_config)
```

The order matters: `fully_shard` rewrites each parameter's `m_value` to its
local shard, so the optimizer's `zeros_like(param)` allocations are sized
for the shard rather than the full tensor.

### 3. Run training as usual

The training loop is unchanged from the DDP path:

```python
optimizer.zero_grad()
logits = model(input_tokens, mask)
loss = ttml.ops.loss.cross_entropy_loss(logits, targets, reduce=ttml.ops.ReduceType.MEAN)
loss.backward(False)

ttml.sync_gradients(model.parameters())  # managed params are already reduce-scattered; averages only unsharded ones
optimizer.step()
```

`fully_shard` installs forward hooks that all-gather weights into full
shape before each forward pass and reduce-scatter gradients back into shard
shape after each backward pass — both transparent to the rest of the loop.

---

## API: `fully_shard`

```python
def fully_shard(
    module: AbstractModuleBase,
    shard_dim: Union[int, Literal["auto"]] = "auto",
    mesh_axis: str = "fsdp",
    reshard_after_forward: bool = True,
    replicate: Sequence[str] = (),
    *,
    reduce_dtype: Optional[ttnn.DataType] = None,
    fused_linear: bool = False,
) -> AbstractModuleBase
```

Wraps `module` in place and returns it. After the call:
- Every parameter owned by `module` (transitively, but excluding
  parameters owned by *nested* `fully_shard`-ed submodules) is sharded
  along `shard_dim` across `mesh_axis`.
- `module.forward` is replaced with a hooked version that gathers and
  reshards on every call.
- Two convenience methods are attached:
  - `module.unshard()` — manually all-gather every managed parameter.
  - `module.reshard()` — manually swap them back to local shards.

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `module` | required | An `AbstractModuleBase` instance (block, root model, etc.). |
| `shard_dim` | `"auto"` | Tensor dim to shard along, or `"auto"`. Auto picks `rank-2` (the second-to-last dim, `O` in `[1, 1, O, I]` weights) or `rank-1` (the last dim), preferring whole-tile shards and skipping dims of size 1 or already taken by another mesh axis (e.g. TP). Parameters whose chosen dim is not divisible by the FSDP axis size are skipped with a warning. Parameters whose shards aren't whole tiles are still sharded, with one warning per shape, shard dim and axis size. |
| `mesh_axis` | `"fsdp"` | Name of the mesh axis to shard across. Must exist on the mesh and have size > 1. Kept distinct from `"dp"` so a 2D mesh `("fsdp", "dp")` cleanly supports hybrid sharded data parallel later. |
| `reshard_after_forward` | `True` | If `True`, weights are resharded between forward and backward to keep peak memory low; the backward-pre callback re-gathers just in time. If `False`, weights stay gathered between forward and backward — cheaper in CCL but uses more memory. |
| `replicate` | `()` | Regex patterns of parameters to keep replicated instead of sharding, searched for (`re.search`) in each parameter's dotted name relative to `module`. See [Keeping parameters replicated](#keeping-parameters-replicated). |
| `reduce_dtype` | `None` | The dtype the backward hook reduce-scatters gradients in: `ttnn.DataType.FLOAT32` sums and averages in fp32 and keeps the mean shard in fp32, so the next micro-batch adds to it in fp32. `None` takes `training_config.precision.reduce_dtype`, which `create_optimizer` stores, when the hook runs, as `ttml.sync_gradients` does. See [Gradient reduction in fp32](MIXED_PRECISION.md#gradient-reduction-in-fp32). |
| `fused_linear` | `False` | If `True`, `LinearLayer`, `RowParallelLinear` and `ColumnParallelLinear` weights stay sharded in the forward and are gathered over fabric while the layer's matmul runs. See [Gathering linear weights inside the matmul](#gathering-linear-weights-inside-the-matmul-fused_linear). |

### Gathering linear weights inside the matmul (`fused_linear`)

By default every managed weight is all-gathered before the module's forward
runs. With `fused_linear=True` the weights of `LinearLayer`,
`RowParallelLinear` and `ColumnParallelLinear` modules stay sharded in the
forward, and the layer calls `ttml.ops.linear.sharded_weight_linear`, which
gathers the weight over fabric while the matmul runs, so the gather is hidden
behind compute instead of preceding it:

```python
for block in model.blocks:
    ttml.fsdp.fully_shard(block, fused_linear=True)
ttml.fsdp.fully_shard(model, fused_linear=True)
```

or, for the training example and the GRPO trainer:

```yaml
device_config:
  enable_fsdp: true
  fsdp_fused_linear: true
```

A weight takes this path when all of these hold; any other weight is
gathered before the forward as usual:

- it is the `weight` of a `LinearLayer`, a `RowParallelLinear` or a
  `ColumnParallelLinear` (not a LoRA linear),
- FSDP sharded it along its output features (dim `rank-2`, what `"auto"`
  picks when that dim is free) or its input features (dim `rank-1`) into
  whole tiles,
- it is not tied to another parameter.

`ttml.fsdp.fused_linear_parameters(model)` lists the weights that take it.

In the forward, the dim FSDP sharded decides which op runs the matmul:

- output features: `all_gather_minimal_matmul_outer_dim_async`,
- input features: `ttnn.experimental.all_gather_minimal_matmul_async` with
  `gather_in1=True` and `transpose_b=True`.

On a mesh with a TP axis next to the FSDP axis, FSDP shards the dim TP left
free, and every device gathers its own TP shard along the FSDP axis:

- `RowParallelLinear`: TP shards the input features, so FSDP shards the
  output features.
- `ColumnParallelLinear`: TP shards the output features, so FSDP shards the
  input features.

The backward takes the same path. The input gradient is `grad @ weight`, and
the two ops swap roles for it: a weight sharded along its output features is
gathered by `ttnn.experimental.all_gather_minimal_matmul_async`
(`gather_in1=True`), one sharded along its input features by
`all_gather_minimal_matmul_outer_dim_async` (`transpose_b=False`). The weight
gradient is reduce-scattered back to shards by the layer's own backward,
averaged over the FSDP axis as `backward_post` does for every other parameter.
Where the FSDP axis is a ring, one op computes it and
reduce-scatters it while its matmul runs
(`minimal_matmul_row_reduce_scatter_async`): for a weight sharded along its
input features the op computes the transposed gradient, whose rows are those
features, and the shard is transposed back.

With an fp32 gradient reduction (`reduce_dtype`) only the forward is fused:
the fused reduce-scatter sums in bf16, so the backward gathers such a weight
like any other and `backward_post` reduces its gradient in fp32.

Code that reads such a weight through `Parameter.tensor` instead of calling
the layer (Qwen3's MLP hands its three weights to one SwiGLU op, for one)
still gets the whole weight: the read gathers it on the spot, its backward
gets it gathered again, and the next reshard puts the shard back. Use
`Parameter.peek_tensor()` to look at the stored shard without gathering.

**Cost.** A call needs workspace of the whole weight's size on every device:
for the gather, or for the running sum of a weight gradient that is
reduce-scattered inside its matmul. It is allocated for the call and freed
after it.

### Recommended usage pattern (FSDP2-style root)

```python
for block in model.blocks:
    ttml.fsdp.fully_shard(block)
ttml.fsdp.fully_shard(model)
```

The outer `fully_shard(model)` is a *root* wrapper: it owns only the
parameters that *aren't* already managed by a nested wrapper (typically
`tok_emb`, `ln_fc`, `fc` for a transformer). Each block's wrapper handles
its own parameters independently. This matches PyTorch FSDP2 semantics and
is what gives the canonical "one block gathered at a time" memory profile.

You can wrap any other granularity (e.g. only every other block, or just
the root), but per-block wrapping is the granularity we test against.

### Keeping parameters replicated

Some parameters are too small to shard into whole 32×32 tiles. Their
`all_gather` and `reduce_scatter` then take ttnn's slow composite path on
every step. Keeping them replicated skips those CCLs; their gradients are
just all-reduced once per step.

Each wrapper only examines the parameters it owns, so pass the same
patterns to every `fully_shard` call, each per-block wrapper as well as the
root. Passing them to the root alone can't reach parameters inside wrapped
blocks:

```python
replicate = [r"(q|k)_norm\.weight$"]
for block in model.blocks:
    ttml.fsdp.fully_shard(block, replicate=replicate)
ttml.fsdp.fully_shard(model, replicate=replicate)
```

Or set them in `device_config` for the
[training example](/tt-train/sources/examples/train/train.py) and the
[GRPO trainer's Qwen3 setup](/tt-train/sources/ttml/ttml/trainers/grpo_trainer/grpo_ttml_model.py):

```yaml
device_config:
  enable_fsdp: true
  mesh_shape: [32, 1]
  fsdp_replicate_params: ["q_norm.weight", "k_norm.weight"]
```

A tied parameter is kept replicated if a pattern matches any of its names,
and outer wrappers then leave it alone. A parameter already sharded on the
FSDP axis (e.g. by a TP-style mapper) can't be kept replicated, so matching
it raises.

The run logs how many parameters were kept replicated and warns about
patterns that matched nothing. `ttml.fsdp.replicated_parameters(model)`
lists them.

On Qwen3-0.6B at FSDP 8, replicating the q/k norms cut step time by 9%
(278.6 → 253.3 ms).

**Cost.** Every device holds the full parameter, its gradient and its
optimizer state. For small parameters that's negligible: Qwen3-32B's 128
q/k norms take ~4 MiB per device instead of ~1 MiB. Don't replicate large
matrices or embeddings.

**Gradient sync.** Each FSDP rank sees different data, so the training loop
must average replicated gradients over the FSDP axis with
`ttml.sync_gradients(model.parameters())`, which covers DDP, FSDP and HSDP.
It skips sharded parameters, so one call covers the whole model. `SFTTrainer` and `GRPOTrainer` already do this.

---

## How it works under the hood

FSDP splits the model state across `axis_size` ranks, then "unshards"
(all-gathers) parameters just before they are needed and "reshards"
(deallocates the gathered copy) as soon as possible.

### Parameter lifecycle

```
                        ┌───────────────────────────────────┐
                        │       SHARDED  (rest state)       │
                        │  m_value = local 1/N slice        │
                        │  m_grad  = local 1/N slice        │
                        └───────────────────────────────────┘
                                       │
                            forward begins
                                       ▼
                        ┌───────────────────────────────────┐
                        │  pre_forward (Python hook)        │
                        │   - all_gather(local_shard)       │
                        │   - m_value = full tensor         │
                        └───────────────────────────────────┘
                                       │
                          original forward runs against full m_value
                                       │
                                       ▼
                        ┌───────────────────────────────────┐
                        │  post_forward (Python hook)       │
                        │   - m_value = cached local shard  │
                        │   - deallocate gathered tensor    │
                        └───────────────────────────────────┘
                                       │
                            backward begins
                                       ▼
                        ┌───────────────────────────────────┐
                        │  backward_pre (autograd callback) │
                        │   - re-gather m_value             │
                        │   - if m_grad initialized (the    │
                        │     shard a previous micro-batch  │
                        │     left), set it aside and       │
                        │     drop m_grad                   │
                        └───────────────────────────────────┘
                                       │
                          module's internal backward closures run
                                       │
                                       ▼
                        ┌───────────────────────────────────┐
                        │  backward_post (autograd callback)│
                        │   - m_value = local shard,        │
                        │     deallocate gathered weight    │
                        │   - cast m_grad to fp32 if the    │
                        │     sum runs in fp32              │
                        │   - reduce_scatter(m_grad),       │
                        │     deallocate gathered grad      │
                        │   - mean over axis_size           │
                        │   - m_grad  = local-shard grad,   │
                        │     plus the set-aside shard      │
                        └───────────────────────────────────┘
                                       │
                            optimizer.step() runs against shards
```

### Why two pairs of hooks?

`pre_forward` and `post_forward` are pure-Python wrappers around the
module's `forward`. Easy.

`backward_pre` and `backward_post` are harder: TTML's autograd doesn't
expose tensor-level hooks the way PyTorch does. So `fully_shard` inserts
two **identity autograd callback nodes** (`ttml.autograd.callback`) into
the graph at module boundaries:

- The output of the wrapped forward is wrapped with a callback whose
  closure runs `backward_pre`. Topologically this node sits *just after*
  the module's internal forward ops, which means in reverse topo order it
  fires *just before* their backward closures.
- The first tensor argument is wrapped with a callback that runs
  `backward_post`. Topologically it sits *before* the internals, so it
  fires *after* every backward closure that contributes to its gradient.

Both callbacks are zero-copy (they share the underlying `tt::tt_metal::Tensor`
handle with their input) and only cost one graph node per FSDP module per
step.

### Initial sharding (`fully_shard` time)

Each replicated parameter is replaced with its local shard via a
host-roundtrip:

1. The full tensor is composed from the mesh as a `float32` numpy array.
2. A new `MeshMapperConfig` is built with the existing placements
   preserved on every other axis (so a TP-sharded weight stays
   TP-sharded), with `Shard{shard_dim}` installed on the FSDP axis.
3. The numpy array is redistributed back to the mesh through a fresh
   `from_numpy` call with that mapper.

---

### Gradient sync

Call `ttml.sync_gradients(model.parameters())`, as `SFTTrainer` and
`GRPOTrainer` do. Axes missing from the mesh are skipped, so the same call
works for DDP, FSDP and HSDP. Each parameter is filtered per axis:

- A parameter skips every axis its own label shards it on. That covers
  FSDP-sharded parameters on `"fsdp"`, since `backward_post` already
  reduce-scattered their gradients; under HSDP they still all-reduce over
  `"dp"`. It also covers a parameter its model shards on `"dp"`, such as
  MoE experts placed on that axis.
- Replicated parameters (from `replicate=`, or ones that couldn't be
  sharded) all-reduce over both axes.

After the average, `sync_gradients` sums the gradients of parameters marked
with `ttml.parallel.mark_partial` across the axes they are partial on, such
as the sequence-parallel norms over `"tp"`.

## Gradient accumulation

`fully_shard` supports `gradient_accumulation_steps > 1`. The gradient
summed over the micro-batches stays sharded the whole time, as in
PyTorch's FSDP2:

- `backward_pre` finds the mean shard the previous micro-batch's
  `backward_post` left (`is_grad_initialized()`), sets it aside and drops
  the gradient, so the module's backward builds a new full-size one.
- `backward_post` reduce-scatters the new gradient as usual and adds its
  mean to the set-aside shard with `add_grad`, which sums in fp32 when the
  shard is fp32 or `precision.reduce_dtype` is `float32` (see
  [fp32 gradient accumulation](MIXED_PRECISION.md#fp32-gradient-accumulation)).
- A parameter that a micro-batch's backward doesn't reach keeps its shard.

So no collective is spent on the accumulated gradient, and no device holds
it at full size. The math is the same as adding the micro-batches'
gradients before one reduce-scatter; the additions run in another order,
so the results differ in the last bits.

With `gradient_accumulation_steps == 1` the optimizer's `zero_grad()`
drops the gradients at the end of each step, so there is nothing to set
aside.

## Gradient checkpointing (memory-efficient runner)

With `runner_type: memory_efficient`, each block's forward runs twice:
once without gradients, keeping only the block's input, and again inside
the backward, to rebuild the activations the block's backward needs.
Both forwards all-gather the block's weights. The block's backward follows
the second forward at once, so the wrapped forward keeps the weights it
gathered for it, and `backward_pre` finds them gathered. Each weight is
all-gathered twice per micro-batch, as without checkpointing, instead of
three times. The backward would gather the weights anyway, so with one FSDP
unit per checkpointed block, as `train.py` and the GRPO trainer wrap
models, this costs no memory. Units nested inside one checkpointed block
stay gathered together from the recompute until each one's backward.

The wrapped forward tells the second run by
`AutoContext.is_backward_in_progress()`, which is true while
`Tensor.backward()` runs, a backward started inside it included: a forward
run with gradients enabled while a backward is in progress is a recompute.

---

## Combining with TP

FSDP and TP are configured on different axes, so a 2D mesh with both
parallelisms enabled splits parameters along TWO dimensions:

```yaml
device_config:
  enable_fsdp: true
  enable_tp: true
  mesh_shape: [4, 8]   # FSDP=4, TP=8
```

In this layout:
- TP weights (e.g. `ColumnParallelLinear`, `RowParallelLinear`) have
  `Shard{tdim}` on the `"tp"` axis applied at construction.
- `fully_shard` then adds `Shard{shard_dim}` on the `"fsdp"` axis.
  `auto` picks a different tensor dim than the one TP already claimed.
- Forward all-gathers across FSDP (full TP-shard); backward
  reduce-scatters across FSDP (averages TP-shards across DP groups).
- TP's own all-reduce / scatter / broadcast on the `"tp"` axis is
  unchanged.

---

## Hybrid FSDP+DDP (HSDP)

FSDP and DDP can coexist on a 2D mesh: the DDP axis replicates the
sharded model state across DP groups, and the FSDP axis shards the
weights within each DP group. The same shape as PyTorch FSDP2's HSDP
(`Mesh((replicate, shard), ("replicate", "shard"))`).

```yaml
device_config:
  enable_ddp: true
  enable_fsdp: true
  mesh_shape: [4, 8]    # axis 0 = "dp" (D=4), axis 1 = "fsdp" (F=8)
```

In this layout:
- The batch is sharded across **both** the `"dp"` and `"fsdp"` axes —
  every device on the mesh sees a unique `B / (D*F)` slice.
- `fully_shard` uses the `"fsdp"` axis (default). Each block's weights
  are sharded F-way *within* a DP group and **replicated D-way** across
  DP groups.
- During backward:
  - The FSDP backward-post hook reduce-scatters grads across the
    `"fsdp"` axis (size F) — same as pure FSDP.
  - `ttml.sync_gradients(params)` then runs
    a per-param filter: FSDP-managed grads skip the `"fsdp"` axis
    (already reduce-scattered) but all-reduce across `"dp"` to average
    each shard over DP replicas. Any non-FSDP / replicated parameter
    all-reduces on both axes.

---

## Constraints and gotchas

- **Build order.** `fully_shard` must be called before
  `create_optimizer`. The optimizer's state tensors are sized from the
  parameter's shape at construction, so resharding after the optimizer
  exists would leave its state mis-sized. The training script raises if
  you try to use `--resume` or `--model_save_path` with `enable_fsdp:
  true` because the pickle checkpoint format would only capture per-rank
  slices.
- **Muon is unsupported.** `MuonComposite`'s Newton–Schulz update is not
  elementwise; running it on a shard would produce a different result
  than running it on the full weight. The constructor errors out if any
  parameter is sharded.
- **`clip_grad_norm`** gives the norm of the whole model under FSDP,
  HSDP and TP: it adds up each sharded gradient's sum of squares over
  the mesh axes its parameter is sharded on and counts a replicated
  gradient once. Call it after `ttml.sync_gradients`, as `SFTTrainer`
  and `GRPOTrainer` do, so that replicated gradients already match. On a
  mesh with devices on other hosts it takes only replicated gradients
  (DDP across hosts) for now.
- **Parameters with no usable or divisible shard dim** (e.g. a `[1, 1, 1, 1]`
  scalar) stay replicated, with a warning.

---

## Debugging tips

- **`module.unshard()` / `module.reshard()`** are exposed on every
  wrapped module. Useful to manually inspect a parameter's full value
  outside the training loop.
- **`ttml.fsdp.is_fsdp_managed(param.tensor)`** returns `True` for any
  parameter `fully_shard` has touched. `average_gradients`, and so
  `sync_gradients`, doesn't read this marker: for each parameter it skips
  the axes the value's topology label says it is sharded on.

---

## TODOs

These are known to be incomplete pieces of the FSDP prototype, in
roughly the order I'd tackle them:

- [ ] **Add prefetching / CCL-compute overlap.** The hook architecture is
  designed for this — each FSDPState already knows its neighbors via
  the natural module ordering. The plan is:
    - In `pre_forward` of block `i`, kick off an *async* all-gather for
      block `i+1` using `ttnn::experimental::all_gather_async` with ccl subdevice.
    - In `pre_forward` of block `i+1`, wait on the prefetched future
      instead of issuing a fresh gather.
    - Symmetric on backward: `backward_pre` of block `i` triggers async
      gather for block `i-1`.

- [ ] **Lazy init.** The
  current host-roundtrip path is correct but spends ~`num_devices * total_params`
  bytes of host RAM transiently at `fully_shard` time. Plus it doesn't allow for a model with
  weights not fitting in a single chip memory. Need lazy init infra to enable training of a model
  like Qwen-32B or Llama-70B on a single galaxy.

- [ ] **Muon + FSDP.** Newton–Schulz needs the full weight matrix.
  Either materialize full weight inside Muon's step (one extra
  all-gather + reduce-scatter per Muon param per step), or shard
  Muon-managed weights along a different axis so they stay full on
  every FSDP rank.
