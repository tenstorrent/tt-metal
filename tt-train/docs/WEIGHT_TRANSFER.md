# Weight transfer (ttml ↔ tt-transformers)

Reference for two related dict formats, for Llama and Qwen3:

1. The HuggingFace `transformers` state-dict (the format on the HF Hub).
2. The on-device dict that
   [`weights_ref_hf_dict(model)`](../sources/ttml/ttml/trainers/grpo_trainer/grpo_ttml_model.py)
   produces for transfer to tt-transformers'
   [`Transformer.update_weights`](../../models/ttt_compat/tt/model.py).
   The cross-rank weight bridges carry this dict from a ttml rank to a
   tt-transformers rank over MPI:
   [`HostWeightBridge`](../sources/ttml/ttml/trainers/grpo_trainer/remote_rollout/weight_bridge.py)
   for `ttt_remote_sync` and
   [`ThreadedWeightBridge`](../sources/ttml/ttml/trainers/grpo_trainer/remote_rollout/threaded_weight_bridge.py)
   for `ttt_remote_async`, both in the wire format of §4.
   The GRPO examples use it to push the freshly-updated policy to the
   inference worker at a generation-batch boundary once `weight_sync_every`
   optimizer steps have passed since the last push.

§1–§3 cover Llama: the structural rules apply to every Llama 3 / 3.1 / 3.2 /
3.3 decoder (only counts and dims change), and the full key listing in §2.3 is
for `meta-llama/Llama-3.2-1B-Instruct`. §4 is the wire format of both
bridges. §5 covers what differs for Qwen3.

---

## 1. Model configuration → tensor counts

For a Llama-3-style decoder with `L` layers, hidden size `H`, intermediate
size `I`, `n_heads` attention heads, `n_kv_heads` grouped-query heads, head
dim `D = H / n_heads`, and vocab size `V`, the HF state dict has:

```
3 global tensors
+ L blocks × 9 tensors per block
= 3 + 9·L
```

| Model                    | L  | H    | I     | n_heads | n_kv_heads | D   | V       | total keys |
|--------------------------|----|------|-------|---------|------------|-----|---------|------------|
| Llama-3.2-1B-Instruct    | 16 | 2048 | 8192  | 32      | 8          | 64  | 128 256 | 147        |
| Llama-3.2-3B-Instruct    | 28 | 3072 | 8192  | 24      | 8          | 128 | 128 256 | 255        |
| Llama-3.1-8B-Instruct    | 32 | 4096 | 14336 | 32      | 8          | 128 | 128 256 | 291        |

`n_kv_heads · D` is the K / V projection width (e.g. `8 · 64 = 512` for 1B).

---

## 2. HF naming convention (Llama-3.2-1B-Instruct)

All linear weights follow PyTorch's `nn.Linear` layout: shape is
`(out_features, in_features)` and the forward pass is
`y = x @ W.T + b` (no biases on the Llama linears).

### 2.1 Global tensors (3)

| HF key                       | shape         | semantics                          |
|------------------------------|---------------|------------------------------------|
| `model.embed_tokens.weight`  | `(V, H)`      | input token embedding lookup table |
| `model.norm.weight`          | `(H,)`        | final RMSNorm gain (γ)             |
| `lm_head.weight`             | `(V, H)`      | output projection                  |

For Llama-3.2-1B-Instruct and Llama-3.2-3B-Instruct
**`tie_word_embeddings = true`** in `config.json`. The safetensors files
on the Hub only contain `model.embed_tokens.weight`; HF re-uses the same
storage for `lm_head` on load. `transformers` *will* return both keys
from `model.state_dict()` (they share the same tensor), but the on-disk
representation has only one. The in-process transfer format in §3 fans
the single ttml tensor out into both HF keys (see [§3.5 Subtleties](#35-subtleties)).

### 2.2 Per-block tensors (9 per `model.layers.{i}`)

Replace `{i}` with the block index `0 … L-1`.

| HF key                                                 | shape                  | role                          |
|--------------------------------------------------------|------------------------|-------------------------------|
| `model.layers.{i}.input_layernorm.weight`              | `(H,)`                 | pre-attention RMSNorm γ       |
| `model.layers.{i}.self_attn.q_proj.weight`             | `(n_heads · D, H)`     | Q projection (e.g. `2048×2048`) |
| `model.layers.{i}.self_attn.k_proj.weight`             | `(n_kv_heads · D, H)`  | K projection (e.g. `512×2048`)  |
| `model.layers.{i}.self_attn.v_proj.weight`             | `(n_kv_heads · D, H)`  | V projection (e.g. `512×2048`)  |
| `model.layers.{i}.self_attn.o_proj.weight`             | `(H, n_heads · D)`     | attention output projection   |
| `model.layers.{i}.post_attention_layernorm.weight`     | `(H,)`                 | pre-MLP RMSNorm γ             |
| `model.layers.{i}.mlp.gate_proj.weight`                | `(I, H)`               | SwiGLU gate (W1)              |
| `model.layers.{i}.mlp.up_proj.weight`                  | `(I, H)`               | SwiGLU up   (W3)              |
| `model.layers.{i}.mlp.down_proj.weight`                | `(H, I)`               | SwiGLU down (W2)              |

### 2.3 Full key list for Llama-3.2-1B-Instruct (147 keys)

Verbatim listing for `meta-llama/Llama-3.2-1B-Instruct`:

```text
model.embed_tokens.weight                        shape=(128256, 2048)
model.layers.0.self_attn.q_proj.weight           shape=(2048, 2048)
model.layers.0.self_attn.k_proj.weight           shape=(512, 2048)
model.layers.0.self_attn.v_proj.weight           shape=(512, 2048)
model.layers.0.self_attn.o_proj.weight           shape=(2048, 2048)
model.layers.0.mlp.gate_proj.weight              shape=(8192, 2048)
model.layers.0.mlp.up_proj.weight                shape=(8192, 2048)
model.layers.0.mlp.down_proj.weight              shape=(2048, 8192)
model.layers.0.input_layernorm.weight            shape=(2048,)
model.layers.0.post_attention_layernorm.weight   shape=(2048,)
...  (layers 1 .. 15 repeat the 9-tensor pattern above)  ...
model.layers.15.self_attn.q_proj.weight          shape=(2048, 2048)
model.layers.15.self_attn.k_proj.weight          shape=(512, 2048)
model.layers.15.self_attn.v_proj.weight          shape=(512, 2048)
model.layers.15.self_attn.o_proj.weight          shape=(2048, 2048)
model.layers.15.mlp.gate_proj.weight             shape=(8192, 2048)
model.layers.15.mlp.up_proj.weight               shape=(8192, 2048)
model.layers.15.mlp.down_proj.weight             shape=(2048, 8192)
model.layers.15.input_layernorm.weight           shape=(2048,)
model.layers.15.post_attention_layernorm.weight  shape=(2048,)
model.norm.weight                                shape=(2048,)
lm_head.weight                                   shape=(128256, 2048)
```

---

## 3. Transfer format: `ttml → tt-transformers`

[`weights_ref_hf_dict(model)`](../sources/ttml/ttml/trainers/grpo_trainer/grpo_ttml_model.py)
returns a `dict[str, ttnn.Tensor]`: the HF keys of §2, each mapped to one
on-device tensor on the **training mesh**. This dict is what tt-transformers'
`Transformer.update_weights(hf_state_dict, hf_rope=False)` and the weight
bridges accept. Everything in this section is the contract.

### 3.1 Training mesh

Every value lives on the mesh the trainer runs with: the mesh that
`device_config.mesh_shape` opens on the training rank. A value has one buffer
on each device of that mesh. What the buffers hold depends on the setup:

| Training setup | `device_config`                          | Training mesh | Values                                          |
|----------------|------------------------------------------|---------------|-------------------------------------------------|
| one device     | `mesh_shape: [1, 1]`                     | `[1, 1]`      | replicated: the device holds each whole tensor   |
| DDP            | `enable_ddp: true`, `mesh_shape: [1, N]` | `[1, N]`      | replicated: every device holds each whole tensor |
| TP             | `enable_tp: true`, `mesh_shape: [1, tp]` | `[1, tp]`     | the norms replicated; every other key sharded    |

Refused: DDP together with TP; FSDP with a remote rollout backend; Qwen3 with TP.

### 3.2 Tensor properties

| property        | value                                                        | notes                                              |
|-----------------|--------------------------------------------------------------|----------------------------------------------------|
| Python type     | `ttnn.Tensor`                                                | on-device handle, no host download                 |
| mesh            | the training mesh (§3.1)                                     | one buffer per device                              |
| `dtype`         | `ttnn.bfloat16`                                              | matches ttml's storage; consumer recasts if needed |
| `layout`        | `ttnn.TILE_LAYOUT`                                           | `copy_to_buffer` re-layouts only on mismatch       |
| `memory_config` | `ttnn.DRAM_MEMORY_CONFIG` (interleaved)                      | consumer re-shards if its destination is L1        |
| rank            | 4D, `(1, 1, *, *)`                                           | the HF shape after two leading unit dims           |
| `.shape`        | **one device's buffer**                                      | replicated: the HF shape; sharded: §3.4            |
| placement       | replicated `[Replicate, Replicate]`; sharded `[Replicate, Shard(dim)]` | `tensor_topology().placements()`; the bridges read it |

The 4D shape convention is the consumer's contract — every leaf
`.update()` method in tt-transformers (`Attention`, `MLP`, `RMSNorm`,
`LMHead`, `Embedding`) accepts 4D explicitly and adapts dtype / layout /
memcfg inside `copy_to_buffer`.

### 3.3 Key set

Identical to HF safetensors (§2): **`3 + 9·L`** HF dot-keys. For
Llama-3.2-1B-Instruct that is exactly the 147 keys listed in
[§2.3](#23-full-key-list-for-llama-32-1b-instruct-147-keys).

### 3.4 Shape and placement per key

`L = num_hidden_layers`, `H = hidden_size`, `I = intermediate_size`,
`V = vocab_size`, `n_h = num_attention_heads`,
`n_kv = num_key_value_heads`, `D = H / n_h`, `tp` = the TP size.
Without TP every value is replicated and has the HF shape on every device.

| HF key                                             | HF shape            | under TP                  | one device under TP    |
|----------------------------------------------------|---------------------|---------------------------|------------------------|
| `model.embed_tokens.weight`                        | `(1, 1, V, H)`      | sharded, dim 2 (vocab)    | `(1, 1, V/tp, H)`      |
| `lm_head.weight`                                   | `(1, 1, V, H)`      | sharded, dim 2 (vocab)    | `(1, 1, V/tp, H)`      |
| `model.norm.weight`                                | `(1, 1, 1, H)`      | replicated                | `(1, 1, 1, H)`         |
| `model.layers.{i}.input_layernorm.weight`          | `(1, 1, 1, H)`      | replicated                | `(1, 1, 1, H)`         |
| `model.layers.{i}.post_attention_layernorm.weight` | `(1, 1, 1, H)`      | replicated                | `(1, 1, 1, H)`         |
| `model.layers.{i}.self_attn.q_proj.weight`         | `(1, 1, n_h·D, H)`  | sharded, dim 2 (outputs)  | `(1, 1, n_h·D/tp, H)`  |
| `model.layers.{i}.self_attn.k_proj.weight`         | `(1, 1, n_kv·D, H)` | sharded, dim 2 (outputs)  | `(1, 1, n_kv·D/tp, H)` |
| `model.layers.{i}.self_attn.v_proj.weight`         | `(1, 1, n_kv·D, H)` | sharded, dim 2 (outputs)  | `(1, 1, n_kv·D/tp, H)` |
| `model.layers.{i}.self_attn.o_proj.weight`         | `(1, 1, H, n_h·D)`  | sharded, dim 3 (inputs)   | `(1, 1, H, n_h·D/tp)`  |
| `model.layers.{i}.mlp.gate_proj.weight`            | `(1, 1, I, H)`      | sharded, dim 2 (outputs)  | `(1, 1, I/tp, H)`      |
| `model.layers.{i}.mlp.up_proj.weight`              | `(1, 1, I, H)`      | sharded, dim 2 (outputs)  | `(1, 1, I/tp, H)`      |
| `model.layers.{i}.mlp.down_proj.weight`            | `(1, 1, H, I)`      | sharded, dim 3 (inputs)   | `(1, 1, H, I/tp)`      |

Strip the two leading unit dims of the HF shape and you get the HF Linear
`(out, in)` / embedding `(V, H)` / gamma `(H,)` shapes from §2 exactly.

A sharded key:
- Device `(0, d)` holds the `d`-th of `tp` equal, consecutive chunks along
  the shard dim. Joining the buffers along that dim in device order gives the
  HF tensor exactly, with no padding. On the wire this device is
  `{"coord": [0, d]}` in the entry's `shards` list (§4).
- Dim 2 is the rows of the HF `(out, in)` matrix: the output features of
  q/k/v/gate/up, and the vocab of `lm_head` and `embed_tokens`. Dim 3 is the
  columns: the input features of `o_proj` and `down_proj`. ttml's class
  names count the other way: `ColumnParallelLinear` splits the rows of its
  weight, `RowParallelLinear` the columns.
- `V` must be a multiple of `32·tp` (the model build refuses other vocabs),
  and `n_h`, `n_kv` and `I` must divide by `tp`.

Llama-3.2-1B-Instruct, shape on one device:

| keys                      | DDP `[1, 2]`           | TP 2                  | TP 4                  |
|---------------------------|------------------------|-----------------------|-----------------------|
| `q_proj`                  | `(1, 1, 2048, 2048)`   | `(1, 1, 1024, 2048)`  | `(1, 1, 512, 2048)`   |
| `k_proj`, `v_proj`        | `(1, 1, 512, 2048)`    | `(1, 1, 256, 2048)`   | `(1, 1, 128, 2048)`   |
| `o_proj`                  | `(1, 1, 2048, 2048)`   | `(1, 1, 2048, 1024)`  | `(1, 1, 2048, 512)`   |
| `gate_proj`, `up_proj`    | `(1, 1, 8192, 2048)`   | `(1, 1, 4096, 2048)`  | `(1, 1, 2048, 2048)`  |
| `down_proj`               | `(1, 1, 2048, 8192)`   | `(1, 1, 2048, 4096)`  | `(1, 1, 2048, 2048)`  |
| `lm_head`, `embed_tokens` | `(1, 1, 128256, 2048)` | `(1, 1, 64128, 2048)` | `(1, 1, 32064, 2048)` |
| norms                     | `(1, 1, 1, 2048)`      | `(1, 1, 1, 2048)`     | `(1, 1, 1, 2048)`     |

### 3.5 Subtleties

- **Tied embeddings.** Llama-3.2-1B-Instruct has
  `tie_word_embeddings = true`. ttml stores a single `Llama/fc/weight`.
  The exporter exposes the same `ttnn.Tensor` handle under **both**
  `model.embed_tokens.weight` and `lm_head.weight` — the consumer's
  strict dispatcher requires both keys. Aliasing is safe because
  `update_weights` does a per-key `ttnn.copy` into separate destination
  buffers and never aliases the source.

- **Fused projections.** ttml stores Q, K and V as a single
  `qkv_linear/weight` of shape `(1, 1, (n_h + 2·n_kv)·D, H)` with Q rows
  first (`[0, n_h·D)`), then K, then V, and gate/up as a single
  `w_gate_up/weight` of shape `(1, 1, 2·I, H)` with gate rows first. The
  exporter splits these into `q_proj` / `k_proj` / `v_proj` and
  `gate_proj` / `up_proj` via `ttnn.slice`. These slices are *newly
  allocated* tensors (~`((n_h + 2·n_kv)·D + 2·I)·H·sizeof(bf16)·L` bytes
  total; ~1.2 GB for Llama-3.2-1B-Instruct) and can be freed immediately
  after `update_weights` returns.

- **Q / K row order (RoPE convention).** ttml's
  `GroupedQueryAttention` applies RoPE on Meta-style
  interleaved-pair rotary `(h_0, h_1), (h_2, h_3), …`;
  `ttml.common.utils.unpermute_proj_rows` has already converted
  HF → Meta on load. tt-transformers' default for Llama-3.2-1B
  (`use_hf_rope = False`) uses the same Meta convention. So Q / K rows
  in the exported dict are already in the consumer's order; pass
  `hf_rope = False` to `update_weights`. The exporter does **not**
  apply any row permutation. If a future consumer is built with
  `use_hf_rope = True`, the caller is responsible for permuting Q / K
  on host before re-uploading (the on-device HF ↔ Meta permutation in
  `Attention.update` currently raises `NotImplementedError`).

- **Aliasing & lifetime.** Apart from the per-layer projection slices, every
  value in the dict is a *handle* into ttml's live parameter store. Do
  not mutate ttml's parameters between the call to `weights_ref_hf_dict`
  and the call to `update_weights`. After `update_weights` returns the
  projection slices may be deallocated; the rest are owned by ttml and stay
  live as long as the ttml model lives.

- **Both bridges carry both placements.** `HostWeightBridge`
  (`ttt_remote_sync`) and `ThreadedWeightBridge` (`ttt_remote_async`) read
  every device of a sharded value and device 0 of a replicated one, and send
  them in the wire format of [§4](#4-wire-format). They differ only in
  transport and in how they write to the receiving devices.

### 3.6 Limitations

- **The same TP degree on training and rollout.** The rollout side receives
  the training layout as it is, on `[1, tp]` submeshes: device `(0, d)` of a
  rollout submesh gets the chunk of training device `(0, d)`. Nothing
  re-splits a weight, so `remote_rollout_config.tensor_parallel` must equal
  the training `tp` (1 without TP). The trainer refuses other values at
  startup, and the receiver refuses a manifest whose `mesh_shape` differs
  from its submesh.
- **Line meshes only.** TP runs on `[1, tp]` meshes on both sides.
- **No transfer in-process.** `ttml_in_process_sync` also runs with TP, but
  transfers nothing: its sampler is the trainer's TP model.
- **Tied Llama only.** The exporter requires `weight_tying=Enabled`; GRPO
  refuses Qwen3 with TP and DDP together with TP.

### 3.7 Usage

In-process (ttml model and tt-transformers model on the same Python
process and the same mesh):

```python
hf_dict = weights_ref_hf_dict(ttml_model)
try:
    ttt_model.update_weights(hf_dict, hf_rope=False)
finally:
    del hf_dict  # frees the per-layer projection slices
```

Cross-rank, via the `WeightBridge` (one process per rank, separate
meshes; the BoolQ GRPO example uses this path at a generation-batch boundary
once `weight_sync_every` optimizer steps have passed since the last push):

```python
# ttml rank
client = MPIRolloutClient(peer_rank=TTT_RANK, bridge=HostWeightBridge.init_sender(mesh=ttml_mesh, peer_rank=TTT_RANK))
client.send_weights(weights_ref_hf_dict(ttml_model), version=step)

# ttt rank — inside MPIRolloutServer.serve_forever, via TTTRolloutSampler.update_weights(weights, version):
ttt_model.update_weights(received_hf_dict, hf_rope=False)
```

End-to-end smoke tests (run under tt-run, not in CI):
- Cross-rank ttml -> TTT transfer: [`weight_transfer/test_weight_transfer.py`](../tests/python/remote_rollout/weight_transfer/test_weight_transfer.py).
- `HostWeightBridge` alone: [`weight_bridge/test_weight_bridge.py`](../tests/python/remote_rollout/weight_bridge/test_weight_bridge.py).

---

## 4. Wire format

Both weight bridges send the dict of §3 in this format: `HostWeightBridge` (`ttt_remote_sync`) and
`ThreadedWeightBridge` (`ttt_remote_async`). Rank 0 sends one manifest message for each push, then the tensor
messages of each entry, in manifest order. The bridges share one implementation
([`remote_rollout/weight_wire.py`](../sources/ttml/ttml/trainers/grpo_trainer/remote_rollout/weight_wire.py))
and differ only in transport:

| | `HostWeightBridge` (`ttt_remote_sync`) | `ThreadedWeightBridge` (`ttt_remote_async`) |
|---|---|---|
| communicator | the global context, inside the RPC weight transfer | a private duplicate, on a background thread |
| tags | 22101/22102 (manifest), 22105/22106 (tensors) | 0/1 (manifest), 2/3 (tensors) |
| weight version | in the RPC request | `"weight_version"` in the manifest |
| sender reads | the exported dict, on CQ0 | its send pads, on CQ1 |
| receiver writes | new tensors on each submesh, freed after `update_weights` | persistent pads on each submesh, on CQ1 |
| end of stream | the RPC shutdown request | an empty manifest message at close |

Every message is framed as an 8-byte length message, then the body.

The manifest is JSON:
- `mesh_shape`: the training mesh, for example `[1, 4]`.
- `entries`: one entry for each HF key, sorted by key. Each entry has a `placement`, read from the tensor's
  topology label, and exactly the fields of that placement:
  - `"replicated"` (label `Replicate` on every axis): `key`, `placement`, `shape`, `dtype`, `layout`. Every
    device holds the whole tensor, so one copy (read from device `(0, 0)`) is sent; `shape` is its shape.
  - `"sharded"` (label `Shard(dim)` on one mesh axis): `key`, `placement`, `shard_dim`, `shard_shape`,
    `shards`, `dtype`, `layout`. `shard_dim` is the tensor dim the mesh shards (2 or 3 for the Llama
    weights); `shard_shape` is one device's chunk; the whole tensor is `shard_shape` with dim `shard_dim`
    times `len(shards)`.

  A tensor sharded on more than one mesh axis is refused before the first message.

```json
{"weight_version": 12,
 "mesh_shape": [1, 4],
 "entries": [
   {"key": "model.layers.0.input_layernorm.weight", "placement": "replicated",
    "shape": [1, 1, 1, 2048], "dtype": "BFLOAT16", "layout": "TILE"},
   {"key": "model.layers.0.self_attn.q_proj.weight", "placement": "sharded",
    "shard_dim": 2, "shard_shape": [1, 1, 512, 2048], "dtype": "BFLOAT16", "layout": "TILE",
    "shards": [{"coord": [0, 0]}, {"coord": [0, 1]}, {"coord": [0, 2]}, {"coord": [0, 3]}]}]}
```

**`shards` and `coord`.** `shards` lists the devices that hold the chunks of a sharded weight, in the order
their messages follow the manifest. Each item is `{"coord": [row, col]}`, a mesh coordinate on the training
mesh; with TP the mesh is `[1, tp]`, so `[0, d]` is the `d`-th device of the row. Message `i` of the entry is
the chunk that training device `shards[i].coord` holds: chunk `d` of `tp` equal, consecutive chunks along
`shard_dim`, which is rows (`shard_dim` 2) or columns (`shard_dim` 3) `d·n/tp` to `(d+1)·n/tp − 1` of the HF
tensor, where `n` is the size of that dim. The sender lists every coordinate once, in row-major order
(`[0, 0], [0, 1], [0, 2], [0, 3]` for `[1, 4]`). Example: `q_proj` at TP 4 has `n = 2048` rows, so message 2
(`coord [0, 2]`) carries rows 1024–1535.

The receiver refuses a manifest, before it writes anything, where an entry:
- has a placement other than `"replicated"` or `"sharded"`, or not exactly the fields of its placement (for
  example a replicated entry with `shard_dim`, `shard_shape` or `shards`, or a sharded entry with `shape`);
- is sharded and `shard_dim` is not an int with `0 <= shard_dim < len(shard_shape)`;
- is sharded and `shards` does not list every coordinate of the rollout submesh exactly once;
- is sharded and `mesh_shape` is not the rollout submesh shape.

`TTTRolloutSampler.update_weights` (both backends) then checks, before any copy, that each key has the
placement tt-transformers expects: `q/k/v_proj`, `gate/up_proj`, `lm_head` and `embed_tokens` sharded on
dim 2; `o_proj` and `down_proj` sharded on dim 3; every other key replicated (§3.4).

After the manifest, the messages follow entry by entry: one message for a replicated entry, or one message for
each item of `shards`, in list order. Each message is `torch.save` of one chunk. Rank 1 writes the message of
`shards[i]` to the device at `shards[i].coord` of each rollout submesh, and the one message of a replicated
key to every device.

Because the receiver writes the chunk of training device `(0, d)` to device `(0, d)` and never re-splits it,
the rollout TP degree must equal the training TP degree (§3.6).

---

## 5. Qwen3

`_qwen3_weights_ref_hf_dict` exports a ttml `Qwen3` in the same format as
§3, with these differences. Qwen3 values are always replicated: GRPO refuses
Qwen3 with TP, so only the one-device and DDP rows of §3.1 apply.

- **Key set: `3 + 11·L`** (311 keys for Qwen3-0.6B, `L = 28`). Each layer adds
  `self_attn.q_norm.weight` and `self_attn.k_norm.weight` (QK-Norm gammas,
  `(1, 1, 1, head_dim)`) to the 9 Llama keys.
- **`head_dim` is explicit** (128 for every Qwen3 dense model), so
  `q_proj` is `(1, 1, n_h·128, H)` and `o_proj` `(1, 1, H, n_h·128)`;
  for Qwen3-0.6B that is `(1, 1, 2048, 1024)`, not `(1, 1, H, H)`.
- **Fused `kv_proj`.** ttml stores K and V as one `kv_proj/weight` (K rows,
  then V rows); the exporter cuts it into `k_proj` and `v_proj` with
  `ttnn.slice`. These are the only newly allocated values; `q_proj`, the MLP
  weights and the norms are live handles.
- **Row order.** Q/K rows and the QK-Norm gammas are interleaved per head
  (`[r0, i0, r1, i1, ...]`), which is what tt-transformers'
  `reverse_permute` produces, so the consumer uses `hf_rope=False`.
- **Tied embeddings** for Qwen3-0.6B, 1.7B and 4B (`embed_tokens` and
  `lm_head` are the same `fc` handle); an untied model exports `tok_emb`
  as `embed_tokens`.

---

## References

* HF reference implementation: `transformers.models.llama.modeling_llama`
  ([huggingface/transformers](https://github.com/huggingface/transformers/tree/main/src/transformers/models/llama)).
* ttml model definition: `ttml.models.llama.Llama`
  ([`models/llama/__init__.py`](../sources/ttml/ttml/models/llama/__init__.py)).
* ttml weight export: `weights_ref_hf_dict` in
  [`ttml/trainers/grpo_trainer/grpo_ttml_model.py`](../sources/ttml/ttml/trainers/grpo_trainer/grpo_ttml_model.py).
* tt-transformers dispatcher:
  [`Transformer.update_weights`](../../models/ttt_compat/tt/model.py).
* Cross-rank transport: `WeightBridge` in
  [`ttml/trainers/grpo_trainer/remote_rollout/weight_bridge.py`](../sources/ttml/ttml/trainers/grpo_trainer/remote_rollout/weight_bridge.py).
