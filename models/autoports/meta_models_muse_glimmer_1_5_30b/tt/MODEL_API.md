# What the model offers the vLLM adapter

`tt/generator_vllm.py` translates the TT plugin's calls into the calls below and owns everything that is not device
work: request seeds, page-table bookkeeping, alignment, statistics. `tt/standin.py` implements the same interface on
the host and checks every rule marked **[checked]**. The adapter loads the class named in `MUSE_GENERATOR`
(default `models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator:Generator`).

All arrays are numpy. `B` = decode rows of the call, `W` = page-table width (`ceil(max_seq_len / block)`).

```python
class Generator:
    decode_batch_sizes = (1, 16)      # traces that exist after warmup; the largest is max_batch
    prefill_align = 32                # divides the block size; `start` is a multiple of it
    fabric_config = {...}             # class attribute, kwargs of ttnn.set_fabric_config, applied before the mesh opens

    @classmethod
    def build(cls, hf_config, mesh_device, *, max_batch, max_seq_len) -> "Generator"
    def allocate_kv(self, num_blocks: int, block: int, table_width: int) -> None
    def warmup_prefill(self, trace: bool) -> None     # called untraced for both first, then traced
    def warmup_decode(self, trace: bool) -> None
    def prefill(self, rows: list[PrefillRow], device_sampling: bool) -> list[int | np.ndarray | None]
    def decode(self, step: DecodeStep) -> handle      # submits, never waits
    def read_start(self, handle) -> (host_handle, events)      # non-blocking copy, events for ttnn.event_synchronize
    def read_finish(self, host_handle) -> np.ndarray  # tokens [B] int, or logits [B, vocab] fp32
    def close(self) -> None                           # traces released while the mesh is open
```

## KV
- One pool of `num_blocks` blocks of `block` tokens (served with 128, serve/launch.sh); every layer, sliding ones too, uses the same block ids.
  Position `p` of a row lives in block `table[row, p // block]`, at `p % block`. Block 0 is vLLM's null block: never
  written, and table entries past a row's length are 0 or stale ids inside the pool. Reading them is harmless,
  writing through them is not.
- A block shared by several requests (prefix cache) is only ever read. **[checked]**

## Prefill: `PrefillRow(tokens, start, end, blocks, sample, params, seed, slot)`
- Compute `tokens[start:end]` at absolute positions and write their KV. `tokens` holds the whole history `[0, end)`;
  `[0, start)` is already in the KV, written by this or by another request. **[checked]**
- `start` is a multiple of `prefill_align`; `end` is anything. `end - start` is at most `max_num_batched_tokens` +
  `prefill_align` - 1 from the server, but any length must work. Rows come by ascending `start`; one may read
  blocks that an earlier row of the call writes (tt/packing.py decides which run together).
- `sample=False`: a chunk that does not finish its prompt. Write the KV, skip the head, return `None`.
- `sample=True`: `device_sampling` returns the token drawn with `params`, `seed` at index `end`; otherwise the
  last position's final logits `[vocab]` fp32, after the softcap.
- Blocks. The plugin has no asynchronous prefill.

## Decode: `DecodeStep(batch, inputs, table, dirty, sampling, device_sampling)`
- `batch` is one of `decode_batch_sizes`.
- `inputs = (tokens[B], positions[B])`: load the resident token and position; -1 marks an idle row. `None`: the device
  goes on from its own state: the token it sampled, the position it advanced. The host values are a step behind then
  and are not passed.
- Each step consumes the resident token at the resident position, writes that one KV position, advances the position
  by one and, with `device_sampling`, writes the sampled token into the resident token input. **[checked]**
- **An idle row writes no KV**, not even through a stale table row. **[checked]**
- `table [max_batch, W]` int32 is the host mirror of the device's single table, shared by all batch sizes; `dirty` lists
  `(row, first, last)` column ranges that changed since the previous decode call. At 16 rows some row crosses a block
  every other step, and the whole table is 2 MB at 1M tokens with 32-token blocks: upload only the ranges.
- `sampling`: row parameters to load (`SamplingRows`: temperature, top_k, top_p, seed uint64, each `[B]`), or `None` to
  keep them. The draw for the token at index `i` is `sampling_ref.uniform(seed, i)`, `i` = the consumed position + 1:
  a function of the seed and the position only, never of slot, batch or earlier draws. **[checked]**
- `tt/sampler.py` implements this rule (serve/SAMPLER.md); it wants raw logits, before the softcap.
- `device_sampling=False`: `read_finish` returns final logits; the next call always brings `inputs`.
- `read_start` / `read_finish` may run after later `decode` calls were submitted (async scheduling keeps two steps in
  flight): the output of step N must survive step N + 1. **[checked]**

## What the adapter does not need
No per-slot state: rows may move between any two calls, and then `inputs`, `table` and `sampling` are reloaded. No
penalties, logprobs, min_p or grammar on the device: the plugin routes such steps to the host sampler, which only needs
the logits. No context limit below `max_seq_len`.
