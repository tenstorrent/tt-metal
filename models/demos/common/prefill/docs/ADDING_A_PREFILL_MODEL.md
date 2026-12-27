# Adding a model to the prefill runner

The disaggregated prefill runner is a **model-agnostic engine** in the common
package (`models/demos/common/prefill/`). It owns everything that is the same for
every model:

- rank topology and the per-rank contiguous layer split (pipeline parallel),
- the H2D input socket (rank 0) and the D2D inter-rank activation sockets,
- the request (unbounded, production) serving loop,
- fabric-link lease/reclaim per chunk, per-layer LayerAck, and graceful shutdown
  (the producer/scheduler closes the request stream with an all -1 PrefillMetadata
  sentinel; each rank forwards it downstream and exits — SIGKILL is the hard fallback),
- KV-chunk-table publish + WORKER_READY handshake for cache migration.

The engine never imports a model class. It selects an adapter by name
(`PREFILL_MODEL` env var) and drives the model entirely through it:

```
common/prefill/runners/prefill_runner.py ──> PrefillModelAdapter ──build_runtime──> runtime
              (engine, common)                  (you implement)        (you implement)
```

Integrating a model is two pieces, both living in **your model's own package**:

1. a `PrefillModelAdapter` subclass — a thin factory + descriptor: it says where the
   model's config / weights / trace live, how to allocate its KV cache, and how to
   build its runtime;
2. the **runtime** object your adapter's `build_runtime` returns — knows how to run a
   chunk and read/write the cache, but holds no resources itself.

The engine owns the resources and the orchestration: it allocates the KV cache (via
the adapter) and passes it into every runtime call, and it owns the loop, the sockets,
and all comms (migration publish, the LayerAck channel, shutdown). The adapter and
runtime never trigger those. Then register the adapter and run. The interfaces below
are the entire contract.

---

## 1. The adapter interface

Subclass `PrefillModelAdapter` (`models/demos/common/prefill/adapter.py`) and
implement every abstract method. Set the identity / default-path class attributes;
they are read by the engine and the producers.

```python
from models.demos.common.prefill.adapter import PrefillModelAdapter, PrefillRunParams


class MyModelAdapter(PrefillModelAdapter):
    # --- identity & defaults (class attributes) ---
    name: str                  # registry key; also the weight-cache dir prefix ({name}_{arch}_{N}dev)
    model_config: type         # static model-dimension constants (must expose FABRIC_PAYLOAD_SIZE, etc.)
    hf_model_default: str      # config.json dir; PREFILL_HF_MODEL overrides
    ttnn_cache_default: str    # TTNN weight-cache root; PREFILL_TTNN_CACHE overrides
    prefill_trace_default: str # golden trace dir (token_ids + KV); PREFILL_TRACE_DIR overrides
    default_gate_mode: str = "DEVICE_FP32"  # MoE gate mode name; PREFILL_GATE_FALLBACK_MODE overrides
    l1_small_size: int = 0     # L1_SMALL carve-out at mesh-open (only if an op routes semaphores there)
    supports_dflash: bool = False  # may PREFILL_DFLASH=1 attach the DFlash drafter to this model? The
                               # drafter is a separate checkpoint targeting ONE architecture (today only
                               # Kimi-K3 with DSpark), so leave it False unless a matching drafter exists.
    supports_packed_forward: bool = False  # does the runtime implement prefill_forward (section 2.1)? Without
                               # it, a forward of several chunks runs prefill_chunk once per chunk.
    passes_indexer_indices: bool = False  # can a pipeline split hand indexer indices between ranks? Unless
                               # supports_packed_forward_indexer_indices, the runner refuses F > 1 across ranks.
    supports_media: bool = False  # does the first rank's runtime splice media embeddings (section 2.2)? Without
                               # it, the runner refuses PREFILL_MEDIA_MAX_REFS > 0.

    def load_hf_config(self):
        """Load and normalize the HF config from PREFILL_HF_MODEL (falling back to
        hf_model_default). The engine sets `.max_seq_len` on the returned config."""

    def weight_cache_path(self, mesh_shape: tuple, sp_axis: int = 0):
        """The TTNN weight-cache dir for this model + mesh (or None if disabled).
        Mirror the layout the cache-populate run wrote so the runner reads the same files.
        `sp_axis` is the mesh axis SP runs on (the runner passes 0); raise if your model does not support it."""

    def allocate_kv_cache(self, *, mesh_device, hf_config, params: PrefillRunParams) -> KvCaches:
        """Allocate (and zero) this model's KV cache(s) on device and return them as a `KvCaches` — your
        own concrete subclass (a named struct of one or more device tensors; e.g. M3's k/v/index_k, or
        the DeepSeek family's kvpe + optional DSA index). The single place your model's KV layout is
        defined. The engine treats it as an opaque handle: it allocates it once, passes it into every
        runtime call that touches it, and frees it with the mesh at shutdown. `params` carries
        max_seq_len / mesh_shape / this rank's num_layers / num_users / ... ."""

    def build_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams):
        """Construct the model for this rank and return the runtime handle (section 2).
        The runtime is stateless w.r.t. the KV cache — it receives the engine-owned cache
        as an argument on each call. The engine calls `.compile(kv_cache)` next. `params`
        carries the resolved per-rank knobs (mesh shape, this rank's num_layers /
        first_layer_idx / is_first_rank / is_last_rank, chunk_size, num_users, max_seq_len,
        capacity_factor, num_links, gate_mode_name, kv_only_last_layer, weight_cache_path)
        — read them instead of os.environ."""
```

That is the entire adapter contract — four methods plus the attributes. The adapter is
a factory + descriptor; it performs no device work or comms itself, and it does not
hold the cache (the engine does).

Test-only metadata (HF download coordinates, reference-model classes, PCC
thresholds) is optional and only needed if you wire pytest coverage; see the
attributes and lazy `reference_*_cls` properties on `PrefillModelAdapter`. Keep the
adapter module **import-light** — no reference-modeling / device / runtime imports at
module load (do them lazily inside the methods), so importing an adapter stays cheap
for the H2D producers.

---

## 2. The runtime interface

`build_runtime` returns a runtime handle. This is where the model actually lives: the
engine compiles it, drives it per chunk, and reads a few attributes off it. The
runtime knows how to read/write the KV cache but does NOT own it — the engine
allocates the cache (via the adapter's `allocate_kv_cache`) and passes it into every
call that touches it. The engine owns the loop, the sockets, the cache lifetime, and
all comms (migration publish, LayerAck channel lifecycle, shutdown).

```python
class PrefillRuntime:  # structural contract — not a base class you must inherit
    mesh_device: "ttnn.MeshDevice"
    """The open mesh device. The engine synchronizes and closes it."""

    config: "PrefillRunParams-like"
    """An object exposing at least: chunk_size, max_seq_len, first_layer_idx,
    is_first_rank, is_last_rank. The engine reads these to drive the chunk schedule
    and the per-rank pipeline role."""

    def compile(self, kv_cache: "ttnn.Tensor") -> None:
        """Warm up / compile the model so the per-chunk loop hits no first-run cost.
        The engine calls this once, after build_runtime, with the cache it owns."""

    def make_chunk_input(self, token_ids: list[int]) -> "ttnn.Tensor":
        """Build one chunk's device input for prefill_chunk: the chunk's token IDs on
        the first rank, or a placeholder hidden-state activation on a non-first pipeline
        rank (which receives the real activation over the D2D socket)."""

    def prefill_chunk(self, input_tensor, kv_cache, *, slot_id, actual_start, actual_end, request_id=0):
        """Prefill ONE chunk into user `slot_id`'s slice of `kv_cache` (the engine-owned
        cache, passed in), in order (a chunk's KV must be written before the next reads
        it). `[actual_start, actual_end)` is the absolute KV-position range of the chunk's
        real (non-pad) tokens: actual_start is the cache write offset, and the last chunk's
        tail may be pad (actual_end < actual_start + chunk_size). Return this rank's output
        hidden state on a non-last pipeline rank, or None on the last/single rank (the
        populated cache is the output).

        `request_id` increases with every call: the runner's forward index, or `c * F + k` for chunk k of
        forward c when a packed forward runs chunk by chunk. No runtime keys on it (TODO: drop it from the
        contract); the runner ALWAYS passes it, so accept it even if unused."""

    def capture_trace(self, kv_cache) -> None:
        """OPTIONAL — implement only if your model supports segmented trace capture/replay. The
        engine calls this via `getattr(runtime, "capture_trace", None)`, once, after `compile()`
        and only when `config.use_trace` is set; a model that never traces can omit it entirely, and
        the runner then refuses PREFILL_USE_TRACE=1 instead of running eagerly.
        Must be idempotent (no-op if already captured) since the engine does not track capture
        state itself."""

    # --- REQUIRED KV-table hooks: `build_kv_chunk_table` and `kv_migration_stages`. The engine builds a
    #     chunk table on every run, so a runtime missing them fails at bringup. Keep the heavy table logic
    #     in your model's own module (a thin forwarder on the runtime), not inline here. ---
    def build_kv_chunk_table(
        self, kv_cache, path: str, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None
    ) -> str:
        """Build + serialize the KV-chunk address table for `kv_cache` (your model's block-cyclic layout)
        to `path` and return it; issue no comms (the engine publishes it). Use the shared
        `serialize_kv_chunk_table` helper (common/prefill/runners/migration.py) for the config-population +
        protobuf-serialize boilerplate; supply only your model's table builder + chunk geometry."""

    def kv_migration_stages(self, kv_cache, first_layer_idx=None, num_my_layers=None):
        """One `KvCacheStage` (common/prefill/runners/migration.py) per config of your merged table, in
        config order — the engine gathers a layout for each, on every rank, and hands them back to
        `build_kv_chunk_table` as `stage_layouts`. A single-cache model returns a one-element list
        anchored on whichever tensor it migrates, since the engine treats `kv_cache` as opaque and
        cannot pick for you. Number a stage in its own space when that is not the model's global layer
        numbering (a cache only some layers write), and map it back to model layers in your
        `build_kv_chunk_table` (see DeepSeek's `kv_table_layer_rows`).

        Return `[]` only for a cache layout with no table yet (GPT-OSS's bounded sliding cache): the
        engine then serves without a table, which it allows single-rank with both
        `PREFILL_ENABLE_MIGRATION` and `PREFILL_MIGRATION_EXPORT_TO_FILE` off, and rejects otherwise."""

    # If your merged table's second config is NOT a DSA index cache, override `cache_kind(config_id)`
    # on the ADAPTER (default: 0 = "kvpe", 1 = "index", else "other") so the producer and the
    # migration driver do not infer an index cache from the config count. Kimi-K3 publishes its KDA
    # state as configs 1 and 2 this way (models/demos/deepseek_v3_d_p/tt/kda/KDA_STATE_MIGRATION.md).
    # If a layer's cache is not on the token axis, also override `layer_position_range(layer_idx,
    # real_len)` (default `(0, real_len)`): the driver issues one /migrate per run of consecutive layers
    # with equal ranges and byte-verifies that range. Kimi-K3 returns its KDA window there.

    def set_layer_completion_sink(self, sink) -> None:
        """Register the per-layer completion sink. Required at any rank count, unless the runner runs
        with PREFILL_LAYER_ACK_D2H=1 and takes completions off the device instead. That mode needs
        `set_d2h_ack_service(service)` on the runtime; without it the runner refuses
        PREFILL_LAYER_ACK_D2H=1 right after building the runtime.

        As KV-writing layers finish, call `sink.layers_completed(layer_start, layer_end, slot_id,
        actual_start, actual_end)` for the layers `[layer_start, layer_end)` (one layer, or a span), naming
        the chunk `prefill_chunk` was given -- bind it per call rather than reading mutable state, since the
        callback fires synchronously mid-forward. The consumer retires a chunk once completions cover all of
        its KV-writing layers.

        Layer indices MUST be GLOBAL: with rank-local indices every rank reports the same layers and the
        chunk never retires. If your model enumerates only its own slice, add
        `config.first_layer_idx`; if it numbers its blocks globally at build time, pass it through."""
```

A runtime that can fail one request instead of stopping (MiniMax-M3, when an image's embeddings cannot be served)
calls `sink.chunk_failed(slot_id, actual_start, actual_end)` for that chunk, on a rank that reports its layers and no
later than that rank's last layer of it, and still reports every layer. With `PREFILL_LAYER_ACK_D2H=1` there is no
layer sink, so on the first rank with `PREFILL_MEDIA_MAX_REFS > 0` the runner passes one through
`set_chunk_failure_sink(sink)` if the runtime has it.

### 2.1 Packed forwards (optional)

Empty chunks must trail the live chunks. Each live chunk occupies a complete slot, even when the last
token only fills part of it. With tile-aligned chunk rows per SP shard, the runner automatically transfers
only the live rows of each activation plane. The backing tensor keeps its full shape and plane stride.
Treat the remaining rows as stale, including during a full trace replay with fewer live chunks. Auxiliary
segments such as indexer indices and MTP lookahead IDs still travel in full.

Use `packed_activations.py` to keep only the live rows across layers. Keep the full chunk list for routing
and acknowledgements. Warm up each supported live count before capture and restore the packed shape for
fixed-size consumers and pipeline outputs.

Adapters using the shared MoE block accept **one to eight chunks** per forward. The block skips
trailing empty chunks when each chunk maps to whole row blocks on the chosen mesh and split layout.
Otherwise it runs the ordinary schedule with padding metadata. Fully occupied splits may group chunks
when their weights and scratch buffers are compatible. The runtime warms only reachable live counts
and keeps a full-capacity trace for fallback.

With `PREFILL_FORWARD_TOKENS_BUDGET` (default `chunk_size`, a multiple of it) one forward carries
F = `forward_tokens_budget // chunk_size` chunks (`PrefillRunParams.forward_chunks`): `forward_tokens_budget`
rows. F = 1 is the `prefill_chunk` path above, unchanged. At F > 1 the runner calls `prefill_chunk` once per
non-empty chunk, each with its own slot, range, `request_id` and 12 B metadata tensor, and joins the outputs back
into the forward's layout; each call returns its chunk's activation on a non-last rank and None on the last. A
runtime that sets `supports_packed_forward = True` on the adapter gets the whole forward through `prefill_forward`
instead. At F > 1 the runner refuses a runtime whose `prefill_forward` does not match the flag:

```python
    def prefill_forward(self, input_tensor, kv_cache, chunks, request_id=0, d2h_service=None, *, metadata_msg=None):
        """One forward of `params.forward_chunks` chunks
        (`prefill_chunk.PrefillChunk(slot_id, actual_start, actual_end)`, in pack order). `input_tensor` is the
        forward's packed H2D tokens on the first rank (chip c holds slice c of every chunk's rotated tokens, in
        chunk order: `chunk_layout.pack_forward_tokens`), or the `[1, 1, forward_tokens_budget, H]` activation
        from the previous rank. Return the forward_tokens_budget-row activation on a non-last rank, None on the
        last. Size the non-first-rank placeholder input to forward_tokens_budget. Report layer completions as
        `prefill_chunk` does, once for each non-empty chunk, after that chunk's layers ran. `request_id` is as
        for `prefill_chunk`."""
```

Metadata (`prefill_chunk`), little-endian uint32: at F = 1 today's 12 B `(slot_id, actual_start, actual_end)`
record; at F > 1 tt-d-gen's `PrefillBatchMetadata`, 8 + 12 * F B: `{num_chunks, 0}` then F records, those
past `num_chunks` set to `(0xFFFFFFFF, 0, 0)`. `num_chunks` (1..F) is the forward's non-empty chunk count; the
runtime gets F chunks, the ones past `num_chunks` empty. The H2D producer must use the same F (tt-d-gen's
`max_chunks_per_batch`), as `prefill_producer.py` and `migration_driver.py` do.
`[actual_start, actual_end)` keeps its single-chunk meaning; `actual_start == actual_end` is an empty chunk
(no attention, no KV write, slot ignored). The SHUTDOWN / WARMUP sentinels fill every word with -1 / -2. Order
contract, validated on the first rank (`prefill_chunk.validate_chunks`):

- at least one non-empty chunk; empty chunks only after every non-empty one;
- a slot's chunks are one run of consecutive chunks (`actual_start` of each = `actual_end` of the previous),
  and only the run's last chunk may be partial; chunks never overlap, so a last chunk near the cache end pads
  into the cache instead of moving back over its predecessor;
- `actual_start % 32 == 0`, `actual_start < actual_end <= actual_start + chunk_size`,
  `actual_start + chunk_size <= max_seq_len`;
- runs of different slots may come in any order, and partial chunks may sit anywhere in the forward. The MoE block
  reads the bounds of each chunk from `MoEBlockPacking` and skips padding wherever it occurs. The producer puts
  partial chunks last to shorten the dispatch loop for models that use `packed_real_rows`.

Each layer completion names one chunk, on either path, so a consumer retires each chunk on its own.

When F > 1, the runner checks the adapter's capabilities before loading the model. Tracing requires
`supports_packed_forward_trace = True` (the adapter stages each
chunk's inputs before a trace replay) and `supports_packed_forward_d2h_acks = True` (it sends one 12 B
`(slot_id, actual_start, actual_end)` record per chunk per KV-writing layer through the D2H ack service, each
chunk's records in layer order). The runner's LayerAckService takes `open_chunks = F`: chunks may interleave,
and a chunk starts only while every chunk in progress has one record. An empty
position that a traced capture still runs sends `(INVALID_SLOT, 0, 0)`, the same marker as the packed H2D
metadata's empty positions; the service skips those records. Any other record on `INVALID_SLOT`, or one with an
empty range (`actual_end <= actual_start`), fails the run.

Kimi K3.1 enables `supports_packed_forward_dflash` for traced MLA DFlash2 with MTP off.
Both manifests use 2,560 tokens per chunk and reserve one private scratch slot beyond the request slots.

| Manifest | Chunks per forward | Token budget | Request slots | SC4 ring/ring performance baseline |
| --- | ---: | ---: | ---: | --- |
| `kimi_k3_1_dflash_packed.json` | 2 | 5,120 | 97 | `sc4_rr_dflash_packed` |
| `kimi_k3_1_dflash_packed4.json` (SC4 CI) | 4 | 10,240 | 94 | `sc4_rr_dflash_packed4` |

Each non-final rank forwards its accumulated FC projection in a separate D2D segment. The final
rank slices the local sequence rows by chunk before applying RoPE and writing the drafter's
sliding window. Target layers acknowledge every chunk before moving to the next layer. The
drafter acknowledges all five layers for one chunk before moving to the next chunk.
A shorter trace skips the empty tail. If only the full capture fits, the empty position writes
to the scratch slot and its completion records use `INVALID_SLOT`. The migration table exposes
only request slots.

A pipeline split that passes indexer indices between ranks (`passes_indexer_indices`, GLM-5.3's cross-layer reuse) is
refused at F > 1 too, unless `supports_packed_forward_indexer_indices = True`: the runtime's
`indexer_indices_shape()` then covers all F chunks (GLM-5.3 stacks them chunk-major along rows), `prefill_forward`
takes the upstream rank's as `indexer_indices=`, and `outbound_indexer_indices` holds its own for every chunk, so the
runner sends one index tensor per forward exactly as it does per chunk at F = 1. On any rank but the first,
`prefill_forward` takes the upstream rank's packed activation (every chunk's rows back to back on each chip) and a
non-last rank returns its own.

MTP is refused at F > 1 too, unless `supports_packed_forward_mtp = True` (GLM-5.3), eager or traced. A packed
forward then carries every chunk's MTP lookahead, chunk by chunk:

- **H2D row, per SP chip**: every chunk's ids back to back (as above), then one `num_mtp_tokens(K)`-id lookahead
  block per chunk, in chunk order: `F * (chunk_size / sp + num_mtp_tokens(K))` ids
  (`make_h2d_spec(..., forward_chunks=F)`). Block k is exactly what a one-chunk forward of chunk k sends after its
  ids; an empty chunk's block is all `MTP_PAD_TOKEN_ID`. The H2D metadata is unchanged.
- **D2D record**: the forward's chunk metadata, then one provided-levels word per chunk (empty chunks 0), which
  the first rank's runner counts from each chunk's block (`chunk_provided_levels`). At F = 1 this is today's single
  word, so the record is unchanged.
- **D2D id segments**: as at F = 1, the ids ride as two segments of the activation's service, split per chip as
  the first rank cuts its H2D row: every chunk's ids (`F * chunk_size / sp`), then every chunk's lookahead block
  (`F * num_mtp_tokens(K)`; `mtp_id_segment_specs(..., forward_chunks=F)`). The activation itself is the forward's
  hidden rows only.
- **`prefill_forward(..., mtp_tokens=, mtp_id_segments=, provided_levels=)`**: the first rank's lookahead blocks
  (`[sp, 1, F * num_mtp_tokens]`), a downstream rank's two id segments, and one provided-levels count per chunk. A
  non-last rank returns `[activation, chunk ids, lookahead ids]`. The last rank builds each chunk's MTP input from
  that chunk's ids and block alone, then runs the MTP layer packed like a trunk layer; each chunk's acks include
  its MTP layers (`layer_ack_layers`).
- **Traced** (`PREFILL_USE_TRACE=1`): the first rank keeps the lookahead blocks in a persistent buffer
  (`claim_persistent_overhang`), a downstream rank its id segments (`claim_persistent_extras`), and the last rank
  refreshes one level geometry per chunk position before each replay
  (an empty chunk provides every level). The MTP region is captured twice: "generate", replayed when any chunk
  generates a level, and "provided", when none does.

### 2.2 Media embeddings (optional)

For a model whose first rank splices media embeddings into its token embeddings, the adapter sets
`supports_media = True` (the runner checks the adapter's flag at startup) and the runtime takes `media_refs=` in
`prefill_forward` / `prefill_chunk`. What the runner passes, what it refuses, the shared splice code and how to add
a model's media module are in [`../media/README.md`](../media/README.md).

A model that also sets `supports_mtp` must follow **MTP** in [`../media/README.md`](../media/README.md); the runner
does not check it.

---

## 3. Register it

Add one line to `ADAPTER_PATHS` in `models/demos/common/prefill/adapter.py`, mapping
the model name to its adapter class as a `"module.path:ClassName"` string (imported
lazily, so the common module never imports your model at load):

```python
ADAPTER_PATHS = {
    "kimi_k3": "models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3:KimiK3Adapter",
    "my_model": "models.demos.my_model.tt.runners.adapters.my_model:MyModelAdapter",
}
```

Set `PREFILL_MODEL` explicitly or through a manifest. Under `tt-run` (which does not
propagate shell `PREFILL_*`), set it in the binding YAML's `global_env`. The same
registry feeds the pytest `variant` fixture (`tests/conftest.py`), so the adapter is
the single source of truth for both the runner and the tests.

### Per-model manifest (keeps bindings model-agnostic)

Rather than scattering `PREFILL_MODEL` and the model's knobs across every rank-binding,
put them in a per-model **manifest** in your package and point the binding at it:

```json
// models/demos/my_model/tt/runners/manifests/my_model.json
{ "env": { "PREFILL_MODEL": "my_model", "PREFILL_MAX_SEQ_LEN": "262144", "PREFILL_NUM_USERS": "86" } }
```

The manifest has two jobs, and only two: it names the model (the one thing the adapter cannot
supply, since the name is what selects the adapter), and it carries the production-shape defaults a
deployer may legitimately override per deployment — sequence length, user count, and any op-mode
flag someone would flip in the field. Everything that is a fixed property of the model belongs on
the adapter, where it can be computed and reviewed: layer count (`model_config.NUM_LAYERS`), gate
mode (`default_gate_mode`), weight/cache/trace paths, capability flags. The boundary test is whether
two deployments of the same model could legitimately want different values.

```yaml
# the binding's global_env then needs only this model reference:
PREFILL_MANIFEST: "models/demos/my_model/tt/runners/manifests/my_model.json"
```

The manifest's `env` map is applied with `setdefault` before the runner reads its config, so a
binding `global_env` value still wins. Precedence under `tt-run`: `global_env` > manifest > code
default — uniform across ranks (model/run config must be identical on every rank). NOTE: a
shell-exported `PREFILL_*` is NOT an override here — `tt-run` only passes through the
`TT_/ARCH_/WH_/TTNN_/DEEPSEEK_/MESH_` prefixes, so override via `global_env`, not the shell.

This keeps the rank-binding + mesh-graph descriptors model-agnostic shared topology config (under
`models/demos/common/prefill/runners/topology_configuration/`) — the same binding runs any model by
swapping the manifest. (The runner reads only the manifest's `env` block; see `_apply_manifest_env`.)

## 4. Validate

**Request mode + producer** — request mode is the only serving path. The runner builds the H2D service
and exports its descriptor; the producer (prefill_producer.py / the scheduler) connects by
`PREFILL_H2D_SERVICE_ID` and pushes token chunks. The shared env (`PREFILL_MODEL`, `PREFILL_SP/TP`,
`PREFILL_CHUNK_SIZE`, `PREFILL_NUM_USERS`, `PREFILL_MAX_SEQ_LEN`, `PREFILL_H2D_SERVICE_ID`) must match on
both so the byte layout agrees. `PREFILL_MAX_SEQ_LEN` sizes the per-user cache (default 16 chunks) and
must be ≥ `chunks * PREFILL_CHUNK_SIZE`, else the runner asserts when a chunk overruns a slot.

Your adapter's `allocate_kv_cache` must pass `bank_aligned=True` to the model's KV allocator, and the
allocator must call `check_kv_bank_aligned` (common/prefill/runners/kv_bank_alignment.py) on the per-device
row count, so every slot and layer starts on DRAM bank 0. Nothing enforces this for a new adapter. `PREFILL_MAX_SEQ_LEN` must be a multiple of stripes × 32 × the DRAM
bank count, where stripes is the number of devices a token row is split over (2048 for SP=8 on 8 banks).

```bash
# terminal A — runner (creates the H2D service, exports the descriptor, serves):
PREFILL_MODEL=my_model PREFILL_SP=8 PREFILL_TP=4 PREFILL_H2D_SERVICE_ID=my_prefill \
  python -m models.demos.common.prefill.runners.prefill_runner

# terminal B — producer (pushes 11 chunks from the golden trace):
PREFILL_MODEL=my_model PREFILL_SP=8 PREFILL_TP=4 PREFILL_H2D_SERVICE_ID=my_prefill \
PREFILL_PRODUCER_CHUNKS=11 \
  python -m models.demos.common.prefill.runners.prefill_producer
```

**KV PCC** — validate prefill writes correct KV. The producer reads the KV back device-lessly and PCCs
vs the golden trace, which reads the KV chunk table + device map the runner always publishes: run the
runner with `PREFILL_ENABLE_MIGRATION=0` (the default, so the table stays on disk) and the producer with
`PREFILL_PRODUCER_CHECK_PCC=1`. Full two-terminal
recipe in `docs/PREFILL_MIGRATION_TESTING.md` Gate 1. The runner PCCs nothing on any path — it publishes
the table and the device map, and every read-back runs in the reader's own process. The producer's reader
calls the adapter's optional `read_slot_kv_and_check_pcc` before the MLA fallback. It receives
`table, device_map, slot_id, real_len, trace_dir` plus the keyword arguments `read_chunks`, `rank`,
`num_ranks` and `checks`. Return the minimum PCC for each cache. To include per-layer limits
in the rank verdict, set `kv_check_type` to the class that collects them. The producer creates one
instance per validation run. Standalone reads pass `checks=None` and must enforce the same limits.

Set `logical_context_tokens` when physical cache alignment pads beyond the usable context.
Set `requires_exact_prefix` for snapshot state that can resume only from the committed end of a
slot. The producer then keeps continuation boundaries aligned to migration records and rejects a
truncated reference. Set `verify_layer_completions` to require a complete acknowledgement drain in
verification runs. For hybrid caches override `check_output_finite` to scan the terminal state after
the ranks finish the shutdown handshake. The default scans the final KV layer.

**Live migration** — `PREFILL_ENABLE_MIGRATION=1` hands the same table to a migration worker instead
and blocks on its ready, so the endpoint must be up (see
`deepseek_v3_d_p/tt/runners/kv_migration_setup.py`).

## Checklist

- [ ] Adapter implements every abstract `PrefillModelAdapter` method (incl.
      `allocate_kv_cache`); `name`, `model_config`, and the default paths are set.
- [ ] `build_runtime` returns a runtime satisfying the section-2 interface (cache
      passed in, not stored).
- [ ] No reference-modeling / heavy imports at module load (lazy inside methods).
- [ ] Registered in `ADAPTER_PATHS` (`models/demos/common/prefill/adapter.py`).
- [ ] Weight cache populated; golden trace staged.
- [ ] Request-mode producer PCC run passes (`PREFILL_PRODUCER_CHECK_PCC=1`), which reads back the KV chunk table the runner always builds; the live-migration publish exercised too if your model uses it.
