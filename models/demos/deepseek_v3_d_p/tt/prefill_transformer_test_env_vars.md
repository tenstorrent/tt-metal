# Environment variables for `test_prefill_transformer.py`

This documents the main environment variables reachable from
`models/demos/deepseek_v3_d_p/tests/test_prefill_transformer.py` — the test file
itself, its `conftest.py`, and the helper modules it imports.

## How env vars get resolved

The test runs the **`DSV3` variant** by default (from `tests/model_variants.py`).
Several env var *names* are indirected through the variant definition — that's why
the DSV3 run uses `DEEPSEEK_V3_HF_MODEL`, `TT_DS_PREFILL_TTNN_CACHE`, and
`TT_DS_PREFILL_HOST_REF_CACHE`. For the Kimi variant the same roles map to
different names (see the Kimi section).

The three reference sources for PCC checks are tried in priority order:

1. **On-disk golden trace** (`DEEPSEEK_V3_TRACE_DIR`)
2. **Reference cache** (`TT_DS_PREFILL_HOST_REF_CACHE`)
3. **Live HF model computation**

---

## Tier 1 — paths/data that matter to run the test

### `DEEPSEEK_V3_HF_MODEL`  (`variant.env_var`)
Path to the HF model dir (weights + `config.json` + `*.index.json` + tokenizer).
Drives the `model_path`, `hf_config`, `state_dict`, and `tokenizer` fixtures.
If unset/invalid it falls back to `default_local_path` → `shared_path`
(`/proj_sw/user_dev/deepseek-ai/DeepSeek-R1-0528`) → **auto-download from HuggingFace**.

### `TT_DS_PREFILL_TTNN_CACHE`  (`variant.ttnn_cache_env`)
Directory for cached TTNN weight tensors (`.tensorbin`). First run dumps converted
weights; later runs load directly, skipping torch conversion. Subdir is
`{variant}_{bh|wh}_{Ndev}`. Fallback: `<model_path>/tensor_cache_...`.

### `TT_DS_PREFILL_HOST_REF_CACHE`  (`variant.ref_cache_env`)
Directory of cached **PyTorch reference outputs** (`.pt`, keyed by
weight/input/isl/layers/experts/padding). Used as reference source #2 for PCC checks
so it doesn't recompute the HF forward each run.
Fallback: `/tmp/deepseek_v3_d_p_transformer_ref_cache`.

### `DEEPSEEK_V3_TRACE_DIR`
Base dir for pre-computed **golden debug traces** (safetensors) — reference source #1
(highest priority, via `find_trace_dir`/`TRACE_LOOKUP`).
Default `/mnt/MLPerf/deepseek-prefill-cache`. Only used for pretrained + 256-expert
configs; the trace is chosen by `(input_source, padding_side)` and an isl that is either
an exact match or the smallest available trace `>= isl_total` (sliced down — see
"Arbitrary ISL via trace slicing" below).

#### How the trace directory is located (it is a fixed lookup, not a search)

`DEEPSEEK_V3_TRACE_DIR` is only the **base** directory. The code never scans/globs
inside it to "find" a matching trace — the subdirectory names are hardcoded, and a trace
is chosen by dictionary lookup with an isl fallback (exact key match, else the smallest
registered trace whose key length is `>= isl_total`, then sliced).

**Step 1 — the base path**. The env var replaces the leading path; the subdirectory
names are baked in:

```python
TRACE_DIR_BASE = Path(os.getenv("DEEPSEEK_V3_TRACE_DIR", "/mnt/MLPerf/deepseek-prefill-cache")).resolve()
LONGBOOK_QA_ENG_5120  = TRACE_DIR_BASE / "longbook_qa_eng_prefill_5120_nopad"
LONGBOOK_QA_ENG_25600 = TRACE_DIR_BASE / "longbook_qa_eng_prefill_25600_nopad"
LONGBOOK_QA_ENG_56320 = TRACE_DIR_BASE / "longbook_qa_eng_prefill_56320_nopad"
```

Two shared filesystems, different layouts; the in-code default targets the first:

| filesystem | traces sit | native lengths |
|---|---|---|
| `/mnt/MLPerf/deepseek-prefill-cache` (CIv1, mounted `:ro` by `blackhole-e2e-tests-impl.yaml`) | in the base | 5120, 25600 |
| `/mnt/models/deepseek-prefill-cache` (Exabox, Blaze/Galaxy `mpirun`) | under `golden/` | 5120, 56320 |

**Step 2 — the lookup table**. The key is the tuple
`(input_source, isl_total, padding_side)`, where `isl_total` is the trace's native
(generated) sequence length:

```python
TRACE_LOOKUP: dict[tuple[str, int, str], Path] = {
    ("longbook_qa_eng", 5120,  "right"): LONGBOOK_QA_ENG_5120,
    ("longbook_qa_eng", 25600, "right"): LONGBOOK_QA_ENG_25600,
    ("longbook_qa_eng", 56320, "right"): LONGBOOK_QA_ENG_56320,
}
```

**Step 3 — `find_trace_dir`**. Requires `use_pretrained` is True **and**
`n_routed_experts == 256` (traces were captured from the full pretrained DeepSeek-R1,
so they are invalid for random-weight or reduced-expert runs), and the directory must be
"ready" (physically exists **and** contains `metadata.json`). It returns
`(trace_dir, lookup_isl)` or `None`, resolving in two stages:

1. **Exact match** — `TRACE_LOOKUP.get((input_source, isl_total, padding_side))`; e.g.
   `("longbook_qa_eng", 5120, "right")`. Normally no slicing.
2. **Arbitrary-ISL fallback** — if there is no exact match, pick the **smallest ready
   trace with the same `(input_source, padding_side)` whose key length is `>= isl_total`**.
   The caller then slices the first `isl_total` positions. So asking for `longbook_qa_eng`
   at `isl=25000` with only a `56320` trace present resolves to the `56320` trace, sliced
   to `25000`.

### Arbitrary ISL via trace slicing

`test_prefill_transformer.py` supports **any requested `isl_total`** as long as a trace
with the same `(input_source, padding_side)` and a **native isl `>= isl_total`** exists.
When the matched trace is longer than requested, `slice_debug_trace()` truncates it to the
first `isl_total` positions.

This is **exact** for causal, `*_nopad` prefill traces: a transformer's per-layer decoder
output and KV-cache entry at position `i` depend only on positions `0..i` (causal
attention + absolute-position RoPE), so they are identical whether the full sequence or
just its first `isl_total` tokens are prefilled. The per-layer hidden-state PCC and the
KVPE PCC checks therefore remain valid on the sliced reference.

**Note:** the trace's stored `logits` / `next_token_id` belong to the *full* sequence's final
position. `logits.safetensors` is not read at all: the prefill transformer has no norm / LM-head /
sampling tail (the populated KV cache is its output). On a **full-model, unsliced** run the test
derives the first token on the host (final norm + LM head on the CPU over the last layer's hidden
state) and compares it with the trace's `next_token_id` (from `metadata.json` or
`output_metadata.json`); a trace that records neither logs N/A and does not fail, and a sliced
trace skips the check.

Requesting an `isl_total` **larger** than every available trace still yields no trace
(the test then falls back to reference cache / live HF compute).

**Step 4 — reading the trace** (`load_debug_trace`, line 941+). Once a directory passes,
the loader reads by **fixed filenames/keys**, not by searching:

- `metadata.json` → `token_ids` and `n_layers`.
- Hidden states: per-layer files `hidden_states/layer_{i}.safetensors`
  (key `decoder_output_layer_{i}`) **or** a flat `hidden_states.safetensors` — per-layer
  is used if the `hidden_states/` subdir exists.
- KV cache: `kv_cache/layer_{i}.safetensors` or flat `kv_cache.safetensors`, preferring
  the key `kv_post_transform_layer_{i}` and falling back to `compressed_kv_layer_{i}`
  (with a warning that PCC will be unreliable).
- A `logits.safetensors`, if present, is ignored.

**What this means for you:**

- To point at a custom trace location, set `DEEPSEEK_V3_TRACE_DIR` to a base dir that
  **contains the exact hardcoded subdirectory names** above — e.g.
  `$DEEPSEEK_V3_TRACE_DIR/longbook_qa_eng_prefill_5120_nopad/metadata.json`.
- If no trace matches your `(input_source, padding_side)` with a native isl `>= isl_total`,
  **no trace is used regardless of the env var** — the test falls back to the reference
  cache / live HF compute.
- `DEEPSEEK_V3_TRACE_DIR` covers only the table above. The `variant_default` PCC rows instead read
  `variant.test_prefill_trace_default` — a hardcoded adapter path, with no env override here.

### `HF_HOME`
HuggingFace cache dir used for the auto-download fallback (weights, config, tokenizer).
Default `~/.cache/huggingface`.

---

## Tier 2 — optional behavior toggles

### `TT_DS_PREFILL_INFINITEBENCH_CACHE`
Where the InfiniteBench subset is cached. Needed whenever a `longbook_qa_eng` run tokenizes:
the smoke rows, and any pcc run where no golden resolved. Falls back under `HF_HOME`.

### `TT_DS_PREFILL_DEBUG_TOKEN_COUNT`
`1/true/yes` enables a token-count debug path inside the MoE block (`tt_moe.py`).

### `PREFILL_REF_ATTN`
Attention backend for the host reference forward (`utils/transformer_helpers.py`). Default `eager`,
which every PCC path assumes; set `sdpa` for golden generation past ~55k tokens, where eager's
`[heads, seq, seq]` score matrix does not fit.

### `PREFILL_TORUS_XY_CERTIFIED`
Set to `1` on a cabling-certified Galaxy allocation to run the wrapped-fabric cases (`FABRIC_2D_TORUS_XY`,
or `FABRIC_2D_TORUS_X` for a 4x4 stage descriptor) that CI otherwise skips on Galaxy. Requires an explicit
`TT_MESH_GRAPH_DESC_PATH`; if it is unset while such a case is collected, `conftest.py` exits with code 2.

### `MESH_DEVICE`
If `TG`/`GALAXY`, the code treats the device as a Galaxy (`is_tg` in `perf_utils.py`).

### `PREFILL_SUMMARIES`
Root dir for CI summary files, one per-kind subdir: `PREFILL_SUMMARIES/pcc` (per-run PCC markdown),
`PREFILL_SUMMARIES/perf` (chunk-timing tables). One file per parameterized run; a CI step globs a subdir
and concatenates into `$GITHUB_STEP_SUMMARY`. Default `/tmp/prefill_summaries_<user>`. (PCC PNG plots are
separate and still go to the trace dir, not here.)

### `DEEPSEEK_V3_MLA_REF_CACHE`  (`variant.mla_ref_cache_env`)
MLA-layer reference cache dir. Primarily exercised by `test_mla.py`, defined on the variant.

---

## Tier 3 — CI-only (no effect on a normal local run)

### `GITHUB_ACTIONS`
When **unset** and a trace dir exists, the test does an extra local-only branch
(line 826). Set by CI.

### `EXPECT_NUM_TESTS`
Optional guardrail: warns (never fails) if collected test count ≠ this. Inert unless set.

### `GITHUB_STEP_SUMMARY`
Path where the above warning is also appended (CI job summary).

### `CI` / `TT_GH_CI_INFRA`
`CI=true`, or `TT_GH_CI_INFRA` being set to any value, marks a CI run: test-defined `uncollect_if`
deselections apply (e.g. `test_ds_prefill_transformer` keeps only the `DEVICE_FP32` gate mode), and on
Galaxy wrapped (ring/torus) fabric cases are skipped unless certified (see `PREFILL_TORUS_XY_CERTIFIED`).

---

## Kimi variant equivalents (only if you run the `kimi_k2_7` variant)

Same roles as the DSV3 names above:

- `DEEPSEEK_V3_HF_MODEL` → `KIMI_K2_7_HF_MODEL`
- `TT_DS_PREFILL_TTNN_CACHE` → `TT_KIMI_PREFILL_TTNN_CACHE`
- `TT_DS_PREFILL_HOST_REF_CACHE` → `TT_KIMI_PREFILL_HOST_REF_CACHE`
- `DEEPSEEK_V3_MLA_REF_CACHE` → `KIMI_MLA_REF_CACHE`

---

## Mistral variant equivalents (only if you run the `mistral_small_4` variant)

Same roles again:

- `DEEPSEEK_V3_HF_MODEL` → `MISTRAL4_HF_MODEL`
- `TT_DS_PREFILL_TTNN_CACHE` → `TT_MISTRAL4_PREFILL_TTNN_CACHE`
- `TT_DS_PREFILL_HOST_REF_CACHE` → `TT_MISTRAL4_PREFILL_HOST_REF_CACHE`
- `DEEPSEEK_V3_MLA_REF_CACHE` → `MISTRAL4_MLA_REF_CACHE`

`TT_MISTRAL4_PREFILL_TTNN_CACHE` has no default — point it at a writable directory of your own.

---

## NOT used by this test

A large `PREFILL_*` family exists in this module
(`PREFILL_HF_MODEL`, `PREFILL_TTNN_CACHE`, `PREFILL_NUM_LAYERS`, `PREFILL_SP`/`PREFILL_TP`,
`PREFILL_STANDALONE_CHUNKED_*`, `PREFILL_CHUNK_SIZE`, `PREFILL_MIGRATE_*`, `PREFILL_STRESS_*`,
`PREFILL_H2D_*`, `MIGRATION_DONE_FILE`, `DEEPSEEK_PREFILL_TRACE_DIR/PT`, etc.), and
`TT_PREFILL_DUMP_LAYERS` / `TT_PREFILL_DUMP_DIR` (`LayerOutputCapture` in test_prefill_transformer_chunked.py: a real
prompt's layer outputs for the sparse MLA real-data perf test).

These belong to the multi-process prefill runner (`tt/runners/*`) and the
chunked/migration/stress tests — they are **not** read by `test_prefill_transformer.py`,
so setting them here has no effect. Note the runner uses `PREFILL_TTNN_CACHE` /
`PREFILL_HF_MODEL` while this test uses the `TT_DS_PREFILL_*` / `DEEPSEEK_V3_HF_MODEL`
names — don't confuse the two families.

---

## Minimal working example (DSV3)

```bash
TT_DS_PREFILL_TTNN_CACHE=/mnt/models/DeepSeek-R1-0528-Cache/DeepSeek-R1-0528-Cache-prefill_secure \
DEEPSEEK_V3_HF_MODEL=/mnt/models/deepseek-ai/DeepSeek-R1-0528 \
TT_DS_PREFILL_HOST_REF_CACHE=/mnt/models/deepseek-prefill-cache/golden/ \
pytest models/demos/deepseek_v3_d_p/tests/test_prefill_transformer.py
```

The effective working set for this test is: `DEEPSEEK_V3_HF_MODEL`,
`TT_DS_PREFILL_TTNN_CACHE`, `TT_DS_PREFILL_HOST_REF_CACHE` (+ optionally
`DEEPSEEK_V3_TRACE_DIR` and `HF_HOME`).
