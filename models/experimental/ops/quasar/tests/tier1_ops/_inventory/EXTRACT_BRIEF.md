# Extraction brief (Phase 2) — shared by every cluster agent

Static analysis only. ttnn cannot be imported on this machine: do NOT run pytest or any python
that imports ttnn/torch-model code. Read code.

## Goal
Enumerate every ttnn op call (full argument signature) that the **tier-1 CI tests of your cluster**
execute, as JSON records in the format of `SCHEMA.md` (same directory — read it first).
Output: `_inventory/extract/<cluster>.json`; validate with
`python3 -c "import json; json.load(open(PATH))"`.
Reference output from the calibrated pilot: `_inventory/extract/gpt_oss.json` (look at a few records
to match style; its op recall against a real graph capture was 36/38 ops, 39/40 signatures).

## Inputs
- `_inventory/manifest.json`: entries whose `clusters` contain your cluster. `invocations` give the
  pytest files, `-k`/`-m` filters, `--ignore`/`--deselect`, env vars (HF_MODEL → config.json dir,
  MESH_DEVICE, model-specific knobs); `skus` give the hardware. Files prefixed `tt-transformers:` are in
  the external checkout at `manifest.json["tt_transformers_checkout"]`.
- SKU → arch / mesh: wh_n150 WH 1x1, wh_n300 WH 1x2, wh_llmbox(_perf) WH T3K 8 chips, wh_galaxy(_perf)
  WH 32 chips, bh_p150 / bh_p150b_civ2 BH 1x1, bh_p300 BH 2 chips, bh_quietbox_2 BH 4 chips,
  bh_galaxy BH 32 chips, bh_sc1(_high_power) BH galaxy via multihost, bh_sc4(_high_power) 4 BH galaxies.
  The exact mesh shape a test opens comes from ITS fixtures — resolve it (see below), don't assume.

## Decide coverage FIRST (lessons from the pilot)
Before tracing ops, determine which test functions/params actually run in CI for each SKU:
1. Mesh selection fixtures/helpers (e.g. `parametrize_mesh_with_fabric`, `mesh_device` indirect params,
   MESH_DEVICE env): under `CI=true` many pick the largest mesh that fits. Galaxy may open (4,8) not (8,4).
2. Skip gates: `skipif(os.environ.get("CI") == "true")`, `run_in_ci`, `is_blackhole()/is_wormhole_b0()`
   vs the SKU's arch, device-count gates, model-variant gates (e.g. expert count / layer count / config
   flags that make a path unreachable for THIS model's config.json), `-m` markers, `-k` expressions.
3. Weight-dependent tests: CI may skip loading weights (e.g. `--skip-model-load`, random weights) —
   shapes are unaffected, note it.
Write the resulting covered/skipped test list into the JSON `notes` (brief).

## Tracing rules
- Trace from each covered test into model code down to every `ttnn.*` call, including
  `ttnn.experimental.*`, `ttnn.transformer.*`, tensor operator overloads, and ttnn calls inside helper
  utilities (models/common, ttt_compat, tt_dit/utils, ...). Resolve config choosers (program configs,
  memory configs, compute kernel configs) to the concrete branch for each (mode, seq_len, mesh, arch).
- Shapes: resolve numerically from config.json + test params, PER-DEVICE after mesh sharding. Shapes
  that depend on tokenized prompts etc. → `expr` + confidence `unresolved` (pick a plausible default in
  `notes`).
- Normalize op names to the canonical alias: `ttnn.mul`→`ttnn.multiply`, `ttnn.sub`→`ttnn.subtract`,
  `ttnn.div`→`ttnn.divide`; keep in-place variants (`ttnn.add_`) distinct.
- `multi_device` only for CCL-like / mesh-aware ops (see SCHEMA); fill the `ccl` block.
- Do NOT record: `ttnn.generic_op` (list in `skipped`), from_torch/to_torch/as_tensor/deallocate/
  to_device/from_device, trace capture/execute, semaphore/event/global-CB creation, config constructors,
  host-only helpers. DO record to_memory_config, to_layout, typecast, reshape/view, i2s/s2i, clone, etc.
- Collapse identical records (same op + encoded args/kwargs + mesh); list all sources.

## Sub-agents
Only for large clusters, and at most 3 helpers. If you split by subsystem, give each helper the tensor
specs at its module boundaries (input/output dtype, layout, memory config, shape) that you resolved, so
specs are not guessed independently on each side; you own the final merge.

## Reply
<= 300 words: record count, distinct ops (list), covered vs skipped tests (why), confidence breakdown,
biggest uncertainties, and anything that would change the brief for other clusters. Do not paste JSON.
