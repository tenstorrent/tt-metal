# tier1_ops inventory record schema

Static analysis (no graph capture) of the tier-1 model tests listed in
`tests/pipeline_reorg/models_{e2e,unit}_tests.yaml` (`tier: 1`). `manifest.json` lists every
tier-1 CI entry, its SKUs (and mesh shape), env vars, pytest invocations with their
`-k` / `-m` / `--ignore` / `--deselect` filters, and the expanded test files grouped by
model cluster. Files prefixed `tt-transformers:` are in the pinned external tt-transformers
checkout (path in `manifest.json["tt_transformers_checkout"]`).

Each extraction agent writes `_inventory/extract/<cluster>.json`:

```jsonc
{
  "cluster": "gpt_oss",
  "records": [ <record>, ... ],
  "skipped": [ {"op": "ttnn.generic_op", "source": "path:line", "reason": "..."} ],
  "notes": "free text: what could not be resolved, assumptions, coverage gaps"
}
```

## record

```jsonc
{
  "op": "ttnn.matmul",            // fully qualified python callable as the model calls it.
                                  // Operator overloads are normalized: a+b -> ttnn.add,
                                  // a*b -> ttnn.multiply, a-b -> ttnn.subtract, a/b -> ttnn.divide,
                                  // t[...] -> ttnn.Tensor.__getitem__ (records the slices).
  "source": "models/demos/gpt_oss/tt/mlp.py:123",   // the ttnn call site
  "reached_from": ["models/demos/gpt_oss/tests/unit/test_mlp.py::test_mlp[prefill_128-1x4]"],
  "models": ["gpt-oss-120b"],      // manifest "model" values whose tier-1 tests reach it
  "phase": "decode",               // free tag: prefill / decode / vision / vae / text_encoder / setup ...
  "mesh": {"shape": [1, 4], "skus": ["bh_quietbox_2"]},   // mesh the test runs on (per sku)
  "multi_device": false,           // true ONLY when the op's behaviour depends on >1 device:
                                   // CCLs (all_gather*, reduce_scatter*, all_reduce*, all_to_all*,
                                   // point_to_point, send/recv, fused matmul+CCL ops, ring/joint SDPA
                                   // with ring exchange, mesh_partition, neighbor_pad_async ...).
                                   // Ops on per-device shards are single-device: record PER-DEVICE shapes.
  "ccl": {                          // only when multi_device
     "cluster_axis": 1, "topology": "Linear|Ring", "num_links": 1, "dim": 3,
     "ring_size": 4                 // devices along the op's axis
  },
  "args":   [ <value>, ... ],       // positional args, encoded as below
  "kwargs": { "name": <value> },
  "outs":   [ <tensor spec> ],      // expected output spec(s) if derivable, else []
  "count_hint": "per layer x 36 layers x decode steps",  // optional, rough frequency
  "confidence": "resolved|inferred|unresolved",
  "notes": "how shapes were resolved; which branch of a config chooser was taken; etc."
}
```

## value encodings (same as `../qwen3_vl_ops/graph_case.py` CASES)

| k | meaning | fields |
|---|---|---|
| `t` | tensor | `shape` (per-device ints), `dtype` (`BFLOAT16`, `BFLOAT8_B`, `BFLOAT4_B`, `FLOAT32`, `UINT32`, `INT32`, `UINT16`, `UINT8`), `layout` (`TILE`/`ROW_MAJOR`), `mem` (memory spec) |
| `tlist` | list of tensors | `v`: [tensor specs] |
| `mem` | memory config argument | memory spec fields + `"k": "mem"` |
| `cfg` | program/compute config | `kind` (ttnn class name, e.g. `MatmulMultiCoreReuseMultiCast1DProgramConfig`, `WormholeComputeKernelConfig`, `SDPAProgramConfig`), `fields` {ctor kwargs} |
| `dtype` | dtype argument | `v` |
| `layout` | layout argument | `v` |
| `acts` | fused activation(s) | `v`: ["silu", ...] |
| `lit` | python literal (int, float, bool, str, list, None) | `v` |
| `slices` | `__getitem__` key | `v`: [[start, stop, step], ...] |
| `expr` | **only when unresolved**: symbolic value | `v`: "seq_len // 32" |

memory spec: `{"layout": "INTERLEAVED|HEIGHT_SHARDED|WIDTH_SHARDED|BLOCK_SHARDED|ND_SHARDED",
"buffer": "DRAM|L1", "shard": null | {"grid": [[x0,y0,x1,y1], ...], "shape": [h, w],
"orientation": "ROW_MAJOR|COL_MAJOR"}}`

Program configs that the op picks automatically (no `program_config` passed) are recorded
as absent; note in `notes` when the auto-selection is shape-dependent.
`compute_kernel_config` IS recorded (as `cfg`) — unlike the graph capture, static analysis can see it.

## Distinctness

Emit one record per distinct (op, arg/kwarg encoding, mesh) combination reached, not one per
call site execution. Different call sites with identical encodings may be merged by listing
all sources in `source` as `"a.py:1; b.py:7"`.
