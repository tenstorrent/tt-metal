# Saved evidence of FastH3 task 1909, broker job 317 (tag proj1, box yyz2-d30u08)

Asked for by ltx-rt-mac. Collected 2026-12-14 from saved files only: no device job, no new measurement.
Job 317: encoder-only test of `pre_block.proj` of the H3 voice encoder, tree bd1364aa100a, rc 0, 81 s, 1 test passed.
The box's `out/proj1/loc.jsonl` and the local `tt-project/t1909/proj1.loc.jsonl` have the same sha256 (dcf5fe7de80c...).

| File | What | Source |
|---|---|---|
| `job317-loaded-modules.txt` | The loaded-module list as the job wrote it: 162 lines `<sha256>  <path>` | box `out/proj1/loaded-modules.sha256`; its sha256 equals the digest in row 1 (`load`) |
| `job317-loaded-modules.json` | Source, checks against the tree manifest, the 5 named modules and 6 native libraries of the rows | rows 0, 1, 77 |
| `job317-manifests/tree-bd1364aa100a.sha256` | Tree manifest, 643 files | box copy; sha256 equals row 0 `tree_sums` |
| `job317-manifests/flash1909.sha256` | Staged files: 2 drivers, job script, 2 input files | box copy; in no row |
| `job317-manifests/cache-*.before/.after.sha256` | Device weight cache lists (175 files), same before and after | box `out/proj1/`; digests in rows 0 and 77 |
| `job317-manifests/loc-manifest-rows.json` | Rows 0 (`prov`), 1 (`load`), 77 (`prov_end`) and the 5 `input` rows, whole | `proj1.loc.jsonl` |
| `job317-manifests/SHA256SUMS` | sha256 of the files above | made here |
| `job317-bindings.json` | `fixture`, `effective_compute`, `layout`: each record present / absent / from_source_not_recorded, with file and row or line | rows, run log, driver source, broker log |
| `job317-isfinite.json` | NaN / +inf / -inf counts of all 80 tensors in the 5 saved output files, file sizes and sha256 | one CPU-only torch run on the box |
| `job317-box-copies/` | Run log, `job.sh`, `job.env`, `loc.jsonl`, SHA256SUMS | box copies, for checking the line numbers cited |

## Result of the isfinite check
All 5 files (randn60800, randn60801, randn800, randn60000, voice.wav), 16 tensors each (4 runs x proj ch0, proj ch1,
mean, logs), 371712 values: 0 NaN, 0 +inf, 0 -inf. All 80 tensor sha256 equal the ones in the run rows.

## Absent (not recorded by the job)
- Compute kernel config (math fidelity, fp32 accumulation, approx mode), weight and output dtype, any op keyword other
  than the program config.
- Tensor layout (tile or row-major), memory config, shard spec, output padded shape, weight logical shape.
- Program hash or kernel identity: only the count of new program-cache entries around the op.
- A read-back of the fabric payload size (4352 B is a text literal of the driver) and of l1_small.
- Mesh-coordinate to chip map; the full process environment (11 variables are recorded).
- A manifest of the build folder; a module list taken after the encodes (the list is from load time).
- The fixed-shape arm's rows past the voice's own length were never saved, so the isfinite check cannot cover them.
- 7 loaded tree files and 62 build files are not in the tree manifest (their sha256 are in the module list only).
