# TTNN weight-cache tools (local, not for main)

Scripts used to build and convert prefill TTNN weight caches outside the repo. They are starting points:
copy, adapt to your model and paths, run, and never commit them to main.

There are two kinds of job:

- **Build from a bf16 (dequantized) HF checkpoint, with no device.** Open a mock mesh, construct the model
  layer by layer with real weights and `weight_cache_path=<dir>`. Construction writes the tensorbins. No
  forward pass runs, and no `/dev/tenstorrent` is opened.
- **Convert an existing cache.** Example: the cache for the other SP/TP axis on a square mesh is the
  existing cache with its chip grid transposed. It is derived on the host, without a device or a checkpoint.

## `glm53/`: GLM-5.3, 4x4 stage

Build on a mock mesh:

- `run_cache_build.sh <layers|globals|mtp> <out_dir> <label>`: wrapper with timestamped heartbeat (RSS,
  free memory, open tenstorrent fds). Needs `TT_METAL_HOME` (a built checkout); `BUILD_SP_AXIS=0|1`.
- `build_glm_cache_layers_mock.py`, `build_glm_cache_globals_mock.py`, `build_glm_mtp_cache_mock.py`:
  trunk layers, model-level files (embedding, final norm), MTP layer.
- `check_complete.py`: runs the runner's completeness check on a cache dir.

Convert by transposition: `derive.py`, `flip.py`, `tbin.py` (tensorbin header parser), `plan_all.py`, plus
the checks `compare_cache_payloads.py`, `verify_names_sizes.py`, `verify_sha.py`.

## `k31/`: Kimi-K3.1, 4x4 stage

Convert `mesh4x4.tpaxis0` (SP on axis 1) to `mesh4x4.tpaxis1` (SP on axis 0) by transposition: `survey.py`,
`plan_all.py`, `derive.py`, `flip.py`, `tbin.py`, `move.py` (moves staged files in without overwriting and
writes layer markers), then the checks `compare.py`, `verify_final.py`, `smoke.py` (the runner's cache
resolution and completeness check for every stage). `hdiff.py` and `peek.py` are small debugging helpers.

The K3.1 mock *build* script was not kept. To rebuild it, follow the GLM-5.3 mock builders with
`TtKimiK3Transformer` and `KimiK31Config`. `test_k31_weight_cache.py` on branch
`mvasilijevic/k31/local-tools` shows the K3.1 construction arguments (real-device 8x4 version).

## Gotchas

- Set `TT_METAL_MOCK_CLUSTER_DESC_PATH` (UMD's `blackhole_galaxy.yaml` example; its folder depends on the UMD
  version) before importing ttnn.
- Configure the fabric before opening the mock mesh (`FABRIC_2D_TORUS_X` on 4x4). Without it Kimi's AttnRes
  fails with `IndexError: map::at`. The fabric setting does not change any cached byte.
- Build layer 0 first: it also writes the files every layer shares. The last layer writes the final norm.
- The runner's completeness check reads per-layer markers and does not notice missing model-level files.
  Check those separately, with one directory listing (per-pattern globs on network storage take 20+ min).
- The SP axis selects the cache directory (`4x4_sp1` vs `4x4`). A cache built for the wrong axis reads as
  incomplete.
- A layer with routed experts needs about 70 GB of host RAM. Limit how many layers build in parallel.
- Validate by comparing a few layers byte for byte with a cache that is known good, in both directions.
