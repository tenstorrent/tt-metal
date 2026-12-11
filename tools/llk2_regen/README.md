# LLK 2.0 regen run tooling

## Compare harness (`compare/`) and kernel timing (`timing/`)

Run everything that touches the board through
`bin/regen board run --run <run> --item <item> --timeout <s> -- <cmd>`, with `PYTHON` / `python` from the build's
`python_env` and `TT_METAL_HOME` set. Build and warm the JIT cache first.

### compare.py: 1.0 (A) vs 2.0 (B) on identical inputs

- Op level (a compute kernel through `ttnn.generic_op`, the harness supplies tile-streamer reader/writer and CBs):
  `python tools/llk2_regen/compare/compare.py op --spec SPEC.json --out R.json [--a JSON] [--b JSON] [--tol JSON | --tol-run RUN_DIR [--tol-class op|kernel|<class>]]`
  - SPEC: `pattern` (eltwise, matmul, reduce_row, reduce_col), `inputs` (shape, dtype, dist, params, special, role),
    `output.dtype`, `common` / `a` / `b` side configs (kernel, defines, compile_args, named_compile_args,
    math_fidelity, fp32_dest_acc_en, math_approx_mode, dst_full_sync_en, bfp8_pack_precise, unpack_to_dest_mode),
    optional `golden` torch expression on x0..x3. Examples: `compare/specs/*.json`.
  - Kernel contract (CBs c_0..c_3 in, c_16 out; per-pattern runtime args = named CT args): `compare/cmp_program.py`.
  - Example (2.0 op kernel vs the 1.0 test kernel):
    `compare.py op --spec compare/specs/eltwise_sub_bf16.json --b '{"kernel": "tt_metal/tt-llk/llk2/kernels/test_sub.cpp"}' --out r.json`
- Kernel level (a real ttnn op, the switch flipped in one process; A = switch unset, B = `TT_LLK2=1`):
  `python tools/llk2_regen/compare/compare.py kernel --case FILE.py:FUNC --out R.json [--switch TT_LLK2] [--a-env K=V] [--b-env K=V] [--mesh 2x2 --fabric FABRIC_1D]`
  - FUNC(device, seed) returns `{"run": fn -> torch output(s), "launch": fn -> device tensor, "meta": {...}}`;
    see `compare/cases/examples.py`. `LLK2_SWITCH_*` lines printed during each side are recorded; a miss on B is
    flagged in `notes`.
- Exit status 0 pass, 1 fail, 2 error. One JSON per comparison (schema `llk2-compare/1`): verdict, tolerance and its
  source, per output `metrics` (pcc, max_abs, max_rel with its floor, ulp_max/ulp_mean for bf16/fp32,
  nonfinite counts per side and mismatch, bit_exact) and `checks`, seed, input dtypes/shapes/dists and hashes of the
  device values, side configs, plan, env (tt-metal SHA, SFPI path).
- Metric definitions (max_rel floor = 1% of rms(A), ULP on the ordered-integer line, non-finite classes):
  `compare/cmp_metrics.py` docstring. Inputs (seeds, presets, special values): `compare/cmp_inputs.py`.
- Tolerances: `--tol` > spec `tolerance` > `run.yaml` `tolerances.<op|kernel>` or `.classes.<class>` (`--tol-run`)
  > the contract example (op: pcc 0.9999, max_rel 0.01, nonfinite 0; kernel: pcc 0.999, max_rel 0.02, nonfinite 0).
- Proof: `compare/proof.sh OUT_DIR` (self passes bit-exact, negative controls fail, HiFi4 vs HiFi2 reported);
  `compare/summarize.py R.json ...` prints one line per result.
- Offline self-test: `compare.py selftest`.

### timing.py: device time, A B A B interleaved

- `python tools/llk2_regen/timing/timing.py kernel --case FILE.py:FUNC --out T.json [--switch TT_LLK2] [--repeats 5] [--iters 3] [--rounds 1] [--compiler NAME|SFPI_DIR|stock]`
- `python tools/llk2_regen/timing/timing.py op --spec SPEC.json [--a JSON] [--b JSON] --out T.json` (op level, same spec as compare)
- `python tools/llk2_regen/timing/timing.py band --in M1.json ... --out BAND.json` (noise band from 1.0-vs-1.0 runs)
- `tools/llk2_regen/timing/noise_band.sh OUT_DIR [COMPILER]` (matmul, SDPA, add, layernorm; 3 rounds x 5 repeats);
  `timing/proof.sh OUT_DIR [COMPILER]` adds two A-vs-B measurements that do differ.
- Method: device profiler in process (`ReadDeviceProfiler` + `get_latest_programs_perf_data`), DEVICE KERNEL
  DURATION summed over the call's programs, max over chips; `tt-smi -r` first; warmup calls unmeasured; per side
  median, min, max, range %; `diff_pct` = (median B - median A) / median A * 100, negative = B faster. One JSON per
  measurement (schema `llk2-timing/1`). Details in the `timing.py` docstring.
- Compiler: `--compiler` sources `tools/llk2_regen/compiler_env.sh NAME` when present, else `stock` / an SFPI dir with
  a per-compiler `TT_METAL_CACHE`.
