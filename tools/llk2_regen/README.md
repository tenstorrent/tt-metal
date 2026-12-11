# LLK 2.0 regen tooling

Scripts the LLK 2.0 regen run reuses. Each prints its usage line when called without arguments (or with `-h`).

| Script | What it does |
|---|---|
| `elf_text_hash.py` | Hash the executable sections of every kernel ELF in a JIT cache; compare two hash lists. |
| `jit_root.sh` | Make a commit (exported) or another worktree a JIT runtime root for the base build. |
| `test_infra_smoke.py` | Small 1.0 ttnn ops (add, matmul, SDPA, sum, exp, gelu) against torch. |

## Environment

```bash
source /localdev/pmilenkovic/cache_env.sh
export CCACHE_BASEDIR=/localdev/pmilenkovic/llk2-regen-work CCACHE_NOHASHDIR=1 REGEN_DATA=/localdev/pmilenkovic/llk2-regen-data
export TT_METAL_SFPI_PATH=$REGEN_DATA/<run>/compilers/sfpi-8.5.0   # stock SFPI 8.5.0, sha256-checked
export TT_METAL_CACHE=/localdev/pmilenkovic/cache/tt-metal-<piece>   # one per compiler and per piece
source <worktree>/python_env/bin/activate
```

`TT_METAL_SFPI_PATH` selects the SFPI root for the CMake build (runtime objects) and for the JIT, ahead of
`runtime/sfpi` and `/opt/tenstorrent/sfpi`; when it is set but has no compiler, the JIT fails instead of falling
back. The JIT build key hashes the compiler's `--version` output, but a wrapper with extra flags reports the same
version, so keep one `TT_METAL_CACHE` per compiler configuration.

## Another worktree of the run branch

A worktree that changes host code (switch, hooks, program factories) needs its own build:

```bash
git -C <base> worktree add <wt> <branch-or-commit>
cd <wt> && git submodule update --init --recursive          # ~12 s
cp -al <base>/.cpmcache <wt>/.cpmcache                       # hardlinked CPM sources: no 3.6 GB download
CMAKE_BUILD_PARALLEL_LEVEL=16 ./build_metal.sh -c --release  # with the environment above
```

Measured on 2026-12-11 (`wt-buildcheck` at 7565c2b041, ccache warm from the base build, load 25-80 from other
agents' builds): worktree add 6 s, submodules 12 s, `.cpmcache` link 8 s, build 1308 s (22 min). The base's own
rebuild took 787 s at load 20-35. The worktree build is not much faster than a cold one because the CPM
directories of protobuf and capnproto are named by a hash that includes their PATCHES' absolute paths, so the
worktree gets new directories, its `-isystem` paths differ, and every TU that sees them misses ccache
(`evidence/infra-base/wt-buildcheck-ccache-debug/`: same TU, different hash input only in those two paths).
Budget about 20 minutes per host-code worktree build and serialize them by load. The shared ccache limit is now
40 GB (`ccache -M 40G`); the default 5 GB would evict the base's objects.
Without a python env of its own the worktree can use the base's `python_env` only for JIT-only changes (below).

A worktree that changes only JIT-compiled files (compute/dataflow kernels, `tt_metal/tt-llk/**` headers, llk2
headers) does not need a build. Use the base build's libraries and python env, and make the worktree the JIT's
runtime root and the current directory:

```bash
tools/llk2_regen/jit_root.sh <base> --worktree <wt>            # links <wt>/runtime -> <base>/runtime
cd <wt>                                                         # the kernel path resolver tries the cwd first
source <base>/python_env/bin/activate
TT_METAL_RUNTIME_ROOT=<wt> TT_METAL_CACHE=<own cache> pytest <tests>
```

The base's `runtime/` holds the LTO runtime objects and `runtime/sfpi`; everything else the JIT reads comes from the
worktree. Kernel `.cpp` files resolve against the cwd first, then `TT_METAL_KERNEL_PATH`, then the root;
`-I` include paths are under the root. Python (`ttnn/ttnn/*.py`) and all host code still come from the base
build, so a change there needs a build. Checked on the board: a root whose `sdpa.cpp` starts with `#error` fails
only `test_sdpa` with that error (`evidence/infra-base/board-jit-root-negative-control.log`), and a root at an
older commit compiled every kernel header from that root (`jit-root-S1-deps.txt`).

## Byte-identical check of 1.0 kernel images

Same build, same compiler, two JIT roots (old and new commit), one cache each, the same 1.0 workload:

```bash
tools/llk2_regen/jit_root.sh <base> <old commit> <dir-old>   # export: tt_metal/, ttnn/, links to the base's rest
cd <dir-old> && TT_METAL_RUNTIME_ROOT=<dir-old> TT_METAL_CACHE=<cache-old> pytest tools/llk2_regen/test_infra_smoke.py
# ... the same for the new commit (or the base itself), through bin/regen board run
python3 tools/llk2_regen/elf_text_hash.py hash <cache-old> > old.tsv
python3 tools/llk2_regen/elf_text_hash.py hash <cache-new> > new.tsv
python3 tools/llk2_regen/elf_text_hash.py compare old.tsv new.tsv    # exit 0: every ELF's text is identical
```

Firmware the base build pre-compiled (`tt_metal/pre-compiled/<build key>/`) is not in the new cache; hash that
directory (as `firmware/`) to compare firmware too. The JIT build key does not depend on device headers, so the
kernel hash directories match between the two caches.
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
