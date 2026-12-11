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

## ttsim and ttsim-perf

| Script | What it does |
|---|---|
| `ttsim_env.sh <bh\|bh_perf\|bh_x2\|bh_x4\|bh_x4_perf>` | Point tt-metal at the run's ttsim build with CI's sim env; source it, `eval` its output, or `-- <cmd>`. |
| `ttsim_smoke.py` | Single-chip ttnn.add and ttnn.matmul against torch, with wall times (works on ttsim and on the board). |
| `ttsim_perf_cycles.py` | Device-profiler cycles of one compute op, per run and over repeats; on `bh_perf` they are **estimated**. |
| `ttsim_mesh_check.py` | 4-chip check: open a 2x2 or 1x4 mesh with fabric; the DiT's all_gather_async, reduce_scatter_minimal_async and ring_joint_sdpa. |

The simulator is ttsim-private, built with its `make.py` into `$REGEN_DATA/<run>/ttsim/src/src/_out/<config>/libttsim.so`
(`<config>_perf` is the ttsim-perf build of the same chip). Rebuild a config in seconds:
`cd $REGEN_DATA/<run>/ttsim/src && ./make.py -j16 src/_out/bh/libttsim.so`. The commit and `.so` hashes of the run's
build are in `$REGEN_DATA/<run>/evidence/infra-ttsim/ttsim_build.txt`.

```bash
source $REGEN_DATA/<run>/evidence/infra-base/env.sh && source <base>/python_env/bin/activate
export TT_METAL_CACHE=/localdev/$USER/cache/tt-metal-<piece>-ttsim   # own JIT cache, one per compiler
T=<wt>/tools/llk2_regen; cd <base>   # cwd = TT_METAL_HOME: python finds ttnn and models/ from it
$T/ttsim_env.sh bh -- python $T/ttsim_smoke.py
$T/ttsim_env.sh bh -- pytest tests/ttnn/unit_tests/operations/eltwise/test_add.py      # any 1-chip test
$T/ttsim_env.sh bh_perf -- python $T/ttsim_perf_cycles.py --op matmul --profiler-dir <dir>   # ESTIMATED cycles
$T/ttsim_env.sh bh_x4 -- python $T/ttsim_mesh_check.py --shape 2x2 --ops ag,rs             # or --shape 1x4
TTSIM_FAST_DISPATCH=1 $T/ttsim_env.sh bh_x4 -- python $T/ttsim_mesh_check.py --ops sdpa --num-links 2 \
    --sdpa-shape 1,4,4096,0,128
```

What `ttsim_env.sh` sets (as `.github/actions/setup-ttsim` does for the `sim_*` SKUs): `TT_METAL_SIMULATOR`,
`TT_METAL_SIMULATOR_HOME`, `TT_METAL_SLOW_DISPATCH_MODE=1`, `TT_METAL_DISABLE_SFPLOADMACRO=1`, `ARCH_NAME=blackhole`,
and `TT_METAL_CACHE` only if unset. Blackhole needs no `soc_descriptor.yaml`: UMD reads the arch from the simulated PCI
id. `DISABLE_SFPLOADMACRO` is a JIT define, so simulator kernels get their own build key and never collide with board
binaries in a shared cache; it also means ttsim runs a kernel variant without SFPLOADMACRO, not the board's binary.

Notes from stage 0 (run wan22_t2v_qb2-20261211-2106, ttsim-private a507e53, base c2b47022ed):
- Single chip: add and matmul pass on `bh`; once the JIT cache is warm the smoke script takes about as long on ttsim
  as on the board (7.7 s vs 7.5 s wall time, mostly Python and device open). A warm op takes 7 to 17 ms on ttsim and
  0.1 ms on the board. Small kernel tests are as fast on ttsim as on the board, need no board lock and never hang
  the board.
- Slow dispatch refuses sub-device managers (`TT_FATAL: Using sub device managers is unsupported with slow dispatch`).
  Ring SDPA and anything else built on the DiT's sub-device setup needs `TTSIM_FAST_DISPATCH=1`. That works on `bh_x4`.
- ttsim-perf: `ttsim_perf_cycles.py` runs the op N times in one process and reads the device profiler
  (`TT_METAL_DEVICE_PROFILER=1`, `TT_METAL_PROFILER_DIR`), taking the TRISC-KERNEL span per core. Separate processes
  give identical cycle counts, run by run, even when they run at the same time on a loaded box. Within one process
  the warm repeats differ by about 1%. 256x256 bf16 matmul: estimated 8626 cycles (board 8205, +5%); exp: estimated
  3311 (board 3249). Use ttsim-perf to compare two versions of a kernel, not as an absolute number, and confirm on
  the board.
- 4 chips (`bh_x4`, CI SKU sim_bh_quietbox_2): yes. 2x2 and 1x4 meshes open with FABRIC_1D. all_gather_async and
  reduce_scatter_minimal_async through the DiT's CCLManager match torch on both axes (AG bit-exact). A 2x2 check
  takes 34 s with a cold JIT and 5 s warm. ring_joint_sdpa through the DiT unit test's helper (bh_qb_ge config, 2
  links, q128/k512) passes at the Wan 480p bound (PCC 0.9996, MSE 5e-5): 62 s at 1x4x4096x128 and 235 s at
  1x4x8192x128. Time grows with the square of the sequence, so the full Wan 480p shape (40 heads, 32760) would take
  about 10 h. Test multi-device kernels at reduced shapes and leave full shapes to the board or CI.
- In fast dispatch, use one mesh per process. Running ops on a mesh and then on its submesh stalled, and close
  throws `cq ID 0 is in use by parent/child mesh`. `ttsim_mesh_check.py` refuses `--ops sdpa` together with ag/rs.

## Switch, detection hook and trace hook

Names and formats: `docs/contracts.md` of the regen repo ("Names on the tt-metal side", "kernels.json").
Code: `tt_metal/api/tt-metalium/experimental/llk2_switch.hpp` (API), `tt_metal/impl/program/llk2_hooks.cpp`
(called from `prep_kernel` in `ProgramImpl::compile`), and the launch hooks in `ttnn/api/ttnn/device_operation.hpp`
(`enqueue_mesh_workload`).

| Variable | Effect |
|---|---|
| `TT_LLK2=1` | ops with a 2.0 kernel use it; prints `LLK2_SWITCH_ACTIVE` once per process and `LLK2_SWITCH_MISS op=<op> src=<path> hash=<stem>/<hash>/` once per distinct 1.0 compute kernel that compiles |
| `TT_LLK2_KEEP_1_0=<id>,...` | with `TT_LLK2=1`, keeps these kernels.json ids on 1.0 (an entry ending in `*` is a prefix); bisecting only |
| `TT_LLK2_TRACE_DIR=<dir>` | trace hook: `<dir>/kernels-<pid>.jsonl` (every compute kernel the JIT prepares: op, runtime id, device, id, source, defines, CT args, compute config, CB formats, JIT hash dir) and `<dir>/launches-<pid>.jsonl` (launch counts per op, kernels and per-device tensor shapes; rewritten every 2000 launches and at exit) |
| `TT_LLK2_TRACE_PARTS='<part>=<glob>,...;...'` | with the `llk2_trace_parts` pytest plugin, tags each kernel and launch with the model part (`TT_LLK2_PART`) |

Runtime kernels under `tt_metal/impl/` (the dispatch subordinate that runs on the TRISCs) are compute-processor
kernels but not op kernels and use no LLK compute API: the detection hook does not report them, and
`trace_to_kernels.py` leaves them out unless `--include-runtime`. The op name comes from the launch: ttnn names the
op before its factory runs (Metal 2.0 programs compile inside the factory, before the runtime id is set) and again
at enqueue; a program compiled outside any ttnn launch is `unknown`.

All are read on every use (no caching), so tests can flip them with `monkeypatch.setenv`. Unset, the hooks return
at once and nothing changes. The detection hook runs where kernels compile, so a 1.0 kernel whose program was
compiled before `TT_LLK2=1` was set (a program-cache hit afterwards) is not reported: set the switch for the whole
process, as CI does.

### Porting a kernel: select the 2.0 kernel in the factory

1. At op launch (where `operation_attributes` are built, never inside the factory) store the switch:
   ```cpp
   #include <tt-metalium/experimental/llk2_switch.hpp>
   struct operation_attributes_t { ...; tt::tt_metal::experimental::llk2::Switch llk2; };
   auto attrs = operation_attributes_t{..., tt::tt_metal::experimental::llk2::Switch::at_launch()};
   ```
   `Switch` holds `on` and the keep list, hashes and prints by reflection, so it is in the program-cache key and the
   switch can be toggled within one process.
2. In the factory, build the 1.0 compute kernel config as before, compute its kernels.json id, and swap only the
   source (plus the defines / named CT args the 2.0 kernel needs) when the stored switch says so:
   ```cpp
   namespace llk2 = tt::tt_metal::experimental::llk2;
   // ProgramDescriptor factories:
   const std::string id = llk2::kernel_id(ttsl::get_type_name<MyDeviceOperation>(), compute_desc);
   // CreateKernel factories: llk2::kernel_id(ttsl::get_type_name<MyDeviceOperation>(), path, compute_config)
   if (attrs.llk2.use_llk2(id)) {
       compute_desc.kernel_source = "tt_metal/tt-llk/llk2/kernels/my_kernel.cpp";
   }
   ```
   `kernel_id` is the id the trace hook puts in kernels.json: `<op>_<kernel stem>_<8 hex>` where the hex hashes the
   source path, defines, CT args, named CT args, fidelity, fp32_dest_acc_en, dst_full_sync_en, math_approx_mode,
   unpack_to_dest_mode and bfp8_pack_precise of the 1.0 kernel (not the CB formats: kernels.json lists them per id).
   For a Metal 2.0 `KernelSpec` factory, whose lowering adds CT args, pass the ids from kernels.json as literals
   (`use_llk2` takes one id; call it for the id that matches the variant, or test several).
3. A case the 2.0 kernel does not support keeps the 1.0 source; the detection hook then prints its
   `LLK2_SWITCH_MISS` line, so a fallback is never silent. Record it as a fallback for the run.
4. CBs, readers, writers and runtime args stay unchanged. The 2.0 source lives under `tt_metal/tt-llk/llk2/kernels/`;
   anything else counts as 1.0.

Example: the `[LLK 2.0 regen] infra: switch demo` commit wires `ExampleDeviceOperation` (`ttnn.composite_example`)
to a test-only twin `tt_metal/tt-llk/llk2/kernels/eltwise_sfpu_switch_demo.cpp`; `tests/test_llk2_switch_demo.py`
checks on, off, kept and toggling through the program cache in one process.

### Tracing a model (stage 1)

```bash
export TT_LLK2_TRACE_DIR=$PWD/generated/llk2_trace
export TT_LLK2_TRACE_PARTS="$(python3 tools/llk2_regen/trace_to_kernels.py --parts-env <model.yaml>)"
PYTHONPATH=$PWD/tools/llk2_regen:$PYTHONPATH pytest -p llk2_trace_parts <test> ...
python3 tools/llk2_regen/trace_pack.py pack $TT_LLK2_TRACE_DIR      # CI: carry the files out in the log
# later, locally:
python3 tools/llk2_regen/trace_pack.py unpack <ci.log> <trace dir>
python3 tools/llk2_regen/trace_to_kernels.py <trace dir> [--ops-report ops_perf_results.csv] \
    --evidence <path under evidence/> --out kernels.json --reconcile-out reconcile.json
```

`trace_to_kernels.py` prints a reconciliation table (programs compiled, launches counted by the hook, launches in
the ops report, per kernel and per op). `device_time_share` needs an ops report (`python -m tracy -r
--no-op-info-cache -m "pytest ..."`); its rows join on `COMPUTE KERNEL HASH` (the JIT hash dir) or on the runtime id
(`GLOBAL CALL COUNT >> 10`).
