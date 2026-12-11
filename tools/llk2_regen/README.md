# LLK 2.0 regen tooling

Scripts the LLK 2.0 regen run reuses. Each has a usage line at its top (`-h` prints it).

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
