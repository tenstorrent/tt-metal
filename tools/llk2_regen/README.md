# LLK 2.0 regen tools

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
