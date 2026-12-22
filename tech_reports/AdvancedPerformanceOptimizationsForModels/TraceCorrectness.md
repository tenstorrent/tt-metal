# Which tracing is this about?

There are three systems in the Tenstorrent ecosystem that may be called tracing:

1. Metal tracing, also known as trace capture/replay, TTNN trace, device trace, captured trace, trace replay, command/dispatch trace.

```
# Begin recording operations
tid = ttnn.begin_trace_capture(device, cq_id=0)
output = run_model(input)
ttnn.end_trace_capture(device, tid, cq_id=0)

# Replay the traced operations
ttnn.execute_trace(device, tid, cq_id=0)
```

2. TT-NN Graph Tracing, also known as graph capture, graph trace, C++ graph capture, runtime graph capture, captured graph, graph report.

```
ttnn.graph.begin_graph_capture()
```

3. TT-NN Tracer, also known as computation-graph tracing, operation tracing, model tracing, Torch/TTNN tracing, NetworkX graph tracing

```
ttnn.tracer.trace()
```

This guide is about system 1 - trace capture/replay.

# What does tracing do?

Metal Trace is a performance optimization feature that minimizes host overhead for constructing and dispatching operations. It is especially useful when the time to execute the operation on device is shorter than the time needed to dispatch it, which is commonly the case with small tensors and simple operations.

# How does it do it?

When capturing, the operation dispatching commands are saved into a DRAM buffer allocated for this purpose.
The commands contain the addresses of the operands, input/output shapes etc.

When replaying, the same chain of operations is executed again. Whichever addresses were read from and written to during capture will be read from and written to again. No allocator operations or checks are performed. Importantly, the operation's [program factory](../../docs/source/ttnn/ttnn/adding_new_ttnn_operation.rst#programdescriptor-pattern-recommended) does not run again during replay.

# Requirements and important details

## Full pre-compilation

Before capturing a trace, all programs must already be compiled and present in the program cache.
This means the exact path needs to be executed before starting capture.
Some operations perform auto-tuning and may compile differently (with different program cache keys) based on parameters other than operation arguments, for example available L1 memory. For a detailed example, see https://github.com/tenstorrent/tt-metal/issues/46533.
Make sure to replicate the conditions faithfully in warmup. If a program cache miss happens during trace capture, an error will be printed.

## Unsafe allocations

The captured chain of operations may include allocations and deallocations of temporary tensors. After capture, these will no longer be visible to the allocator, even though replay will use those locations. If you allocate a new buffer after capturing a trace, it may include addresses that will be overwritten when that trace gets executed again.
As a consequence, a buffer allocated after capture is potentially unsafe if it remains allocated when replay happens.

You can use the trace allocation tracker tool to check a program for potentially unsafe allocations.

If we capture multiple traces, we may want to persist the input tensors as placeholders where new inputs will be copied, while being aware that the old contents may be corrupted by executing other traces. To exempt such tensors from validation, use `trace_allocation_tracker.acknowledge_corruptible(tensor)`.

Buffer allocations may not be explicit!
For example `ttnn.reshape`, when first executed with a new shape, may allocate a lookup table to speed up future executions. If this happens after some trace has already been captured, executing that trace may corrupt this table. This will lead to undefined behavior, including data corruption and hangs.
When a new program is compiled, the compilation result is saved in program cache. Program cache buffers share the address space with regular buffers - they may also be corrupted, if not allocated before all trace capture.

### Concurrent execution

Additional potentially unsafe scenarios arise when executing operations concurrently on different subdevices, as both have access to the entirety of DRAM and can issue NoC transfers to another subdevice's cores.

The trace allocation tracker accounts for allocations from all subdevices, but it only performs its check when trace replay starts. It is possible for subdevice B conflicting work to be dispatched and execute while subdevice A replay continues.

Two example scenarios:

- **Concurrent traces:** Traces captured at different times can use the same physical addresses for temporary memory. If they are executed concurrently on different subdevices, they can corrupt each other's work.
- **Concurrent traced and untraced work:** While a trace runs, work on another subdevice can allocate and use a buffer that overlaps the trace's temporary memory. Either execution can corrupt the other's data. This can happen even if no unsafe buffer was allocated when replay was submitted. These buffers will be reported at the next replay check if they remain allocated. If released before that check, they will not be reported, even if corruption already occurred.

The checker cannot account for these scenarios, as the host doesn't know whether a previously dispatched replay is still ongoing on device. When using tracing with concurrent work on different subdevices, careful code analysis needs to be performed to establish that no overlap is possible.

### Circular buffers at replay

Replay rewrites the statically allocated circular buffers of every captured program. Enqueuing a program checks that its circular buffers do not reach an L1 buffer, but replaying a trace does not enqueue its programs again. So replay checks this itself, always, with or without the trace allocation checker: while an L1 buffer allocated after the capture sits below the end of the trace's circular-buffer region, `ttnn.execute_trace` raises `Replaying trace 0 would overwrite the L1 buffer at 0x1c800 ...` instead of overwriting it. L1 buffers alive at the end of the capture belong to the trace or sit above the region, so they never trigger it; a buffer allocated after the capture in the place of one of them does, because replay tells them apart by buffer, not by address. The check covers lockstep L1 buffers; per-core L1 buffers (`TT_METAL_ALLOCATOR_MODE_HYBRID`) and programs with circular buffers on service cores are not checked at replay.

### Using the trace allocation checker

The trace allocation checker is built into TT-NN and does not require a special build. It is disabled by default. To enable the safety check, set the following environment variable before starting Python:

```sh
TT_METAL_TRACE_ALLOC_TRACKING=1 python your_program.py
```

The environment variables are read once while TT-NN starts up, so they must be set before `import ttnn`. Changing them from Python after importing TT-NN has no effect.

Once a trace has been captured, the checker accounts for subsequent device-buffer allocations for that trace. Immediately before `ttnn.execute_trace`, it checks whether any buffers unsafe for the requested trace are still alive. If it finds candidates, it runs Python garbage collection and checks again. If unsafe buffers remain, `ttnn.execute_trace` raises a `RuntimeError` instead of replaying the trace and potentially corrupting them. Buffers that have already been released are removed from the accounting automatically. The replay itself runs the same check, so C++ callers (including ones that call `MeshCommandQueue::enqueue_trace` directly) and code that bypasses `ttnn.execute_trace` get an error too (`Replaying trace 0 would overwrite 2 live buffer(s) allocated after its capture: ...`), without the garbage collection retry and the diagnostics.

Accounting is kept separately for each `(sub-device manager, trace ID)` pair. Trace IDs are interpreted under the currently active sub-device manager, so the manager used to capture a trace must also be active when the trace is ended, executed, or released. For example, given `capture(trace_a)`, `allocate(x)`, then `capture(trace_b)` under one manager, `x` is unsafe when executing `trace_a` but safe when executing `trace_b`, because it was already present in the allocator when `trace_b` was captured. An allocation made after both captures is unsafe for both traces.

Accounting includes the global allocator and all subdevice allocators of the capture manager. It is not restricted to the subdevices used by the trace. For example, a tracked, non-exempt buffer allocated on subdevice 1 after capture of a trace on subdevice 2 is recorded as potentially unsafe for that trace. If the buffer remains allocated at that trace's pre-replay check, the checker rejects replay.

> **Warning: limits of the pre-replay check.** Accounting across subdevices does not establish all the memory-safety requirements for [concurrent execution](#concurrent-execution).

Trace storage itself is excluded from accounting. Buffers in the reserved `BufferType::TRACE` region cannot overlap ordinary buffers. With `trace_region_size=0`, trace storage is instead allocated top-down in DRAM; capture validates its address against the current capture's DRAM high-water marks and the maximum high-water mark of every live trace. Capture fails rather than retaining a dynamic trace buffer that could be corrupted by replay.

For more information about where unsafe buffers were allocated and which Python objects still hold them, enable diagnostics as well:

```sh
TT_METAL_TRACE_ALLOC_TRACKING=1 \
TT_METAL_TRACE_ALLOC_TRACEBACKS=1 \
TT_METAL_TRACE_ALLOC_REFERRER_DEPTH=10 \
python your_program.py
```

The checker supports these environment variables:

| Environment variable | Default | Effect |
| --- | --- | --- |
| `TT_METAL_TRACE_ALLOC_TRACKING` | Disabled | Set to `1` (or `all`) to account for unsafe allocations and validate them before trace replay, or to `overlap` for [overlap mode](#overlap-mode). `0` disables it; any other value is an error. |
| `TT_METAL_TRACE_ALLOC_TRACEBACKS` | Disabled | Set to `1`, together with tracking, to capture Python allocation tracebacks and analyze live Python referrers when validation fails. This has additional runtime and memory cost. |
| `TT_METAL_TRACE_ALLOC_REFERRER_DEPTH` | `10` | Maximum number of container and object-attribute levels traversed by referrer analysis. It must be a non-negative integer and is used only when diagnostics are enabled. |
| `TT_METAL_TRACE_ALLOC_SKIP_PROGRAM_CACHE` | Disabled | Set to `1`, together with tracking, to exclude buffers allocated for program-cache entries from accounting. |

The checker will attempt to provide a traceback to the part of the code which allocated the unsafe buffer. It will also perform a scan, attempting to find where a reference to the buffer is being held and keeping it alive.

Program-cache buffers are checked by default because they share device address space with ordinary buffers and can genuinely be corrupted by trace replay. If they are known to be irrelevant for a particular investigation, they can be filtered out with:

```sh
TT_METAL_TRACE_ALLOC_TRACKING=1 \
TT_METAL_TRACE_ALLOC_SKIP_PROGRAM_CACHE=1 \
python your_program.py
```

This option should normally be used only to reduce diagnostic noise while investigating other allocations. It does not make late program compilation safe and can conceal an incomplete warmup or an incorrectly keyed program cache.

Some trace inputs and outputs are intentionally reused even though replaying another trace may overwrite them. Acknowledge a specific device tensor after allocating it with:

```python
from ttnn.tools import trace_allocation_tracker

trace_allocation_tracker.acknowledge_corruptible(tensor)
```

This immediately removes the tensor's backing buffer from validation. Views share their backing-buffer ID, so acknowledging a view acknowledges the shared buffer as well.

If a narrowly scoped block creates several intentionally corruptible buffers, the whole block can be acknowledged:

```python
from ttnn.tools import trace_allocation_tracker

with trace_allocation_tracker.corruptible_allocation_scope(device):
    trace_input = create_trace_input()
    trace_output = create_trace_output()
```

Use `corruptible_allocation_scope` sparingly: every device allocation made inside it is excluded, including implicit allocations and program-cache allocations. Neither acknowledgment prevents corruption; it only tells the checker that the program is prepared for it. The program must still overwrite an acknowledged input before use and copy an acknowledged output to safe storage before another trace can overwrite it.

#### Overlap mode

By default the checker is conservative: every buffer allocated after a capture is unsafe for that trace, wherever it landed. That is the right default for a single model, which can allocate everything it keeps before its first capture. It is too coarse when several independent workloads share one device in one process (for example two models served from one process, taking turns): every buffer one of them keeps that was allocated after the other's capture is reported, including its own trace outputs and every program compiled after the other's capture.

`TT_METAL_TRACE_ALLOC_TRACKING=overlap` narrows the accounting to buffers that can actually be overwritten. While a trace is captured, the allocator records the per-bank address ranges of every buffer allocated during the capture (the trace's intermediates and outputs, whether freed during the capture or not). After the capture, a new buffer is unsafe for that trace only if its range overlaps those addresses for the same buffer type. (L1 that the trace's circular buffers use is covered by the [replay check](#circular-buffers-at-replay), in every mode.) The error names the trace, each buffer, its buffer type and its address range:

```
Found 1 device buffer(s) still alive before replay of trace 0 in memory its capture used. These will be corrupted on replay.
Buffer 16 [op: ttnn.to_device; DRAM [0x594680, 0x594e80), 2048 B per bank]
```

Released traces stop counting, and acknowledgments work as in the default mode.

Overlap mode misses one case that the default mode catches: a buffer that existed before the capture and that the trace writes in place (its persistent outputs, a KV cache, an input it updates), freed while the trace is live, with a new buffer allocated into its memory. The capture did not allocate that memory, so overlap mode does not count the new buffer, and replay overwrites it. The default mode counts every buffer allocated after the capture, so it reports it. Keep such buffers allocated while the trace is live, or use the default mode. Per-core L1 allocations (`TT_METAL_ALLOCATOR_MODE_HYBRID`) have no single address range: when allocated after a capture they stay unsafe for every trace, as in the default mode, and when allocated during a capture they are not part of its recorded memory.

The checker detects live allocations that could overlap addresses used by a captured trace. It does not validate other trace requirements, such as complete warmup, correct cache keys, stable shapes, or correct selection among multiple captured control-flow paths.

## Unexpected compilation parameters

Operation arguments may be compile time constants even if you don't expect them. For example, with integer `k` in `ttnn.slice(tensor, k)`, different `k` values will lead to recompilation. When tracing, look for variants where changing parameters are runtime arguments. For example, `ttnn.slice` has a variant which accepts the slicing index as a tensor. When traced, trace execution will read new index from the captured tensor and not recompile when it changes.

## Key the cache correctly

Be careful when tracing bigger operation blocks, such as a full model forward pass.
When the trace is replayed, the python code is not executed again. If there are conditional statements deciding which device operations get executed, they will not be re-evaluated on trace execution.
You can record separate traces for different paths, and replay the right one depending on the conditions.

If there are multiple decision points and capturing traces for all combinations is not feasible, consider splitting the traced operation into sections.

## Dynamic trace buffer allocation

Usually, the traces are recorded into a pre-allocated trace region, with its size set when opening the device.
This means you need to appropriately size the buffer to accommodate all traces you plan to capture.

You can avoid this by passing `trace_region_size=0`. With this set, traces will be saved in dynamically allocated, top-down DRAM buffers. The allocation is validated against the DRAM high-water marks of the current capture and every live trace. If the trace buffer could overlap memory used by trace replay, capture fails and a reserved trace region must be used instead.

# Common pattern

```
from ttnn.tools import trace_allocation_tracker


class FunGen:
    @staticmethod
    def fun(x, cond_a, cond_b):
        if cond_a:
            x = op_a1(x)
        else:
            x = op_a2(x)
        if cond_b:
            return op_b1(x)
        else:
            return op_b2(x)

    def __init__(self, mesh_device):
        self.mesh_device = mesh_device
        self.trace_inputs = dict()
        self.trace_ids = dict()
        self.trace_outputs = dict()

        # warmup - compilation
        for cond_a in True, False:
            for cond_b in True, False:
                x = create_x()
                self.fun(x, cond_a, cond_b)
        # trace capture
        for cond_a in True, False:
            for cond_b in True, False:
                trace_key = (cond_a, cond_b)
                x = create_x()
                trace_id = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
                out = self.fun(x, cond_a, cond_b)
                ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=0)
                # These two may be overwritten by executing other traces,
                # But we always write them before use
                # and read from them right after executing their trace
                trace_allocation_tracker.acknowledge_corruptible(x)
                trace_allocation_tracker.acknowledge_corruptible(out)
                self.trace_inputs[trace_key] = x
                self.trace_ids[trace_key] = trace_id
                self.trace_outputs[trace_key] = out

    def traced_fun(self, x, cond_a, cond_b):
        trace_key = (cond_a, cond_b)
        trace_input = self.trace_inputs[trace_key]
        trace_output = self.trace_outputs[trace_key]
        trace_id = self.trace_ids[trace_key]
        ttnn.copy_host_to_device_tensor(x, trace_input)
        ttnn.execute_trace(self.mesh_device, trace_id, cq_id=0, blocking=False)
        # Need to move the output to non-corruptible memory before any other trace is executed
        # This can be a host copy, or a copy to some other safe tensor.
        result = ttnn.from_device(trace_output, blocking=True)
        return result
```

## LLM trace allocation tests in CI

Issue [#55039](https://github.com/tenstorrent/tt-metal/issues/55039) adds allocation checks to
the model sweeps and a monthly audit. These jobs cover LLM inference, including vision-language
variants. They exclude CNNs, diffusion models (including Qwen Image), audio models, embedding
models and training tests.

The focused sweeps use the existing e2e commands from
[`models_e2e_tests.yaml`](../../tests/pipeline_reorg/models_e2e_tests.yaml). The configuration in
[`models_trace_config.yaml`](../../tests/pipeline_reorg/models_trace_config.yaml) selects model
IDs and SKUs. A shared runner generates standard entries in
[`models_sweep_tests.yaml`](../../tests/pipeline_reorg/models_sweep_tests.yaml), preserving each
source test's model tier, SKU and owner:

| Model | Tier 1: Wednesday and Saturday | Tier 2: Saturday |
| --- | --- | --- |
| Llama 3.1-8B | WH N150, BH P150 | WH T3K |
| Qwen 3.6-27B | BH QuietBox 2 | |
| Gemma 4-26B-A4B | BH QuietBox 2 | WH T3K |
| GPT-OSS 120B | WH Galaxy, BH QuietBox 2, BH Galaxy | |

The **LLM Trace Allocation Audit** workflow runs on the first day of each month at 06:00 UTC.
It reads the same e2e registry and selects entries in the four focused families:
Llama, Qwen, Gemma and GPT-OSS, except Qwen Image. Other families, including DeepSeek,
are excluded. It retains the selected entries' registered SKUs and tiers, including multihost
jobs when present. New models and SKUs within these families enter the audit automatically.
Coordinate added hardware time with the model owners before expanding the family list.
For a new LLM family, add its `model_family` value to
`families` in `models_trace_config.yaml`. Use `exclude_models` for non-LLM models that share
an LLM family. Neither change needs Python code.

To add a focused sweep, first register the model's traced inference command in the e2e registry.
Then add its model ID and selected single-host SKUs under `sweeps` in `models_trace_config.yaml`, for example:

```yaml
sweeps:
  new-llm: [wh_n150, bh_p150]
```

Generate the CI entries and check the time budgets:

```bash
python .github/scripts/utils/model_trace_tests.py sync-sweeps
python .github/scripts/utils/verify_time_budget.py
```

Commit both the configuration and generated sweep entries. Adjust `.github/time_budget.yaml`
if the added work exceeds an existing budget. The generator inherits the e2e metadata and
resolves separate e2e entries for the same model across SKUs. It rejects unknown selections.
CI checks that the generated section is current, including when an e2e tier or timeout changes.
The sweep workflows accept model filters as text, so new models do not require dropdown edits.

`models_trace_config.yaml` is configuration, not a test registry. The changed-test gate skips
it through `NON_MATRIX_YAMLS`. The time-budget checker skips its mapping format. Both gates
still process the generated entries in `models_sweep_tests.yaml`.

Both paths set the following variables before the model command starts:

```bash
export TT_METAL_TRACE_ALLOC_TRACKING=1
export TT_METAL_TRACE_ALLOC_TRACEBACKS=1
export TT_METAL_TRACE_ALLOC_REFERRER_DEPTH=10
export TT_METAL_TRACE_ALLOC_SKIP_PROGRAM_CACHE=0
```

The check includes program-cache allocations. The flags are also inherited by `tt-run`,
which forwards `TT_` variables to its ranks. The sweeps do not add allocation acknowledgements,
retry failures, increase trace reservations or change model assertions. An allocation error
fails the job. Logs and pytest reports use the existing CI artifact and dashboard paths.

Run a focused check from the repository root on the matching CI hardware:

```bash
python .github/scripts/utils/model_trace_tests.py run \
  --test-name 'Llama 3.1-8B e2e tests' --sku wh_n150
```

Add `--dry-run` to print the command without opening a device. The SKU selects the registered
CI configuration; it does not turn a larger machine into that SKU. A local Galaxy submesh
requires the model's normal submesh setting and is not a physical N150 or T3K CI validation.
The model checkpoint and tensor cache must be available at the paths in the source command.
For shared CI caches, use the workflow's write-access option when a cache must be created.

Use **Run workflow** on `llm-trace-allocation.yaml` to run the audit manually. The `model` and
`skus` inputs accept `all` or comma-separated exact identifiers. A selection with no matching
LLM tests fails during matrix preparation. To inspect the matrix locally:

```bash
python .github/scripts/utils/model_trace_tests.py matrix \
  --model gpt-oss-120b --skus wh_galaxy_perf
python -m pytest --noconftest .github/scripts/utils/test_model_trace_tests.py -q
```

Allocation diagnostics add host overhead. `DIAGNOSTIC_TIMEOUT_MULTIPLIER` in
`model_trace_tests.py` controls the extra job time for both schedules. Its current value is 2;
this estimate needs measurements on each CI SKU. Individual test timeouts and performance
assertions remain unchanged, so a timeout or performance failure must be distinguished from
an unsafe-allocation report. The tracker checks trace replays that the source test actually
executes. Passing an eager-only or skipped test does not establish trace correctness. The audit
does not replace output-accuracy tests or prove that every serving shape has been warmed up.
