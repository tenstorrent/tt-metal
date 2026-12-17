# VAD Quasar per-op tests

Each distinct op call the model makes, alone: the Quasar op on the device against the host op of
`../../tt/tt_host_fallback.py`, from the same inputs. A failing case names one op, one call site and
one set of arguments, with no model around it.

| File | What it is |
|---|---|
| `test_<op>.py` | One case per distinct call of `<op>` in the model, id = its call site (`tt_head_290` = `tt_head.py:290`). Generated: do not edit. |
| `op_check.py` | What every case runs: makes the inputs, runs the op on the host and on the device, compares. |
| `generate_op_tests.py` | Writes the `test_<op>.py` files from a recorded model run. |
| `run_op_tests.py` | Runs the tests and writes the results to `STATUS_<platform>.md` ([Status](#status)). |
| `triage.json` | The diagnosed failures: area, cause and fix, which the md shows per case ([Triage](#triage)). Written by hand, kept on regeneration. |

A case holds the call's shapes, dtypes, layouts, memory configs and other arguments. Its inputs are
drawn like the model's values: their mean, spread and range; masks and indices from their own values.
Some calls raise on the device in the recorded run because the Quasar op does not support them yet;
the host fallback ran them instead. Their cases carry that error, for example `test_div.py`
`tt_nms_free_coder_30`: "binary op DIV_FLOOR is not supported for a DataType::INT32 ...". The errors are
the recording's, so Blackhole's: some, like the float32 broadcasts of the binary ops, are Blackhole's alone
and pass on ttsim. When
such a case runs:

- the device op raises the same error: xfail, the known gap;
- it raises another error: failed, something else broke;
- it runs: checked like any other case, so it passes once the Quasar op supports the call.

A case passes when the device output has PCC >= 0.99 with the host output and differs from it by at
most 10% of the host's largest value (integers: exactly).

## Run

In this order, from the tt-metal root. Steps 1 and 2 are needed only after a change to the model;
the generated tests in the repo come from them.

```sh
# 1. Record every distinct op call of an end-to-end run on Blackhole: 1 layer, 2 cores
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 VAD_NUM_LAYERS=1 \
    VAD_HOST_FALLBACK=1 VAD_HOST_OPS=conv2d VAD_RECORD_OPS=/tmp/vad_ops \
    pytest models/experimental/vad/quasar/tests/pcc/test_tt_vad.py

# 2. Write the test_<op>.py files from the recording
python models/experimental/vad/quasar/tests/ops/generate_op_tests.py /tmp/vad_ops "VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores"

# 3. Every case on Blackhole -> STATUS_blackhole.{json,md}; conv2d hangs there, so it is skipped
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 VAD_HOST_OPS=conv2d \
    python models/experimental/vad/quasar/tests/ops/run_op_tests.py

# 4. Every case on Quasar ttsim -> STATUS_ttsim.{json,md}; conv2d runs on the device here. With the ttsim
#    TT_METAL_* and ARCH_NAME variables of ../../README.md, "Run on ttsim" (TT_METAL_DISABLE_SFPLOADMACRO and
#    TT_METAL_QUASAR_NOC_API_VERSION=2 included: ttsim has no SFPLOADMACRO, and DFB implicit sync hangs under v1),
#    without its VAD_* lines: a call whose sites are all in VAD_HOST_OPS is skipped, not run
unset VAD_HOST_OPS
python models/experimental/vad/quasar/tests/ops/run_op_tests.py
```

Some of the cases, or one case, with the ttsim or Blackhole variables of step 3 or 4. Through
`run_op_tests.py` the result goes into `STATUS_<platform>`; through `pytest` it does not, and a ttsim
abort ends that run:

```sh
python models/experimental/vad/quasar/tests/ops/run_op_tests.py -k "test_add or test_softmax"
python models/experimental/vad/quasar/tests/ops/run_op_tests.py -k "test_softmax and tt_mha_167_4"
pytest models/experimental/vad/quasar/tests/ops/test_softmax.py -k tt_mha_167_4
```

`-k` matches substrings: `tt_mha_167` also picks `tt_mha_167_2` to `tt_mha_167_6`, and a call
site id names a case of every op called on that line (`tt_nms_free_coder_30` is in `test_div.py` and
`test_typecast.py`), so name the test file too.

### 1. Record

`VAD_RECORD_OPS=<dir>` writes each distinct call, before it runs, to `<dir>/index.json`, with
the error it raised on the device if any; a later recording to the same directory replaces it. The input
values are the first call's, unless an input of that call held one value only (the backbone's warm-up on
zeros) and a later call with the same specs has real values. A call site keeps at most 4 calls that differ
only in integer arguments: the backbone's banded convs slice the input over 5000 times
(`slice@common.py:362`), and the run logs at exit how many calls it left out. A left-out call that raises
on the device is recorded anyway.
Sharded memory configs and program configs name logical cores, which start at (0,0) on every
architecture: a recording on a 2-core Blackhole grid runs on ttsim's grid. Record on a grid no
larger than the one the tests run on, and on the grid the Blackhole run uses (step 3): some calls
depend on it (below).

Record on Blackhole: the run takes minutes there and hours on ttsim, which also aborts it on the
first feature it lacks. The recorded device errors are Blackhole's, so a call that raises only on
Blackhole is an xfail there and a normal case on ttsim. Most calls come out the same on both, as
the grid is logical; a few follow the grid: `tt/common.py` plans the backbone convs from the grid's L1
(DRAM placement, banded convs with explicit `[top, bottom, left, right]` padding), and `max_pool2d`
(`tt_backbone.py:70`) returns NHWC on a small grid and flattened rows on the full grid, so a recording
on 2 cores fails `max_pool2d` on the full Blackhole grid.

The run logs a `critical` line for every device call that raises (tt-metal logs each `TT_THROW` and
`TT_FATAL`), followed the first time per call site by `[QSR] <op> (<device op>) at <site> on the host: <reason>`:
the host fallback ran it, and the recording keeps the error.

### 2. Generate

The second argument of `generate_op_tests.py` names the recorded run, for example
`"VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores"`: the model, `VAD_NUM_LAYERS` and the grid. The recording does not
hold them, and each test file's docstring states them. The script replaces every generated
`test_<op>.py` and deletes the `STATUS_*` files, whose results belong to the old cases.

### 3 and 4. Run the cases

`run_op_tests.py` takes pytest's arguments. It runs pytest in a child process: ttsim aborts the
process on a feature it lacks, and the case that did it fails with ttsim's error line while a new
child goes on with the next cases. ttsim also waits forever for a hung kernel (its runs leave `TT_METAL_OPERATION_TIMEOUT_SECONDS` at 0): a case that
runs `OP_TESTS_CASE_TIMEOUT` seconds (default 600 on ttsim, off on silicon) is killed and fails as a hang. A slower
case needs a larger `OP_TESTS_CASE_TIMEOUT`: `test_reshape.py` `tt_mha_136`, (101, 1800, 256), runs 10.5
minutes on ttsim before it aborts, so rerun a case that fails as a hang alone with `OP_TESTS_CASE_TIMEOUT=1400`. On ttsim each case runs in a process of its own (`OP_TESTS_ONE_PER_PROCESS`, default 1 there): the
first program after the device is closed and opened again in one process hangs on ttsim, and the device
fixture does that between cases. A tt-device-mcp job has 25 minutes; split a longer ttsim run with
`-k` (`-k 'test_a or test_c'`, then the rest), or give `OP_TESTS_DONE_FILE=<file>`, which lists the cases a
run ran: the next run with the same file skips them. Runs at the same time need one file each, and each its
own `TT_METAL_CACHE`. All 931 cases took 46 minutes on ttsim, 6 runs at a time, in two tt-device-mcp jobs.

## Status

`run_op_tests.py` keeps the result of every case in `STATUS_<platform>.json` and writes them to
`STATUS_<platform>.md`: [STATUS_blackhole.md](STATUS_blackhole.md), [STATUS_ttsim.md](STATUS_ttsim.md).
A run updates the cases it runs, so `-k` parts add up, also when they run at the same time: each
save writes the run's own cases over the json as it is on disk then. Delete the json to start over
without regenerating. The md lists the counts per op; the causes of the failed, xfail and not run
cases, one row each with its area, the cases it covers and its fix ([Triage](#triage)); and every
such case with why and its cause's row. Each op links to its test file, each case to its pytest.param
and to the model line it was recorded at. Each case also keeps the device op it called (`ttnn.experimental.quasar.softmax`,
`ttnn.concat`): `qttnn` takes the Quasar fork op where the build has one, so a rebase that adds a fork op
moves its cases to it; the md names each op by the device op, so it shows which one a result belongs to.

### Triage

Each failed, xfail or not run case in the md has an area, where its cause lies and so who fixes it, and
a cause and fix. They come from `triage.json` beside this file:

| area | the cause lies in |
|---|---|
| ttsim | the simulator: it models the hardware wrongly or lacks the feature |
| ttnn op | the op: its validation, program factory or kernels |
| LLK | the compute primitives: unpack, math, pack, SFPU and their configuration |
| tt-metal runtime | dataflow buffers, the NOC API, dispatch, device open and close |
| port | this port: a host op, or test inputs unlike the model's |

An entry matches a case on the keys it gives - `platform`, `op` (as `qttnn` names it or the device op),
`case`, and `error`, a regular expression searched in the case's why - and gives `area`, `cause`, `fix`,
`evidence` and `verified`. The first match wins, so a case-specific entry goes before a general one. An
entry not `verified` shows its area as suspected; a case no entry matches is untriaged. The error text
alone rarely decides the area, so diagnose a new failure before writing its entry:

1. On ttsim, run the case again on the ttsim release `tt_metal/ttsim-version` names. If it passes there,
   bisect ttsim between that tag and the build that failed: the first bad commit tells whether ttsim
   broke or now models the hardware more strictly, which exposes a tt-metal bug. The case's result
   stays the newest ttsim's: a pass on an older ttsim goes in the entry's evidence, not in STATUS.
2. ttsim's `UnsupportedFunctionality` / `UnimplementedFunctionality` line names the check: read it in
   ttsim's source; formats are `DataFormat` values (`tt_metal/api/tt-metalium/data_formats/data_format.hpp`).
3. An error from the op's validation or program factory is the ttnn op's; one in the kernels' compute
   primitives is LLK's.
4. A case that fails on Blackhole too is not ttsim's.

Write the evidence (commit, file and line, the run) in the entry and set `verified` once it is proven.
