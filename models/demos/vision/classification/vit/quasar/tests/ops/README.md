# ViT Quasar per-op tests

Each distinct op call the model makes, alone: the Quasar op on the device against the host op of
`../../tt/tt_host_fallback.py`, from the same inputs. A failing case names one op, one call site and
one set of arguments, with no model around it.

| File | What it is |
|---|---|
| `test_<op>.py` | One case per distinct call of `<op>` in the model, id = its call site (`ttnn_optimized_sharded_vit_quasar_366` = `ttnn_optimized_sharded_vit_quasar.py:366`). Generated: do not edit. |
| `op_check.py` | What every case runs: makes the inputs, runs the op on the host and on the device, compares. |
| `generate_op_tests.py` | Writes the `test_<op>.py` files from a recorded model run. |
| `run_op_tests.py` | Runs the tests and writes the results to `STATUS_<platform>.md` ([Status](#status)). |
| `triage.json` | The diagnosed failures: area, cause and fix, which the md shows per case ([Triage](#triage)). Written by hand, kept on regeneration. |

A case holds the call's shapes, dtypes, layouts, memory configs and other arguments. Its inputs are
drawn like the model's values: their mean, spread and range; masks and indices from their own values.
Some calls raise on the device in the recorded run because the Quasar op does not support them yet;
the host fallback ran them instead. Their cases carry that error, for example `test_reshape.py`
`..._322`: "Quasar reshape of MX tensors ... supports only metadata-only views". When such a case runs:

- the device op raises the same error: xfail, the known gap;
- it raises another error: failed, something else broke;
- it runs: checked like any other case, so it passes once the Quasar op supports the call.

A case passes when the device output has PCC >= 0.999 with the host output, an RMS difference of at most 3%
of the host's RMS, and no value further off than 5% of the host's largest. Integers, and the ops that only move or select values (`EXACT` in `op_check.py`), must match
exactly.

## Run

From the tt-metal root, with the ttsim `TT_METAL_*` variables of [../../README.md](../../README.md), "Run on
ttsim". The tensors are mxint8, which only Quasar has, so these cases do not run on Blackhole. Steps 1 and 2
are needed only after a change to the model; the generated tests in the repo come from them.

```sh
# 1. Record every distinct op call of an end-to-end run: 12 layers, 2 cores, about 7 minutes
VIT_HOST_FALLBACK=1 VIT_RECORD_OPS=/tmp/vit_ops pytest --timeout=0 \
    models/demos/vision/classification/vit/quasar/tests/pcc/test_ttnn_optimized_sharded_vit_quasar.py::test_vit

# 2. Write the test_<op>.py files from the recording
python models/demos/vision/classification/vit/quasar/tests/ops/generate_op_tests.py /tmp/vit_ops \
    "vit-base-patch16-224, batch 10, 12 layers, 2 cores"

# 3. Every case -> STATUS_ttsim.{json,md}, with VIT_HOST_OPS unset: a case whose op or call site it names is skipped
python models/demos/vision/classification/vit/quasar/tests/ops/run_op_tests.py
```

Some of the cases, or one case. Through `run_op_tests.py` the result goes into `STATUS_ttsim`; through
`pytest` it does not, and a ttsim abort ends that run:

```sh
python models/demos/vision/classification/vit/quasar/tests/ops/run_op_tests.py -k "test_add or test_softmax"
python models/demos/vision/classification/vit/quasar/tests/ops/run_op_tests.py -k "test_linear and quasar_340"
pytest models/demos/vision/classification/vit/quasar/tests/ops/test_linear.py -k quasar_340
```

`-k` matches substrings of the whole test id, and every id holds "vit" and "quasar".

### 1. Record

`VIT_RECORD_OPS=<dir>` writes each distinct call, before it runs, to `<dir>/index.json`, with
the error it raised on the device if any; a later recording to the same directory replaces it.
Sharded memory configs and program configs name logical cores, which start at (0,0) on every
architecture. Record on a grid no larger than the one the tests run on: a larger one also changes the calls,
as the model shards its activations in L1 when they fit the grid.

The run logs a `critical` line for every device call that raises (tt-metal logs each `TT_THROW` and
`TT_FATAL`), followed the first time per call site by `[QSR] <op> (<device op>) at <site> on the host: <reason>`:
the host fallback ran it, and the recording keeps the error.

### 2. Generate

The second argument of `generate_op_tests.py` names the recorded run, for example
`"vit-base-patch16-224, batch 10, 12 layers, 2 cores"`: the model, its layers and the grid. The recording does not
hold them, and each test file's docstring states them. The script replaces every generated
`test_<op>.py` and deletes the `STATUS_*` files, whose results belong to the old cases.

### 3. Run the cases

`run_op_tests.py` takes pytest's arguments. It runs pytest in a child process: ttsim aborts the
process on a feature it lacks, and the case that did it fails with ttsim's error line while a new
child goes on with the next cases. A hung kernel waits forever unless `TT_METAL_OPERATION_TIMEOUT_SECONDS`
is set, and ttsim runs leave it at 0: a case that runs `OP_TESTS_CASE_TIMEOUT` seconds (default 600 on
ttsim, off on silicon) is killed and fails as a hang. On ttsim each case runs in a process of its own (`OP_TESTS_ONE_PER_PROCESS`, default 1 there): the
first program after the device is closed and opened again in one process hangs on ttsim, and the device
fixture does that between cases. To fit a job time limit, split a ttsim run with `-k`
(`-k 'test_a or test_c'`, then the rest); parts can run at the same time, each with its own
`TT_METAL_CACHE`.

## Status

`run_op_tests.py` keeps the result of every case in `STATUS_<platform>.json` and writes them to
`STATUS_<platform>.md`: [STATUS_ttsim.md](STATUS_ttsim.md).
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

Write the evidence (commit, file and line, the run) in the entry and set `verified` once it is proven.
