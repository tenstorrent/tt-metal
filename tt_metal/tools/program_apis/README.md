# program_apis

Which TTNN ops and which LLK functions does a program need?

This is a proof of idea on **mock data**. The programs in `programs.json` are
invented, and the two models are stand-ins: each is a set of per-op tests that
already lives in this repository, not a full model.

## The idea

A program names its models. Each model is run once per platform, under two
tools at the same time:

    llk_api_analyzer --run  [ pytest <test> --trace-params ] ...

- `tt_metal/tools/llk_api_analyzer` reads the kernels the run compiled and
  lists the LLK functions in them. It is not on `main` yet (see Setup).
- `ttnn.operation_tracer` (switched on by `model_tracer/tracer_pytest_plugin.py`)
  records each TTNN op the run called.

The output of a run is a few files in `runs/<model>/<platform>/`. Those files
are the source of truth. The tables are rebuilt from them on every query, and
what a program needs is a query, not stored data:

    program -> its models -> their runs -> TTNN ops, LLK functions

## Setup, once

1. Build tt-metal and create `python_env` (`./build_metal.sh`, `./create_venv.sh`).
2. Get the analyzer. It is not on `main` yet and is not part of this change:
   `git checkout origin/halgh/llk-api-analyzer -- tt_metal/tools/llk_api_analyzer`
3. `uv pip install --python python_env/bin/python pyelftools` (the analyzer needs it).
4. Get the simulator: the ttsim release named in `tt_metal/ttsim-version`. Put
   `libttsim_qsr.so` in one directory together with a copy of
   `tt_metal/soc_descriptors/quasar_32_arch_ttsim.yaml` named
   `soc_descriptor.yaml`, and point `platforms.quasar-ttsim.simulator` in
   `programs.json` at the `.so`.

## Use

From the repository root:

    P=tt_metal/tools/program_apis/program_apis.py
    python3 $P run                  # every model some program uses; about 30-40 minutes each
    python3 $P run --model mock-llm # one model; two models can run side by side
    python3 $P status               # what has been run, and how each run went
    python3 $P needs mock-a         # the two lists program mock-a needs
    python3 $P who conv2d           # which models and programs need an op or function
    python3 $P diff mock-a mock-b   # what mock-a needs that mock-b does not
    python3 $P db                   # write program_apis.sqlite, for the dashboard and ad-hoc SQL

A re-run of a model replaces its previous run. There is no history. The run
files and `program_apis.sqlite` are not kept in git.

## Dashboard

`dashboard.py` is a web view of `program_apis.sqlite`. It only reads the
database and needs only the Python standard library.

    python3 $P db                                        # write the database first
    python3 tt_metal/tools/program_apis/dashboard.py     # then open http://127.0.0.1:8765/

| Page | Shows |
| --- | --- |
| Programs | Every program, with its platform and the size of its lists |
| A program | A menu: Models, TTNN ops, LLK functions |
| Models | The program's models, and how each model's run went |
| A model | A menu: TTNN ops and LLK functions for that model, and the run's details |
| TTNN ops, LLK functions | The list for the whole program or for one model, depending on where it was opened |

It listens on this machine only; `--host` and `--port` change that. The
database is opened afresh for every page, so after a re-run, `db` and a
browser refresh are enough. A list built on a partial run says so.

## Files of one run

| File | What it is |
| --- | --- |
| `run.json` | The run's record: commit, status, test counts, the command, and each test that did not pass with how it ended |
| `ops.json` | Per TTNN op: number of calls, and each distinct set of arguments |
| `llk.json` | The analyzer's JSON output, unchanged |
| `tests.tsv`, `logs/`, `collect.log`, `analyzer.log`, `driver.sh` | What ran, and what it printed |

## Tables

| Table | One row per | Filled from |
| --- | --- | --- |
| `program`, `model`, `program_model` | program, model, program-model pair | `programs.json` |
| `run` | model on a platform | `run.json` |
| `ttnn_op` | op name | `ops.json` |
| `llk_function` | function name, with its layer | `llk.json` |
| `run_ttnn_op` | op used by a run: calls, number of configurations | `ops.json` |
| `run_llk_function` | function used by a run: number of configurations, number of kernels | `llk.json` |

`program_op` and `program_llk` are views that join a program to its models'
runs. The two catalogue tables hold names only; everything about how an op or
function is used stays in the usage tables and, in full, in the files.

## Result of the first run

tt-metal `f222c25f2311`, ttsim v1.17.1, Quasar.

| Model | Tests passed | Skipped | Did not finish | TTNN ops | LLK functions |
| --- | --- | --- | --- | --- | --- |
| `mock-cnn` (`yolo_ops`, `-m emulator`) | 103 of 144 | 4 | 37 | 26 | 223 |
| `mock-llm` (`gpt_oss_ops`, `-m emulator`) | 108 of 134 | 11 | 15 | 47 | 238 |

- Program `mock-a` (both models) needs 59 TTNN ops and 270 LLK functions
  (100 compute API, 63 `llk_*`, 107 `_llk_*`). Program `mock-b` (`mock-llm`
  only) needs 47 and 238. 14 ops and 191 functions are needed by both models.
- The analyzer's output for the two runs is 25 MB. The tables built from it
  are 148 KB: 270 function rows and 461 usage rows.
- The tables were checked against the tools' own output: op names and call
  counts against the tracer's log lines, function names per layer against a
  separate count of `llk.json`. Both agree for both models.

## Limits

- **The lists are incomplete where the simulator cannot run a test.** 46 of
  the 52 tests that did not finish stopped on `UnimplementedFunctionality:
  noc_cmd_ctrl: multicast` (conv2d, matmul, linear, sparse_matmul), 3 on
  `UnsupportedFunctionality: tile_rd_bytes` and 3 on the 180 s time limit.
  The op tracer records an op only after it returns, so an op called only by
  such tests is missing from the TTNN list. Its kernels were compiled before
  it ran, so its LLK functions are listed. `status` and `needs` say so.
- A list is only as complete as the stand-in tests. A real model run would
  replace them.
- The TTNN list keeps everything the tracer saw, including host-side helpers
  such as `ttnn.from_torch` and `ttnn.to_torch`.
- `mock-llm` runs with `TTNN_GRAPH_OPS_BF8_AS_BF16=1`, the suite's own switch,
  because Quasar has no block-float formats. Its bfloat8 cases therefore ran
  as bfloat16.
- "Configurations" of an op means distinct argument sets after removing
  values that change from run to run (`hash`, `device_ids`, object addresses).
  That definition is this tool's, not the tracer's.
- The analyzer reads the `trisc0`, `trisc1` and `trisc2` kernels. Whether
  Quasar builds a fourth compute kernel that it would miss was not checked.
- `model_tracer/generic_ops_tracer.py` is not used: it keeps only ops listed
  in `tests/sweep_framework/Allops.txt`, which has none of the
  `ttnn.experimental.quasar.*` ops, so it returned an empty list.
- One pytest process per test, because the simulator ends the process when it
  meets a feature it does not implement. That costs about 10 s per test.
