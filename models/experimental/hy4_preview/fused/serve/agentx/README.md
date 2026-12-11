# AgentX with 8 users: the launch of record

What starts and drives the AgentX runs of the serving form of record on one Blackhole Galaxy, through the standalone
server of this tree (`server.py --engine board`, not vLLM): "r30", the model-build switches of the runs of 2026-12-02
(every decode switch of that date, two prefill stacks, a context of up to 1,048,576 positions) with this tree's
defaults for the rest. The model-build switches of the form are set nowhere else in this tree, and all of them are
off by default: a launch from `serve_engine_board.sh` alone runs the decode pass of the defaults.

| life | run | per user (tokens/s) | E2E (tokens/s/user) | first token, p50 | decode, ms a pass | requests |
|---|---|---|---|---|---|---|
| r30 (2026-12-03, these files as they are, the plugin's loop) | `g50e_r30_a` | 78.29 | 52.82 | 0.81 s | 25.59 | 179 |
| | `g50e_r30_b` | 79.33 | 55.58 | 0.79 s | 25.70 | 175 |
| r29 (2026-12-02, 1,048,576 positions) | `g50e_r29_a` | 79.74 | 56.42 | 0.77 s | 25.49 | 176 |
| | `g50e_r29_b` | 78.33 | 54.65 | 0.79 s | 25.45 | 179 |
| r28 (2026-12-02, 786,432 positions) | `g50e_r28_a` | 79.07 | 54.90 | 0.78 s | 25.44 | 174 |
| | `g50e_r28_b` | 77.98 | 54.81 | 0.79 s | 25.28 | 180 |

Averages of the client's own table (`agentx/profile_export_console.txt`: "Output Token Throughput Per User", "E2E
Output Token Throughput", "Time to First Token"); the decode pass is the server's pass clock. AgentX starts every
conversation with a random id, so two runs never send the same texts: compare averages, not requests. The rounds
before them are in `../RESULTS.md`, section 17.

### What r29 literally ran, and what r30 changes
r28 and r29 are the history behind this directory, not runs of it. Against `serve_r30.sh` they differ in three
things:

| | r28, r29 | r30 (these files) |
|---|---|---|
| the serving loop (server, scheduler, policies, store) | the development tree's own, still beside the engine | the plugin's (tenstorrent/vllm-tt-plugin-hy4, `../_plugin.py`): what this tree holds. The lives through `vllm serve` ran it (`g50v3_L78_b`: 79.58 / 55.41 in r28's form) |
| the dispatch buffer of the prefill stack's sliced MoE | 4 entries a token: the default then, `HY4_SHARED_CAPACITY=4` now | the picks a token (8), the default now: no pass can overfill it. No switch in `r30.env` |
| the device's status read behind decode passes | `--engine-arg check_every=512` | `check_every=4096` |

The model-build switches are the same 35, and the scheduler's settings are the same values; r29 set them through
`/admin` before each run, `serve_r30.sh` gives them at the start ("What a run sets"). To run r29's form from here:
`EXTRA_ENV="HY4_SHARED_CAPACITY=4" serve_r30.sh <log-name> <port> --engine-arg check_every=512`.

**r30 is a run of these scripts on the board** (2026-12-03 01:15 to 02:21 UTC: `serve_r30.sh` with the plugin's loop, a driver that runs the checks and then what `run_r30.sh` does). Over the whole life: pool 314 frames, 89,388 decode passes at 25.73 ms, 1,750 prefill passes at 656.2 ms, a status read every 4,096 decode passes at 465 ms a read (0.11 ms a decode pass), the device walk's mismatches 0, the six GPQA questions 4 of 6 with every text equal to the earlier forms'. On full request durations the two runs are 78.06 / 52.68 and 79.12 / 55.45. A first start of the same life on the same day ended 4.5 minutes into its first run with the device time-out inside a prefill pass that is listed as an open fault of the stack; the board was reset and the life started again unchanged.

## Files
| file | what |
|---|---|
| `serve_r30.sh` | starts the server: the model-build switches, the engine arguments, the scheduler's settings |
| `r30.env` | the 35 model-build switches of the form, r29's (a 36th, `HY4_MLP2_PRE_TABLE`, is set by `serve_r30.sh`) |
| `run_r30.sh` | one run: the store cleared, the settings read back from `/stats` (set through `/admin` only where they differ), then the client |
| `serve_hy4.sh`, `run_hy4.sh` | the `tencent/Hy4` companions (DFly2 or plain; `serve_hy4.sh` loads `SWITCHES`, default `hy4.env`, for both forms before `EXTRA_ENV`, `SWITCHES=none` for none; `run_hy4.sh` keeps the server's `block_max` and logs `draft_stats.py`) |
| `hy4.env` | the 20 default model-build switches for `tencent/Hy4` (5 prefill, 15 decode; measured 2026-12-10 at 78 layers, `dfly2`: 74.4 tokens/s/user, 50.6 E2E) |
| `draft_stats.py` | speculative-decoding / walk summary line and result table across preview MTP, official DFly2, and plain run directories |
| `agentx_client.sh` | the client command with every argument written out (no helper of another kit) |
| `prepare_mtp_shared.py` | writes the draft (MTP) layer's expert files in the shared order (needed) |
| `pre_table.pt`, `pre_table.py` | the pre-fetch guesses of the MLP half and how the file was made (optional) |

The files of the form of 2026-11-29 that were here on the branch `hy4-preview/agentx-repro` (`serve_r21.sh`,
`r21.env`, `run_r21.sh`) are replaced, not kept beside these: that form's site pads belong to the kernels of its
own tree, and it was not built again on this one. `r30.env`'s header lists what changed between the two sets.

## What has to be on the host
`serve_engine_board.sh` takes the work area from `HY4_HOST_ROOT`: the python environment
(`$HY4_HOST_ROOT/hy4/tt-metal/python_env`), a tt-metal build with this branch's ttnn changes (`HY4_KBUILD`, default
`$HY4_HOST_ROOT/hy4/kernel/tt-metal`), the checkpoint (`HY4_HF_MODEL`), the logs and the Galaxy lock. The serving
loop is the plugin's (tenstorrent/vllm-tt-plugin-hy4): `HY4_PLUGIN` names a checkout of it unless it is installed
or lies beside this tree.

### Files the build reads
Every one is read by the model with the default named in the file that reads it, and the build logs the directory
it loaded from ("weight sources", "shared experts", "token table", "pre table" in the server's log).
`serve_r30.sh` looks for the expert files and the token table under `$HY4_HOST_ROOT/hy4/kernel/weights` unless the
variable is set.

| variable | default directory | what the serving form reads there | made by |
|---|---|---|---|
| `HY4_HF_MODEL` | | the checkpoint: the decode side's attention, indexer, router, norm and head weights are converted from it at every build (no cache of converted decode weights is read) | |
| `HY4_MOE_STREAMS` | `moe` | the dense FFN of layer 0 only (`layer0/tp32`, 0.38 GB): with shared layers every MoE layer is read in the shared order | `fused/moe/prepare.py --layers 0 --split tp32` |
| `HY4_SHARED_STREAMS` | `moe_shared` | every MoE layer (1 .. 77) in the shared order, gate \| up and down (`layer<N>/tp8g4`, 5.6 GB a layer, 432 GB): layers 1 .. 45 once for both programs, 46 .. 77 for the decode side | `fused/moe/prepare.py --order shared --kinds gate_up down --split tp8g4` |
| `HY4_MTP_SHARED_STREAMS` | `moe_mtp_shared` | the draft layer's experts in the shared order (`layer78/tp8g4`, 5.6 GB) | `prepare_mtp_shared.py` here |
| `HY4_MTP_TABLE_DIR` | `mtp` | the draft layer's token table, `mtp_token_table_bf16.v2.pt` (1.48 GB), with a stamp of the embedding and the layer it was made from | the build itself: made from the checkpoint when the file is missing or its stamp is another (33 s in the one log of it) |
| `HY4_MLP2_PRE_TABLE` | `pre_table.pt` here | the pick counts behind `HY4_MLP2_PRE=6` (81 KB); with the variable unset and `HY4_MLP2_PRE` on, the model reads `pre_table.pt` here itself (`layer_mlp/program.py` `PRE_TABLE`) | `pre_table.py` here |
| `PREFILL_TTNN_CACHE` | `$HY4_HOST_ROOT/hy4/prefill-cache/weights` | the prefill stack's converted weights (`hy4_preview_bh_32dev/8x4_tp32` under it, 446 GB). The stack's MTP level (`HY4_PROMPT_ENTRIES=1`) keeps its own files BESIDE that root, in `hy4_mtp_ttnn_cache_mlafmt2` of the root's parent (0.15 GB; `TT_GLM53_MTP_TTNN_CACHE` names another place): "The prefill stack's two caches" below | the prefill stack, at its first build |

Not read by this form, although older launchers set them: `HY4_DECODE_WEIGHT_CACHE` (the cache of the earlier
decode model in `tt/model.py`; the fused model has none) and `HY4_MTP_STREAMS` (the draft layer's files in the
other container: a model WITHOUT shared layers reads them).

The shared-order files of the draft layer are what a model with `draft_steps` and shared layers cannot be built
without ("Making the expert files" has the command).

### The expert files are built at the start when they are missing
`../prepare_on_start.py` checks the three expert variables above before any process opens the mesh, and builds
from the checkpoint whatever is missing or incomplete; then the build goes on as before. Where it runs:
- `serve_vllm.sh` and `serve_engine_board.sh` (the standalone server of `serve_r30.sh`): check and build, before the
  Galaxy lock is taken (`serve_engine_board.sh` takes the model's arguments from its `--engine-arg`s and checks the
  roots its caller exported, which `serve_r30.sh` sets). One SIGTERM (or SIGINT, SIGHUP) to the script during the
  build ends the builders and the script; nothing is started.
- `BoardEngine.open`: checks only, never builds (the lock is held there). A missing or incomplete layer is the error
  of `HY4_PREPARE_EXPERTS=0`, with the command that builds them all.
- The import of `generator_vllm_board.py` (the class the plugin loads, in vLLM's front process before the engine
  process exists), only with `HY4_PREPARE_ON_IMPORT=1`: a launch of `vllm serve` by another launcher
  (tt-inference-server's model spec sets it) goes through it. With vLLM's default fork the engine process does not
  import the module again: its worker relies on the front having built or checked the files. A failure is printed
  as one line `HY4_PREPARE error: ...` on stderr, since vLLM reports only that the architecture failed to load.

It builds what the model's arguments read (`HY4_VLLM_MODEL_ARGS`, or the engine's): layer 0; with shared layers
every MoE layer in the shared order (`HY4_SHARED_STREAMS`) and, with drafts, the draft layer; without shared layers
every MoE layer in the paired order of `mlp_split` (`HY4_MOE_STREAMS/layer<N>/tp8g4`). A layer whose model record
names another checkpoint (or another revision) is never built over; one without a record is stale, and the error
names the adoption command (a source check and the record, no conversion) beside `HY4_PREPARE_EXPERTS=rebuild`. A variable that is not set is not looked at; nothing is done on
the simulated mesh. Each of these says so in a line ("HY4_PREPARE nothing checked: ..."). `prepare_on_start` itself
runs without `TT_METAL_MOCK_CLUSTER_DESC_PATH` (it sets it for its builders); the two tools below need it.

| switch | default | what |
|---|---|---|
| `HY4_PREPARE_EXPERTS` | `1` | `0`: never build; a missing, incomplete or stale layer ends the start with an error that names the variables, the paths, the layers and the commands below (a stale layer: the difference). `rebuild`: also build a stale layer again, in place |
| `HY4_PREPARE_WORKERS` | `3` | layers built at once, one process each (on the simulated mesh) |
| `HY4_PREPARE_LAYER_TIMEOUT_S` | `1800` | a builder that runs longer is ended (its process group) and the start fails |
| `HY4_PREPARE_LOCK_TIMEOUT_S` | `7200` | the longest wait for another start's lock of a root; then the start fails and names the lock file |
| `HY4_PREPARE_ON_IMPORT` | not set | `1`: the import of `generator_vllm_board.py` checks and builds; not set: the import does nothing of the kind |

- Complete: a layer's directory (`layer<N>/tp32` or `layer<N>/tp8g4`) has its manifest with this tree's container
  stamp and the directory's layer number, all 64 tensor files, one size for the files of a kind, and sizes that add
  up to the manifest's bytes. A directory the launcher created empty, tensors without a manifest (an interrupted run
  of the tools), a file cut short: incomplete, built again.
- Stale: a manifest with another container's stamp, with none, or of another layer. Not built again by default: the start ends with
  an error that names the root, the layer and the difference (a root may be shared by trees of another format).
  `HY4_PREPARE_EXPERTS=rebuild` builds such layers again in place.
- A layer is built under `<root>/.hy4-prepare/`, checked complete there, and moved into place file by file: the
  older manifest removed first, then the older JSON files of that container format the new build did not write,
  every file the tool wrote, the manifest last. An interrupted start leaves nothing that reads as complete; the next
  start builds the rest.
- The builders run in sessions of their own: a SIGTERM, SIGINT or SIGHUP to the process that started them, or its
  end by an error, ends them and waits for them; they hold the roots' locks with it (a SIGKILL of that process leaves
  them to finish their layer and release the locks; the next start waits for them).
- A lock file in each root it writes (`.hy4-prepare.lock`): a second start waits, then finds the files complete. A
  volume where the lock cannot be taken (read-only, no locks) ends the start with an error that names the file.
  The leftovers of an interrupted build are removed, then the free space of each file system (the roots on one are
  summed) and the checkpoint (`HY4_HF_MODEL`) are checked before anything is built.
- The server's log has a line a layer ("HY4_PREPARE ... layer N ... in S s"). All 79 layer directories (438 GB,
  into an empty root on a local NVMe disk, off the board): 2,028 s with three processes, 42 to 85 s a layer, 65 GiB
  of memory at the peak for the three; every tensor file equal in every byte to the files the runs of record
  loaded. With every file complete the check took 2 to 6 s (a stat of about 5,000 files on a network disk).

`HY4_PROMPT_ENTRIES=1` (in `r30.env`) is a switch, not a file: the prefill stack also writes the draft layer's
entries of a prompt, so drafts are right from the first decode pass behind a prefill. It changes what the prefill
stack's root has to hold ("The prefill stack's two caches").

### Making the expert files
All three tools run on the host alone: on the simulated mesh (`TT_METAL_MOCK_CLUSTER_DESC_PATH` set; they refuse to
run without it, since ttnn's host tensor conversion would open the board), with this tree and the build's `ttnn` on
`PYTHONPATH` and the checkpoint in `HY4_HF_MODEL`. The descriptor is a file of the UMD submodule: a checkout
without its submodules takes the build tree's.

    export TT_METAL_MOCK_CLUSTER_DESC_PATH=<build>/tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml
    export HY4_HF_MODEL=<checkpoint>
    W=$HY4_HOST_ROOT/hy4/kernel/weights
    # layer 0, the dense FFN (HY4_MOE_STREAMS)
    python -m models.experimental.hy4_preview.fused.moe.prepare --layers 0 --split tp32 --out $W/moe
    # MoE layers 1 .. 77 in the shared order (HY4_SHARED_STREAMS); --layers takes one layer or several
    python -m models.experimental.hy4_preview.fused.moe.prepare --layers $(seq 1 77) --split tp8g4 --order shared \
        --kinds gate_up down --out $W/moe_shared
    # the draft layer in the shared order (HY4_MTP_SHARED_STREAMS)
    python models/experimental/hy4_preview/fused/serve/agentx/prepare_mtp_shared.py $W/moe_mtp_shared

Each layer's directory gets `manifest.json` (`manifest.shared.json` in the shared order) with the container's stamp;
the build compares the stamp before it loads a layer.

What was run, and what the times are of:

| files | size on our host | time | what the time is |
|---|---|---|---|
| layer 0 (`moe/layer0`) | 382,247,700 B | 4.7 s | the tool's own figure for the layer (`mk5_prepare_tp32.log`) |
| layers 1 .. 77, shared order (`moe_shared`) | 431,640,513,619 B (5,605,711,872 B of tensors a layer) | 36.5 to 100.6 s a layer, 5,185 s summed | the tool's figure a layer (`g50s_prepare_shared_0.log`, `_1`, `_2`): three processes side by side, each taking every third layer, with 1,701, 1,745 and 1,739 s of layer time; the logs carry no start time, their last lines are 44 s apart |
| the draft layer, shared order (`moe_mtp_shared`) | 5,605,724,999 B | 21.5 s | the tool's figure (`g50e_r5_mtp_shared.log`) |
| the token table (`mtp/mtp_token_table_bf16.v2.pt`) | 1,484,785,830 B | 33 s | the build's own line, in a job at low priority on four cores (`g50v3_rev1i_eng6_mock.log`); the only log of it |
| `pre_table.pt` | 81,449 B | | in this directory |
| the prefill stack's root | 446,103,571,046 B | 1,877 s | the stack's build in a start that converted layers 5 .. 77 into the root (`e2e_bd_L78_P31_tp32.log`, 2026-11-25, on the board); 118 s with one layer's attention weights missing (`e2e_bd_L78_P31_tp32_b.log`). A start on an EMPTY root was not timed |
| the MTP level's directory beside it | 151,086,720 B | | written by the first start with the level, not timed apart |

About 885 GB in all beside the checkpoint (1,560,018,399,506 B). The serving lives' root was a directory of links
into the root of the earlier runs plus 49 files, 5.8 GB, of its own (the rest of layer 77, the final norm and
`ihc_head.pt`: with the level the last layer runs whole); the 446 GB count what the links lead to.

The three command lines above were run as written on 2026-12-03, each into an empty directory on the simulated
mesh: layer 0 (6.6 s), layer 1 of the shared order alone (33.2 s) and the draft layer (33.0 s). In every case the
64 tensor files are equal in every byte to the ones the runs of record loaded, and only the manifest differs (it
holds the times). The other 76 layers of the shared order were made on 2026-11-26 by the same command line, one
layer a call (the logs above); `$(seq 1 77)` in ONE call, as written here, was not run.

### When a file is missing
- An expert root that is not a directory: `serve_r30.sh` names it and exits with status 2 before anything else (a
  new host: create the three directories, empty, and the start builds the files).
- An expert file: built at the start (above); with `HY4_PREPARE_EXPERTS=0` the start ends with an error that
  names what is missing. Files of another container: the start ends with an error (above, "Stale").
- With `HY4_MLP2_PRE` on and no file at `HY4_MLP2_PRE_TABLE`: `serve_r30.sh` names it and exits with status 2
  before the server is started. A launch that does not go through `serve_r30.sh` ends in `torch.load`'s
  FileNotFoundError inside the build; with the variable unset the model reads `pre_table.pt` here.
- No token table, or one of another checkpoint: the build makes it (the table above) and says why the kept file was
  not used; `HY4_MTP_TABLE_DIR` has to be writable then.
- Nothing under `PREFILL_TTNN_CACHE`: the next section.

### The prefill stack's two caches
The stack checks its root category by category and converts what is missing from the checkpoint into it
(`tt_prefill_runtime.py`: "TTNN weight cache at ... is missing ...; building it from the checkpoint"), so the root
has to be writable whenever something is missing, and the first start pays for the conversion (the table above).
With the root complete the log says "TTNN weight cache complete at ...; loading from disk".

A root built WITHOUT `HY4_PROMPT_ENTRIES=1` lacks most of layer 77: without the level the stack's last layer only
fills its KV slot (`prefill_bridge.py`: `kv_only_last_layer` is off with the level). By the code such a root is
completed from the checkpoint at the first start with the switch, as any incomplete root is; a start of this
launch on a root of that kind was not tried.

The MTP level's directory is different. EVERY start of the four lives we looked at (`g50e_serve_r28.log`,
`g50e_serve_r29.log`, `g50e_serve_r30.log`, `g50v3_L78_b.log`) logs, once for each of the two prefill stacks,
"MTP weight cache incomplete at .../hy4_mtp_ttnn_cache_mlafmt2/...; building it from <checkpoint>": the level is
built without its attention's output side and without its MoE, and the check of that form looks for a file the
directory never gets ("TTNN cache missing: layer_78.mla.kv_a_layernorm"). So the level's weights are read from the
checkpoint at every start, not only when the directory is empty (in r30's log the line of the level's build
follows within 25 ms; the level's share of the start is not timed apart). The six files in the directory are those
of the first start (2026-11-26) and no later start added or changed one. The directory was writable in every one of
these starts; a start with it read-only was not tried.

### The kernels' cache
`serve_engine_board.sh` and `serve_vllm.sh` set `TT_METAL_CACHE` (`$HY4_HOST_ROOT/hy4/kernel/jit-cache`): tt-metal
keeps the compiled kernels there and takes them from there at the next start. A directory that does not outlive the
server means every kernel is compiled again at every start. We have not timed a start on an empty one.

### The same files under tt-inference-server
The model's entry in tt-inference-server (tenstorrent/tt-inference-server#5654) names the same variables relative to
its TT cache directory:

| variable | under the TT cache |
|---|---|
| `HY4_MOE_STREAMS` | `weights/moe` |
| `HY4_SHARED_STREAMS` | `weights/moe_shared` |
| `HY4_MTP_SHARED_STREAMS` | `weights/moe_mtp_shared` |
| `HY4_MLP2_PRE_TABLE` | not set: the model reads `pre_table.pt` of the image's tree |
| `HY4_MTP_TABLE_DIR` | `weights/mtp` |
| `PREFILL_TTNN_CACHE` | `prefill-cache/weights` |
| `TT_METAL_CACHE` | `kernel-cache` |

### The pre-fetch table (optional)
`HY4_MLP2_PRE=6` lets every chip fetch 6 expert slots before the router has run; `pre_table.pt` says which experts
to guess (pick counts of three recorded texts, `[78, 256]`). A wrong guess costs time, never correctness. To run
without it, start with `EXTRA_ENV="HY4_MLP2_PRE=0"`.

### The client
AIPerf at the pin tt-inference-server uses for its agentic traces runs, in an environment of its own
(`AIPERF_PYTHON`). The arguments are those of tt-inference-server's AgentX configuration ("ci" shape: 900 s, 8
users), `--max-context-length 1048576` included: the kit's own value, which this form serves. `agentx_client.sh`
discovers `MODEL` from `/v1/models` and defaults `TOKENIZER` to `MODEL` (set `TOKENIZER` explicitly if `MODEL` is a
served alias); the tokenizer (`models--<org>--<name>` for the served model — `tencent/Hy4` and `tencent/Hy4-preview`
have different tokenizers) and the public trace dataset are read through the caller's Hugging Face variables (for the
older `../run_agentx.sh` and `../run_agentx_client.sh` scripts, `$RUNS/hf_hub` must hold `models--<org>--<name>` for
`TOKENIZER`).

## Running
    export HY4_HOST_ROOT=<work area>
    S=models/experimental/hy4_preview/fused/serve/agentx
    DRY=1 $S/serve_r30.sh agentx_r30 18760                                      # prints the environment and the command
    setsid nohup $S/serve_r30.sh agentx_r30 18760 > serve_r30.out 2>&1 &      # its pid is the server's
    # wait for: curl -o /dev/null -w '%{http_code}' http://127.0.0.1:18760/health  -> 200
    # (watch the pid too: a failed build ends the process)
    AIPERF_PYTHON=<venv>/bin/python CPUS=24-31,56-63 $S/run_r30.sh agentx_r30_a 18760
    AIPERF_PYTHON=<venv>/bin/python CPUS=24-31,56-63 $S/run_r30.sh agentx_r30_b 18760
    kill -TERM <server pid>                                                    # once; never kill -9

A run takes about 22 minutes (warm-up, then 900 s). The server holds the Galaxy for its whole life.

What the server logged while it built in r29's life (`$HY4_HOST_ROOT/hy4/logs/<log-name>.log`):
`pool allocated: 314 frames`, `engine built in 373 s: pool 314 frames (2572288 positions), workbench 128 frames,
the longest context 1048576 positions`. A smaller pool means less free DRAM beside the programs than that host had.
The launcher writes the life's switches into the log's first lines (`switches: ...`), and the engine the plugin's
path and commit (`the serving loop that drives this engine: ...`).

## What a run sets
Every setting of the runs of record can be given when the server starts, and `serve_r30.sh` gives them there.
r29's life started with another policy (few rows 4 / 5 s, queue fifo, grid 4,096, no spin wait, no rows kept)
for its start-up checks and set the runs' values through `/admin` before each run; `/stats` of that life shows the
values below in force during the runs. Given at the start, they have run on the board through `vllm serve` (the
same engine arguments and `ServeConfig` fields, with `park_rows` 0), not through this script.

| setting | value | at the start (`serve_r30.sh`) | while serving (`run_r30.sh`, only when `/stats` differs) |
|---|---|---|---|
| layers, longest context | 78, 1,048,576 positions | `--engine-arg layers=78`, `max_positions=1048576` | |
| the device's status read | behind every 4,096th decode pass (r29: 512th) | `--engine-arg check_every=4096` | |
| shared expert layers | 1 .. 45 (one copy of the routed experts for both programs) | `--engine-arg shared_layers=[...]` | |
| drafts | 2 draft steps; verify blocks of up to 4 rows, rule "short" | `--engine-arg draft_steps=2`, `--set block_max=4 --set block_rule=short` | `/admin/block_max?value=4` |
| scheduler | policy guard: no prefill pass while an answer of at most 256 tokens decodes, or after 7 s; the shortest job's prefill first; at most 8 prefill passes in a row | `--set policy=guard --set policy_k=256 --set max_wait_s=7 --set queue=sjf --set prefill_cap=8` | `/admin/policy?name=guard&k=256&max_wait_s=7&queue=sjf` |
| prefill grid | 512 | `--engine-arg prefill_grid=512` | `/admin/model?prefill_grid=512` (takes force with a clear of the store) |
| rows for short answers | 5 rows, at most 256 tokens, 2 s | `--set park_rows=5 --set park_short=256 --set park_max_s=2` | `/admin/model?park_rows=5&park_short=256&park_max_s=2` (`PARK=0`: `park_rows=0`, a control run) |
| the host's wait for a pass | spin, share 0.9, margin 1.0 ms | `--engine-arg spin_wait=true` (these are its defaults) | `/admin/model?spin_wait=1&spin_share=0.9&spin_margin_ms=1.0` (`SPIN=1` only: `/stats` does not show it) |
| the store | empty before every run | | `/admin/clear_store` (always) |
| model build | `r30.env` | environment | |

Through `/admin` only: the clear of the store, another share or margin of the spin wait, the probes
(`probe_every`), and whatever a run changes against the start (the control run's `park_rows=0`).

## The four decode switches of 2026-12-02, and what ran with them
`HY4_SEL_ONE`, `HY4_DRAFT_HEAD_BFP8`, `HY4_P1_QA2` and `HY4_MLP_RELAY_PAUSE` are off by default and on in
`r30.env`, with the acceptance walk on the device (`HY4_DM_WALK=1`). Each was first gated alone against the tree
before it (6 layers on the board: ids, logits and committed tokens; 78 layers: the pass's time). What ran with all
four on together and the walk's switch:

| what | where | result |
|---|---|---|
| the serving form's regression, 90 tests (`g50d_reg_rp_on_mock`) | simulated mesh (programs compiled and checked, nothing executes) | 90 passed |
| the engine's golden and blocks stages at 6 layers, both prefill stacks, 2 draft steps, layers 1 and 2 shared (`g50d_eng6_rp_on`; `tests/test_board_engine.py`) | board | against the kept outputs of the same stages with the first two switches alone: ids equal 32 / 32 and 6 / 6, logits equal in every bit, the 8 fresh prompts equal; verify blocks: the committed tokens equal on 18 of 18 requests (558 tokens). The walk's switch was in the job's environment; the job's log has no line of the walk's own |
| the pass's time at 78 layers by layout (`g50d_cost78_rp`) | board | passed; 0.11 to 0.26 ms a pass below the tree without the fourth switch |
| server life `g50e_r28` (78 layers, standalone server, 786,432 positions): two AgentX runs, then six GPQA questions | board | 79.07 / 54.90 and 77.98 / 54.81; walk mismatch 0, fallback 0, faults 0; GPQA 4 of 6, every text equal in every character to the reference life's (`g50e_r23`, which answered 42 of 48) |
| server life `g50v3_L78_b` (78 layers, the same form through `vllm serve`) | board | run a 79.58 / 55.41; run b ended by a device time-out in a prefill pass |
| server life `g50e_r29` (78 layers, standalone server, 1,048,576 positions): two AgentX runs, then the six GPQA questions | board | 79.74 / 56.42 and 78.33 / 54.65; over the life 87,938 decode passes queued by the device and 1,122 written by the host, walk mismatch 0, fallback 0, faults 0; GPQA 4 of 6, texts equal to the reference life's |

Not run with them: the 48 GPQA questions in full (the six long ones stand for them since `g50e_r24`: their texts
are compared character by character), and anything on a second Galaxy.
All of these ran with the dispatch buffer at 4 entries a token and, the `vllm serve` life aside, with the
development tree's loop.

## How this directory was checked
- `bash -n` on the three scripts.
- `tests/test_agentx_launch.py` (CPU only): `DRY=1 serve_r30.sh` gives the 35 switches of `r30.env` and no
  `HY4_SHARED_CAPACITY`, the paths under `HY4_HOST_ROOT` and the arguments above; no file here names a path of a host; the server's command of the
  dry run, started on a stand-in engine (the emulated one behind `BoardEngine.open`: the plugin's server, HTTP
  thread and scheduler as on the board), shows the form's settings in `/stats` from the start; `run_r30.sh` against
  it with a stub in the client's place sends no `/admin` call but the store's clear, and the stub gets the client's
  arguments of record; `PARK=0` sends the one call `park_rows=0`.
- `r30.env` is the switch set the server of `g50v3_L78_b` wrote into its log (`serve_vllm.sh` logs its switches;
  `serve_engine_board.sh` did not until now), paths aside.
- A whole life off the board: `serve_r30.sh` with `HY4_SERVE_MOCK=1` (`serve_engine_board.sh` on the simulated
  mesh: no board, no lock) at 6 layers, behind the driver of the next life of record: the build, the start-up
  checks, two runs with a stand-in client, the stop on one SIGTERM. The simulated mesh executes nothing, so no text
  is judged there.
- Not checked: a build on the board from these scripts; the client itself (AIPerf was not started).

## Not carried over from r29's life
- Its driver ran checks between the server's start and the first run (a conversation crossing a frame boundary,
  retrieval requests, the same texts with and without verify blocks, the texts with rows parked, and a retrieval
  pair after the grid change) and the six GPQA questions behind the last run. They need scripts that are not in
  this tree; they do not change the server's state for the runs.
- That life's prefill weight cache was a root of its own, built with the draft layer's level
  (`HY4_PROMPT_ENTRIES=1`).
