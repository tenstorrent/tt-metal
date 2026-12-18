"""Long (~33.4K token) chat for the 32K accuracy reference.  Real content: two source files of this checkout
(models/demos/llama3_70b_galaxy/tt/generator.py pasted whole, then the head of ttnn/ttnn/distributed/ttrun.py),
questions by the user, answers written for this bring-up (grounded in the pasted code).  Used by make_texts.py long."""
import hashlib
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
F1 = "models/demos/llama3_70b_galaxy/tt/generator.py"
F2 = "ttnn/ttnn/distributed/ttrun.py"
F2_LINES = 245

A1 = """Here is an overview of `generator.py`, organised around what the `Generator` class has to do for the serving loop.

**Module-level helpers (lines 40-180).** `_as_list` and `_fill_inactive_params_from_active` normalise per-slot sampling parameters: slots that are not currently decoding borrow the parameters of an active slot so that the on-device sampler always sees a full-width batch. `get_prefill_warmup_sequence_lengths` and `get_padded_prefill_len` define the set of prefill shapes the model is compiled and traced for (128, then 1024, then powers of two). `_should_skip_prefix_caching` decides whether reusing a cached prefix is actually cheaper than recomputing the whole prompt, because chunked SDPA and column replication have a fixed overhead. `_get_max_blocks_prefill` and `_pad_or_create_page_table` keep the paged KV page table at a shape the traced programs expect.

**Construction and slot management (184-266).** `Generator.__init__` stores the model, the mesh device and the tokenizer, and sets up the bookkeeping for traces (`trace_id_prefill`, `trace_ids_decode`, the cached trace inputs and outputs). `release_request` frees the sampling state of a finished user, and `_set_prefill_column_mask` configures which mesh columns take part in a prefill when users are spread over the 8x4 mesh.

**Prefill (448-1480).** `prefill_forward_text` is the entry point used by the vLLM plugin. It warms the model up the first time it is called, works out how many tokens of each prompt are already cached (`start_pos`), rounds that down to the SDPA chunk alignment, and then calls `prefill_forward_single_user_text` per user. That function pads the prompt to the traced length, builds the per-user page table, runs the model in prefill mode and either returns logits for the last real token or samples on device. The `_easy_trace_prefill`, `_capture_trace_prefill`, `_prepare_trace_prefill`, `_record_trace_prefill` and `_prefill_forward_trace_text` group implements trace capture: the first call for a padded length compiles and records, later calls only copy new inputs into the persistent input tensors and replay.

**Decode (1486-1860).** `decode_forward` takes the last token and the current position of every active user. In the traced path it first refreshes only the inputs that changed (`reload_inputs`, `reload_page_table`, `reload_sampling_params`), then replays the captured trace, so the host cost per step is a few small copies and one enqueue. `_decode_preparation_key` makes the cache key for a trace from the page-table and sharding configuration, and `_capture_trace_text` records a new trace when the key is unseen. The `_decode_easy_trace_text` variant is the simpler wrapper used by the generic harness.

**Sampling and output (1858-2020).** `sample_decode_on_device` runs top-k/top-p/temperature on the mesh, optionally with penalties computed from the prompt and output token buffers; `read_decode_output` and `process_decode_output_host` read the result back, either asynchronously or blocking, and convert it to tokens or to logits for host-side sampling.

**Convenience wrappers (2021-2157).** `chat_completion` and `text_completion` are the demo paths: tokenise, prefill, loop decode, detokenise. `warmup_model_prefill` is the hook the plugin calls before serving, and `__del__` releases the traces.

In short: prefill is padded, chunk-aligned and traced per padded length; decode is a single traced program per configuration whose inputs are refreshed on every step; and the sampler lives on the device so the host only moves token ids."""

U2 = "Thanks, that helps. One thing I don't get: why does `get_padded_prefill_len` round every length up to 1024 when the prompt is at most 1024 tokens, and then switch to powers of two? Doesn't that waste a lot of compute on short prompts?"

A2 = """It does waste compute on short prompts, and it is a deliberate trade. The function (around line 93) returns 128 for prompts of up to 128 tokens, 1024 for anything up to 1024 tokens, and otherwise the next power of two (`2 ** (seq_len - 1).bit_length()`).

The reason is the number of traces. Every padded length is a separate compiled program and a separate captured trace, and every trace holds device memory for its persistent inputs and its command buffers. The warmup helper `get_prefill_warmup_sequence_lengths` pre-captures one trace per bucket, so the fewer the buckets the shorter the start-up time and the less DRAM is spent on trace buffers. A prompt of 300 tokens padded to 1024 runs about 3.4 times the necessary matmul work, but a few hundred tokens of prefill on a 70B model on a galaxy is only tens of milliseconds, whereas hitting an un-traced shape costs a compile of seconds.

There are two downsides. First, time to first token for short prompts is flat at the 1024 cost, which hurts interactive latency when most requests are a few hundred tokens. Second, as the docstring of `_should_skip_prefix_caching` points out, the coarse buckets erase the benefit of prefix caching for short prompts: if 700 of 900 tokens are cached, the new part is 200 tokens but both pad to 1024, so reusing the prefix saves nothing and still pays the chunked-SDPA overhead. That is why the heuristic compares the padded lengths and falls back to the regular path.

If short-prompt latency matters more than trace memory, the usual remedy is to add intermediate buckets such as 256 and 512 to both functions, at the price of two more traces."""

U3_HEAD = "OK. Now I'd like you to read the beginning of the launcher that starts distributed jobs, `ttnn/ttnn/distributed/ttrun.py`. I only pasted the first part of the file. Please explain what each piece does, why it exists, and point out anything fragile or surprising."

A3 = """This is the first 245 lines of `tt-run`, and nearly all of it is about one problem: building a correct `mpirun` command line on machines whose Open MPI versions and launch environments differ. Going through it in order:

**Imports and constants.** `TT_RUN_PREFIX` tags every log line, `INTERRUPTED_EXIT_CODE = 130` follows the shell convention of 128 plus SIGINT, and `PRETTY_PRINT_THRESHOLD` controls when long commands are printed across several lines. `RANKFILE_LINE_PATTERN` matches rankfile lines of the form `rank 3=hostname slot=0:1` so the host of every rank can be recovered later. `MPI_HOST_FLAGS` lists the spellings of host-selection options so the code can tell when the user has already chosen hosts. `_OPENMPI_VERSION_RE` extracts the major and minor version from the text printed by `mpirun --version`.

**Phase 2 troubleshooting hints.** The launcher works in two phases: phase 1 discovers the physical topology and writes rank bindings, phase 2 launches the real application. The two constants and `_emit_phase2_troubleshooting_hint` print a different hint depending on whether the user went through the new mesh-graph-descriptor flow, where a stale phase 1 cache is the likely culprit and `--force-rediscovery` is the cure, or the legacy rank-binding flow, where the golden mapping files should be checked. It is a small function, but it shows the design: failures during discovery are common enough that the tool prints advice instead of only the error.

**`ORIGINAL_CWD`.** The working directory is captured when the module is imported. Under SLURM or sbatch the directory can change between submission and execution, and every relative path later given to mpirun must be relative to the directory that `subprocess.run` actually uses, so freezing it at import time is the safe choice. The downside is that anything that changes directory before the import silently changes the meaning of all later relative paths.

**`RankfileSyntax`.** The same placement request is spelled three different ways: `--map-by rankfile:file=PATH` for Open MPI 5.x with PRRTE, `--rankfile PATH` for 4.x, and `--mca rmaps_rankfile_path PATH` as a fallback. The enum names these, and `_parse_rankfile_syntax_option` maps the `--rankfile-syntax` command-line choice onto it, where `auto` returns `None` so that detection decides.

**`_plain_mpirun_beside` and `get_mpi_launcher`.** This is the most interesting part of the section. The docstring explains that the repository wants the ULFM-capable Open MPI that tt-metal is linked against, found through `mpirun-ulfm` on the `PATH`, but the launcher it returns is the plain `mpirun` that sits next to it, never the wrapper. The wrapper adds `--with-ft ulfm`, which makes the job fault tolerant: a rank that dies from SIGABRT or SIGSEGV no longer takes the job down, the surviving ranks keep waiting, and `mpirun` can even exit with status 0 when every rank crashed, so a CI step would report success for a failed run. The code resolves symlinks with `Path.resolve(strict=True)`, takes the sibling file named `mpirun` and checks that it is executable. If that fails it warns and falls back to the wrapper itself, and if there is no `mpirun-ulfm` at all it falls back to plain `mpirun` from the `PATH`. Anyone who really wants fault tolerance has to ask for it explicitly with `--mpi-args "--with-ft ulfm"`.

**`rankfile_path_for_mpi_cli` and `build_rankfile_args`.** PRRTE misparses absolute POSIX paths in `rankfile:file=...` because the extra slashes look like unsupported qualifiers, so the path is always converted to one relative to the working directory of the mpirun call. If the rankfile lives outside that directory the relative path starts with `..`, and the code only warns. `build_rankfile_args` then returns the argument list for whichever syntax was chosen and raises `ValueError` for an unknown one.

**`_parse_hosts_option`.** A click callback that validates `--hosts`. It splits on commas, strips whitespace, drops empty entries and rejects duplicates, hostnames that start with a dash, hostnames containing newlines or tabs, and hostnames containing spaces. The dash check exists because an empty shell variable after a bare `--hosts` would otherwise swallow the next option and turn it into a hostname, which the error message mentions explicitly.

**`_get_openmpi_runtime_version`.** It runs `mpirun --version` with a ten second timeout, searches stdout and stderr together, and returns `(major, minor)` or `None`. Returning `None` on any failure makes the caller choose the older `--rankfile` syntax.

**Things I would call fragile.** First, version detection relies on parsing human-readable text, so a vendor build that prints its version differently falls back to the 4.x syntax even if it is 5.x underneath. Second, the validation in `_parse_hosts_option` only covers the shape of the string, not whether the hosts are resolvable. Third, the cwd freeze at import time already mentioned. Fourth, the ULFM behaviour depends on an installation layout, a sibling `mpirun` next to the resolved `mpirun-ulfm`, which holds for the Docker images and the Debian packages but is not guaranteed elsewhere. In every one of these cases the code logs a warning rather than failing, which keeps launches going but moves problems from start-up time to a harder-to-diagnose failure later."""


def build_long(build):
    f1 = (REPO_ROOT / F1).read_text()
    lines2 = (REPO_ROOT / F2).read_text().splitlines(keepends=True)[:F2_LINES]
    f2 = "".join(lines2)
    u1 = (
        "I am trying to understand the serving generator of our Llama-3 70B galaxy implementation. Below is the whole of "
        f"`{F1}`. Please give me a structured overview of what the Generator class does for prefill and for decode, how "
        "traces are used, and what the module-level helpers are for.\n\n```python\n" + f1 + "\n```"
    )
    u3 = U3_HEAD + f"\n\n`{F2}` (lines 1-{F2_LINES}):\n\n```python\n" + f2 + "\n```"
    messages = [
        {"role": "user", "content": u1},
        {"role": "assistant", "content": A1},
        {"role": "user", "content": U2},
        {"role": "assistant", "content": A2},
        {"role": "user", "content": u3},
        {"role": "assistant", "content": A3},
    ]
    sha = lambda p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest()[:16]
    commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    note = (
        f"user-pasted real files of this checkout: {F1} (whole, sha256[:16] {sha(F1)}) and {F2} (lines 1-{F2_LINES}, "
        f"sha256[:16] of the whole file {sha(F2)}); tt-metal HEAD at build time {commit}; assistant answers written for this bring-up"
    )
    return build("long32k", messages, source_note=note)
