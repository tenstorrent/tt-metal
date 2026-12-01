# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end benchmark of Qwen3.8-Flash-Next on a Blackhole Galaxy (8x4): prefill + greedy decode.

Loads the model once (real checkpoint at HF_MODEL, device weights from the cache), then for every point of the run
matrix (input length x batch x trace) runs warm-up iterations, then --reps timed iterations of one prefill followed
by --osl - 1 decode steps (the prefill yields the first output token). Results go to --out:

  env.json        commits of the three repos, ttsim / firmware / KMD versions, host setup (CPU governor)
  results.json    per configuration: median / spread of every metric over the repetitions, accuracy, memory
  results.csv     the same, one row per configuration (the metrics table of the report)
  runs.csv        every repetition, raw
  op_counts.json  (--count-ops) top-level TT-NN ops per prefill / decode step, by module
  profile.json    (--profile) host wall time of the profiled prefill and decode step, for analyze_profile.py

Modes (see README.md):
  default        the timing matrix
  --profile      one prefill (--profile-isl) and one decode step between Tracy signposts, under `python -m tracy`
  --count-ops    the op counts only; with --random-weights it also runs on the simulator (run_sim_op_count.sh)

Bring-up limits that shape the matrix (tt/model.py): one user per chip, so a batch of up to 32 users (the layout
the vLLM server runs; empty slots still run in the same program); no tracing; context <= --max-seq-len (the
KV cache length), so an input length that does not leave room for --osl output tokens is cut to the largest
multiple of 128 that does. Inputs above 2048 tokens (the QSA indexer budget) run sparse attention. Unsupported points are recorded as such, not skipped silently.
"""

import argparse
import contextlib
import csv
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from models.demos.qwen38_flash_next.perf import env_info, golden, instrument, stats
from models.demos.qwen38_flash_next.tt.matmul_configs import selected_decode_configs
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK
from models.demos.qwen38_flash_next.tt.sampling import UserParams

# KV cache length of the default matrix: room for the 4096-token input (above the 2048-token QSA budget) and 128
# output tokens. Without --max-seq-len the run takes the longest input plus the output, in whole prefill chunks.
MAX_SEQ_LEN = 4224
# Text for the prompts: ~6.9k tokens of synthetic prose (a few sentences repeated), one passage per mesh row at
# its own offset (the passages overlap at long input lengths).
TEXT = Path(__file__).with_name("bench_prompt.json")
# Context of the inputs longer than TEXT: the tech reports (real prose), as a chat-template user message with
# thinking off and a question after the document, so the model answers at once as it would in serving.
LONG_TEXT = Path(__file__).parents[4] / "tech_reports"
LONG_QUESTION = "\n\n---\n\nSummarize the document above in two sentences."
# Device-hygiene check of CLAUDE.md: nothing else may hold the Galaxy.
HYGIENE_PATTERN = "vllm|EngineCore|TTVisibleDevicesDiscovery|run_vllm_api_server|pytest"
GALAXY_CHIPS = 32
# Per-repetition metrics, in table order.
METRICS = (
    "ttft_ms",
    "prefill_tok_s",
    "decode_ms_per_step",
    "decode_tok_s_per_user",
    "decode_tok_s_total",
    "e2e_tok_s_total",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--isl", default="128,1024,2048,4096", help="input lengths, comma-separated (multiples of 128)")
    p.add_argument("--osl", type=int, default=128, help="output tokens per run (1 from prefill + osl-1 decode steps)")
    p.add_argument("--batch", default="8,32", help="users per run, comma-separated (supported: 1..32, one per chip)")
    p.add_argument(
        "--trace",
        choices=("on", "off"),
        default="on",
        help="decode mode: on (default) traced, as the server runs it; off eager",
    )
    p.add_argument(
        "--token-select",
        choices=("device", "host"),
        default="device",
        help="decode steps: greedy tokens picked on device (default; only the ids are read back) or host argmax of the\n"
        "full logits (the accuracy guard and --record-golden always read the logits)",
    )
    p.add_argument(
        "--sampling",
        choices=("greedy", "generation_config"),
        default="greedy",
        help="decode token selection: greedy, or sampled with the checkpoint's generation_config (temperature 1.0,\n"
        "top_k 20, top_p 0.95): drawn on device with QWEN38_DEVICE_SAMPLING=1, else on the host (the switch's\n"
        "default); not with --golden / --record-golden (they read the logits)",
    )
    p.add_argument("--n-layers", type=int, default=None, help="first n decoder layers (default: all 48)")
    p.add_argument("--warmup", type=int, default=1, help="untimed iterations per configuration")
    p.add_argument("--reps", type=int, default=5, help="timed iterations per configuration")
    p.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="KV cache length (default: the longest input plus --osl, rounded up to a multiple of 128)",
    )
    p.add_argument("--golden", type=Path, help="golden file (golden.py format), e.g. one recorded with --record-golden")
    p.add_argument("--min-pcc", type=float, default=0.95, help="accuracy guard: worst logit PCC vs the golden")
    p.add_argument("--record-golden", type=Path, help="write this run's tokens / logits as a golden file")
    p.add_argument(
        "--golden-logit-steps",
        default="0,1,2,3,7,15,31,63,127",
        help="steps whose logits --record-golden keeps (0 = prefill)",
    )
    p.add_argument("--profile", action="store_true", help="profile one prefill + one decode step (run under Tracy)")
    p.add_argument("--profile-isl", type=int, default=128, help="input length of the profiled prefill")
    p.add_argument("--profile-batch", type=int, default=8, help="users of the profiled run")
    p.add_argument(
        "--profile-flush-layers",
        type=int,
        default=0,
        help="read the device profiler every N layers inside the profiled pass (0: only at its end); use if the\n"
        "device profiler buffers overflow on long prefills",
    )
    p.add_argument(
        "--python-zones",
        action="store_true",
        help="record a Tracy zone for every Python call inside the profiled prefill and decode step (needs\n"
        "`python -m tracy -p`); shows what fills the host time between ops, at the cost of a longer host wall time",
    )
    p.add_argument("--count-ops", action="store_true", help="count TT-NN ops per prefill / decode step only")
    p.add_argument(
        "--l1-peak",
        action="store_true",
        help="record the peak L1 buffer use per bank in the startup (decode trace captures) and in each\n"
        "configuration's warm-up (instrument.L1Peak; slower host)",
    )
    p.add_argument("--random-weights", action="store_true", help="seeded random weights (op counts, simulator)")
    p.add_argument("--random-experts", type=int, default=512, help="routed experts with --random-weights")
    p.add_argument("--out", type=Path, help="output directory (default: generated/qwen38_bench/<time>_<label>)")
    p.add_argument("--label", default="run", help="name of this run, e.g. baseline or moe-matmul")
    p.add_argument("--no-tt-smi", action="store_true", help="do not read firmware versions with tt-smi -s")
    p.add_argument("--skip-hygiene", action="store_true", help="do not check for other processes on the Galaxy")
    a = p.parse_args(argv)
    a.isl = [int(x) for x in a.isl.split(",")]
    a.batch = [int(x) for x in a.batch.split(",")]
    a.trace = [a.trace]
    a.golden_logit_steps = [int(x) for x in a.golden_logit_steps.split(",")]
    if a.golden and a.record_golden:
        p.error("--golden teacher-forces the run, --record-golden records a free-running one: give one of them")
    if a.sampling != "greedy" and (a.golden or a.record_golden or a.token_select != "device"):
        p.error("--sampling generation_config needs --token-select device and no golden")
    if a.reps < 1 or a.warmup < 0:
        p.error("--reps >= 1 and --warmup >= 0")
    if a.random_weights and (a.golden or a.record_golden):
        p.error("--random-weights has no golden")
    if a.max_seq_len is None:
        longest = max(a.isl + ([a.profile_isl] if a.profile else []))
        a.max_seq_len = -(-(longest + a.osl) // PREFILL_CHUNK) * PREFILL_CHUNK
    # The prefill needs at least one chunk below the context left after the output tokens (effective_isl).
    if not 1 <= a.osl <= a.max_seq_len - PREFILL_CHUNK + 1:
        p.error(f"--osl must be in 1..{a.max_seq_len - PREFILL_CHUNK + 1} for --max-seq-len {a.max_seq_len}")
    return a


def check_hygiene():
    """Other processes on the Galaxy (CLAUDE.md, device hygiene) -> list of their command lines."""
    out = subprocess.run(["pgrep", "-af", HYGIENE_PATTERN], capture_output=True, text=True).stdout
    mine = {str(os.getpid()), str(os.getppid())}
    return [l for l in out.splitlines() if l.split(" ", 1)[0] not in mine]


def effective_isl(isl, osl, max_seq_len):
    """Input length the model can run with osl output tokens: prefill needs T < max_seq_len, the last decode step
    runs at position T + osl - 2 < max_seq_len. -> (T, note or None)."""
    limit = min(max_seq_len - 1, max_seq_len - osl + 1)
    if isl % PREFILL_CHUNK:
        raise ValueError(f"input length {isl} is not a multiple of {PREFILL_CHUNK}")
    if isl <= limit:
        return isl, None
    cut = limit // PREFILL_CHUNK * PREFILL_CHUNK
    return cut, (
        f"input {isl} + {osl} output tokens exceed the {max_seq_len}-token context (--max-seq-len): measured at "
        f"input {cut}"
    )


def text_tokens(tokenizer, rows, length):
    """One distinct passage of the sample text per row: token ids [rows, length]. Inputs longer than the text
    come from long_text_tokens."""
    ids = tokenizer(json.loads(TEXT.read_text())[0]["prompt"], return_tensors="pt").input_ids[0]
    if length + rows > ids.numel():
        return long_text_tokens(tokenizer, rows, length)
    stride = (ids.numel() - length) // max(rows - 1, 1)
    assert stride > 0, f"sample text has {ids.numel()} tokens, too short for {rows} rows of {length}"
    return torch.stack([ids[r * stride : r * stride + length] for r in range(rows)])


def long_text_tokens(tokenizer, rows, length):
    """Chat-template prompts of exactly length tokens: a distinct passage of the tech reports per row, then
    LONG_QUESTION, thinking off. -> token ids [rows, length]."""
    marker = "\x00DOCUMENT\x00"
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker + LONG_QUESTION}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    head, tail = (tokenizer(t, add_special_tokens=False, return_tensors="pt").input_ids[0] for t in chat.split(marker))
    text = "\n\n".join(f.read_text() for f in sorted(LONG_TEXT.rglob("*.md")))
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    doc = length - head.numel() - tail.numel()
    stride = (ids.numel() - doc) // max(rows - 1, 1)
    assert stride > 0, f"{LONG_TEXT} has {ids.numel()} tokens, too short for {rows} rows of {doc}"
    return torch.stack([torch.cat([head, ids[r * stride : r * stride + doc], tail]) for r in range(rows)])


def with_users(tokens, users):
    """The prompts of the first `users` users (one per chip)."""
    return tokens[:users]


def memory(mesh):
    """Device memory per chip, bytes. The mesh allocates in lockstep, so every chip holds the same."""
    import ttnn

    out = {}
    for name, buffer_type in (("dram", ttnn.BufferType.DRAM), ("l1", ttnn.BufferType.L1)):
        v = ttnn.get_memory_view(mesh, buffer_type)
        out[f"{name}_allocated_bytes"] = v.num_banks * v.total_bytes_allocated_per_bank
        out[f"{name}_total_bytes"] = v.num_banks * v.total_bytes_per_bank
        out[f"{name}_largest_free_per_bank_bytes"] = v.largest_contiguous_bytes_free_per_bank
    return out


# --sampling generation_config: the checkpoint's generation_config, what vLLM applies to the graded serving's requests.
GENERATION_CONFIG_SAMPLING = UserParams(temperature=1.0, top_k=20, top_p=0.95)


def _str_keys(obj):
    """obj with every dict key that JSON cannot take (e.g. the start-up report's row-split step keys, tuples) as its
    str()."""
    if isinstance(obj, dict):
        return {
            k if isinstance(k, (str, int, float, bool)) or k is None else str(k): _str_keys(v) for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_str_keys(v) for v in obj]
    return obj


class Runner:
    def __init__(self, generator, osl, device_tokens=True, sampling=None):
        self.generator = generator
        self.osl = osl
        self.device_tokens = device_tokens  # decode steps pick greedy tokens on device (no logits readback)
        self.sampling = sampling  # UserParams: decode steps sample (generator.decode_forward(sampling=...))
        self.prefill_issue_s = None  # the last prefill's host part (Qwen38FlashNextModel.last_prefill_issue_s)

    def iteration(self, tokens, users, guard=None, recorder=None, counter=None):
        """One prefill + osl - 1 decode steps -> timings. guard teacher-forces and checks the logits; recorder
        records the free-running outputs; counter (an OpCounter) is reset before each phase."""
        gen = self.generator
        if counter:
            counter.reset()
        t0 = time.perf_counter()
        gen.model.last_prefill_issue_s = None
        logits = gen.prefill_forward(tokens)
        nxt = logits.argmax(-1)
        prefill_s = time.perf_counter() - t0
        self.prefill_issue_s = gen.model.last_prefill_issue_s  # the host's part (None off the eager slot prefill)
        counts = {"prefill": counter.counts.copy()} if counter else None
        self._observe(0, logits, guard, recorder)
        steps = []
        for step in range(1, self.osl):
            # Teacher-forced while the golden has tokens, free-running after.
            feed = guard.next_tokens(step - 1) if guard and step - 1 < guard.n_tokens else nxt
            if counter and step == 1:
                counter.reset()
            # The accuracy guard and the golden recorder need the logits: host argmax then.
            device_tokens = self.device_tokens and guard is None and recorder is None
            t0 = time.perf_counter()
            if device_tokens and self.sampling is not None:
                logits, nxt = None, gen.decode_forward(feed, sampling=self.sampling)
            elif device_tokens:
                logits, nxt = None, gen.decode_forward(feed, greedy=True)
            else:
                logits = gen.decode_forward(feed)
                nxt = logits.argmax(-1)
            steps.append(time.perf_counter() - t0)
            if counter and step == 1:
                counts["decode"] = counter.counts.copy()
            self._observe(step, logits, guard, recorder)
        return prefill_s, steps, counts

    @staticmethod
    def _observe(step, logits, guard, recorder):
        # Outside the timed region: the host-side PCC over the vocabulary must not count as latency.
        if guard:
            guard.check(step, logits)
        if recorder:
            recorder.add(step, logits)


def metrics(isl, users, prefill_s, steps):
    decode_s = sum(steps)
    out = {
        "ttft_ms": 1e3 * prefill_s,
        # User-visible rate: the prompt tokens of the active users over the time to first token.
        "prefill_tok_s": users * isl / prefill_s,
        "decode_ms_per_step": 1e3 * decode_s / len(steps) if steps else None,
        "decode_step_p90_ms": 1e3 * sorted(steps)[int(0.9 * (len(steps) - 1))] if steps else None,
    }
    if steps:
        out["decode_tok_s_per_user"] = len(steps) / decode_s
        out["decode_tok_s_total"] = users * len(steps) / decode_s
        out["e2e_tok_s_total"] = users * (len(steps) + 1) / (prefill_s + decode_s)
    return out


def open_mesh():
    from models.demos.qwen38_flash_next.demo.demo import open_galaxy

    return open_galaxy()


def close_mesh(mesh):
    import ttnn

    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def trace_events(generator):
    """The generator's decode-trace counters (tt/slot_trace.py SlotDecodeTrace.events), zero before any trace."""
    trace = getattr(generator, "_decode_trace", None)
    return trace.events() if trace is not None else {"captures": 0, "releases": 0}


def decode_split(generator, steps):
    """Host phases of the last `steps` traced decode steps (tt/slot_trace.py SlotDecodeTrace.split_summary), None
    without a decode trace."""
    trace = getattr(generator, "_decode_trace", None)
    return trace.split_summary(last=steps) if trace is not None and steps else None


def build_generator(mesh, a):
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    if not a.random_weights:
        return Qwen38FlashNextGenerator.from_pretrained(mesh, n_layers=a.n_layers, max_seq_len=a.max_seq_len)
    from models.demos.qwen38_flash_next.tests import hf_reference as ref
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
    from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
    from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

    n_layers = a.n_layers or 3
    args = Qwen38FlashNextModelArgs(mesh, max_batch_size=1, max_seq_len=a.max_seq_len)
    args.moe_num_experts = a.random_experts
    cfg = ref.text_config(num_experts=a.random_experts, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE)
    hf_model = ref.causal_lm(cfg, n_layers)
    checkpoint = StateDictCheckpoint(ref.state_dict(hf_model))
    del hf_model
    model = Qwen38FlashNextModel(mesh, args, checkpoint, n_layers=n_layers, text_config=cfg, slot_users=True)
    return Qwen38FlashNextGenerator(model)


class Output:
    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.results = {"configs": []}

    def write_json(self, name, obj):
        (self.path / name).write_text(json.dumps(_str_keys(obj), indent=2, default=str) + "\n")

    def add(self, config):
        self.results["configs"].append(config)
        self.flush()

    def flush(self):
        self.write_json("results.json", self.results)
        rows = []
        for c in self.results["configs"]:
            row = {k: c.get(k) for k in ("isl", "isl_requested", "osl", "batch", "trace", "n_layers", "status")}
            for m in METRICS:
                s = (c.get("metrics") or {}).get(m)
                row[f"{m}_median"] = s and s["median"]
                row[f"{m}_spread_pct"] = s and s["spread_pct"]
            acc = c.get("accuracy") or {}
            row["min_pcc"] = acc.get("min_pcc")
            row["token_match_rate"] = acc.get("token_match_rate")
            row["dram_gb_per_chip"] = c.get("memory", {}).get("dram_allocated_bytes", 0) / 1e9 or None
            row["note"] = c.get("note")
            rows.append(row)
        _write_csv(self.path / "results.csv", rows)
        _write_csv(self.path / "runs.csv", [r for c in self.results["configs"] for r in c.get("runs", [])])


def _write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run_matrix(a, mesh, generator, tokenizer, out, rows, n_layers):
    sampling = GENERATION_CONFIG_SAMPLING if a.sampling == "generation_config" else None
    runner = Runner(generator, a.osl, device_tokens=a.token_select == "device", sampling=sampling)
    gold = golden.load(a.golden) if a.golden else None
    recorded = {}
    # --record-golden records the first repetition of the largest supported batch of every input length.
    record_users = max((b for b in a.batch if 1 <= b <= rows), default=None)
    for isl_requested in a.isl:
        isl, note = effective_isl(isl_requested, a.osl, a.max_seq_len)
        case = gold["cases"].get(isl) if gold else None
        base_tokens = case["input_ids"] if case is not None else text_tokens(tokenizer, rows, isl)
        for users in a.batch:
            for trace in a.trace:
                config = {
                    "isl": isl,
                    "isl_requested": isl_requested,
                    "osl": a.osl,
                    "batch": users,
                    "trace": trace,
                    "token_select": a.token_select,
                    "sampling": a.sampling,
                    "n_layers": n_layers,
                    "note": note,
                }
                reason = None
                if not 1 <= users <= rows:  # parse_args checked the trace modes
                    reason = f"one user per chip: batch <= {rows}"
                if reason:
                    out.add({**config, "status": "unsupported", "reason": reason})
                    print(f"[skip] isl={isl} batch={users} trace={trace}: {reason}", flush=True)
                    continue
                # With trace on, the startup (generator.warm_up) captured the decode trace of every QSA width.
                generator.trace = trace == "on"
                config["active_config"] = generator.active_config()
                print(f"[run] isl={isl} batch={users} trace={trace} ({a.warmup} warm-up, {a.reps} reps)", flush=True)
                if case is not None:
                    guard_case = {**case, "input_ids": case["input_ids"][:users]}
                    guard_case["tokens"] = case["tokens"][:users]
                    guard_case["logits"] = {s: l[:users] for s, l in case["logits"].items()}
                    # The guard fills the batch only: `users` prompts and teacher-forced tokens, not one per chip.
                    tokens = golden.Guard(guard_case, users, a.min_pcc).input_ids()
                else:
                    tokens = with_users(base_tokens, users)
                events = [trace_events(generator)]
                with instrument.L1Peak(mesh) if a.l1_peak else contextlib.nullcontext() as l1:
                    for _ in range(a.warmup):
                        runner.iteration(tokens, users)
                if l1:
                    config["l1_peak_warmup"] = l1.summary()
                    print(f"  warm-up {l1.line()}", flush=True)
                events.append(trace_events(generator))
                runs, accuracy, timed_steps = [], [], 0
                for rep in range(a.reps):
                    guard = golden.Guard(guard_case, users, a.min_pcc) if case is not None else None
                    record = a.record_golden and rep == 0 and users == record_users and isl not in recorded
                    recorder = golden.Recorder(tokens, a.golden_logit_steps) if record else None
                    prefill_s, steps, _ = runner.iteration(tokens, users, guard=guard, recorder=recorder)
                    timed_steps += len(steps)
                    m = metrics(isl, users, prefill_s, steps)
                    issue = runner.prefill_issue_s
                    m["prefill_issue_ms"] = None if issue is None else 1e3 * issue
                    runs.append({"isl": isl, "batch": users, "trace": trace, "rep": rep, **m})
                    if guard:
                        accuracy.append(guard.result())
                    if recorder:
                        recorded[isl] = recorder.case()
                    print(
                        f"  rep {rep}: ttft {m['ttft_ms']:.1f} ms, decode {m['decode_ms_per_step'] or 0:.1f} ms/step"
                        + ("" if issue is None else f", prefill host issue {1e3 * issue:.1f} ms")
                        + (f", min PCC {accuracy[-1]['min_pcc']}" if guard else ""),
                        flush=True,
                    )
                events.append(trace_events(generator))
                # Captures and releases of the decode traces after startup: in the warm-up and in the timed reps (each
                # one a capture inside a measured step). Both 0 when the startup warmed everything.
                config["trace_events"] = {
                    f"{phase}_{k}": events[i + 1][k] - events[i][k]
                    for i, phase in enumerate(("warmup", "timed"))
                    for k in events[0]
                }
                if generator.trace:
                    print(f"  trace events: {config['trace_events']}", flush=True)
                    # Where the host time of a traced decode step goes (median over the timed steps).
                    config["decode_split"] = decode_split(generator, timed_steps)
                    print(f"  decode split: {config['decode_split']}", flush=True)
                # The prefill path the generator took, as the server would: "row split" for one long prompt.
                config["prefill_path"] = generator.last_prefill_path
                print(f"  prefill path: {config['prefill_path']}", flush=True)
                config.update(
                    status="ok",
                    metrics={
                        k: stats.summarize([r.get(k) for r in runs])
                        for k in (*METRICS, "decode_step_p90_ms", "prefill_issue_ms")
                    },
                    memory=memory(mesh),
                    runs=runs,
                    accuracy=_accuracy_summary(accuracy) if gold else None,
                )
                if gold and case is None:
                    config["accuracy"] = {"error": f"golden has no case for input length {isl}"}
                out.add(config)
    if a.record_golden and recorded:
        golden.save(
            a.record_golden, recorded, source=f"bench --record-golden ({a.label})", model=os.environ.get("HF_MODEL")
        )
        print(f"golden written to {a.record_golden} (input lengths {sorted(recorded)})")


def _accuracy_summary(results):
    """Worst over the repetitions (they are deterministic, so normally all equal)."""
    if not results:
        return None
    pccs = [r["min_pcc"] for r in results if r["min_pcc"] is not None]
    return {
        **results[0],
        "min_pcc": min(pccs) if pccs else None,
        "token_match_rate": min(r["token_match_rate"] for r in results),
        "passed": all(r["passed"] for r in results),
        "reps": len(results),
    }


def run_profile(a, mesh, generator, tokenizer, out, rows):
    """Warm up, then one prefill and one decode step between signposts, flushing the device profiler around each
    so the report holds them whole. analyze_profile.py reads the regions back from the ops report."""
    import ttnn

    if os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        print("warning: TT_METAL_DEVICE_PROFILER is not set; run under `python -m tracy -r -p` (run_profile.sh)")
    if not 1 <= a.profile_batch <= rows:
        sys.exit(f"--profile-batch {a.profile_batch}: one user per chip, so 1..{rows}")
    isl, note = effective_isl(a.profile_isl, 2, a.max_seq_len)
    tokens = with_users(text_tokens(tokenizer, rows, isl), a.profile_batch)
    model = generator.model
    # The decode mode before the warm-up: traced, the warm-up captures the trace and the profiled step replays it.
    generator.trace = a.trace[0] == "on"
    for _ in range(max(1, a.warmup)):
        logits = generator.prefill_forward(tokens)
        for _ in range(2):
            logits = generator.decode_forward(logits.argmax(-1))
    if a.profile_flush_layers:
        _flush_every(model, a.profile_flush_layers, mesh)
    instrument.set_signposts(True)
    ttnn.ReadDeviceProfiler(mesh)
    times = {}
    instrument.signpost("QWEN38_PROFILE_BEGIN prefill")
    t0 = time.perf_counter()
    with python_zones(a.python_zones):
        logits = generator.prefill_forward(tokens)
        nxt = logits.argmax(-1)
    times["prefill"] = time.perf_counter() - t0
    instrument.signpost("QWEN38_PROFILE_END prefill")
    ttnn.ReadDeviceProfiler(mesh)
    instrument.signpost("QWEN38_PROFILE_BEGIN decode")
    t0 = time.perf_counter()
    with python_zones(a.python_zones):
        generator.decode_forward(nxt).argmax(-1)
    times["decode"] = time.perf_counter() - t0
    instrument.signpost("QWEN38_PROFILE_END decode")
    ttnn.ReadDeviceProfiler(mesh)
    instrument.set_signposts(False)
    out.write_json(
        "profile.json",
        {
            "isl": isl,
            "batch": a.profile_batch,
            "trace": a.trace[0],
            "active_config": generator.active_config(),
            # The program each one-tile-row decode matmul call got (tt/matmul_configs.py), by call shape.
            "decode_matmul_selected": selected_decode_configs(),
            "n_layers": model.n_layers,
            "full_layers": model.args.hf_config.get_text_config().num_hidden_layers,
            "note": note,
            "host_wall_s": times,
            "profile_flush_layers": a.profile_flush_layers,
            # Python zones lengthen the host wall time; the stack step gives the unprofiled one.
            "python_zones": a.python_zones,
        },
    )
    print(
        f"profiled prefill {isl} tokens: {times['prefill'] * 1e3:.1f} ms, decode step ({'traced' if generator.trace else 'eager'}): "
        f"{times['decode'] * 1e3:.1f} ms"
    )


@contextlib.contextmanager
def python_zones(enabled):
    """Tracy zones for every Python call while open (tracy.Profiler; active only under `python -m tracy -p`)."""
    if not enabled:
        yield
        return
    from tracy import Profiler

    profiler = Profiler()
    profiler.enable()
    try:
        yield
    finally:
        profiler.disable()


def _flush_every(model, n, mesh):
    import ttnn

    for layer in model.layers[n - 1 :: n]:
        forward = layer.forward

        def flushed(*args, _forward=forward, **kwargs):
            result = _forward(*args, **kwargs)
            ttnn.ReadDeviceProfiler(mesh)
            return result

        layer.forward = flushed


def run_count_ops(a, generator, tokenizer, out, rows, n_layers):
    """Top-level TT-NN ops of one prefill per input length and of one decode step."""
    runner = Runner(generator, osl=2)
    args = generator.model.args
    full_layers = args.hf_config.get_text_config().num_hidden_layers
    result = {"n_layers": n_layers, "random_weights": a.random_weights, "cases": {}}
    if a.random_weights:
        result["random_experts"] = a.random_experts
    for isl_requested in a.isl:
        isl, note = effective_isl(isl_requested, 2, a.max_seq_len)
        if a.random_weights:
            vocab = generator.model.vocab
            tokens = torch.randint(0, vocab, (rows, isl), generator=torch.Generator().manual_seed(isl))
        else:
            tokens = text_tokens(tokenizer, rows, isl)
        runner.iteration(tokens, rows)  # compile outside the count
        with instrument.OpCounter() as counter:
            _, _, counts = runner.iteration(tokens, rows, counter=counter)
        case = {}
        for phase, c in counts.items():
            counter.counts = c
            case[phase] = counter.summary(args, full_layers)
        result["cases"][str(isl)] = {"isl_requested": isl_requested, "note": note, **case}
        decode = case["decode"]
        print(
            f"ops: prefill {isl}: {case['prefill']['total']} ({n_layers} layers), "
            f"decode step: {decode['total']}, full model decode step: {decode['full_model']['total']}"
        )
    out.write_json("op_counts.json", result)


def main(argv=None):
    a = parse_args(argv)
    on_sim = bool(os.environ.get("TT_METAL_SIMULATOR"))
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    root = Path(__file__).resolve().parents[4]
    out = Output(a.out or root / "generated/qwen38_bench" / f"{stamp}_{a.label}")
    print(f"output: {out.path}")

    if not (a.skip_hygiene or on_sim):
        others = check_hygiene()
        if others:
            sys.exit("other processes may hold the Galaxy (device hygiene, CLAUDE.md):\n  " + "\n  ".join(others))
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    env = env_info.collect(run_tt_smi=not (a.no_tt_smi or on_sim))
    env["argv"] = [sys.argv[0], *(sys.argv[1:] if argv is None else argv)]
    env["warnings"] = env_info.warnings(env)
    out.write_json("env.json", env)
    for w in env["warnings"]:
        print(f"warning: {w}")
    if not (a.skip_hygiene or on_sim):
        # The rest of the hygiene rule: every chip visible and tt-smi working.
        problems = (
            []
            if env["device"]["num_dev_nodes"] == GALAXY_CHIPS
            else [f"{env['device']['num_dev_nodes']} of {GALAXY_CHIPS} chips under /dev/tenstorrent"]
        )
        problems += [env["device"]["tt_smi_error"]] if env["device"].get("tt_smi_error") else []
        if problems:
            sys.exit("the Galaxy is not healthy (device hygiene, CLAUDE.md): " + "; ".join(problems))
    mesh = open_mesh()
    try:
        t0 = time.perf_counter()
        generator = build_generator(mesh, a)
        model = generator.model
        load_s = time.perf_counter() - t0
        rows = generator.batch_size
        full_layers = model.args.hf_config.get_text_config().num_hidden_layers
        instrument.instrument_model(model)
        tokenizer = None
        if not a.random_weights:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model.args.CKPT_DIR)
        out.results.update(
            label=a.label,
            started=stamp,
            mesh=list(mesh.shape),
            n_layers=model.n_layers,
            full_model=model.n_layers == full_layers,
            # Weight conversion / caching is not part of any metric; a first run converts, later runs read the cache.
            load_s=load_s,
            memory_after_load=memory(mesh),
            warmup=a.warmup,
            reps=a.reps,
            golden=str(a.golden) if a.golden else None,
            min_pcc=a.min_pcc,
            run_config=model.args.run_config.as_dict(),
        )
        out.flush()
        print(f"model: {model.n_layers}/{full_layers} layers, loaded in {load_s:.1f} s")
        if "on" in a.trace and not (a.count_ops or a.profile):
            # The serving startup of a traced decode: every prefill variant up to --max-seq-len, then the trace of
            # every QSA width; afterwards nothing compiles or captures (trace events stay 0 in warm-up and reps).
            with instrument.L1Peak(mesh) if a.l1_peak else contextlib.nullcontext() as l1:
                report = generator.warm_up()
            out.results.update(startup=report, memory_after_startup=memory(mesh))
            if l1:
                out.results.update(l1_peak_startup=l1.summary())
                print(f"startup {l1.line()}", flush=True)
            out.flush()
            decode = report["decode"]
            print(
                f"startup: {report['seconds']:.1f} s (prefill variants {report['prefill']['seconds']:.1f} s, "
                f"decode traces of widths {decode['widths']} {decode['seconds']:.1f} s, "
                f"{sum(decode['trace_bytes'].values()) / 2**20:.1f} MiB of traces)",
                flush=True,
            )
        if not a.count_ops:
            # The timed and profiled runs start with the n-gram table in the page cache (bounded wait; the traced
            # startup above waited already), so that a cold first lookup does not land in the measured steps.
            model.wait_for_ngram_preload()
            out.results.update(ngram_preload=model.ngram_preload_report())
            out.flush()
        if a.count_ops:
            run_count_ops(a, generator, tokenizer, out, rows, model.n_layers)
        elif a.profile:
            run_profile(a, mesh, generator, tokenizer, out, rows)
        else:
            run_matrix(a, mesh, generator, tokenizer, out, rows, model.n_layers)
        # The program each one-tile-row decode matmul call of the run got (tt/matmul_configs.py), by call shape.
        out.results["decode_matmul_selected"] = selected_decode_configs()
        out.results["finished"] = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        out.flush()
    finally:
        close_mesh(mesh)
    print(f"results: {out.path}")


if __name__ == "__main__":
    main()
