# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""tt-transformers engine for the math arena: every model answers the same question at batch 1.

An engine is one process that owns one mesh. Each of its models is a single-model tt-transformers Generator
on the device the config places it on. Every step issues one traced decode per active model, then reads all
logits back: models on different chips decode in parallel, models on the same chip take turns. An engine can
see only some chips through TT_VISIBLE_DEVICES, for example one engine per chip (see configs/quietbox.yaml).
"""

from __future__ import annotations

import ast
import fcntl
import json
import os
import re
import threading
import time
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a careful math assistant. Solve the problem step by step. Think inside <think></think> and use the "
    "calculator tool for every arithmetic operation: reason about the step, call the tool, then continue from its "
    "result. When you are done, give the final numeric answer as <answer>number</answer>."
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression and return the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The arithmetic expression to evaluate. Only numbers, + - * / and parentheses "
                        'are allowed, e.g. "(56 - 23) * 2".',
                    }
                },
                "required": ["expression"],
            },
        },
    }
]
CHAT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def calculator(expression: str) -> str:
    allowed = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.UAdd,
        ast.USub,
    )
    try:
        tree = ast.parse(str(expression).strip(), mode="eval")
        if not all(isinstance(n, allowed) for n in ast.walk(tree)):
            raise ValueError("only numbers, + - * / and parentheses are allowed")
        value = eval(compile(tree, "<calculator>", "eval"), {"__builtins__": {}}, {})
        if abs(value - round(value)) < 1e-9 * max(1.0, abs(value)):
            return str(int(round(value)))
        return f"{value:.6f}".rstrip("0").rstrip(".")
    except ZeroDivisionError:
        return "Error: division by zero"
    except Exception as exc:
        return f"Error: could not evaluate {expression!r} ({exc})"


def session(model, tok, limits, question, sampling, thinking, emit, sample):
    """One model's answer as a coroutine: yields ("prefill", ids) or ("decode", token, pos), receives logits.

    Tool responses are fed through decode one token at a time; they are short, so this is simpler than
    resuming a prefill from a cached prefix.
    """
    im_end, eot = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")
    if model["mode"] == "calc":
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
        prompt = tok.apply_chat_template(
            msgs, tools=TOOLS, add_generation_prompt=True, enable_thinking=True, tokenize=False
        )
        budget, max_turns = limits["calc_max_tokens"], limits["calc_max_turns"]
    else:
        msgs = [{"role": "user", "content": question + CHAT_SUFFIX}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=thinking, tokenize=False)
        budget, max_turns = limits["chat_max_tokens"], 1
    ids = tok(prompt, add_special_tokens=False)["input_ids"][: limits["max_seq_len"] // 2]
    t0 = time.time()
    logits = yield ("prefill", ids)
    t_first, pos, generated, stop = time.time(), len(ids), 0, "length"

    def feed(tokens):
        nonlocal pos
        out = None
        for t in tokens:
            out = yield ("decode", t, pos)
            pos += 1
        return out

    for _ in range(max_turns):
        turn_ids, sent = [], ""
        while generated < budget and pos < limits["max_seq_len"] - 64:
            nxt = sample(logits, sampling)
            generated += 1
            turn_ids.append(nxt)
            if nxt in (im_end, eot):
                break
            text = tok.decode(turn_ids, skip_special_tokens=False)
            if not text.endswith("�") and len(text) > len(sent):
                emit("delta", text[len(sent) :])
                sent = text
            logits = yield ("decode", nxt, pos)
            pos += 1
        if not turn_ids or turn_ids[-1] not in (im_end, eot):
            stop = "length"
            break
        stop = "stop"
        if model["mode"] != "calc" or turn_ids[-1] != im_end:
            break
        turn_text = tok.decode(turn_ids, skip_special_tokens=False)
        calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", turn_text, re.S)
        if not calls:
            break
        results = []
        for call in calls:
            try:
                expr = json.loads(call).get("arguments", {}).get("expression", "")
            except Exception:
                expr = call
            results.append(calculator(expr))
            emit("tool", {"expression": str(expr), "result": results[-1]})
        suffix = "\n<|im_start|>user" + "".join(f"\n<tool_response>\n{r}\n</tool_response>" for r in results)
        suffix += "<|im_end|>\n<|im_start|>assistant\n"
        logits = yield from feed([im_end] + tok(suffix, add_special_tokens=False)["input_ids"])
        emit("turn", {})
    else:
        stop = "max_turns"
    dt = time.time() - t_first
    return {
        "tokens": generated,
        "seconds": round(time.time() - t0, 1),
        "tok_per_s": round(generated / dt, 1) if generated and dt > 0 else None,
        "stop": stop,
    }


def _optimizations(precision):
    from models.ttt_compat.tt.model_config import DecodersPrecision

    if precision == "accuracy":
        return lambda a: DecodersPrecision.accuracy(a.n_layers, a.model_name)
    if precision == "performance":
        return lambda a: DecodersPrecision.performance(a.n_layers, a.model_name)
    if precision == "rollout":  # what GRPO rollouts use; needs ttml
        from ttml.trainers.grpo_trainer.remote_rollout.ttt_presets import bf16_attn_bfp8_mlp_optimizations

        return lambda a: bf16_attn_bfp8_mlp_optimizations(a.n_layers, a.model_name)
    raise ValueError(f"unknown precision {precision!r}")


def engine_main(cfg, in_q, out_q, cancel):
    """Runs in its own process. cfg: one entry of the config's `engines`, merged with the shared settings and
    holding the `models` this engine serves (see server.load_config)."""

    def exit_with_parent(parent=os.getppid()):  # an orphaned engine would hold the devices forever
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(0)

    threading.Thread(target=exit_with_parent, daemon=True).start()

    if cfg.get("visible_devices") is not None:
        # Must be set before ttnn is imported.
        os.environ["TT_VISIBLE_DEVICES"] = str(cfg["visible_devices"])
        os.environ.pop("TT_MESH_GRAPH_DESC_PATH", None)

    import torch
    import ttnn

    # Every engine is a process with its own torch thread pool. With the default (one thread per core) eight
    # engines oversubscribe the host and slow each other down, so each gets its share of the cores.
    torch.set_num_threads(cfg["torch_threads"])
    from transformers import AutoTokenizer

    from models.ttt_compat.tt.common import PagedAttentionConfig, create_tt_model
    from models.ttt_compat.tt.generator import Generator, create_submeshes

    def status(state):
        out_q.put((None, cfg["index"], "status", {"state": state}))

    status("opening devices")
    mesh_shape = ttnn.MeshShape(*cfg["mesh_shape"])
    num_devices = cfg["mesh_shape"][0] * cfg["mesh_shape"][1]
    if num_devices > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape, trace_region_size=cfg["trace_region_size"], num_command_queues=1)
    submeshes = create_submeshes(mesh, num_devices)  # one [1, 1] submesh per device; [mesh] itself for one
    paged = PagedAttentionConfig(block_size=32, max_num_blocks=cfg["max_seq_len"] // 32)
    page_table = torch.arange(paged.max_num_blocks, dtype=torch.int32).reshape(1, -1)
    optimizations = _optimizations(cfg["precision"])
    cache_root = Path(cfg["weight_cache"])

    ms = {}
    for model in cfg["models"]:
        status(f"loading {model['label']}")
        # ModelArgs reads the checkpoint and tokenizer from HF_MODEL. TT_CACHE_PATH (converted weights) does not
        # include the model name, so each model gets its own directory or they all load the first one's weights.
        os.environ["HF_MODEL"] = model["repo"]
        model_cache = cache_root / model["repo"].replace("/", "--")
        model_cache.mkdir(parents=True, exist_ok=True)
        os.environ["TT_CACHE_PATH"] = str(model_cache)
        device = submeshes[cfg["placement"][model["id"]]]
        # Engines of different replicas load the same model into the same cache directory. Take turns, so that
        # one engine converts the weights and the others load the finished files instead of half-written ones.
        with open(model_cache / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            model_args, tt_model, kv, _ = create_tt_model(
                device,
                instruct=True,
                max_batch_size=1,
                optimizations=optimizations,
                max_seq_len=cfg["max_seq_len"],
                paged_attention_config=paged,
            )
        ms[model["id"]] = {
            "model": model,
            "gen": Generator([tt_model], [model_args], device, tokenizer=model_args.tokenizer),
            "kv": [kv],
            "tok": AutoTokenizer.from_pretrained(model["repo"]),
            "fresh_trace": True,
        }
    # Stage every model's decode-trace inputs before any trace is captured, so no persistent buffer of one
    # model is allocated in memory that another model's trace on the same chip replays over.
    for m in ms.values():
        m["gen"]._prepare_decode_trace_once(kv_cache=m["kv"], page_table=page_table, on_device_sampling=False)

    def sample(logits, sp):
        logits = logits.float()
        if sp["temperature"] <= 0:
            return int(logits.argmax())
        logits = logits / sp["temperature"]
        v, i = torch.topk(logits, sp["top_k"]) if sp["top_k"] > 0 else torch.sort(logits, descending=True)
        probs = torch.softmax(v, -1)
        if sp["top_p"] < 1.0:
            probs = probs * (probs.cumsum(-1) - probs < sp["top_p"])
            probs = probs / probs.sum()
        return int(i[torch.multinomial(probs, 1)])

    def prefill(m, ids):
        logits = m["gen"].prefill_forward_text(
            torch.tensor([ids]),
            page_table=page_table,
            kv_cache=m["kv"],
            prompt_lens=[len(ids)],
            enable_trace=False,
            warmup_prefill=False,
        )
        return logits.reshape(-1, logits.shape[-1])[0]

    def decode_all(reqs):
        """reqs: {model id: (token, pos)}. Issue every traced decode first, then read all logits back."""
        outs = {}
        for mid, (token, pos) in reqs.items():
            m = ms[mid]
            outs[mid] = m["gen"].decode_forward(
                torch.tensor([[token]]),
                torch.tensor([pos]),
                enable_trace=True,
                page_table=page_table,
                kv_cache=m["kv"],
                read_from_device=False,
                reload_inputs=True,
                reload_page_table=m["fresh_trace"],
                reload_sampling_params=False,
                reset_sampling_state=False,
            )
            m["fresh_trace"] = False
        reads = {mid: ms[mid]["gen"].read_decode_output(out, async_read=True) for mid, out in outs.items()}
        logits = {}
        for mid, (host, events) in reads.items():
            for event in events:
                ttnn.event_synchronize(event)
            lg, _ = ms[mid]["gen"].process_decode_output_host(host)
            logits[mid] = lg.reshape(-1, lg.shape[-1])[0]
        return logits

    def run(job_id, question, sampling, thinking, limits=cfg, quiet=False):
        sessions, reqs = {}, {}
        for mid, m in ms.items():
            if quiet:
                emit = lambda *a: None
            else:
                emit = lambda kind, data, mid=mid: out_q.put((job_id, mid, kind, data))
            sessions[mid] = session(m["model"], m["tok"], limits, question, sampling, thinking, emit, sample)
            reqs[mid] = next(sessions[mid])

        def advance(mid, logits):
            try:
                reqs[mid] = sessions[mid].send(logits)
            except StopIteration as done:
                reqs.pop(mid)
                if not quiet:
                    out_q.put((job_id, mid, "done", done.value))

        while reqs:
            if cancel.is_set():
                for mid in list(reqs):
                    reqs.pop(mid)
                    out_q.put((job_id, mid, "done", {"stop": "cancelled"}))
                return
            for mid, r in list(reqs.items()):
                if r[0] == "prefill":
                    advance(mid, prefill(ms[mid], r[1]))
            decodes = {mid: r[1:] for mid, r in reqs.items() if r[0] == "decode"}
            if decodes:
                for mid, lg in decode_all(decodes).items():
                    advance(mid, lg)

    # Compile prefill/decode programs and capture every decode trace before taking requests.
    status("warming up")
    greedy = {"temperature": 0.0, "top_k": 0, "top_p": 1.0}
    for _ in range(2):
        run(None, "What is 2 + 3?", greedy, True, limits=dict(cfg, calc_max_tokens=4, chat_max_tokens=4), quiet=True)
    status("ready")

    while True:
        job = in_q.get()
        if job is None:
            break
        try:
            run(**job)
        except Exception as exc:  # report and keep serving
            import traceback

            traceback.print_exc()
            for mid in ms:
                out_q.put((job["job_id"], mid, "error", repr(exc)))
                out_q.put((job["job_id"], mid, "done", {"stop": "error"}))
    ttnn.close_mesh_device(mesh)
