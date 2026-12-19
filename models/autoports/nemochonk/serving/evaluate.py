# SPDX-License-Identifier: Apache-2.0
"""Run the pinned eval client against a private, logged TT server in one queued job."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ..eval import gpqa
from ..eval.common import SAMPLING, dump, snapshot
from ..reference.fp32 import snapshot_path
from ..tt.cache_size import BLOCK, default_tokens, feature_flags, prefix_features, service_pool
from ..tt.dispatch import DEFAULT_TRACE_BYTES, INTERMEDIATE_TRACE_BYTES, TRACE_BYTES_4096
from .check_server import server
from .launch import NAME
from .launch import options as launch_options
from .sweep import flags, settings, step_counts

EVAL = Path(__file__).resolve().parents[1] / "eval"


def gpqa_prompt_lengths(task):
    """Use the native tokenizer, exact option shuffle, and same chat request as the client."""
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    cases = gpqa.selection(snapshot("gpqa", "Idavidrein/gpqa", "gpqa_diamond.csv"), task, gpqa.OPTION_SEED)
    tokenizer = MistralTokenizer.from_file(str(snapshot_path() / "tekken.json"))
    return [
        len(
            tokenizer.encode_chat_completion(
                ChatCompletionRequest(
                    messages=[UserMessage(content=r["prompt"])], reasoning_effort=SAMPLING["reasoning_effort"]
                )
            ).tokens
        )
        for r in cases
    ]


def probe(base, directory):
    """Confirm complete response recording, incremental delivery and token accounting."""
    old = set(directory.glob("*.body"))
    body = {
        "model": NAME,
        "messages": [{"role": "user", "content": "What is 23 times 37? Explain the arithmetic briefly."}],
        "max_tokens": 512,
        "stream": True,
        "stream_options": {"include_usage": True},
        **SAMPLING,
    }
    req = Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    raw = bytearray()
    times = []
    record = {"request": body, "body": "", "reasoning": ""}
    done = False
    try:
        with urlopen(req, timeout=180) as stream:
            for line in stream:
                now = time.monotonic()
                raw.extend(line)
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    continue
                chunk = json.loads(data)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                record["id"] = chunk["id"]
                if chunk.get("usage"):
                    record["usage"] = chunk["usage"]
                for choice in chunk["choices"]:
                    delta = choice.get("delta", {})
                    text = delta.get("content") or ""
                    thought = delta.get("reasoning") or delta.get("reasoning_content") or ""
                    if text or thought:
                        times.append(now - start)
                    record["body"] += text
                    record["reasoning"] += thought
                    if choice.get("finish_reason"):
                        record["finish"] = choice["finish_reason"]
    except HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors="replace")) from exc
    captures = list(set(directory.glob("*.body")) - old)
    record.update(times_s=times, done=done, files=[str(p) for p in captures])
    dump(Path("probe.json"), record)
    if len(captures) != 1 or captures[0].read_bytes() != raw:
        raise RuntimeError("The server reply log does not reproduce the HTTP response")
    if not done or not record.get("finish") or not record.get("usage", {}).get("completion_tokens"):
        raise RuntimeError("The stream is incomplete")
    if len(times) < 2 or times[-1] - times[0] < 0.001:
        raise RuntimeError("No evidence of incremental delivery")
    print("probe", record["id"], record["finish"], record["usage"], len(times), "chunks", flush=True)


def extra_probes(base):
    """Exercise Mistral text, automatic tool extraction and explicit output constraints."""

    def request(case, content, **params):
        body = dict(
            model=NAME,
            messages=[dict(role="user", content=content)],
            max_tokens=512,
            temperature=0,
            min_p=0,
            reasoning_effort="low",
            **params,
        )
        req = Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=180) as response:
                result = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(exc.read().decode(errors="replace")) from exc
        dump(Path(f"probe-{case}.json"), dict(request=body, response=result))
        choice = result["choices"][0]
        print(case, result["id"], choice["finish_reason"], choice["message"], flush=True)
        return choice

    plain = request("plain", "Reply with just the word lemon.")
    assert "lemon" in (plain["message"]["content"] or "").lower()
    tool = dict(
        type="function",
        function=dict(
            name="bash",
            description="Run a shell command.",
            parameters=dict(type="object", properties=dict(command=dict(type="string")), required=["command"]),
        ),
    )
    choice = request(
        "tool",
        "Call the bash tool with command pwd. Do not answer with text.",
        tools=[tool],
        tool_choice="auto",
        parallel_tool_calls=True,
    )
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]["function"]
    assert call["name"] == "bash" and json.loads(call["arguments"])["command"].strip() == "pwd"
    schema = dict(
        type="object",
        properties=dict(code=dict(type="string", enum=["lemon"])),
        required=["code"],
        additionalProperties=False,
    )
    result = request(
        "json",
        "Give a JSON object with code lemon.",
        response_format=dict(type="json_schema", json_schema=dict(name="fruit", strict=True, schema=schema)),
    )
    assert json.loads(result["message"]["content"]) == {"code": "lemon"}


def harness(args, base):
    output = Path(args.task).resolve()
    workers = args.swe_workers if args.task.startswith("swe") else None
    opts = [
        "--out",
        str(output),
        "--workers",
        str(workers or args.users),
        "--model",
        NAME,
        "--api-base",
        base + "/v1",
        "--server-config",
        str(Path("server.json").resolve()),
    ]
    if args.task.startswith("gpqa"):
        if getattr(args, "conversation_pool", False):
            opts.extend(["--max-tokens", str(args.gpqa_cap)])
        if args.task == "gpqa198":
            # A preempted stream can wait for free pages and replay tens
            # of thousands of generated tokens before its next SSE event.
            opts.extend(["--timeout", "1800"])
        subprocess.run([sys.executable, str(EVAL / "gpqa.py"), args.task, *opts], check=True)
    else:
        # Build the pinned images once before acquiring the serving slot.
        # Verification and fetched-fix auditing are separate CPU stages.
        if args.swe_images:
            opts.extend(["--image-manifest", str(args.swe_images.resolve())])
        command = [str(args.swe_python), str(EVAL / "swe.py")]
        subprocess.run([*command, "prepare", args.task, *opts], check=True)
        env = dict(
            os.environ,
            MSWEA_GLOBAL_CONFIG_DIR=str(output / "settings"),
            HF_DATASETS_CACHE=str(output / "dataset-cache"),
            HF_HUB_OFFLINE="1",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
        )
        subprocess.run([*command, "execute", "agent", "--out", str(output)], check=True, env=env)


def task_defaults(args):
    """Apply task-specific settings only to omitted CLI options."""
    swe, science = args.task.startswith("swe"), args.task.startswith("gpqa")
    if science:
        args.gpqa_cap = gpqa.CONVERSATION_CAP if args.conversation_pool else gpqa.GENERATION_CAP
    if args.users is None:
        args.users = 8 if swe else 16 if science else 4
    if args.context is None:
        args.context = 131072 if swe else 73728
    if args.chunk is None:
        args.chunk = 2048 if swe else 4096 if science else 128
    if args.kv_tokens is None:
        if science and not args.prefix_slots:
            # Leave one guard page per user within the 589824-slot BF16 limit.
            args.kv_tokens = max(args.context, min(args.users * args.context, 589312))
        else:
            args.kv_tokens = default_tokens(args.users, args.context)
    if args.prefix_slots is None:
        # Explicit cold packing or a larger pool can exclude snapshots.
        fit = service_pool(args).prefix_allowed
        args.prefix_slots = 32 if swe and fit and args.chunk >= BLOCK and not args.pack_prefill else 0
    if args.prefill_1024 is None:
        # Preserve explicit trace budgets sized for the older APC control.
        base = TRACE_BYTES_4096[0] if args.prefill_4096 else DEFAULT_TRACE_BYTES
        fits = args.trace_bytes is None or args.trace_bytes >= base + INTERMEDIATE_TRACE_BYTES * (
            1 + int(args.prefill_256)
        )
        args.prefill_1024 = bool(swe and args.prefix_slots and args.chunk > 512 and fits)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="SWE defaults to B8, context 131072, 32 snapshots and 2048-token chunks with a 1024-row trace. "
        "GPQA defaults to B16, context 73728, 589312 KV tokens and 4096-token chunks.",
    )
    settings(p, users=None)
    p.add_argument(
        "task", choices=["probe", "gpqa10", "gpqa198", "swe-easy", "swe-hard", "swe-short", "swe10", "swe100"]
    )
    prefix_features(p, served=True)
    p.add_argument("--prefix-slots", type=int, choices=range(33), help="Model-owned GDP snapshots, 0 disables reuse")
    p.add_argument("--no-prefill-1024", action="store_false", dest="prefill_1024", help="Skip the SWE 1024-row trace")
    p.set_defaults(chunk=None, prefill_1024=None)
    p.add_argument("--swe-workers", type=int, help="Limit simultaneous SWE agents without changing server geometry")
    p.add_argument("--swe-images", type=Path, help="Use the qualified SWE image manifest, with digest checks")
    p.add_argument("--swe-python", type=Path, help="Python executable in the dedicated SWE environment")
    p.add_argument(
        "--capture-turns", action="store_true", help="Keep SWE task token IDs for measured tool-delay and cache replay"
    )
    args = p.parse_args()
    if args.capture_turns and not args.task.startswith("swe"):
        p.error("--capture-turns requires a SWE task")
    task_defaults(args)
    if args.swe_workers is not None and not (args.task.startswith("swe") and 1 <= args.swe_workers <= args.users):
        p.error("--swe-workers requires SWE and a count between one and the physical user capacity")
    if args.swe_images and not args.task.startswith("swe"):
        p.error("--swe-images applies only to SWE tasks")
    if args.task.startswith("swe") and not args.swe_python:
        p.error("Select the dedicated SWE interpreter with --swe-python")
    if args.task.startswith("gpqa") and args.context <= args.gpqa_cap:
        p.error(f"GPQA needs input room plus the configured {args.gpqa_cap:,} output tokens")
    notices = Path("steps.jsonl")
    if feature_flags(args) and not args.prefix_slots:
        p.error("Select --prefix-slots to enable model snapshots")
    options = [*flags(args), *feature_flags(args), "--log-replies"]
    if args.capture_turns or args.task in ("swe-short", "swe-easy", "swe-hard"):
        options.append("--log-token-ids")
    if args.prefix_slots:
        try:
            service_pool(args).check_prefix(args.prefix_slots, args.chunk)
        except ValueError as exc:
            p.error(str(exc))
        options.extend(["--prefix-slots", str(args.prefix_slots)])
    # Pin physical traces and launch geometry in server.json. Replaying
    # its flags should keep the same prefill policy across default changes.
    resolved = launch_options(options)
    if args.coalesce_ms is None:
        options.extend(["--coalesce-ms", str(resolved.coalesce_ms)])
    if args.prefill_4096 is None:
        options.append("--prefill-4096" if resolved.prefill_4096 else "--no-prefill-4096")
    if args.pack_prefill is None:
        options.extend(["--pack-prefill", str(resolved.pack_prefill)])
    if args.trace_bytes is None:
        options.extend(["--trace-bytes", str(resolved.trace_bytes)])
    budget = {}
    if args.task.startswith("gpqa"):
        # vLLM shortens max_tokens to fit the remaining context. Never
        # start a fixed workload unable to serve its requested output cap.
        lengths = gpqa_prompt_lengths(args.task)
        required = max(lengths) + args.gpqa_cap
        if args.context < required:
            p.error(
                f"{args.task} needs --context >= {required} for {max(lengths)} input and {args.gpqa_cap} output tokens"
            )
        budget["gpqa_budget"] = dict(
            prompts=len(lengths),
            minimum_prompt=min(lengths),
            maximum_prompt=max(lengths),
            max_tokens=args.gpqa_cap,
            minimum_context=required,
            option_seed=gpqa.OPTION_SEED,
        )
        print("GPQA token budget", budget["gpqa_budget"], flush=True)
    with server(options, ready_timeout=args.ready_timeout, stats=notices) as base:
        dump(Path("server.json"), dict(model=NAME, flags=options, base=base, sampling=SAMPLING, **budget))
        probe(base, Path("replies"))
        print("max effort chat", step_counts(notices), flush=True)
        if args.task == "probe":
            response = json.loads(Path("probe.json").read_text())
            if not response["reasoning"] or not response["body"]:
                raise RuntimeError("Expected reasoning followed by an answer on the max effort probe")
            extra_probes(base)
            print("all probes", step_counts(notices), flush=True)
            return
        offset = notices.stat().st_size
        start = time.time_ns()
        try:
            harness(args, base)
        finally:
            end = time.time_ns()
            counts = step_counts(notices, offset)
            counts.update(task=args.task, start_ns=start, end_ns=end, step_offset=offset)
            dump(Path("accounting.json"), counts)
            print("evaluation step counts", counts, flush=True)


if __name__ == "__main__":
    main()
