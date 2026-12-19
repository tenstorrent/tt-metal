# SPDX-License-Identifier: Apache-2.0
"""Run pinned Vibe inside an isolated container. Only a local chat endpoint receives calls."""

import gzip
import hashlib
import http.client
import ipaddress
import json
import re
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

if __package__:
    from .common import SAMPLING, anomaly_flags, token_counts
else:
    from common import SAMPLING, anomaly_flags, token_counts

VERSION = "3.2.4"
RUNTIME_SHA = "23bf0a47b33b23f9665164e7fa318ec3552d7609e1d7f58c3341b0f6cba061c3"
PORTABLE_SHA = "81e551c28316f69957905f8454e06f628ca32364504bd3ce7cdc071835f76b3f"
BRIDGE = Path(__file__).with_name("vibe_bridge.py")
LOG_LOCK = threading.Lock()
MAX_FRAME = 8 * 1024**2
RETRIEVAL = re.compile(r"\b(?:git\s+.*?(?:clone|pull|fetch)|curl|wget|pip\d*\s+install|https?://)", re.I)


def verify_bundle(assets, *, portable=False):
    expected = PORTABLE_SHA if portable else RUNTIME_SHA
    with (assets / "runtime.tar").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Mistral Vibe bundle digest mismatch")
    return expected


def verify_container(container):
    if not re.fullmatch("[0-9a-f]{64}", container):
        raise ValueError("Use the full ID of the new task container")
    (meta,) = json.loads(subprocess.check_output(["docker", "container", "inspect", container], timeout=60))
    host = meta["HostConfig"]
    if (
        meta["Id"] != container
        or host["NetworkMode"] != "none"
        or host["Privileged"]
        or meta["Mounts"]
        or host["CapAdd"]
        or "ALL" not in (host["CapDrop"] or [])
        or host["Devices"]
        or host["DeviceRequests"]
        or host["PidMode"]
        or host["IpcMode"] not in ("private", "")
        or not {"no-new-privileges:true", "no-new-privileges"} & set(host["SecurityOpt"] or [])
    ):
        raise ValueError("Expected a network-isolated, unprivileged, mount-free task container")
    (image,) = json.loads(subprocess.check_output(["docker", "image", "inspect", meta["Image"]], timeout=60))
    if sorted(meta["Config"]["Env"] or []) != sorted(image["Config"]["Env"] or []):
        raise ValueError("Task container environment differs from the image")


def endpoint(api_base):
    url = urlsplit(api_base)
    if (
        url.scheme != "http"
        or not ipaddress.ip_address(url.hostname).is_loopback
        or not url.port
        or url.path.rstrip("/") != "/v1"
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError("Expected an explicit loopback HTTP /v1 endpoint")
    return url.hostname, url.port


def chat_request(args, request):
    """No arbitrary proxying, authorization, URLs, media attachments or template options."""
    messages = request["messages"]
    if request["model"] != args.model or not isinstance(messages, list) or not messages:
        raise ValueError("Unexpected model or empty Vibe input")
    allowed = {"role", "content", "reasoning", "reasoning_content", "tool_calls", "name", "tool_call_id"}
    for msg in messages:
        if set(msg) - allowed:
            raise ValueError("Unsupported message fields")
        if msg.get("role") not in ("system", "user", "assistant", "tool"):
            raise ValueError("Unknown message role")
        if msg.get("content") is not None and not isinstance(msg["content"], str):
            raise ValueError("Only text messages are supported")
    payload = dict(model=args.model, messages=messages, stream=bool(request.get("stream")), **SAMPLING)
    if tools := request.get("tools"):
        if any(t["type"] != "function" for t in tools):
            raise ValueError("Only local function calls are supported")
        payload.update(tools=tools, tool_choice="auto", parallel_tool_calls=True)
    if payload["stream"]:
        payload["stream_options"] = {"include_usage": True}
    return payload


def relay(args, request, send, record, history=None):
    payload = chat_request(args, request)
    wire = json.dumps(payload).encode()
    if history is not None:
        with gzip.open(history, "ab", compresslevel=1) as f:
            f.write(wire + b"\n")
    conn = http.client.HTTPConnection(*endpoint(args.api_base), timeout=args.timeout)
    stream = payload["stream"]
    record.update(stream=stream, sampling=SAMPLING, request_sha256=hashlib.sha256(wire).hexdigest())
    first = last = None
    done = not stream
    text, thoughts, calls = [], [], {}
    start = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", wire, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            detail = response.read(2048).decode(errors="replace")
            raise RuntimeError(f"Local chat endpoint HTTP {response.status}: {detail}")
        for line in response if stream else [response.read()]:
            now = time.monotonic()
            if stream:
                send(line)
                if not line.startswith(b"data:"):
                    continue
                line = line[5:].strip()
                if line == b"[DONE]":
                    done = True
                    break
            else:
                send(line + b"\n")
            event = json.loads(line)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("id"):
                if record.get("id_response") and record["id_response"] != event["id"]:
                    raise ValueError("Stream ID changed")
                record["id_response"] = event["id"]
            if event.get("usage"):
                record["usage"] = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason"):
                    record["finish_reason"] = choice["finish_reason"]
                delta = choice.get("delta" if stream else "message") or {}
                text.append(delta.get("content") or "")
                thoughts.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
                if stream and (text[-1] or thoughts[-1] or delta.get("tool_calls")):
                    first = first or now
                    last = now
                for index, item in enumerate(delta.get("tool_calls") or []):
                    call = calls.setdefault(item.get("index", index), {"name": "", "arguments": ""})
                    for key in call:
                        call[key] += (item.get("function") or {}).get(key) or ""
        if not done or not all(record.get(k) for k in ("id_response", "usage", "finish_reason")):
            raise ValueError("Incomplete response, finish reason or token usage")
        count = record["usage"]["completion_tokens"]
        record.update(
            ttft_s=first - start if first else None,
            tokens_per_s_after_first=(count - 1) / (last - first) if first and last > first else None,
        )
        record["flags"] = sorted(set(anomaly_flags("".join(text)) + anomaly_flags("".join(thoughts))))
        if record["finish_reason"] == "length":
            record["flags"].append("output_cap")
        if any(RETRIEVAL.search(c["arguments"]) for c in calls.values()):
            record["flags"].append("possible_retrieval")
        record["calls"] = list(calls.values())
        record["text_sha256"] = hashlib.sha256("".join(text).strip().encode()).hexdigest()
        send(b"\n.\n")
        return "".join(text)
    finally:
        record["elapsed_s"] = time.monotonic() - start
        conn.close()


def run_vibe(container, workdir, prompt, args, directory):
    """Caller verifies bundle once before starting workers, owns the container and must remove it on exit."""
    endpoint(args.api_base)
    verify_container(container)
    docker = ["docker", "exec", "-i", "-w", workdir, container]
    subprocess.run([*docker, "mkdir", "/atlas"], check=True, timeout=60)
    with (args.assets / "runtime.tar").open("rb") as runtime:
        subprocess.run([*docker, "tar", "-xf", "-", "-C", "/atlas"], stdin=runtime, check=True, timeout=180)
    settings = {k: getattr(args, k) for k in ("context", "max_turns", "time_limit", "timeout", "model")}
    settings["prompt"] = prompt
    records = []
    final_text = None
    with (
        (directory / "vibe.log").open("xb") as log,
        subprocess.Popen(
            [*docker, "/atlas/python/bin/python3", "-I", "-c", BRIDGE.read_text()],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        ) as process,
    ):
        timer = threading.Timer(args.time_limit + 90, process.kill)
        timer.start()
        try:

            def send(chunk):
                process.stdin.write(chunk)
                process.stdin.flush()

            send(json.dumps(settings).encode() + b"\n")
            while True:
                line = process.stdout.readline(MAX_FRAME)
                if not line or not line.endswith(b"\n"):
                    raise RuntimeError("Vibe relay exited or exceeded the frame bound")
                frame = json.loads(line)
                if "exit" in frame:
                    break
                if len(records) >= 2 * args.max_turns + 8:
                    raise ValueError("Vibe exceeded the task HTTP safety limit")
                record = dict(id=directory.name, turn=len(records) + 1, id_response=None, elapsed_s=0.0)
                try:
                    final_text = relay(args, frame["request"], send, record, directory / "requests.jsonl.gz")
                except Exception as exc:
                    record["error"] = str(exc)
                    raise
                finally:
                    records.append(record)
                    with LOG_LOCK, (args.out / "tasks.jsonl").open("a") as f:
                        f.write(json.dumps(record) + "\n")
            process.stdin.close()
            if process.wait(timeout=15) != 0:
                raise RuntimeError("Vibe relay process failed")
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
    flags = {f for rec in records for f in rec["flags"]}
    if b"tool call denied" in (directory / "vibe.log").read_bytes().lower():
        flags.add("tool_denied")
    (directory / "vibe.txt").write_text(frame["text"])
    answer = frame["text"].strip()
    finish = records[-1]["finish_reason"] if records else None
    error = None
    if frame["exit"] != 0:
        flags.add("vibe_exit")
        if frame["exit"] == 3:
            flags.add("task_limit")
            answer = ""
        else:
            error = f"Vibe exited with code {frame['exit']}"
    elif final_text is None or final_text.strip() != answer:
        error = "Vibe output did not match the final served answer"
    if not answer:
        flags.add("empty_answer")
    return dict(
        answer=answer,
        answer_date=datetime.now(timezone.utc).date().isoformat(),
        finish=finish,
        turns=len(records),
        usage=token_counts([r["usage"] for r in records]),
        error=error,
        flags=sorted(flags),
        response_ids=[r["id_response"] for r in records],
        vibe_exit=frame["exit"],
    )
