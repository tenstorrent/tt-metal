# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnose empty user and agent replies using their own previous turns from the same task."""

import argparse
import copy
import json
import signal
import socket
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx


def persona(payload):
    first = payload["messages"][0]
    if first["role"] == "system":
        start = first["content"].strip()
        if start.startswith("# User Simulation Guidelines"):
            return "user"
        if start.startswith("<instructions>") and payload.get("temperature") == 1.0:
            return "agent"
    return None


class History:
    """Only replay the same speaker's own previous thoughts on the exact same task transcript."""

    def __init__(self):
        self.sessions = {}

    @staticmethod
    def key(messages):
        def clean(message):
            result = {k: v for k, v in message.items() if v is not None and k not in ("reasoning", "reasoning_content")}
            if result.get("tool_calls"):
                # tau2 redundantly echoes function.name as call.name. Ignore this
                # one duplicate only when both spellings are identical.
                calls = []
                for call in result["tool_calls"]:
                    value = dict(call)
                    if "name" in value and value["name"] == value.get("function", {}).get("name"):
                        del value["name"]
                    calls.append(value)
                result["tool_calls"] = calls
            return result

        return json.dumps(list(map(clean, messages)), sort_keys=True)

    def restore(self, task, payload):
        side = persona(payload)
        if not side:
            return 0
        history = payload["messages"]
        session, previous = self.sessions.get((task, side), ({}, []))
        if len(history) <= len(previous) or self.key(history[: len(previous)]) != self.key(previous):
            session = {}
        self.sessions[task, side] = session, history
        restored = 0
        for i, message in enumerate(history):
            if message["role"] != "assistant" or message.get("reasoning") or message.get("reasoning_content"):
                continue
            reasoning = session.get(self.key(history[: i + 1]))
            if reasoning:
                message["reasoning"] = reasoning
                restored += 1
        return restored

    def save(self, task, payload, message):
        side = persona(payload)
        if not side:
            return
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if not reasoning:
            return
        answer = {k: message[k] for k in ("role", "content", "tool_calls") if message.get(k)}
        self.sessions[task, side][0][self.key(payload["messages"] + [answer])] = reasoning


def cases(path):
    history = History()
    selected = {}
    capped_users = {}
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            request = row["request"]
            if row["task"] == "probe" or not persona(request):
                continue
            task = row["task"]
            full = copy.deepcopy(request)
            n = history.restore(task, full)
            message = row["message"]
            if (
                n
                and row.get("finish_reason") == "stop"
                and not message.get("content")
                and not message.get("tool_calls")
            ):
                selected.setdefault((task, persona(request)), (request, full))
            if n and row.get("finish_reason") == "length" and persona(request) == "user":
                capped_users.setdefault(task, full)
            history.save(task, full, message)
    if not selected:
        raise ValueError("No empty simulated user replies with matched histories")
    return [
        (task, side + "_" + variant, source | {"temperature": temp, "return_token_ids": True})
        for (task, side), (request, full) in sorted(selected.items(), key=lambda p: (int(p[0][0]), p[0][1]))
        for variant, source, temp in [
            ("native0", request, 0.0),
            ("native1", request, 1.0),
            ("full0", full, 0.0),
            ("full1", full, 1.0),
        ]
        if side == "user" or temp == 1.0
    ] + [
        (task, "capped_user_full1", req | {"temperature": 1.0, "return_token_ids": True})
        for task, req in sorted(capped_users.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    probes = cases(args.file)
    print("Probe tasks", [task for task, arm, _ in probes if arm.endswith("_native1")])
    assert all("chat_template_kwargs" not in q and q["top_p"] == 0.95 for _, _, q in probes)
    if args.offline:
        return
    port = 8394
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    server = subprocess.Popen(["bash", "models/autoports/nemotron_cascade/serving/serve.sh", "--prefix"])
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=1800) as client:
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Server exited before probe")
                try:
                    if client.get("/health", timeout=3).is_success:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(1)

            def run(item):
                task, variant, payload = item
                result = client.post("/v1/chat/completions", json=payload).raise_for_status().json()
                choice = result["choices"][0]
                reply = choice["message"]
                ids = choice["token_ids"]
                valid = bool(reply.get("content") or reply.get("tool_calls"))
                return dict(
                    task=task,
                    variant=variant,
                    valid=valid,
                    prompt=result["usage"]["prompt_tokens"],
                    generated=len(ids),
                    first=ids[0],
                    finish=choice["finish_reason"],
                )

            with ThreadPoolExecutor(max_workers=6) as pool, Path("user_probe.jsonl").open("w") as log:
                counts = Counter()
                for row in pool.map(run, probes):
                    print("Probe", row)
                    print(json.dumps(row), file=log, flush=True)
                    counts[row["variant"], row["valid"]] += 1
                print("Summary", sorted(counts.items()))
    finally:
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
        if server.wait(timeout=120) not in (0, 130):
            raise RuntimeError("Server exited uncleanly")


if __name__ == "__main__":
    main()
