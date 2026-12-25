# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A stand-in for the vLLM server, to test the harness without the model.

With tools it plays a short mini-swe-agent run: look around, commit a file, submit. To Terminus 2 it answers in JSON.
Without tools it answers a multiple-choice prompt with A, an Omniscience prompt with "I do not know", and a grader
prompt with D. Every reply carries reasoning the way vLLM returns it (`reasoning`).
"""
import itertools
import json
import sys
import uuid

from aiohttp import web

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
COMMANDS = [
    "pwd; ls; env | grep -ci proxy; curl -s -m 5 -o /dev/null -w '%{http_code}' https://github.com",
    "echo mock > mock_change.txt; git add -A; git commit -qm mock; git log --oneline -1",
    "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
]
counter = itertools.count()


async def chat(request: web.Request) -> web.Response:
    body = await request.json()
    n = next(counter)
    message = {"role": "assistant", "content": None, "reasoning": f"thinking {n}", "tool_calls": []}
    finish = "stop"
    if body.get("tools"):
        turn = sum(m["role"] == "assistant" for m in body["messages"])
        message["tool_calls"] = [
            {
                "id": f"call_{n}",
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": COMMANDS[min(turn, 2)]})},
            }
        ]
        finish = "tool_calls"
    else:
        text = body["messages"][-1]["content"]
        if "task_complete" in body["messages"][0]["content"]:  # Terminus 2, which takes JSON in the text
            turn = sum(m["role"] == "assistant" for m in body["messages"])
            keys = [{"keystrokes": "pwd; ls\n", "duration": 0.5}] if turn == 0 else []
            message["content"] = json.dumps(
                {"analysis": "a", "plan": "p", "commands": keys, "task_complete": turn > 0}
            )
        elif "Gold target:" in text:
            message["content"] = "D"
        elif "multiple choice" in text:
            message["content"] = "Because.\n\nAnswer: A"
        else:
            message["content"] = "I do not know."
    return web.json_response(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
    )


async def models(request: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": [{"id": MODEL, "max_model_len": 131072}]})


async def version(request: web.Request) -> web.Response:
    return web.json_response({"version": "mock"})


if __name__ == "__main__":
    app = web.Application(client_max_size=1 << 30)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/version", version)
    web.run_app(app, host="127.0.0.1", port=int(sys.argv[1]), print=None)
