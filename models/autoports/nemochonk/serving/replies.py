# SPDX-License-Identifier: Apache-2.0
"""Opt-in local evaluation reply capture without buffering a stream."""

import os
import time
import uuid
from pathlib import Path


class ReplyLog:
    def __init__(self, app):
        self.app = app
        self.directory = Path(os.environ["NEMO_REPLY_DIR"])
        self.directory.mkdir(parents=True, exist_ok=True)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in ("/v1/completions", "/v1/chat/completions"):
            return await self.app(scope, receive, send)

        path = self.directory / f"{time.time_ns()}-{uuid.uuid4().hex}.body"
        with path.open("xb") as capture, path.with_suffix(".request").open("xb") as request:

            async def incoming():
                message = await receive()
                if message["type"] == "http.request":
                    request.write(message.get("body", b""))
                    request.flush()
                return message

            async def record(message):
                if message["type"] == "http.response.body":
                    capture.write(message.get("body", b""))
                    capture.flush()
                await send(message)

            await self.app(scope, incoming, record)
