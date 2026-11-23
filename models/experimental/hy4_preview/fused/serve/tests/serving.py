# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A decode server (decode_server.py) on a free local port, in a thread of the test process."""

import asyncio
import json
import os
import threading

import httpx
from aiohttp import web

from models.experimental.hy4_preview.fused.serve.decode_server import DecodeServer

MODEL_DIR = os.environ.get("HY4_HF_MODEL", "/mnt/data/zni/models/Hy4-preview")


class Running:
    def __init__(self, factory, ready_s: float = 60.0, **kw):
        self.server = DecodeServer(factory, MODEL_DIR, "hy4-test", **kw)
        self._up, self._stop = threading.Event(), None
        self.thread = threading.Thread(target=self._run, name="http", daemon=True)
        self.thread.start()
        assert self._up.wait(30), "the server did not start"
        assert self.server.loop_.ready.wait(ready_s), "the model was not built in time"
        self.url = f"http://127.0.0.1:{self.port}"
        self.client = httpx.Client(base_url=self.url, timeout=600.0)

    def _run(self):
        aio = asyncio.new_event_loop()
        asyncio.set_event_loop(aio)
        self._aio = aio
        self._stop = asyncio.Event()

        async def main():
            runner = web.AppRunner(self.server.app(), handler_cancellation=True)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            self.port = site._server.sockets[0].getsockname()[1]
            self._up.set()
            await self._stop.wait()
            await runner.cleanup()

        aio.run_until_complete(main())

    @property
    def model(self):
        return self.server.loop_.model

    def close(self):
        self.client.close()
        self._aio.call_soon_threadsafe(self._stop.set)
        self.thread.join(30)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- client helpers --------------------------------------------------------------------------------------------
    def chat(self, messages, **kw):
        return self.client.post("/v1/chat/completions", json={"model": "hy4-test", "messages": messages, **kw})

    def stream(self, path, body):
        """(chunks as dicts, saw [DONE]) of a streaming request."""
        chunks, done = [], False
        with self.client.stream("POST", path, json={**body, "stream": True}) as r:
            assert r.status_code == 200, (r.status_code, r.read())
            assert r.headers["content-type"].startswith("text/event-stream")
            headers = dict(r.headers)
            for line in r.iter_lines():
                if not line:
                    continue
                assert line.startswith("data: "), line
                if line == "data: [DONE]":
                    done = True
                else:
                    assert not done, "data after [DONE]"
                    chunks.append(json.loads(line[6:]))
        return chunks, done, headers
