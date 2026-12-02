# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ssport (12-02): the runner's client of the REMOTE prefill (ssinghal's release-0.25.0 vLLM server + the ssport hook).

``prefill_rows(tokens, lo, E)``: (1) REG the prompt's key (sha1 of its int32 ids) with the first row wanted ``lo`` and its
length E on the hook's data port, (2) POST /v1/completions with the token ids, max_tokens 1 (the server prefills the
prompt -- from its own prefix cache when it has the prefix -- samples one token and finishes the request), (3) TAKE the
rows the hook extracted for that key right after the prefill: a ``torch.save`` dict (see ``remote_runtime._write_blob``).
``SSPORT_REMOTE`` = host[:api_port[:data_port]] (default ports 8000 / 18991).
"""

from __future__ import annotations

import hashlib
import io
import json
import socket
import time
import urllib.request

import numpy as np
import torch

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def prompt_key(tokens) -> str:
    return hashlib.sha1(np.asarray(tokens, dtype=np.int32).tobytes()).hexdigest()


def _recv_exact(s, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        d = s.recv(min(1 << 22, n - len(out)))
        if not d:
            raise ConnectionError(f"data port closed after {len(out)} of {n} bytes")
        out += d
    return bytes(out)


def _readline(s) -> str:
    out = bytearray()
    while not out.endswith(b"\n"):
        d = s.recv(1)
        if not d:
            break
        out += d
    return out.decode().strip()


class EngineClient:
    def __init__(self, spec: str):
        p = spec.split(":")
        self.host = p[0]
        self.api_port = int(p[1]) if len(p) > 1 else 8000
        self.data_port = int(p[2]) if len(p) > 2 else 18991
        self.timeout = 3600

    def desc(self) -> str:
        return f"{self.host} (api {self.api_port}, data {self.data_port})"

    def _cmd(self, line: str, payload: bool = False):
        with socket.create_connection((self.host, self.data_port), timeout=self.timeout) as s:
            s.sendall((line + "\n").encode())
            head = _readline(s)
            if not payload:
                return head
            if not head.startswith("BLOB "):
                raise RuntimeError(f"hook: {head}")
            return _recv_exact(s, int(head.split()[1]))

    def ping(self) -> None:
        r = self._cmd("PING")
        assert r.startswith("PONG"), r

    def prefill_rows(self, tokens, lo: int, E: int) -> dict:
        assert len(tokens) == E, (len(tokens), E)
        key = prompt_key(tokens)
        t0 = time.time()
        r = self._cmd(f"REG {key} {int(lo)} {int(E)}")
        assert r == "OK", r
        body = json.dumps(
            {"model": MODEL, "prompt": [int(t) for t in tokens], "max_tokens": 1, "temperature": 0}
        ).encode()
        req = urllib.request.Request(
            f"http://{self.host}:{self.api_port}/v1/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            out = json.loads(resp.read())
        t1 = time.time()
        raw = self._cmd(f"TAKE {key}", payload=True)
        t2 = time.time()
        blob = torch.load(io.BytesIO(raw), weights_only=True)
        u = out.get("usage") or {}
        blob["timing"] = dict(
            api=round(t1 - t0, 3),
            take=round(t2 - t1, 3),
            mb=round(len(raw) / 2**20, 1),
            cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            **{k: v for k, v in (blob.get("timing") or {}).items()},
        )
        return blob
