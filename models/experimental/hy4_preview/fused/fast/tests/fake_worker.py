#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A stand-in for worker.py that speaks its protocol without a device (test_fast_host.py). A request's
``opts.behave``: "ok" (default; ``opts.sleep`` seconds first), "hang" (answers hang, exits 3 with the device "open"),
"die" (exits 9 in the request, device "open"), "stuck" (never answers), "leak" (answers with ``window_end``)."""

import json
import os
import signal
import socket
import sys
import time

term = {"flag": False}
signal.signal(signal.SIGTERM, lambda *a: term.__setitem__("flag", True))
chan = socket.socket(fileno=int(sys.argv[1]))
buf = b""


def send(obj):
    chan.sendall((json.dumps(obj) + "\n").encode())


send({"event": "hello", "pid": os.getpid()})
opened = False
chan.settimeout(0.05)
while not term["flag"]:
    try:
        data = chan.recv(65536)
    except socket.timeout:
        continue
    if not data:
        break
    buf += data
    while b"\n" in buf:
        line, buf = buf.split(b"\n", 1)
        msg = json.loads(line)
        if msg["op"] == "close":
            term["flag"] = True
            break
        if not opened:
            opened = True
            send({"event": "opened", "profile": "fake", "s": 0.0})
        opts = msg.get("opts") or {}
        behave = opts.get("behave", "ok")
        time.sleep(float(opts.get("sleep", 0)))
        if behave == "die":
            os._exit(9)
        if behave == "stuck":
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            time.sleep(600)
        reply = {"event": "reply", "id": msg["id"], "status": "ok", "equal": True, "wall_s": 0.0, "lines": []}
        reply["echo"] = opts.get("tag")
        if behave == "hang":
            reply.update(status="hang", equal=None, error={"message": "TIMEOUT: device timeout (fake)"})
            send(reply)
            os._exit(3)
        if behave == "leak":
            reply["window_end"] = "the allocator did not return (fake)"
        send(reply)
if opened:
    send({"event": "closed"})
sys.exit(0)
