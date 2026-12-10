# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Calls the server like the Podium worker does.  python tests/client.py URL REFERENCE.wav SPEECH.wav [SPEECH.wav ...]
Sends the clips one after another, then all at once, and reports per-request latency. The key is read from API_KEY."""

import concurrent.futures
import os
import sys
import time
import urllib.request
import uuid


def convert(url, ref, speech, out=None):
    boundary = uuid.uuid4().hex
    body = b""
    for name, path in (("file", speech), ("reference", ref)):
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{name}.wav"\r\n'
                 "Content-Type: audio/wav\r\n\r\n").encode() + open(path, "rb").read() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "Authorization": f"Bearer {os.environ.get('API_KEY', '')}"}
    req = urllib.request.Request(f"{url}/v1/audio/voice-conversion", data=body, headers=headers)
    t = time.perf_counter()
    wav = urllib.request.urlopen(req, timeout=300).read()
    dt = time.perf_counter() - t
    if out:
        open(out, "wb").write(wav)
    return dt, len(wav)


def main(url, ref, clips):
    while True:
        try:
            urllib.request.urlopen(f"{url}/health", timeout=5)
            break
        except Exception:
            time.sleep(2)
    for c in clips:
        dt, n = convert(url, ref, c, out=f"/tmp/client_{c.split('/')[-1]}")
        print(f"sequential {c}: {dt:.2f}s ({n} bytes)", flush=True)
    t = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(len(clips)) as ex:
        lat = list(ex.map(lambda c: convert(url, ref, c)[0], clips))
    print(f"concurrent x{len(clips)}: wall {time.perf_counter() - t:.2f}s, latencies {[round(x, 2) for x in lat]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
