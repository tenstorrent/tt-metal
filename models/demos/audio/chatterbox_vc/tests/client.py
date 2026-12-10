# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Calls the server like the Podium worker does.  python tests/client.py URL REFERENCE.wav SPEECH.wav [SPEECH.wav ...]
Sends the clips one after another, then all at once, and reports per-request latency."""

import base64
import concurrent.futures
import json
import sys
import time
import urllib.request


def convert(url, ref, speech, out=None):
    b = lambda p: base64.b64encode(open(p, "rb").read()).decode()  # noqa: E731
    req = urllib.request.Request(f"{url}/convert", data=json.dumps({"speech": b(speech), "reference": b(ref)}).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    wav = urllib.request.urlopen(req, timeout=300).read()
    dt = time.perf_counter() - t
    if out:
        open(out, "wb").write(wav)
    return dt, len(wav)


def main(url, ref, clips):
    while True:
        try:
            urllib.request.urlopen(f"{url}/ready", timeout=5)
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
