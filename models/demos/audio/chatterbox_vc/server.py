# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Chatterbox voice conversion on a Tenstorrent device, with the same HTTP API as playground/voice/server.py.

POST /convert takes {"speech": base64 WAV, "reference": base64 WAV} and answers the converted speech as a WAV.
GET /ready answers 200 once the length buckets are compiled.

    python -m models.demos.audio.chatterbox_vc.server          # HOST/PORT env, default 127.0.0.1:8090

One device conversion runs at a time (the lock covers only the device stage), while the host stages of other requests
(audio load, S3 tokenizer, HiFT vocoder, watermark) overlap with it.
"""

import base64
import collections
import hashlib
import io
import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import soundfile
import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.vc import TtChatterboxVC

# Prompt (reference voice) is cut to 10 s = 250 tokens; speech is at most 30 s = 750 tokens.
WARM_TOKENS = [int(t) for t in os.environ.get("CB_WARM_TOKENS", "384,512,640,768,896,1024").split(",") if t]
VOICES = 32  # reference conditionings kept (by content hash)

WAV_BYTES = 30 * 24000 * 2 + 44  # two 30-second mono 24 kHz 16-bit WAVs in base64, plus room for the JSON
MAX_BODY = 2 * 4 * -(-WAV_BYTES // 3) + 1024

ready = threading.Event()
state = {}


def load():
    from chatterbox.vc import ChatterboxVC  # noqa: PLC0415

    torch.set_num_threads(max(1, len(os.sched_getaffinity(0)) // 2))
    device = ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), l1_small_size=262144, trace_region_size=1 << 30)
    vc = TtChatterboxVC(device, ChatterboxVC.from_pretrained("cpu"))
    t0 = time.perf_counter()
    vc.warmup(WARM_TOKENS, list(range(128, 1537, 128)))
    print(f"warmed {WARM_TOKENS} token buckets in {time.perf_counter() - t0:.0f}s", flush=True)
    state.update(vc=vc, lock=threading.Lock(), voices=collections.OrderedDict())
    prime(vc)
    ready.set()


def prime(vc):
    """One throw-away conversion so the first real request doesn't pay for cold host paths (tokenizer, voice analysis)."""
    import numpy as np  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as folder:
        speech, ref = os.path.join(folder, "s.wav"), os.path.join(folder, "r.wav")
        rng = np.random.default_rng(0)
        for path, seconds in ((speech, 3), (ref, 12)):
            soundfile.write(path, (0.05 * rng.standard_normal(24000 * seconds)).astype("float32"), 24000)
        t0 = time.perf_counter()
        vc.convert(speech, vc.voice(ref, cache=False))
        print(f"primed in {time.perf_counter() - t0:.1f}s", flush=True)


def voice_for(reference_bytes, path):
    key = hashlib.sha1(reference_bytes).hexdigest()
    voices = state["voices"]
    if key in voices:
        voices.move_to_end(key)
        return voices[key]
    rd = state["vc"].voice(path, cache=False)
    voices[key] = rd
    while len(voices) > VOICES:
        voices.popitem(last=False)
    return rd


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.answer(200 if self.path == "/ready" and ready.is_set() else 503 if self.path == "/ready" else 404)

    def do_POST(self):
        if self.path != "/convert":
            return self.answer(404)
        if not ready.is_set():
            return self.answer(503)
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            return self.answer(413)
        try:
            t0 = time.perf_counter()
            body = json.loads(self.rfile.read(length))
            reference = base64.b64decode(body["reference"])
            with tempfile.TemporaryDirectory() as folder:
                speech_path, ref_path = (os.path.join(folder, f"{n}.wav") for n in ("speech", "reference"))
                with open(speech_path, "wb") as f:
                    f.write(base64.b64decode(body["speech"]))
                with open(ref_path, "wb") as f:
                    f.write(reference)
                vc = state["vc"]
                rd = voice_for(reference, ref_path)
                t1 = time.perf_counter()
                wav = vc.convert(speech_path, rd)
                t2 = time.perf_counter()
            if os.environ.get("CB_LOG"):
                print(f"request: parse+voice {t1 - t0:.3f}s convert {t2 - t1:.3f}s " +
                      " ".join(f"{k} {v * 1000:.0f}" for k, v in vc.timings.items()), flush=True)
            out = io.BytesIO()
            soundfile.write(out, wav.squeeze(0).numpy(), vc.vc.sr, format="WAV")
        except Exception as error:
            self.log_error("Conversion failed: %r", error)
            return self.answer(500)
        self.answer(200, out.getvalue())

    def answer(self, status, wav=b""):
        self.send_response(status)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(wav)))
        self.end_headers()
        self.wfile.write(wav)


def main():
    server = ThreadingHTTPServer((os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "8090"))), Handler)
    threading.Thread(target=load, daemon=True).start()  # /ready answers 503 meanwhile
    server.serve_forever()


if __name__ == "__main__":
    main()
