# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Chatterbox voice conversion on a Tenstorrent device, following the tt-media-server API conventions.

    POST /v1/audio/voice-conversion   multipart: file (speech to convert), reference (voice sample); answers audio/wav
    POST /v1/audio/transcriptions     multipart: file (audio), optional word_timestamps; answers JSON {text, segments[, words]}
    GET|HEAD /health                  200 {} when ready, 503 otherwise (vLLM / OpenAI compatible)
    GET|HEAD /tt-liveness             liveness + readiness payload, no auth

Auth is `Authorization: Bearer $API_KEY` (or NO_AUTH=1), as in tt-media-server. A request before the model is warm gets
405 "Model is not ready", as there. /docs, /redoc and /openapi.json are served when ENVIRONMENT=development.

    python -m models.demos.audio.chatterbox_vc.server          # HOST/PORT env, default 127.0.0.1:8090

One device conversion runs at a time (the lock is inside the pipeline and covers only the device stages), while the host
stages of other requests (audio load, S3 tokenizer, vocoder source, watermark) overlap with it.
"""

import collections
import hashlib
import io
import os
import secrets
import tempfile
import threading
import time

import soundfile
import torch
import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, Security, UploadFile
from fastapi.security import APIKeyHeader

import ttnn
from models.demos.audio.chatterbox_vc.tt.vc import TtChatterboxVC

# Prompt (reference voice) is cut to 10 s = 250 tokens; speech is at most 30 s = 750 tokens.
WARM_TOKENS = [int(t) for t in os.environ.get("CB_WARM_TOKENS", "384,512,640,768,896,1024").split(",") if t]
VOICES = 32  # reference conditionings kept (by content hash)
MAX_UPLOAD = 30 * 24000 * 2 + 4096  # a 30-second mono 24 kHz 16-bit WAV, plus header room

API_KEY = os.environ.get("API_KEY", "your-secret-key")
NO_AUTH = os.environ.get("NO_AUTH", "").lower() in ("1", "true", "yes")
api_key_header = APIKeyHeader(name="Authorization", auto_error=not NO_AUTH)

ASR_MODEL = os.environ.get("CB_ASR_MODEL", "small.en")  # faster-whisper model; CB_ASR_MODEL=off disables the route
ASR_THREADS = int(os.environ.get("CB_ASR_THREADS", "8"))
MAX_ASR_UPLOAD = 25 << 20

ready = threading.Event()
asr_ready = threading.Event()
asr_lock = threading.Lock()  # one transcription at a time: it is CPU-bound and shares the host with the voice stages
state = {}


def get_api_key(key: str | None = Security(api_key_header)):
    if NO_AUTH:
        return None
    if key is None or not secrets.compare_digest(key, f"Bearer {API_KEY}"):
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")
    return key


def load():
    from chatterbox.vc import ChatterboxVC  # noqa: PLC0415

    torch.set_num_threads(max(1, len(os.sched_getaffinity(0)) // 2))
    device = ttnn.open_device(
        device_id=int(os.environ.get("CB_DEVICE", "0")), l1_small_size=262144, trace_region_size=1 << 30
    )
    vc = TtChatterboxVC(device, ChatterboxVC.from_pretrained("cpu"))
    t0 = time.perf_counter()
    vc.warmup(WARM_TOKENS, list(range(128, 1537, 128)))
    print(f"warmed {WARM_TOKENS} token buckets in {time.perf_counter() - t0:.0f}s", flush=True)
    state.update(vc=vc, voices=collections.OrderedDict())
    prime(vc)
    ready.set()


def load_asr():
    """Speech-to-text on the host CPU (faster-whisper, int8); the device stays with the voice conversion."""
    from faster_whisper import WhisperModel  # noqa: PLC0415

    t0 = time.perf_counter()
    model = WhisperModel(ASR_MODEL, device="cpu", compute_type="int8", cpu_threads=ASR_THREADS)
    state["asr"] = model
    asr_ready.set()
    print(f"asr {ASR_MODEL} loaded in {time.perf_counter() - t0:.0f}s", flush=True)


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


development = os.environ.get("ENVIRONMENT", "").lower() == "development"
app = FastAPI(
    title="Chatterbox voice conversion",
    version="1.0.0",
    docs_url="/docs" if development else None,
    redoc_url="/redoc" if development else None,
    openapi_url="/openapi.json" if development else None,
)


@app.on_event("startup")
def start_loading():
    threading.Thread(target=load, daemon=True).start()  # readiness answers 503 / 405 meanwhile
    if ASR_MODEL != "off":
        threading.Thread(target=load_asr, daemon=True).start()


@app.api_route("/tt-liveness", methods=["GET", "HEAD"])
def liveness():
    return {"status": "alive", "model_ready": ready.is_set(), "asr_ready": asr_ready.is_set()}


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    if not ready.is_set():
        raise HTTPException(status_code=503, detail="Model not ready")
    return {}


@app.post(
    "/v1/audio/voice-conversion",
    response_class=Response,
    responses={200: {"content": {"audio/wav": {}}, "description": "The speech in the reference voice, mono 24 kHz WAV"}},
)
def voice_conversion(
    file: UploadFile = File(..., description="Speech to convert (a format libsndfile reads, e.g. WAV)"),
    reference: UploadFile = File(..., description="Sample of the target voice; the first 10 seconds are used"),
    _key: str | None = Depends(get_api_key),
):
    if not ready.is_set():
        raise HTTPException(status_code=405, detail="Model is not ready")
    speech_bytes, reference_bytes = file.file.read(MAX_UPLOAD + 1), reference.file.read(MAX_UPLOAD + 1)
    if len(speech_bytes) > MAX_UPLOAD or len(reference_bytes) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="Audio is longer than 30 seconds")
    try:
        with tempfile.TemporaryDirectory() as folder:
            speech_path, ref_path = (os.path.join(folder, f"{n}.wav") for n in ("speech", "reference"))
            for path, data in ((speech_path, speech_bytes), (ref_path, reference_bytes)):
                with open(path, "wb") as f:
                    f.write(data)
            vc = state["vc"]
            rd = voice_for(reference_bytes, ref_path)
            t0 = time.perf_counter()
            wav = vc.convert(speech_path, rd)
            if os.environ.get("CB_LOG"):
                print(f"request: convert {time.perf_counter() - t0:.3f}s " +
                      " ".join(f"{k} {v * 1000:.0f}" for k, v in vc.timings.items()), flush=True)
        out = io.BytesIO()
        soundfile.write(out, wav.squeeze(0).numpy(), vc.vc.sr, format="WAV")
    except HTTPException:
        raise
    except Exception as error:
        print(f"Conversion failed: {error!r}", flush=True)
        raise HTTPException(status_code=500, detail="Voice conversion failed") from error
    return Response(content=out.getvalue(), media_type="audio/wav")


@app.post("/v1/audio/transcriptions")
def transcriptions(
    file: UploadFile = File(..., description="Audio to transcribe (any format ffmpeg/PyAV reads)"),
    language: str | None = Form(None, description="Language code; the default is English for an .en model, else detected"),
    word_timestamps: bool = Form(False, description="Also return per-word start and end times"),
    _key: str | None = Depends(get_api_key),
):
    if ASR_MODEL == "off":
        raise HTTPException(status_code=404, detail="Transcription is not enabled")
    if not asr_ready.is_set():
        raise HTTPException(status_code=405, detail="Model is not ready")
    data = file.file.read(MAX_ASR_UPLOAD + 1)
    if len(data) > MAX_ASR_UPLOAD:
        raise HTTPException(status_code=413, detail="Audio is larger than 25 MB")
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "audio")
            with open(path, "wb") as f:
                f.write(data)
            t0 = time.perf_counter()
            with asr_lock:
                segments, info = state["asr"].transcribe(
                    path, language=language or ("en" if ASR_MODEL.endswith(".en") else None),
                    beam_size=1, word_timestamps=word_timestamps)
                segments = list(segments)
            if os.environ.get("CB_LOG"):
                print(f"request: transcribe {time.perf_counter() - t0:.3f}s audio {info.duration:.1f}s", flush=True)
    except Exception as error:
        print(f"Transcription failed: {error!r}", flush=True)
        raise HTTPException(status_code=500, detail="Transcription failed") from error
    out = {
        "text": " ".join(s.text.strip() for s in segments),
        "language": info.language,
        "duration": info.duration,
        "segments": [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments],
    }
    if word_timestamps:
        out["words"] = [{"start": w.start, "end": w.end, "word": w.word.strip()} for s in segments for w in s.words]
    return out


def main():
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8090")), log_level="warning")


if __name__ == "__main__":
    main()
