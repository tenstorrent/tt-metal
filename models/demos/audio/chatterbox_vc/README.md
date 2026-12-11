# Chatterbox voice conversion on Blackhole

[Chatterbox](https://github.com/resemble-ai/chatterbox) VC turns any speech into the voice of a reference clip
(speech -> S3 tokens -> S3Gen flow matching -> mel -> HiFT vocoder -> watermark). On a 64-core CPU a 10 s clip takes
about 4 s. Here the S3Gen **flow stage** (the conformer encoder and the 56-block CFM estimator, which is 95 % of the
CPU time) runs on one Blackhole chip as a single ttnn trace.

| stage | where | 10 s clip |
|---|---|---|
| audio load + S3 tokenizer | host | ~50-70 ms |
| conformer encoder + 10 CFM Euler steps with classifier-free guidance | device (one trace) | ~310 ms |
| HiFT: F0 + harmonic source + STFT, iSTFT | host | ~30 ms |
| HiFT: conv stack (80 convs, Snake, polyphase upsamplers) | device (one trace) | ~50 ms |
| watermark | host | ~14 ms |
| **total** | | **~0.45-0.50 s** (CPU reference: 3.7-4.3 s) |

Other lengths, steady state: 2 s 0.30 s, 5 s 0.36 s, 15 s 0.58 s, 20 s 0.79 s, 30 s 1.23 s. A new reference voice costs one
extra ~0.5 s (S3Gen `embed_ref` on the host), cached by content hash afterwards.

### Floors (measured) and why 0.2 s is not reachable at full fidelity

* **Flow stage.** `tests/latency_floor.py` runs the estimator's op graph (~800 ops) in a trace at several sequence
  lengths: 6.8 ms/step at T=32 (no data, pure op latency), 10.5 at 128, 17.3 at 512, **27.7 at 1024** (the real length for
  a 10 s clip with a 10 s prompt), 54 at 2048. Ten Euler steps therefore cost at least ~68 ms however fast the kernels
  are, and ~21 ms/step of the real step is data-dependent. Matmuls run on 20-52 of 120 cores with default configs, so
  that part can still shrink with sharded program configs and a CFG split over two chips (each worth roughly 50-100 ms),
  but not below ~70 ms + compute (5.8 TFLOP per clip).
* **Everything else** (tokenizer ~50, HiFT ~80, watermark ~14) is each tens of milliseconds and independent of the flow.
  Summing per-stage floors gives ~0.15 s, which would need every stage at its floor at once; each step toward it is a
  separate piece of work (tokenizer on device ~-40 ms, HiFT chunks over several chips ~-30 ms, CFG split ~-80 ms).

### Quality levers that change the output (not enabled by default)

`CB_STEPS=n` Euler steps (default 3 since the 2026-12-10 listening tests; the original model uses 10) and `CB_PROMPT_S=s` seconds of reference prompt (default 10) scale the flow cost
(sequence length and step count). Measured totals for 10 s of speech: 6 steps 0.38 s; 4 steps 0.32 s; 5 s prompt 0.44 s;
6 steps + 5 s prompt 0.33 s; 4 steps + 3 s prompt 0.27 s. Their effect on voice similarity has not been evaluated.

## What is ported

* `tt/estimator.py` - `ConditionalDecoder`: 14 causal ResNet blocks (kernel-3 conv as one matmul over time-shifted,
  channel-concatenated taps; LayerNorm; Mish) and 56 pre-norm transformer blocks (fused QKV, SDPA with a bf8 key-padding
  mask, exact GELU). Time-embedding projections are computed once per step on the host.
* `tt/encoder.py` - `UpsampleConformerEncoder` + `encoder_proj`. The relative-position attention term is computed
  without ESPnet's `rel_shift`: `pe(i-j)` splits by the angle-subtraction identities into functions of `i` and `j`, so
  `BD = [A|B] @ [cos; sin]^T` is a plain matmul.
* `tt/flow.py` - `CausalMaskedDiffWithXvec.inference`: encoder and all 10 Euler steps (CFG batch of 2, fp32 state)
  are captured as **one trace per length bucket** (multiples of 128 tokens, so a handful of shapes cover 1-30 s of
  speech). A request uploads token embeddings, speaker/prompt conditioning and noise, replays the trace, reads the mel.
* `tt/hift.py` - HiFT decoder on device (`ttnn.conv1d` with dilation, polyphase transposed convs, fp32 Snake, on-device
  row masks for padded length buckets); F0, harmonic source, STFT and iSTFT stay on the host.
* `tt/vc.py` - `TtChatterboxVC`: wraps `chatterbox.vc.ChatterboxVC` (loaded on CPU) and swaps in the device flow.
* `server.py` - FastAPI server following the tt-media-server conventions: `POST /v1/audio/voice-conversion` (multipart
  `file` + `reference`, answers `audio/wav`), `Authorization: Bearer $API_KEY`, `GET /health` (503 until warm), `/tt-liveness`,
  405 "Model is not ready" for early requests, OpenAPI under `ENVIRONMENT=development`; reference-voice cache keyed by
  content hash. `deploy/serve.sh` runs it as a restart-always container, `deploy/tunnel.sh` puts a Cloudflare quick tunnel
  in front of it and writes the URL to `tunnel/url`.

## Accuracy

Per-step estimator PCC against torch is 0.9995+; mel PCC of the whole flow stage is 0.9999 (same tokens, voice and
noise). ASR word error rate of converted speech against the input transcript over six clips x two seeds is the same
as the CPU model's (both make the same brand-name slips).

## Run

Needs `chatterbox-tts==0.1.7` (installed `--no-deps`, plus `conformer`, `diffusers==0.29`, `omegaconf`, `pyloudnorm`,
`resemble-perth`, `s3tokenizer`, `transformers==4.49`, `setuptools<81`) next to a working tt-metal.

```bash
# one conversion, timings per stage
python -m models.demos.audio.chatterbox_vc.tests.demo speech.wav reference.wav out.wav
# service on :8090
python -m models.demos.audio.chatterbox_vc.server
# tests (need a device and /work/est_io.pt etc. captured by tests/capture_reference.py)
python -m models.demos.audio.chatterbox_vc.tests.test_estimator_pcc est_io.pt
python -m models.demos.audio.chatterbox_vc.tests.test_encoder_pcc ref_out.pt
python -m models.demos.audio.chatterbox_vc.tests.test_flow_e2e ref_out.pt
```

`CB_MM_FID=HiFi4` selects HiFi4 matmuls (default HiFi2; PCC is the same to 4 digits).

* Speech to text: `POST /v1/audio/transcriptions` (multipart `file`, optional `language`, `word_timestamps`) answers
  `{text, language, duration, segments[, words]}`. It runs faster-whisper `small.en` (int8) on the host CPU
  (`CB_ASR_MODEL`, `CB_ASR_THREADS`; `CB_ASR_MODEL=off` removes the route), about 0.9 s for 10 s of audio, one request
  at a time. Install once: `uv pip install --target /work/asr_extra faster-whisper`, then delete `numpy`, `torch`,
  `huggingface_hub` and `tokenizers` from it (the image's versions are used); `serve.sh` puts it last on `PYTHONPATH`.