# Chatterbox voice conversion on Blackhole

[Chatterbox](https://github.com/resemble-ai/chatterbox) VC turns any speech into the voice of a reference clip
(speech -> S3 tokens -> S3Gen flow matching -> mel -> HiFT vocoder -> watermark). On a 64-core CPU a 10 s clip takes
about 4 s. Here the S3Gen **flow stage** (the conformer encoder and the 56-block CFM estimator, which is 95 % of the
CPU time) runs on one Blackhole chip as a single ttnn trace.

| stage | where | 10 s clip |
|---|---|---|
| audio load + S3 tokenizer | host | ~50 ms |
| conformer encoder + 10 CFM Euler steps with classifier-free guidance | device (one trace) | ~310 ms |
| HiFT vocoder | host | ~170 ms |
| watermark | host | ~12 ms |
| **total** | | **~0.55-0.65 s** (CPU reference: 3.7-4.3 s) |

Measured on an ai& Blackhole Galaxy host (one chip used), 10 s of speech, 10 s reference, steady state, through the HTTP
server: 0.62-0.71 s. Other lengths (in-process): 2 s 0.37 s, 5 s 0.43 s, 15 s 0.75-0.85 s, 20 s 1.1 s, 30 s 2.1-2.6 s.
A new reference voice costs one extra ~0.5 s (S3Gen `embed_ref` on the host), cached by content hash afterwards.

### What bounds it now

The device stage is 250-680 ms (2 s to 30 s of speech). The rest is host work, and the HiFT vocoder is the biggest piece:
it is ~0.2-0.3 s for 10 s and grows faster than linearly, so clips over 12 s are decoded as overlapping 250-frame chunks in
parallel (identical audio, SNR > 105 dB vs the full decode). Because HiFT saturates the host CPU, **concurrent requests do
not speed each other up** (3 at once: ~2.2 s each). The next step is HiFT on device: `ttnn.conv1d` handles the dilated
convolutions correctly (PCC 0.99999) at 1.3-2.1 ms per stage-3 conv, which projects to ~0.1 s for 10 s of speech.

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
* `tt/vc.py` - `TtChatterboxVC`: wraps `chatterbox.vc.ChatterboxVC` (loaded on CPU) and swaps in the device flow.
* `server.py` - same HTTP API as `playground/voice/server.py` (`POST /convert`, `GET /ready`), reference-voice cache
  keyed by content hash, device lock around the device stage only.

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
