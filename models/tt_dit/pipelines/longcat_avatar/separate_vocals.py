# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Vocal separation for LongCat-Video-Avatar audio conditioning (host, ONNX Kim_Vocal_2 MDX-Net).

Adapted from LongCat-Video ``longcat_video/audio_process/vocal_separator.py`` (MIT, Meituan). Needs
``audio-separator==0.30.2``, whose torch pin conflicts with the tt-metal environment, so run it from its own:

    python separate_vocals.py <LongCat-Video-Avatar-1.6 dir> <input audio> <output.wav> [--duration SECONDS]
"""

import argparse
import math
import os
import tempfile

import librosa
import numpy as np
import soundfile
import torch
from audio_separator.separator import Separator
from audio_separator.separator.uvr_lib_v5 import spec_utils


def _demix_batched(model, mix: np.ndarray, batch_size: int) -> np.ndarray:
    model.initialize_model_settings()
    chunk_size = model.chunk_size
    gen_size = chunk_size - 2 * model.trim
    pad = gen_size + model.trim - (mix.shape[-1] % gen_size)
    mixture = np.concatenate(
        (np.zeros((2, model.trim), dtype=np.float32), mix, np.zeros((2, pad), dtype=np.float32)), axis=1
    )
    step = int((1 - model.overlap) * chunk_size)
    starts = list(range(0, mixture.shape[-1], step))
    result = np.zeros((1, 2, mixture.shape[-1]), dtype=np.float32)
    divider = np.zeros_like(result)

    for group_start in range(0, len(starts), batch_size):
        parts, meta = [], []
        for start in starts[group_start : group_start + batch_size]:
            end = min(start + chunk_size, mixture.shape[-1])
            size = end - start
            window = np.tile(np.hanning(size)[None, None, :], (1, 2, 1)) if model.overlap else None
            part = mixture[:, start:end]
            if size != chunk_size:
                part = np.pad(part, ((0, 0), (0, chunk_size - size)))
            parts.append(part)
            meta.append((start, end, size, window))

        with torch.no_grad():
            out = model.run_model(torch.from_numpy(np.stack(parts)).to(model.torch_device, dtype=torch.float32))

        for i, (start, end, size, window) in enumerate(meta):
            chunk = out[i : i + 1, ..., :size]
            if window is not None:
                chunk *= window
                divider[..., start:end] += window
            else:
                divider[..., start:end] += 1
            result[..., start:end] += chunk

    source = (result / divider)[0, :, model.trim : -model.trim][:, : mix.shape[-1]]
    return source * model.compensate


def separate_vocals(
    checkpoint_dir: str, source_path: str, sample_rate: int = 16000, duration: float | None = None, batch_size: int = 2
) -> np.ndarray:
    model_path = os.path.join(checkpoint_dir, "vocal_separator", "Kim_Vocal_2.onnx")
    with tempfile.TemporaryDirectory() as tmp:
        separator = Separator(output_dir=tmp, output_single_stem="vocals", model_file_dir=os.path.dirname(model_path))
        separator.load_model(os.path.basename(model_path))
        model = separator.model_instance

        threshold = model.normalization_threshold
        mix = spec_utils.normalize(wave=model.prepare_mix(source_path), max_peak=threshold, min_peak=-threshold)
        if duration is not None:
            model.initialize_model_settings()
            target = min(math.ceil(duration * model.sample_rate), mix.shape[-1])
            mix = mix[..., : min(target + model.chunk_size, mix.shape[-1])]

        source = spec_utils.normalize(
            wave=_demix_batched(model, mix, batch_size), max_peak=threshold, min_peak=-threshold
        )
    mono = librosa.to_mono(source)
    if model.sample_rate != sample_rate:
        mono = librosa.resample(mono, orig_sr=model.sample_rate, target_sr=sample_rate)
    if duration is not None:
        mono = mono[: math.ceil(target * sample_rate / model.sample_rate)]
    return mono.astype(np.float32, copy=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir")
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()
    soundfile.write(args.output, separate_vocals(args.checkpoint_dir, args.source, duration=args.duration), 16000)
