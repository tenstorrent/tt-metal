# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Chatterbox voice conversion (speech + reference voice -> speech in that voice) with the heavy stages on device."""

import time

import librosa
import torch

from models.demos.audio.chatterbox_vc.tt.flow import TtFlow


class TtChatterboxVC:
    """Wraps a `chatterbox.vc.ChatterboxVC` (loaded on CPU); swaps its S3Gen flow stage for the ttnn one."""

    def __init__(self, device, vc):
        self.device = device
        self.vc = vc
        self.flow = TtFlow(device, vc.s3gen)
        self.timings = {}
        self._voices = {}

    def voice(self, ref_wav_path):
        """Reference conditioning for a voice, cached by path (the Podium presenter's voice is reused for every clip)."""
        from chatterbox.models.s3gen import S3GEN_SR  # noqa: PLC0415

        if ref_wav_path not in self._voices:
            wav, _ = librosa.load(ref_wav_path, sr=S3GEN_SR)
            self._voices[ref_wav_path] = self.vc.s3gen.embed_ref(wav[: self.vc.DEC_COND_LEN], S3GEN_SR, device="cpu")
        return self._voices[ref_wav_path]

    @torch.inference_mode()
    def convert(self, speech_path, ref_dict, noise=None):
        from chatterbox.models.s3tokenizer import S3_SR  # noqa: PLC0415

        s3 = self.vc.s3gen
        t = {}
        t0 = time.perf_counter()
        audio, _ = librosa.load(speech_path, sr=S3_SR)
        audio = torch.from_numpy(audio).float()[None]
        t1 = time.perf_counter()
        tok, _ = s3.tokenizer(audio)
        t2 = time.perf_counter()
        mel = self.flow.inference(tok, ref_dict, noise=noise)
        t3 = time.perf_counter()
        wav, _ = s3.hift_inference(mel.to(s3.dtype), None)
        wav[:, : len(s3.trim_fade)] *= s3.trim_fade
        t4 = time.perf_counter()
        out = self.vc.watermarker.apply_watermark(wav.squeeze(0).numpy(), sample_rate=self.vc.sr)
        t5 = time.perf_counter()
        self.timings = dict(load=t1 - t0, tokenize=t2 - t1, flow=t3 - t2, hift=t4 - t3, watermark=t5 - t4, total=t5 - t0)
        return torch.from_numpy(out).unsqueeze(0)
