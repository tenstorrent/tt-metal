# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Chatterbox voice conversion (speech + reference voice -> speech in that voice) with the heavy stages on device."""

import concurrent.futures
import contextlib
import os
import threading
import time

import librosa
import torch

from models.demos.audio.chatterbox_vc.tt.flow import NeedsWarmup, TtFlow
from models.demos.audio.chatterbox_vc.tt.hift import TtHiFTVocoder


HIFT_HOP = 480  # output samples per mel frame
HIFT_CHUNK = 250  # frames per chunk when a clip is long (HiFT's cost grows faster than linearly with length)
HIFT_MARGIN = 25  # context frames each side: well beyond HiFT's receptive field, output matches the full decode to >100 dB
HIFT_CHUNK_ABOVE = 600  # frames (12 s); shorter clips are decoded in one go


class TtChatterboxVC:
    """Wraps a `chatterbox.vc.ChatterboxVC` (loaded on CPU); swaps its S3Gen flow stage for the ttnn one."""

    def __init__(self, device, vc):
        self.device = device
        self.vc = vc
        self.flow = TtFlow(device, vc.s3gen, n_timesteps=int(os.environ.get("CB_STEPS", "10")))
        if os.environ.get("CB_PROMPT_S"):  # shorter reference prompt (changes the output slightly; default is 10 s)
            vc.DEC_COND_LEN = int(float(os.environ["CB_PROMPT_S"]) * 24000)
        self.vocoder = None if os.environ.get("CB_HIFT_CPU") else TtHiFTVocoder(device, vc.s3gen.mel2wav)
        self.timings = {}
        self._voices = {}
        self.lock = threading.RLock()  # one device conversion stage at a time (flow, vocoder share the trace memory)
        self.flow.lock = self.lock
        if self.vocoder is not None:
            self.vocoder.lock = self.lock
        self._pool = concurrent.futures.ThreadPoolExecutor(4)
        self._hift_threads = max(1, len(os.sched_getaffinity(0)) // 4)
        self._threads = torch.get_num_threads()

    def warmup(self, tokens, frames):
        """Allocate and compile every bucket first, then capture all traces (nothing new may be allocated after)."""
        from models.demos.audio.chatterbox_vc.tt.flow import bucket  # noqa: PLC0415
        from models.demos.audio.chatterbox_vc.tt.hift import FRAME_BUCKET  # noqa: PLC0415

        fb = sorted({bucket(n, self.flow.bucket_step) for n in tokens})
        vb = sorted({-(-m // FRAME_BUCKET) * FRAME_BUCKET for m in frames}) if self.vocoder else []
        for b in fb:
            self.flow.prepare(b)
        for b in vb:
            self.vocoder.prepare(b)
        for b in fb:
            self.flow.capture(b)
        for b in vb:
            self.vocoder.capture(b)

    @torch.inference_mode()
    def voice(self, ref_wav_path, cache=True):
        """Reference conditioning (prompt tokens/mel, speaker embedding) for a voice; cached by path unless told not to."""
        from chatterbox.models.s3gen import S3GEN_SR  # noqa: PLC0415

        if cache and ref_wav_path in self._voices:
            return self._voices[ref_wav_path]
        wav, _ = librosa.load(ref_wav_path, sr=S3GEN_SR)
        rd = self.vc.s3gen.embed_ref(wav[: self.vc.DEC_COND_LEN], S3GEN_SR, device="cpu")
        if cache:
            self._voices[ref_wav_path] = rd
        return rd

    @torch.inference_mode()
    def hift(self, mel):
        """HiFT vocoder (host). Long clips are decoded as overlapping chunks in parallel, which gives the same audio."""
        s3 = self.vc.s3gen
        if self.vocoder is not None:
            try:
                return self.vocoder(mel.float())
            except NeedsWarmup:
                pass
        h = s3.mel2wav
        frames = mel.shape[2]
        if frames <= HIFT_CHUNK_ABOVE:
            wav, _ = s3.hift_inference(mel.to(s3.dtype), None)
            return wav
        f0 = h.f0_predictor(mel)
        src = h.f0_upsamp(f0[:, None]).transpose(1, 2)
        src, _, _ = h.m_source(src)
        src = src.transpose(1, 2)

        def chunk(start):
            a, b = max(0, start - HIFT_MARGIN), min(frames, start + HIFT_CHUNK + HIFT_MARGIN)
            torch.set_num_threads(self._hift_threads)
            with torch.inference_mode():
                w = h.decode(x=mel[:, :, a:b], s=src[:, :, a * HIFT_HOP : b * HIFT_HOP])
            lo = (start - a) * HIFT_HOP
            return w[:, lo : lo + min(HIFT_CHUNK, frames - start) * HIFT_HOP]

        try:
            return torch.cat(list(self._pool.map(chunk, range(0, frames, HIFT_CHUNK))), dim=1)
        finally:
            torch.set_num_threads(self._threads)  # the workers' setting is process-wide

    @torch.inference_mode()
    def convert(self, speech_path, ref_dict, noise=None):
        from chatterbox.models.s3tokenizer import S3_SR  # noqa: PLC0415

        s3 = self.vc.s3gen
        t0 = time.perf_counter()
        audio, _ = librosa.load(speech_path, sr=S3_SR)
        audio = torch.from_numpy(audio).float()[None]
        t1 = time.perf_counter()
        tok, _ = s3.tokenizer(audio)
        t2 = time.perf_counter()
        try:
            mel = self.flow.inference(tok, ref_dict, noise=noise)
        except NeedsWarmup:  # a length that was not warmed: correct but slow (host) path
            mel = s3.flow_inference(tok, ref_dict=ref_dict, finalize=True)
        t3 = time.perf_counter()
        wav = self.hift(mel.to(s3.dtype))
        wav[:, : len(s3.trim_fade)] *= s3.trim_fade
        t4 = time.perf_counter()
        out = self.vc.watermarker.apply_watermark(wav.squeeze(0).numpy(), sample_rate=self.vc.sr)
        t5 = time.perf_counter()
        self.timings = dict(load=t1 - t0, tokenize=t2 - t1, flow=t3 - t2, hift=t4 - t3, watermark=t5 - t4, total=t5 - t0)
        return torch.from_numpy(out).unsqueeze(0)
