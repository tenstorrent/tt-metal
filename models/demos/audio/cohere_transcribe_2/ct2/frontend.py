# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host side of the pipeline: audio loading, long-audio chunking, the log-mel front end, the decoder prompt, the
tokenizer and the joining of chunk texts. Each piece reproduces the reference (transformers cohere_asr
CohereAsrFeatureExtractor and CohereAsrV2Processor at transformers revision 581cb55) step by step.
No weights are involved here."""
import io
import json
import os

import numpy as np
import torch

EPSILON = 1e-5
LOG_ZERO_GUARD_VALUE = 2 ** -24
NO_SPACE_LANGS = ("ja", "zh")  # processing_cohere_asr_v2._NO_SPACE_LANGS


def _hz_to_mel_slaney(f):
    f = np.asarray(f, dtype=np.float64)
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, 27.0 / np.log(6.4)
    mels = 3.0 * f / 200.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) * logstep, mels)


def _mel_to_hz_slaney(m):
    m = np.asarray(m, dtype=np.float64)
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, np.log(6.4) / 27.0
    freq = 200.0 * m / 3.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), freq)


def mel_filter_bank_slaney(num_frequency_bins, num_mel_filters, min_frequency, max_frequency, sampling_rate):
    """transformers.audio_utils.mel_filter_bank(norm="slaney", mel_scale="slaney", dtype=np.float32) as at 581cb55:
    triangles in float64, cast to float32, then the slaney normalisation in place: [num_frequency_bins, num_mel_filters]."""
    mel_min, mel_max = _hz_to_mel_slaney(min_frequency), _hz_to_mel_slaney(max_frequency)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hz_slaney(mel_freqs)
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes)).astype(np.float32, copy=False)
    enorm = 2.0 / (filter_freqs[2: num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    fb *= np.expand_dims(enorm, 0)
    return fb


class FrontEnd:
    """Feature extraction and text handling, configured from processor_config.json and the tokenizer files."""

    def __init__(self, model_dir):
        pc = json.load(open(os.path.join(model_dir, "processor_config.json")))
        fe = pc["feature_extractor"]
        self.sr = fe["sampling_rate"]
        self.n_fft, self.win, self.hop = fe["n_fft"], fe["win_length"], fe["hop_length"]
        self.preemph, self.dither = fe["preemphasis"], fe["dither"]
        self.n_mels = fe["feature_size"]
        self.max_clip_s, self.overlap_s = fe["max_audio_clip_s"], fe["overlap_chunk_second"]
        self.min_energy_window = fe.get("min_energy_window_samples", 1600)
        self.mel_filters = torch.from_numpy(np.ascontiguousarray(
            mel_filter_bank_slaney(self.n_fft // 2 + 1, self.n_mels, 0.0, self.sr / 2, self.sr).T))
        self.prompt_template = pc["prompt_template"]
        slots = pc.get("prompt_slots", {})
        self.languages = slots.get("language", {}).get("values", [])
        self.auto_lang = slots.get("language", {}).get("auto", "unklang")
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

    # ---------------------------------------------------------------- audio
    def load_audio(self, src):
        """Path or bytes of an audio file -> float32 mono at self.sr (host: loading and resampling)."""
        import soundfile as sf
        data, sr = sf.read(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src, dtype="float32",
                           always_2d=True)
        wav = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        if sr != self.sr:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=self.sr)
        return np.ascontiguousarray(wav, dtype=np.float32)

    def split_chunks(self, wav):
        """Long audio -> list of chunks (the reference's energy-based split); <= max_clip_s - overlap_s: one chunk."""
        w = torch.as_tensor(wav, dtype=torch.float32)
        if w.shape[0] / self.sr <= max(0.0, self.max_clip_s - self.overlap_s):
            return [w]
        chunk = max(1, int(round(self.max_clip_s * self.sr)))
        ctx = max(1, int(round(self.overlap_s * self.sr)))
        total, idx, meta = w.shape[0], 0, []
        if total <= chunk:
            return [w]
        while idx < total:
            if idx + chunk >= total:
                meta.append((idx, total))
                break
            s0, s1 = max(idx, idx + chunk - ctx), min(idx + chunk, total)
            split = idx + chunk if s1 <= s0 else self._quietest(w, s0, s1)
            split = max(idx + 1, min(split, total))
            meta.append((idx, split))
            idx = split
        return [w[a:b] for a, b in meta if b > a]

    def _quietest(self, w, start, end):
        seg = w[start:end]
        n = self.min_energy_window
        if seg.shape[0] <= n:
            return (start + end) // 2
        best, at = float("inf"), start
        for i in range(0, seg.shape[0] - n, n):
            win = seg[i:i + n]
            e = torch.sqrt(torch.mean(win * win)).item()
            if e < best:
                best, at = e, start + i
        return at

    # ---------------------------------------------------------------- features
    def features(self, wav):
        """One chunk (1-D float32) -> (log-mel [T, n_mels] float32 of the valid frames only, n_valid).
        Same arithmetic as the reference for batch 1; the reference's trailing masked frame is dropped."""
        x = torch.as_tensor(wav, dtype=torch.float32).clone()[None]
        n = x.shape[1]
        if self.dither > 0 and n > 0:
            g = torch.Generator(device="cpu")
            g.manual_seed(n)
            x[0, :n] += self.dither * torch.randn(n, dtype=x.dtype, generator=g)
        if self.preemph is not None:
            x = torch.cat([x[:, :1], x[:, 1:] - self.preemph * x[:, :-1]], dim=1)
        window = torch.hann_window(self.win, periodic=False)
        st = torch.stft(x, self.n_fft, hop_length=self.hop, win_length=self.win, window=window,
                        return_complex=True, pad_mode="constant")
        mag = torch.view_as_real(st)
        mag = torch.sqrt(mag.pow(2).sum(-1)).pow(2)
        mel = torch.log(self.mel_filters @ mag + LOG_ZERO_GUARD_VALUE).permute(0, 2, 1)  # [1, T, n_mels]
        nv = (n + self.n_fft // 2 * 2 - self.n_fft) // self.hop
        mask = (torch.arange(mel.shape[1])[None, :] < nv).unsqueeze(-1)
        mm = mel * mask
        mean = mm.sum(dim=1) / nv
        mean = mean.unsqueeze(1)
        var = ((mm - mean) ** 2 * mask).sum(dim=1) / (nv - 1)
        std = torch.sqrt(var).unsqueeze(1)
        mel = (mel - mean) / (std + EPSILON)
        mel = mel * mask
        return mel[0, :nv].contiguous(), nv

    # ---------------------------------------------------------------- text
    def prompt_ids(self, language=None, mode="verbatim"):
        if language is not None and language not in self.languages:
            raise ValueError(f"unsupported language {language!r}; supported: {', '.join(self.languages)} or None")
        if mode not in ("verbatim", "clean"):
            raise ValueError(f"unsupported transcript mode {mode!r}")
        toks = [t.replace("{transcript_mode}", mode).replace("{language}", language or self.auto_lang)
                for t in self.prompt_template]
        ids = [self.tok.token_to_id(t) for t in toks]
        if any(i is None for i in ids):
            raise ValueError(f"prompt token not in the vocabulary: {toks}")
        return ids

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=True).strip()

    def join(self, texts, language):
        """Chunk texts of one audio -> one text (the processor's _reassemble_chunk_texts + language rule)."""
        if len(texts) == 1:
            return texts[0]
        parts = [t for t in texts if t and t.strip()]
        if not parts:
            return ""
        parts = [parts[0].rstrip()] + [t.strip() for t in parts[1:]]
        if language in NO_SPACE_LANGS:
            return "".join(parts)
        if language is None:
            joined = "".join(parts)
            if _mostly_cjk(joined):
                return joined
        return " ".join(parts)


def _mostly_cjk(text):
    import unicodedata

    def cj(ch):
        c = ord(ch)
        return (0x4E00 <= c <= 0x9FFF or 0x3400 <= c <= 0x4DBF or 0x20000 <= c <= 0x2A6DF or 0x2A700 <= c <= 0x2B73F
                or 0x2B740 <= c <= 0x2B81F or 0x2B820 <= c <= 0x2CEAF or 0xF900 <= c <= 0xFAFF
                or 0x2F800 <= c <= 0x2FA1F or 0x3040 <= c <= 0x30FF or 0x31F0 <= c <= 0x31FF or 0xFF66 <= c <= 0xFF9F)
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    return 2 * sum(cj(ch) for ch in letters) > len(letters)
