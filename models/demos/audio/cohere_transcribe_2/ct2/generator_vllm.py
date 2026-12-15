# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Cohere Transcribe 2 (cohere_asr_v2, Nano) model class for the Tenstorrent vLLM stack.

Batched FastConformer encoder (sub-batches of 10 chunks in three length buckets, bfp8 weights, bf16
activations, fused conv2d/SDPA/RoPE) and traced batched Transformer decoder (up to max_num_seqs <= 1210
concurrent chunks, paged self & cross KV caches indexed by zero-copy physical slot table, on-device argmax).
"""
import ctypes
import functools
import io
import os
import tempfile
import threading
import warnings
from dataclasses import dataclass, field

try:
    _libc = ctypes.CDLL("libc.so.6")
    _libc.mallopt(-8, 1)                  # M_ARENA_MAX = 1
    _libc.mallopt(-4, 0)                  # M_MMAP_MAX = 0
    _libc.mallopt(-1, -1)                 # M_TRIM_THRESHOLD = -1
    _libc.mallopt(-3, 128 * 1024 * 1024)  # M_MMAP_THRESHOLD = 128 MiB
except Exception:
    pass


class _MemViewIO(io.RawIOBase):
    """Zero-copy readable/seekable stream over a memoryview slice for soundfile."""

    def __init__(self, mv):
        self._mv = mv
        self._pos = 0
        self._len = len(mv)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            new = offset
        elif whence == io.SEEK_CUR:
            new = self._pos + offset
        elif whence == io.SEEK_END:
            new = self._len + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        self._pos = max(0, new)
        return self._pos

    def readinto(self, b):
        n = min(len(b), self._len - self._pos)
        if n <= 0:
            return 0
        b[:n] = self._mv[self._pos : self._pos + n]
        self._pos += n
        return n

    def read(self, size=-1):
        end = self._len if (size is None or size < 0) else min(self._len, self._pos + size)
        out = self._mv[self._pos : end].tobytes()
        self._pos = end
        return out

import numpy as np
import torch
from transformers import PretrainedConfig

from vllm.config.speech_to_text import SpeechToTextConfig
from vllm.model_executor.models.interfaces import SupportsTranscription

MODEL_TYPE = "cohere_asr_v2"
AUDIO_KEY = "ct2_audio"
MEL_SHM_KEY = "ct2_mel_shm"
MEL_OFF_KEY = "ct2_mel_off"
MEL_LEN_KEY = "ct2_mel_len"
MEL_TENSOR_KEY = "ct2_mel"


class CohereAsrV2VllmConfig(PretrainedConfig):
    """The checkpoint's config.json as vLLM needs to see it: a decoder-only model with the decoder's sizes at the
    top level. The encoder and decoder dictionaries stay as they are (ct2/config.py reads the file itself)."""

    model_type = MODEL_TYPE

    def __init__(self, encoder_config=None, decoder_config=None, **kwargs):
        dec = dict(decoder_config or {})
        self.encoder_config = dict(encoder_config or {})
        self.decoder_config = dec
        kwargs["is_encoder_decoder"] = False
        kwargs.setdefault("tie_word_embeddings", True)
        super().__init__(**kwargs)
        self.hidden_size = dec.get("hidden_size", 1024)
        self.num_hidden_layers = dec.get("num_hidden_layers", 4)
        self.num_attention_heads = dec.get("num_attention_heads", 8)
        self.num_key_value_heads = dec.get("num_key_value_heads", self.num_attention_heads)
        self.head_dim = dec.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.intermediate_size = dec.get("intermediate_size", 4 * self.hidden_size)
        self.max_position_embeddings = dec.get("max_position_embeddings", 4096)
        self.rms_norm_eps = dec.get("rms_norm_eps", 1e-6)
        if getattr(self, "vocab_size", None) is None:
            self.vocab_size = dec.get("vocab_size")


def register_hf_config():
    """transformers 5.16 has no cohere_asr_v2: register the config above for it (every process that reads the
    checkpoint's config.json: API server, Omni orchestrator, stage engine)."""
    from transformers import AutoConfig

    AutoConfig.register(MODEL_TYPE, CohereAsrV2VllmConfig, exist_ok=True)


@dataclass
class HostChunk:
    prompt_token_ids: list
    stage_inputs: dict
    max_tokens: int


@dataclass
class HostJob:
    """What host_frontend_prepare made of one upload."""
    duration_s: float
    language: str | None
    prompt_ids: list
    chunks: list = field(default_factory=list)
    shm_path: str | None = None
    extra_shm_paths: list = field(default_factory=list)


_LANGUAGES = {
    "ar": "Arabic", "de": "German", "el": "Greek", "en": "English", "es": "Spanish", "fr": "French",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese",
    "vi": "Vietnamese", "zh": "Chinese",
}


@functools.lru_cache(maxsize=4)
def _frontend(model_dir):
    from ct2.frontend import FrontEnd

    return FrontEnd(model_dir)


_RANDN_CACHE: dict[int, torch.Tensor] = {}
_DITHER_CACHE: dict[tuple, torch.Tensor] = {}
_RANDN_LOCK = threading.Lock()
_HANN_CACHE: dict[tuple, torch.Tensor] = {}
_HANN_LOCK = threading.Lock()
_FB_CSR_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_FB_CSR_LOCK = threading.Lock()
_FB_BANDED_CACHE: dict[int, tuple[torch.Tensor, tuple | None]] = {}
_FB_BANDED_LOCK = threading.Lock()
_AVX_LOGMEL_FN = None
_AVX_LOGMEL_PROBED = False
_AVX_LOGMEL_LOCK = threading.Lock()


def _get_avx_logmel_fn():
    global _AVX_LOGMEL_FN, _AVX_LOGMEL_PROBED
    if _AVX_LOGMEL_PROBED:
        return _AVX_LOGMEL_FN
    with _AVX_LOGMEL_LOCK:
        if _AVX_LOGMEL_PROBED:
            return _AVX_LOGMEL_FN
        fn = None
        try:
            # This file is models/demos/audio/cohere_transcribe_2/ct2/generator_vllm.py of the tt-metal tree.
            tt_home = os.environ.get("TT_METAL_HOME") or os.path.abspath(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), *([os.pardir] * 5)))
            cands = [
                os.path.join(tt_home, "build_Release", "lib", "libtt_stl.so"),
                "libtt_stl.so",
            ]
            for p in cands:
                try:
                    lib = ctypes.CDLL(p)
                    cand_fn = getattr(lib, "ct2_stft512_logmel_avx512", None)
                    if cand_fn is not None:
                        cand_fn.argtypes = [
                            ctypes.c_void_p, ctypes.c_int64,
                            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                            ctypes.c_float, ctypes.c_void_p,
                            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                        ]
                        cand_fn.restype = None
                        fn = cand_fn
                        break
                except OSError:
                    continue
        except Exception:
            fn = None
        _AVX_LOGMEL_FN = fn
        _AVX_LOGMEL_PROBED = True
        return fn


def _get_fb_csr(fe):
    fb = fe.mel_filters
    key = id(fb)
    entry = _FB_CSR_CACHE.get(key)
    if entry is not None and entry[0] is fb:
        return entry[1]
    with _FB_CSR_LOCK:
        entry = _FB_CSR_CACHE.get(key)
        if entry is not None and entry[0] is fb:
            return entry[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            csr = fb.to_sparse_csr()
        _FB_CSR_CACHE[key] = (fb, csr)
        return csr


def _get_fb_banded(fe):
    fb = fe.mel_filters
    key = id(fb)
    entry = _FB_BANDED_CACHE.get(key)
    if entry is not None and entry[0] is fb:
        return entry[1]
    with _FB_BANDED_LOCK:
        entry = _FB_BANDED_CACHE.get(key)
        if entry is not None and entry[0] is fb:
            return entry[1]
        banded = None
        if fb.ndim == 2 and fb.shape[0] <= 128 and fb.shape[1] == 257 and fb.dtype is torch.float32:
            k0, k1, woff, wlist = [], [], [], []
            off = 0
            ok = True
            for m in range(fb.shape[0]):
                nz = torch.where(fb[m] != 0)[0]
                if len(nz) == 0:
                    k0.append(0); k1.append(0); woff.append(off)
                else:
                    s, e = int(nz[0]), int(nz[-1]) + 1
                    if e - s != len(nz):
                        ok = False
                        break
                    k0.append(s); k1.append(e); woff.append(off)
                    wlist.extend(fb[m, s:e].tolist())
                    off += e - s
            if ok:
                banded = (
                    np.ascontiguousarray(k0, dtype=np.int32),
                    np.ascontiguousarray(k1, dtype=np.int32),
                    np.ascontiguousarray(woff, dtype=np.int32),
                    np.ascontiguousarray(wlist, dtype=np.float32),
                    int(fb.shape[0]),
                )
        _FB_BANDED_CACHE[key] = (fb, banded)
        return banded


_W_FULL_CACHE: dict[tuple, torch.Tensor] = {}
_W_FULL_LOCK = threading.Lock()


class _FastFrontendOps(torch.overrides.TorchFunctionMode):
    """PyTorch op accelerations for FrontEnd.features() without modifying ct2/frontend.py:
    - Fused AVX-512 16-frame radix-4 512-pt RFFT + power + banded mel filterbank + log (in libtt_stl.so),
      writing contiguous [1, T, n_mels] so downstream norm & slice are zero-copy/contiguous (~3.2x faster).
    - Fallback: Sparse CSR `mel_filters @ mag` + unfolded `torch.fft.rfft` + in-place `add_`/`log_`.
    - Thread-safe caches for deterministic `hann_window` and length-seeded `dither * randn(n, generator=g)`.
    """

    __slots__ = (
        "_fb_ref", "_fb_csr", "_fb_banded", "_avx_fn",
        "_mag_sq", "_mag_sqrt", "_fresh_mel",
        "_stft_sentinel", "_stft_args", "_log_guard",
        "_last_randn_n", "_last_randn_v",
    )

    def __init__(self, fb_ref: torch.Tensor, fb_csr: torch.Tensor, fb_banded=None, avx_fn=None):
        self._fb_ref = fb_ref
        self._fb_csr = fb_csr
        self._fb_banded = fb_banded
        self._avx_fn = avx_fn
        self._mag_sq = None
        self._mag_sqrt = None
        self._fresh_mel = None
        self._stft_sentinel = None
        self._stft_args = None
        self._log_guard = 0.0
        self._last_randn_n = 0
        self._last_randn_v = None

    def _get_w_full(self, window, n_fft, win_len):
        wkey = (id(window), n_fft, win_len)
        w_full = _W_FULL_CACHE.get(wkey)
        if w_full is None:
            if win_len < n_fft:
                left = (n_fft - win_len) // 2
                wf = torch.zeros(n_fft, dtype=window.dtype)
                wf[left : left + win_len] = window
            else:
                wf = window.contiguous()
            with _W_FULL_LOCK:
                w_full = _W_FULL_CACHE.setdefault(wkey, wf)
        return w_full

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        sent = self._stft_sentinel
        if sent is not None:
            if func is torch.view_as_real and len(args) == 1 and args[0] is sent:
                return sent
            if func is torch.Tensor.pow and len(args) == 2 and args[0] is sent and args[1] == 2 and not kwargs:
                return sent
            if func is torch.Tensor.sum and len(args) == 2 and args[0] is sent and args[1] == -1 and not kwargs:
                return sent
            if func is torch.sqrt and len(args) == 1 and args[0] is sent and not kwargs:
                return sent
            if (
                (func is torch.Tensor.matmul or func is torch.matmul or func is torch.Tensor.__matmul__)
                and len(args) == 2 and args[0] is self._fb_ref and args[1] is sent and not kwargs
            ):
                return sent
            if func is torch.Tensor.add and len(args) == 2 and args[0] is sent and not kwargs:
                self._log_guard = float(args[1])
                return sent
            if func is torch.log and len(args) == 1 and args[0] is sent and not kwargs:
                x, hop, win_len, window = self._stft_args
                self._stft_sentinel = None
                self._stft_args = None
                w_full = self._get_w_full(window, 512, win_len)
                left = (512 - win_len) // 2
                right = left + win_len
                x0 = x[0].contiguous()
                n_wav = int(x0.shape[0])
                T = n_wav // hop + 1
                k0, k1, woff, w_arr, n_mels = self._fb_banded
                mel_out = torch.empty((1, T, n_mels), dtype=torch.float32)
                self._avx_fn(
                    x0.data_ptr(), n_wav,
                    w_full.data_ptr(), left, right,
                    k0.ctypes.data, k1.ctypes.data, woff.ctypes.data, w_arr.ctypes.data,
                    self._log_guard, mel_out.data_ptr(),
                    T, hop, n_mels,
                )
                return mel_out.transpose(1, 2)
        if func is torch.Tensor.matmul or func is torch.matmul or func is torch.Tensor.__matmul__:
            if len(args) == 2 and args[0] is self._fb_ref and not kwargs:
                b = args[1]
                if b.ndim == 3 and b.shape[0] == 1:
                    out = torch.sparse.mm(self._fb_csr, b[0]).unsqueeze(0)
                    self._fresh_mel = out
                    return out
        elif func is torch.stft and len(args) >= 2:
            x, n_fft = args[0], args[1]
            hop = kwargs.get("hop_length")
            win_len = kwargs.get("win_length", n_fft)
            window = kwargs.get("window")
            if (
                window is not None
                and kwargs.get("return_complex")
                and kwargs.get("pad_mode") == "constant"
                and kwargs.get("center", True)
            ):
                if (
                    self._avx_fn is not None
                    and self._fb_banded is not None
                    and n_fft == 512
                    and hop
                    and x.ndim == 2
                    and x.shape[0] == 1
                    and x.dtype is torch.float32
                    and window.dtype is torch.float32
                ):
                    sentinel = torch.empty(0)
                    self._stft_sentinel = sentinel
                    self._stft_args = (x, int(hop), int(win_len), window)
                    self._log_guard = 0.0
                    return sentinel
                w_full = self._get_w_full(window, n_fft, win_len)
                pad = n_fft // 2
                frames = torch.nn.functional.pad(x, (pad, pad)).unfold(-1, n_fft, hop)
                return torch.fft.rfft(frames * w_full, dim=-1).transpose(1, 2)
        elif func is torch.Tensor.pow and len(args) == 2 and args[1] == 2 and not kwargs:
            t = args[0]
            if t is self._mag_sqrt:
                self._mag_sqrt = None
                return t
            return torch.mul(t, t)
        elif func is torch.Tensor.sum and len(args) == 2 and args[1] == -1 and not kwargs:
            t = args[0]
            if t.ndim == 4 and t.shape[-1] == 2:
                out = torch.add(t[..., 0], t[..., 1])
                self._mag_sq = out
                return out
        elif func is torch.sqrt and len(args) == 1 and not kwargs:
            t = args[0]
            if t is self._mag_sq:
                self._mag_sq = None
                self._mag_sqrt = t
                return t
        elif func is torch.Tensor.add and len(args) == 2 and not kwargs:
            if args[0] is self._fresh_mel:
                return args[0].add_(args[1])
        elif func is torch.log and len(args) == 1 and not kwargs:
            if args[0] is self._fresh_mel:
                self._fresh_mel = None
                return args[0].log_()
        elif (func is torch.Tensor.mul or func is torch.mul or func is torch.Tensor.__rmul__) and len(args) == 2 and not kwargs:
            rv = self._last_randn_v
            if rv is not None:
                if args[0] is rv and isinstance(args[1], float):
                    dkey = (self._last_randn_n, args[1])
                    self._last_randn_v = None
                    dv = _DITHER_CACHE.get(dkey)
                    if dv is None:
                        dv = func(*args, **kwargs)
                        if len(_DITHER_CACHE) < 256:
                            with _RANDN_LOCK:
                                _DITHER_CACHE.setdefault(dkey, dv)
                    return dv
                if args[1] is rv and isinstance(args[0], float):
                    dkey = (self._last_randn_n, args[0])
                    self._last_randn_v = None
                    dv = _DITHER_CACHE.get(dkey)
                    if dv is None:
                        dv = func(*args, **kwargs)
                        if len(_DITHER_CACHE) < 256:
                            with _RANDN_LOCK:
                                _DITHER_CACHE.setdefault(dkey, dv)
                    return dv
        elif func is torch.randn and len(args) == 1 and isinstance(args[0], int):
            g = kwargs.get("generator")
            if g is not None and kwargs.get("dtype") is torch.float32 and len(kwargs) == 2:
                n = args[0]
                if g.initial_seed() == n:
                    v = _RANDN_CACHE.get(n)
                    if v is None:
                        v = func(*args, **kwargs)
                        if len(_RANDN_CACHE) < 256:
                            with _RANDN_LOCK:
                                _RANDN_CACHE.setdefault(n, v)
                    self._last_randn_n = n
                    self._last_randn_v = v
                    return v
        elif func is torch.hann_window and len(args) == 1 and isinstance(args[0], int):
            key = (args[0], kwargs.get("periodic", True), kwargs.get("dtype"))
            v = _HANN_CACHE.get(key)
            if v is None:
                v = func(*args, **kwargs)
                with _HANN_LOCK:
                    _HANN_CACHE.setdefault(key, v)
            return v
        return func(*args, **kwargs)


@functools.lru_cache(maxsize=4)
def _max_length(model_dir):
    from ct2.config import ModelCfg

    return ModelCfg.load(model_dir).max_length


def _cleanup_shm(path):
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass


class CohereAsrV2ForConditionalGeneration(SupportsTranscription):
    supported_languages = _LANGUAGES
    supports_transcription_only = True
    no_space_languages = {"ja", "zh"}
    has_host_frontend = True
    decode_steps_per_iter = 20

    model_capabilities = {
        "supports_prefix_caching": False,
        "supports_stage_inputs": True,
        "supports_sample_on_device": True,
    }

    # ------------------------------------------------------------ serving side (API server process)
    @classmethod
    def validate_language(cls, language):
        if language is None or language in cls.supported_languages:
            return language
        raise ValueError(f"Unsupported language: {language!r}. Must be one of {list(cls.supported_languages)} "
                         f"or none (the model then detects it).")

    @classmethod
    def get_speech_to_text_config(cls, model_config, task_type):
        fe = _frontend(model_config.model)
        return SpeechToTextConfig(sample_rate=fe.sr, max_audio_clip_s=int(fe.max_clip_s),
                                  overlap_chunk_second=int(fe.overlap_s),
                                  min_energy_split_window_size=int(fe.min_energy_window))

    @classmethod
    def get_generation_prompt(cls, stt_params):
        raise NotImplementedError(
            "cohere_asr_v2 on TT is served through its host front end (has_host_frontend): the transcription "
            "route calls host_frontend_prepare, not get_generation_prompt")

    @classmethod
    def host_frontend_prepare(
        cls,
        model_config,
        audio_bytes,
        language,
        transcript_mode="verbatim",
        early_submit_cb=None,
        early_batch_size=10,
    ):
        """Load audio, chunk, and compute log-mel features in the API server's worker pool, passing
        bf16 mel tensors to the stage engine via /dev/shm files. When ``early_submit_cb`` is given
        and the recording has more than ``early_batch_size`` chunks, flushes the first batch early
        so the device begins encoding immediately while remaining chunks finish preprocessing."""
        model_dir = model_config.model
        fe = _frontend(model_dir)
        language = cls.validate_language(language)
        prompt = fe.prompt_ids(language, transcript_mode)
        try:
            mv_fn = getattr(audio_bytes, "memoryview", None)
            if callable(mv_fn):
                src = _MemViewIO(mv_fn())
            elif isinstance(audio_bytes, memoryview):
                src = _MemViewIO(audio_bytes)
            elif isinstance(audio_bytes, (bytes, bytearray)):
                src = audio_bytes
            else:
                src = bytes(audio_bytes)
            wav = fe.load_audio(src)
        except Exception as err:
            raise ValueError(f"Invalid or unsupported audio file: {err}") from err
        finally:
            rel_fn = getattr(audio_bytes, "release", None)
            if callable(rel_fn):
                rel_fn()
        if wav.size == 0:
            raise ValueError("The audio file must contain audio samples.")
        max_tokens = _max_length(model_dir) - len(prompt)
        raw_chunks = fe.split_chunks(wav)

        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
        prompt_list = list(prompt)

        fb_ref = fe.mel_filters
        fb_csr = _get_fb_csr(fe)
        fb_banded = _get_fb_banded(fe)
        avx_fn = _get_avx_logmel_fn()

        def _stream_chunks_to_shm(chunk_slice, prefix):
            path = None
            built = []
            try:
                with tempfile.NamedTemporaryFile(dir=shm_dir, prefix=prefix, suffix=".bin", delete=False) as f:
                    path = f.name
                    cur_off = 0
                    with torch.inference_mode(), _FastFrontendOps(fb_ref, fb_csr, fb_banded, avx_fn):
                        for ch in chunk_slice:
                            mel, L = fe.features(ch)
                            mel_bf16 = mel.to(torch.bfloat16)
                            if not mel_bf16.is_contiguous():
                                mel_bf16 = mel_bf16.contiguous()
                            mv = memoryview(mel_bf16.view(torch.uint8).numpy()).cast("B")
                            f.write(mv)
                            built.append(
                                HostChunk(
                                    prompt_token_ids=prompt_list,
                                    stage_inputs={MEL_SHM_KEY: path, MEL_OFF_KEY: cur_off, MEL_LEN_KEY: int(L)},
                                    max_tokens=max_tokens,
                                )
                            )
                            cur_off += len(mv)
            except Exception:
                _cleanup_shm(path)
                raise
            return path, built

        early_chunks = []
        extra_shm_paths = []
        rest_start = 0
        if early_submit_cb is not None and early_batch_size > 0 and len(raw_chunks) > early_batch_size:
            early_shm_path, early_chunks = _stream_chunks_to_shm(raw_chunks[:early_batch_size], "ct2_mel_e_")
            extra_shm_paths.append(early_shm_path)
            rest_start = early_batch_size
            try:
                early_submit_cb(prompt_list, max_tokens, early_chunks, early_shm_path)
            except Exception:
                pass

        # Compute & stream mel spectrograms for remaining chunks directly to /dev/shm (L2-hot!)
        try:
            shm_path, rest_chunks = _stream_chunks_to_shm(raw_chunks[rest_start:], "ct2_mel_")
        except Exception:
            for p in extra_shm_paths:
                _cleanup_shm(p)
            raise

        job = HostJob(
            duration_s=len(wav) / fe.sr,
            language=language,
            prompt_ids=prompt_list,
            chunks=early_chunks + rest_chunks,
            shm_path=shm_path,
            extra_shm_paths=extra_shm_paths,
        )
        return job

    @classmethod
    def host_frontend_cleanup(cls, job):
        if job is not None:
            _cleanup_shm(getattr(job, "shm_path", None))
            job.shm_path = None
            for p in getattr(job, "extra_shm_paths", ()):
                _cleanup_shm(p)
            if hasattr(job, "extra_shm_paths"):
                job.extra_shm_paths = []

    @classmethod
    def host_frontend_text(cls, model_config, job, output_token_ids):
        """The generated ids of every chunk (in chunk order) -> the transcript."""
        fe = _frontend(model_config.model)
        texts = [fe.decode(list(job.prompt_ids) + list(ids)) for ids in output_token_ids]
        return fe.join(texts, job.language)

    # ------------------------------------------------------------ device side (the stage's engine process)
    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1,
                              optimizations=None):
        if tt_data_parallel != 1:
            raise ValueError(f"cohere_asr_v2 runs on one mesh, got tt_data_parallel={tt_data_parallel}")
        if max_batch_size < 1 or max_batch_size > 1210:
            raise ValueError(f"cohere_asr_v2 supports 1 <= max_num_seqs <= 1210 (got {max_batch_size})")
        model_dir = getattr(hf_config, "_name_or_path", None) or hf_config.name_or_path
        if not os.path.exists(os.path.join(model_dir, "config.json")):
            raise ValueError(f"cohere_asr_v2 needs a local checkpoint directory, got {model_dir!r}")
        return cls(model_dir, mesh_device, max_seq_len, max_batch_size=max_batch_size)

    @classmethod
    def get_max_tokens_all_users(cls, max_model_len=None, max_num_seqs=None, **kwargs):
        return int(max_model_len) * int(max_num_seqs)

    def __init__(self, model_dir=None, mesh_device=None, max_seq_len=None, max_batch_size=1,
                 vllm_config=None, prefix=""):
        if model_dir is None:
            raise ValueError("cohere_asr_v2 on TT is built by initialize_vllm_model")
        import ttnn
        from ct2.model import FastModel

        self.mesh_device = mesh_device
        self.max_slots = int(max_batch_size)
        self.fast_model = FastModel(
            model_dir, mesh_device, max_slots=self.max_slots, enc_batch_size=10, tp_max=448,
            enc_fidelity=ttnn.MathFidelity.LoFi, dec_fidelity=ttnn.MathFidelity.LoFi,
            kv_dtype=ttnn.bfloat4_b,
            cross_kv_dtype=ttnn.bfloat4_b,
            cross_v_dtype=ttnn.bfloat4_b,
            decode_k_steps=self.decode_steps_per_iter,
            enc_buckets=[(10, 384), (10, 416), (10, 448)],
            log=lambda s: print(s, flush=True),
        )
        self.fe = self.fast_model.fe
        self.vocab = self.fast_model.cfg.dec.vocab
        self.B_dec = self.fast_model.dec.B_dec
        self.mel_bins = self.fast_model.cfg.enc.mel_bins
        if max_seq_len > self.fast_model.dec.Lmax:
            raise ValueError(f"max_model_len {max_seq_len} is longer than the decoder cache ({self.fast_model.dec.Lmax})")

        # Warm up encoder + cross-KV writes BEFORE capturing the decode trace
        self.fast_model.warmup_and_capture(log=lambda s: print(s, flush=True))

        # Logical slot -> physical slot permutation (zero-copy slot_remap on device!)
        self.slot_to_phys = list(range(self.B_dec))
        self.phys_enc_last_pos = [-1] * self.B_dec
        self._phys_enc_last_pos_np = np.full(self.B_dec, -1, dtype=np.int32)
        self._phys_enc_last_pos_t = torch.from_numpy(self._phys_enc_last_pos_np)
        # Pre-staged /dev/shm mel cache: (bk_idx, buf_idx) -> (batch_key_tuple, L_list, uploaded)
        self._prefetched_mels = {}

        # Preallocated host buffers for fast decode step dispatch
        self._toks_buf = torch.zeros(self.B_dec, dtype=torch.int32)
        self._pos_buf = torch.full((self.B_dec,), -1, dtype=torch.int32)
        self._k_arange = torch.arange(self.decode_steps_per_iter, dtype=torch.int32).unsqueeze(1)
        self._spt_buf = self.fast_model.dec.self_pt_all[:self.B_dec].clone()
        self._cpt_buf = self.fast_model.dec.cross_pt_all[:self.B_dec].clone()
        self._cpos_buf = torch.full((self.B_dec,), -1, dtype=torch.int32)
        self._last_pt_key = None
        self._last_cpos_key = None
        self._st = {
            "t0": 0.0, "t1": 0.0,
            "n_pre": 0, "n_ch": 0, "bk_cnt": [0, 0, 0], "bk_ch": [0, 0, 0],
            "pre_s": 0.0, "load_s": 0.0, "pf_hit": 0, "pf_miss": 0,
            "n_dec": 0, "dec_s": 0.0, "dec_pf_s": 0.0, "dec_b_sum": 0, "dec_act_sum": 0,
            "g_pre": 0.0, "g_dec": 0.0, "g_max": 0.0,
        }
        self._drain_iq_cb = None
        self._ec_prof = None

    def set_engine_core_hooks(self, drain_iq_cb, ec_prof):
        self._drain_iq_cb = drain_iq_cb
        self._ec_prof = ec_prof

    def embed_input_ids(self, input_ids):
        raise NotImplementedError("cohere_asr_v2 on TT runs through prefill_forward / decode_forward")

    def forward(self, input_ids, positions, **kwargs):
        raise NotImplementedError("cohere_asr_v2 on TT runs through prefill_forward / decode_forward")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("cohere_asr_v2 on TT runs through prefill_forward / decode_forward")

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        return []

    def warmup_model_prefill(self, *args, **kwargs):
        pass

    def warmup_model_decode(self, *args, **kwargs):
        pass

    def release_request(self, slot):
        if 0 <= slot < len(self.slot_to_phys):
            p = self.slot_to_phys[slot]
            self.phys_enc_last_pos[p] = -1
            self._phys_enc_last_pos_np[p] = -1

    def note_state_slots_moved(self, moves):
        # Physical slot permutation is applied synchronously in decode_forward when slot_remap arrives.
        pass

    def _flush_wave_stats(self, label="ROUND"):
        st = getattr(self, "_st", None)
        if st and (st["n_pre"] or st["n_dec"]):
            span = st["t1"] - st["t0"]
            busy = st["pre_s"] + st["dec_s"]
            gap = span - busy
            avg_b = st["dec_b_sum"] / max(1, st["n_dec"])
            act_b = st["dec_act_sum"] / max(1, st["n_dec"])
            ec_str = ""
            p = getattr(self, "_ec_prof", None)
            if p is not None:
                runner_oh = max(0.0, p["exec"] - busy)
                ec_str = (
                    f" | ec: iq={p['iq']:.3f}s({p['iq_n']}) bg={p['iq_bg']:.3f}s({p['iq_bg_n']}) "
                    f"sched={p['sched']:.3f}s run={runner_oh:.3f}s samp={p['samp']:.3f}s "
                    f"upd={p['upd']:.3f}s outq={p['outq']:.3f}s"
                )
                for k in p:
                    p[k] = 0 if isinstance(p[k], int) else 0.0
            print(
                f"CT2_WAVE_STATS[{label}] span={span:.3f}s busy={busy:.3f}s gap={gap:.3f}s "
                f"(g_pre={st['g_pre']:.3f}s g_dec={st['g_dec']:.3f}s g_max={st['g_max']:.3f}s) | "
                f"enc={st['pre_s']:.3f}s (load={st['load_s']:.3f}s n_pre={st['n_pre']} ch={st['n_ch']} "
                f"bk={st['bk_cnt']} bk_ch={st['bk_ch']} pf_hit={st['pf_hit']}/{st['pf_hit']+st['pf_miss']}) | "
                f"dec={st['dec_s']:.3f}s (pf={st['dec_pf_s']:.3f}s n_dec={st['n_dec']} avg_B={avg_b:.1f} act_B={act_b:.1f})"
                f"{ec_str}",
                flush=True,
            )
            st.update({
                "t0": 0.0, "t1": 0.0,
                "n_pre": 0, "n_ch": 0, "bk_cnt": [0, 0, 0], "bk_ch": [0, 0, 0],
                "pre_s": 0.0, "load_s": 0.0, "pf_hit": 0, "pf_miss": 0,
                "n_dec": 0, "dec_s": 0.0, "dec_pf_s": 0.0, "dec_b_sum": 0, "dec_act_sum": 0,
                "g_pre": 0.0, "g_dec": 0.0, "g_max": 0.0,
            })

    def release_persistent_capture(self):
        self._flush_wave_stats("FINAL")
        self.fast_model.release_traces()

    def _load_mels_into_host_buf(self, stage_inputs, batch_size, x_h):
        """Read bf16 mels directly from /dev/shm into preallocated x_h [B_enc, Hin, mel_bins] with zero intermediate copy."""
        Hin = x_h.shape[1]
        Ls = [0] * batch_size
        by_shm = {}
        for i in range(batch_size):
            info = stage_inputs[i] if (stage_inputs and i < len(stage_inputs)) else None
            if not isinstance(info, dict):
                raise ValueError(f"cohere_asr_v2: missing stage_inputs for row {i}")
            if MEL_SHM_KEY in info:
                path = info[MEL_SHM_KEY]
                if isinstance(path, list):
                    path = path[0]
                off = info[MEL_OFF_KEY]
                if isinstance(off, list):
                    off = off[0]
                L = info[MEL_LEN_KEY]
                if isinstance(L, list):
                    L = L[0]
                by_shm.setdefault(str(path), []).append((i, int(off), int(L)))
            elif MEL_TENSOR_KEY in info:
                mel = torch.as_tensor(info[MEL_TENSOR_KEY])
                L = min(int(info.get(MEL_LEN_KEY, mel.shape[0])), Hin)
                nc = min(mel.shape[0], L)
                x_h[i, :nc, :] = mel[:nc] if mel.dtype == torch.bfloat16 else mel[:nc].bfloat16()
                Ls[i] = nc
            elif AUDIO_KEY in info:
                mel, L = self.fe.features(torch.as_tensor(info[AUDIO_KEY], dtype=torch.float32).reshape(-1))
                Lc = min(int(L), Hin)
                nc = min(mel.shape[0], Lc)
                x_h[i, :nc, :] = mel[:nc].bfloat16()
                Ls[i] = nc
            else:
                raise ValueError(f"cohere_asr_v2: row {i} stage_inputs has no audio/mel payload: {list(info.keys())}")

        if by_shm:
            x_u8 = x_h.view(torch.uint8).numpy()
            row_bytes = self.mel_bins * 2
            for path, items in by_shm.items():
                with open(path, "rb", buffering=0) as f:
                    for i, off, L in items:
                        Lc = min(L, Hin)
                        nbytes = Lc * row_bytes
                        f.seek(off)
                        mv = memoryview(x_u8[i, :Lc, :]).cast("B")
                        read = 0
                        while read < nbytes:
                            n = f.readinto(mv[read:])
                            if not n:
                                break
                            read += n
                        if Lc < Hin:
                            x_h[i, Lc:min(Hin, Lc + 2), :].zero_()
                        Ls[i] = Lc
        return Ls

    @staticmethod
    def _mel_batch_key(stage_inputs):
        if not stage_inputs:
            return None
        key = []
        for info in stage_inputs:
            if not isinstance(info, dict) or MEL_SHM_KEY not in info:
                return None
            p = info[MEL_SHM_KEY]
            if isinstance(p, list):
                p = p[0]
            off = info[MEL_OFF_KEY]
            if isinstance(off, list):
                off = off[0]
            L = info[MEL_LEN_KEY]
            if isinstance(L, list):
                L = L[0]
            key.append((str(p), int(off), int(L)))
        return tuple(key)

    def _stage_input_tv(self, info, enc):
        if isinstance(info, dict) and MEL_LEN_KEY in info:
            L = info[MEL_LEN_KEY]
            if isinstance(L, list):
                L = L[0]
            return enc.e.sub_len(int(L))
        return enc.Tp

    def _prefetch_waiting_mels(self, waiting_stage_inputs):
        """Stage upcoming scheduler-ordered bucket sub-batches from /dev/shm while decode trace runs."""
        if not waiting_stage_inputs:
            return
        enc = self.fast_model.enc
        # Preserve exact bucket-batch ordering emitted by scheduler.py!
        want_batches = []
        pos = 0
        n_si = len(waiting_stage_inputs)
        while pos < n_si and len(want_batches) < 16:
            bk = enc.pick_bucket(self._stage_input_tv(waiting_stage_inputs[pos], enc))
            bs = bk.B_enc
            if pos + bs > n_si:
                break
            sub = waiting_stage_inputs[pos : pos + bs]
            pos += bs
            key = self._mel_batch_key(sub)
            if key is not None:
                want_batches.append((bk, key, sub))
        if not want_batches:
            return
        existing_by_key = {(bk_i, v[0]): (bk_i, bi) for (bk_i, bi), v in self._prefetched_mels.items()}
        protected = {existing_by_key[(bk.idx, key)] for bk, key, _ in want_batches if (bk.idx, key) in existing_by_key}
        for bk, key, sub in want_batches:
            if (bk.idx, key) in existing_by_key:
                continue
            target_buf = None
            for cand in range(bk.num_bufs):
                if (bk.idx, cand) not in protected:
                    target_buf = cand
                    break
            if target_buf is None:
                continue
            try:
                Ls = self._load_mels_into_host_buf(sub, bk.B_enc, bk._host_bufs[target_buf]["x"])
                uploaded = enc.upload_mel_async(target_buf, bk=bk)
                self._prefetched_mels[(bk.idx, target_buf)] = (key, Ls, uploaded)
                protected.add((bk.idx, target_buf))
            except OSError:
                self._prefetched_mels.pop((bk.idx, target_buf), None)

    def prefill_forward(self, tokens, page_table=None, kv_cache=None, prompt_lens=None, start_pos=None,
                        enable_trace=False, stage_inputs=None, empty_slots=None, sampling_params=None, **kwargs):
        """Batched prefill: encodes all rows in length-bucketed sub-batches, writes cross K/V to their physical
        slots, and runs 6-token prompt prefill + first-token argmax inside the traced encoder."""
        import time as _time
        import ttnn
        _t_pre0 = _time.perf_counter()
        if self._st["t1"] > 0.0 and (_t_pre0 - self._st["t1"]) > 0.5:
            self._flush_wave_stats("ROUND")
        if self._st["t0"] == 0.0:
            self._st["t0"] = _t_pre0
        elif self._st["t1"] > 0.0:
            _dg = _t_pre0 - self._st["t1"]
            self._st["g_pre"] += _dg
            if _dg > self._st["g_max"]:
                self._st["g_max"] = _dg

        B_pre = int(tokens.shape[0])
        if B_pre > self.B_dec:
            raise ValueError(f"cohere_asr_v2 prefill batch {B_pre} exceeds B_dec {self.B_dec}")

        slots = [int(empty_slots[i]) for i in range(B_pre)] if empty_slots is not None else list(range(B_pre))
        phys_slots = [self.slot_to_phys[s] for s in slots]

        plens = [int(prompt_lens[i]) for i in range(B_pre)] if prompt_lens is not None else [int(tokens.shape[1])] * B_pre
        spos = [int(start_pos[i]) for i in range(B_pre)] if start_pos is not None else [0] * B_pre
        use_device_sampling = sampling_params is not None
        enc = self.fast_model.enc
        dec = self.fast_model.dec
        fast_prompt = (
            use_device_sampling
            and all(s == 0 for s in spos)
            and all(p == enc.prompt_len for p in plens)
        )

        # 1. Partition incoming rows into length buckets: emit all full batches per bucket,
        #    then pack any remainders descending by tv into the smallest bucket that fits!
        final_tokens = torch.zeros((B_pre, 1), dtype=torch.int64) if use_device_sampling else None

        sub_batches = []  # list of (bk, [orig_row_idx, ...])
        if len(enc.buckets) == 1 or stage_inputs is None:
            bk0 = enc.default_bucket
            for s_idx in range(0, B_pre, bk0.B_enc):
                sub_batches.append((bk0, list(range(s_idx, min(s_idx + bk0.B_enc, B_pre)))))
        else:
            row_tvs = [self._stage_input_tv(stage_inputs[i], enc) for i in range(B_pre)]
            by_bk = [[] for _ in enc.buckets]
            for i, tv in enumerate(row_tvs):
                by_bk[enc.pick_bucket(tv).idx].append(i)
            rem_rows = []
            for bk in reversed(enc.buckets):
                idxs = by_bk[bk.idx]
                bs = bk.B_enc
                n_full = (len(idxs) // bs) * bs
                for s in range(0, n_full, bs):
                    sub_batches.append((bk, idxs[s : s + bs]))
                if n_full < len(idxs):
                    rem_rows.extend(idxs[n_full:])
            if rem_rows:
                rem_rows.sort(key=lambda i: row_tvs[i], reverse=True)
                pos = 0
                while pos < len(rem_rows):
                    bk = enc.pick_bucket(row_tvs[rem_rows[pos]])
                    sub_batches.append((bk, rem_rows[pos : pos + bk.B_enc]))
                    pos += bk.B_enc

        def _stage_subbatch(bk, row_idxs, buf_idx, pre_Ls=None):
            rn = len(row_idxs)
            sub_si = [stage_inputs[i] for i in row_idxs] if stage_inputs is not None else None
            x_h = bk._host_bufs[buf_idx]["x"]
            if pre_Ls is not None:
                sub_L = list(pre_Ls)
                self._st["pf_hit"] += 1
            else:
                self._prefetched_mels.pop((bk.idx, buf_idx), None)
                _tl0 = _time.perf_counter()
                sub_L = self._load_mels_into_host_buf(sub_si, rn, x_h)
                self._st["load_s"] += _time.perf_counter() - _tl0
                self._st["pf_miss"] += 1
            if bk.idx < 3:
                self._st["bk_cnt"][bk.idx] += 1
                self._st["bk_ch"][bk.idx] += rn
            sub_p = [phys_slots[i] for i in row_idxs]
            sub_ptoks = [tokens[i, :enc.prompt_len].tolist() for i in row_idxs] if fast_prompt else None
            while len(sub_L) < bk.B_enc:
                pad_b = len(sub_L)
                x_h[pad_b, :4, :].zero_()
                sub_L.append(1)
                sub_p.append(-1)  # dummy padding row: minimal tv=1, writes to sink slots
                if sub_ptoks is not None:
                    sub_ptoks.append(sub_ptoks[-1])
            tvs, need_p = enc.prepare_host_batch(None, sub_L, sub_p, sub_ptoks, dec, buf_idx=buf_idx, bk=bk)
            for b in range(rn):
                v = int(tvs[b]) - 1
                self.phys_enc_last_pos[sub_p[b]] = v
                self._phys_enc_last_pos_np[sub_p[b]] = v
            return need_p

        if sub_batches:
            if self._prefetched_mels and stage_inputs is not None and len(sub_batches) > 1:
                pf_keys = {(bk_i, entry[0]) for (bk_i, _), entry in self._prefetched_mels.items()}
                pf_first = []
                pf_rest = []
                for item in sub_batches:
                    bk_s, ridxs = item
                    if len(ridxs) == bk_s.B_enc:
                        k_s = self._mel_batch_key([stage_inputs[i] for i in ridxs])
                        if k_s is not None and (bk_s.idx, k_s) in pf_keys:
                            pf_first.append(item)
                            continue
                    pf_rest.append(item)
                if pf_first:
                    sub_batches = pf_first + pf_rest
            in_flight = []  # (bk, buf_idx, row_idxs)
            in_flight_keys = set()  # (bk.idx, buf_idx)
            max_in_flight = 2
            for bk, row_idxs in sub_batches:
                rn = len(row_idxs)
                sub_si = [stage_inputs[i] for i in row_idxs] if stage_inputs is not None else None
                key = self._mel_batch_key(sub_si) if rn == bk.B_enc else None
                hit_buf = None
                pre_Ls = None
                pre_uploaded = False
                if key is not None and self._prefetched_mels:
                    for (bk_i, b_i), entry in list(self._prefetched_mels.items()):
                        if bk_i != bk.idx:
                            continue
                        k_i, ls_i = entry[0], entry[1]
                        up_i = entry[2] if len(entry) > 2 else False
                        if k_i == key and (bk_i, b_i) not in in_flight_keys:
                            hit_buf = b_i
                            pre_Ls = ls_i
                            pre_uploaded = up_i
                            self._prefetched_mels.pop((bk_i, b_i), None)
                            break
                # Pick a free buffer for this bucket; drain oldest in-flight if needed
                def _drain_one():
                    pbk, pb, prows = in_flight.pop(0)
                    in_flight_keys.discard((pbk.idx, pb))
                    if fast_prompt:
                        ft = enc.read_first_toks(pb, bk=pbk)
                        for j_r, orig_i in enumerate(prows):
                            final_tokens[orig_i, 0] = ft[j_r]

                if len(in_flight) >= max_in_flight:
                    if self._drain_iq_cb is not None:
                        self._drain_iq_cb()
                    _drain_one()
                if hit_buf is not None:
                    buf_idx = hit_buf
                else:
                    buf_idx = None
                    for cand in range(bk.num_bufs):
                        if (bk.idx, cand) not in in_flight_keys and (bk.idx, cand) not in self._prefetched_mels:
                            buf_idx = cand
                            break
                    if buf_idx is None:
                        for cand in range(bk.num_bufs):
                            if (bk.idx, cand) not in in_flight_keys:
                                buf_idx = cand
                                break
                    while buf_idx is None and in_flight:
                        _drain_one()
                        for cand in range(bk.num_bufs):
                            if (bk.idx, cand) not in in_flight_keys:
                                buf_idx = cand
                                break
                need_pn = _stage_subbatch(bk, row_idxs, buf_idx, pre_Ls=pre_Ls)
                if not pre_uploaded and in_flight:
                    pre_uploaded = enc.upload_mel_async(buf_idx, bk=bk)
                enc.launch_prepared_batch(need_pn, buf_idx=buf_idx, mel_uploaded=pre_uploaded, bk=bk)
                in_flight.append((bk, buf_idx, row_idxs))
                in_flight_keys.add((bk.idx, buf_idx))
            if fast_prompt:
                if self._drain_iq_cb is not None:
                    self._drain_iq_cb()
                for pbk, pb, prows in in_flight:
                    ft = enc.read_first_toks(pb, bk=pbk)
                    for j_r, orig_i in enumerate(prows):
                        final_tokens[orig_i, 0] = ft[j_r]

        if fast_prompt:
            _t_pre1 = _time.perf_counter()
            self._st["pre_s"] += _t_pre1 - _t_pre0
            self._st["n_pre"] += 1
            self._st["n_ch"] += B_pre
            self._st["t1"] = _t_pre1
            return final_tokens

        # 2. Fallback prompt loop for non-standard prompt lengths or host sampling
        min_s = min(spos)
        max_p = max(plens)

        pt_key = (B_pre, tuple(phys_slots))
        if pt_key != self._last_pt_key:
            self._spt_buf[:B_pre] = dec.self_pt_all[phys_slots]
            self._cpt_buf[:B_pre] = dec.cross_pt_all[phys_slots]
            spt_arg = self._spt_buf
            cpt_arg = self._cpt_buf
            self._last_pt_key = pt_key
        else:
            spt_arg = None
            cpt_arg = None
        cpos_real = [self.phys_enc_last_pos[p] for p in phys_slots]

        final_logits = torch.zeros((B_pre, 1, self.vocab), dtype=torch.float32) if not use_device_sampling else None

        for step_pos in range(min_s, max_p):
            self._pos_buf.fill_(-1)
            self._cpos_buf.fill_(-1)
            self._toks_buf.zero_()
            any_final = False
            cpos_list = []
            for i in range(B_pre):
                if spos[i] <= step_pos < plens[i]:
                    self._toks_buf[i] = int(tokens[i, step_pos])
                    self._pos_buf[i] = step_pos
                    cp = cpos_real[i]
                    self._cpos_buf[i] = cp
                    cpos_list.append(cp)
                    if step_pos == plens[i] - 1:
                        any_final = True
                else:
                    cpos_list.append(-1)
            cpos_key = (B_pre, tuple(cpos_list))
            if cpos_key != self._last_cpos_key:
                cpos_arg = self._cpos_buf
                self._last_cpos_key = cpos_key
            else:
                cpos_arg = None
            if use_device_sampling or not any_final:
                out = dec.step_batch(self._toks_buf, self._pos_buf, spt_arg, cpt_arg, cpos_arg)
                spt_arg = None
                cpt_arg = None
                if use_device_sampling and any_final:
                    for i in range(B_pre):
                        if step_pos == plens[i] - 1:
                            final_tokens[i, 0] = out[i]
            else:
                out_lg = dec.step_batch_logits(self._toks_buf, self._pos_buf, spt_arg, cpt_arg, cpos_arg)
                spt_arg = None
                cpt_arg = None
                for i in range(B_pre):
                    if step_pos == plens[i] - 1:
                        final_logits[i] = out_lg[i]

        return final_tokens if use_device_sampling else final_logits

    def decode_forward(self, tokens, start_pos=None, page_table=None, kv_cache=None, enable_trace=False,
                       read_from_device=True, slot_remap=None, sampling_params=None, **kwargs):
        """Traced batched decode step for up to B_dec active chunks simultaneously."""
        import time as _time
        _t_dec0 = _time.perf_counter()
        if self._st["t0"] == 0.0:
            self._st["t0"] = _t_dec0
        elif self._st["t1"] > 0.0:
            _dg = _t_dec0 - self._st["t1"]
            self._st["g_dec"] += _dg
            if _dg > self._st["g_max"]:
                self._st["g_max"] = _dg
        if slot_remap is not None:
            remap = slot_remap.tolist()
            n_r = len(remap)
            old = self.slot_to_phys
            self.slot_to_phys = [old[r] for r in remap] + old[n_r:]

        B_cur = int(tokens.shape[0])
        dec = self.fast_model.dec
        toks_1d = tokens.reshape(-1)

        self._toks_buf.zero_()
        self._pos_buf.fill_(-1)
        self._cpos_buf.fill_(-1)

        phys_cur = self.slot_to_phys[:B_cur]
        pt_key = (B_cur, tuple(phys_cur))
        if pt_key != self._last_pt_key:
            self._spt_buf[:B_cur] = dec.self_pt_all[phys_cur]
            self._cpt_buf[:B_cur] = dec.cross_pt_all[phys_cur]
            spt_arg = self._spt_buf
            cpt_arg = self._cpt_buf
            self._last_pt_key = pt_key
        else:
            spt_arg = None
            cpt_arg = None

        if start_pos is not None:
            sp_t = start_pos if isinstance(start_pos, torch.Tensor) else torch.as_tensor(start_pos, dtype=torch.int32)
            sp_t = sp_t.reshape(-1)[:B_cur]
            valid_mask = sp_t >= 0
            self._pos_buf[:B_cur].copy_(torch.where(valid_mask, sp_t, -1))
            self._toks_buf[:B_cur].copy_(torch.where(valid_mask, toks_1d[:B_cur], 0))
            cpos_cur = self._phys_enc_last_pos_t[phys_cur]
            cpos_masked = torch.where(valid_mask, cpos_cur, -1)
            self._cpos_buf[:B_cur].copy_(cpos_masked)
            cpos_key = (B_cur, tuple(cpos_masked.tolist()))
        else:
            raise ValueError("cohere_asr_v2 decode_forward requires start_pos")

        if cpos_key != self._last_cpos_key:
            cpos_arg = self._cpos_buf
            self._last_cpos_key = cpos_key
        else:
            cpos_arg = None

        if sampling_params is not None:
            if self.decode_steps_per_iter > 1:
                pos_row = self._pos_buf.unsqueeze(0)
                pk = pos_row + self._k_arange
                valid = (pos_row >= 0) & (pk < dec.Lmax)
                pos_k = torch.where(valid, pk, -1)
                prefetch_si = kwargs.get("prefetch_stage_inputs")
                drain_cb = self._drain_iq_cb
                if prefetch_si or drain_cb is not None:
                    def during_fn():
                        _tp0 = _time.perf_counter()
                        if drain_cb is not None:
                            drain_cb()
                        if prefetch_si:
                            self._prefetch_waiting_mels(prefetch_si)
                        if drain_cb is not None:
                            drain_cb()
                        self._st["dec_pf_s"] += _time.perf_counter() - _tp0
                else:
                    during_fn = None
                out = dec.step_batch_k(
                    self._toks_buf, pos_k, None, spt_arg, cpt_arg, cpos_arg,
                    during_trace_fn=during_fn,
                )
                _t_dec1 = _time.perf_counter()
                self._st["dec_s"] += _t_dec1 - _t_dec0
                self._st["n_dec"] += 1
                self._st["dec_b_sum"] += B_cur
                self._st["dec_act_sum"] += int(valid_mask.sum().item())
                self._st["t1"] = _t_dec1
                return out[:B_cur, :]
            out = dec.step_batch(self._toks_buf, self._pos_buf, spt_arg, cpt_arg, cpos_arg)
            return out[:B_cur].reshape(B_cur, 1)
        out_lg = dec.step_batch_logits(self._toks_buf, self._pos_buf, spt_arg, cpt_arg, cpos_arg)
        return out_lg[:B_cur]
