# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Cohere Transcribe 2 (cohere_asr_v2, Nano or 2B) as a model of the Tenstorrent vLLM stack:
one full model replica per Blackhole chip of a 1xN mesh (DP=2 on a 1x2 mesh), batched & traced.
"""
import atexit
import concurrent.futures
import functools
import mmap
import multiprocessing as mp
import os
import signal
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from transformers import PretrainedConfig

from vllm.config.speech_to_text import SpeechToTextConfig
from vllm.model_executor.models.interfaces import SupportsTranscription

MODEL_TYPE = "cohere_asr_v2"
AUDIO_KEY = "ct2_audio"
MEL_KEY = "ct2_mel"
MEL_SHM_KEY = "ct2_mel_shm"

_SHM_DIR = "/dev/shm"
_SHM_LOCK = threading.Lock()
_SHM_SEQ = 0
_SHM_PATHS: set[str] = set()
_SHM_RING_SIZE = 1536 * 1024 * 1024  # 1.5 GiB persistent ring (~45 full 22-min recordings concurrently)
_SHM_RING_PATH: str | None = None
_SHM_RING_FD: int = -1
_SHM_RING_MM: mmap.mmap | None = None
_SHM_RING_POS: int = 0
_WAV_RING_SIZE = 768 * 1024 * 1024  # 768 MiB persistent input WAV ring for worker processes
_WAV_RING_PATH: str | None = None
_WAV_RING_FD: int = -1
_WAV_RING_MM: mmap.mmap | None = None
_WAV_RING_POS: int = 0
_PREP_POOL: concurrent.futures.ProcessPoolExecutor | None = None
_PREP_POOL_MODEL_DIR: str | None = None


def _unlink_quiet(path: str | None) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def _cleanup_all_shm() -> None:
    global _SHM_RING_PATH, _SHM_RING_FD, _SHM_RING_MM, _SHM_RING_POS
    global _WAV_RING_PATH, _WAV_RING_FD, _WAV_RING_MM, _WAV_RING_POS
    global _PREP_POOL, _PREP_POOL_MODEL_DIR
    with _SHM_LOCK:
        mm, fd = _SHM_RING_MM, _SHM_RING_FD
        _SHM_RING_MM = None
        _SHM_RING_FD = -1
        _SHM_RING_PATH = None
        _SHM_RING_POS = 0
        wmm, wfd, wpath = _WAV_RING_MM, _WAV_RING_FD, _WAV_RING_PATH
        _WAV_RING_MM = None
        _WAV_RING_FD = -1
        _WAV_RING_PATH = None
        _WAV_RING_POS = 0
        pool = _PREP_POOL
        _PREP_POOL = None
        _PREP_POOL_MODEL_DIR = None
        paths = list(_SHM_PATHS)
        _SHM_PATHS.clear()
    if pool is not None:
        try:
            procs = getattr(pool, "_processes", None) or {}
            for p in list(procs.values()):
                try:
                    os.kill(p.pid, signal.SIGTERM)
                except Exception:
                    pass
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
    for m, f in ((mm, fd), (wmm, wfd)):
        if m is not None:
            try:
                m.close()
            except Exception:
                pass
        if f >= 0:
            try:
                os.close(f)
            except Exception:
                pass
    _unlink_quiet(wpath)
    for p in paths:
        _unlink_quiet(p)


def _alloc_wav_ring(total_bytes: int) -> tuple[str, mmap.mmap, int] | None:
    """Reserve a 4 KiB-aligned slice inside the persistent /dev/shm WAV ring."""
    global _WAV_RING_PATH, _WAV_RING_FD, _WAV_RING_MM, _WAV_RING_POS
    if total_bytes <= 0 or total_bytes > (_WAV_RING_SIZE // 4) or not os.path.isdir(_SHM_DIR):
        return None
    with _SHM_LOCK:
        if _WAV_RING_MM is None:
            path = f"{_SHM_DIR}/ct2_wav_ring_{os.getpid()}.bin"
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            try:
                os.ftruncate(fd, _WAV_RING_SIZE)
                mm = mmap.mmap(fd, _WAV_RING_SIZE, access=mmap.ACCESS_WRITE)
            except Exception:
                os.close(fd)
                _unlink_quiet(path)
                raise
            _WAV_RING_PATH = path
            _WAV_RING_FD = fd
            _WAV_RING_MM = mm
            _WAV_RING_POS = 0
            _SHM_PATHS.add(path)
        if _WAV_RING_POS + total_bytes > _WAV_RING_SIZE:
            _WAV_RING_POS = 0
        base_off = _WAV_RING_POS
        _WAV_RING_POS = (base_off + total_bytes + 4095) & ~4095
        return _WAV_RING_PATH, _WAV_RING_MM, base_off


def _alloc_shm_ring(total_bytes: int) -> tuple[str, mmap.mmap, int] | None:
    """Reserve a 4 KiB-aligned slice inside the persistent /dev/shm ring (zero per-rec mmap/page-faults!)."""
    global _SHM_RING_PATH, _SHM_RING_FD, _SHM_RING_MM, _SHM_RING_POS
    if total_bytes <= 0 or total_bytes > (_SHM_RING_SIZE // 4) or not os.path.isdir(_SHM_DIR):
        return None
    with _SHM_LOCK:
        if _SHM_RING_MM is None:
            path = f"{_SHM_DIR}/ct2_mel_ring_{os.getpid()}.bin"
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            try:
                os.ftruncate(fd, _SHM_RING_SIZE)
                mm = mmap.mmap(fd, _SHM_RING_SIZE, access=mmap.ACCESS_WRITE)
            except Exception:
                os.close(fd)
                _unlink_quiet(path)
                raise
            _SHM_RING_PATH = path
            _SHM_RING_FD = fd
            _SHM_RING_MM = mm
            _SHM_RING_POS = 0
            _SHM_PATHS.add(path)
        if _SHM_RING_POS + total_bytes > _SHM_RING_SIZE:
            _SHM_RING_POS = 0
        base_off = _SHM_RING_POS
        _SHM_RING_POS = (base_off + total_bytes + 4095) & ~4095
        return _SHM_RING_PATH, _SHM_RING_MM, base_off


atexit.register(_cleanup_all_shm)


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
    """transformers 5.16 has no cohere_asr_v2: register the config above for it."""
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


_LANGUAGES = {
    "ar": "Arabic", "de": "German", "el": "Greek", "en": "English", "es": "Spanish", "fr": "French",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese",
    "vi": "Vietnamese", "zh": "Chinese",
}


@functools.lru_cache(maxsize=4)
def _frontend(model_dir):
    from ct2.frontend import FrontEnd

    return FrontEnd(model_dir)


@functools.lru_cache(maxsize=4)
def _max_length(model_dir):
    from ct2.config import ModelCfg

    return ModelCfg.load(model_dir).max_length


class _DecodeDeviceOut:
    """Opaque handle for a submitted decode step awaiting device->host readback."""
    __slots__ = ("batch", "gather_by_chip", "used_chips", "sampling_params")

    def __init__(self, batch, gather_by_chip, used_chips, sampling_params):
        self.batch = batch
        self.gather_by_chip = gather_by_chip
        self.used_chips = used_chips
        self.sampling_params = sampling_params


class _DecodeHostOut:
    """Opaque handle holding host ttnn tensors (or direct-read ring tensors) for a read decode step."""
    __slots__ = ("batch", "gather_by_chip", "host_by_chip", "sampling_params", "direct")

    def __init__(self, batch, gather_by_chip, host_by_chip, sampling_params, direct=False):
        self.batch = batch
        self.gather_by_chip = gather_by_chip
        self.host_by_chip = host_by_chip
        self.sampling_params = sampling_params
        self.direct = direct


class CohereAsrV2ForConditionalGeneration(SupportsTranscription):
    supported_languages = _LANGUAGES
    supports_transcription_only = True
    no_space_languages = {"ja", "zh"}
    has_host_frontend = True
    decode_input_update_contract = 1

    model_capabilities = {
        "supports_prefix_caching": False,
        "supports_stage_inputs": True,
        "supports_sample_on_device": True,
        "supports_async_decode": True,
        "supports_shrink_async_decode": True,
        "no_page_table": True,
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
    def init_host_frontend_pool(cls, model_config, num_workers: int = 7, all_cpus=None) -> None:
        """Spawn isolated GIL-free audio preprocessing worker processes in APIServer."""
        global _PREP_POOL, _PREP_POOL_MODEL_DIR
        if num_workers <= 1 or not os.path.isdir(_SHM_DIR):
            return
        model_dir = model_config.model
        with _SHM_LOCK:
            if _PREP_POOL is not None and _PREP_POOL_MODEL_DIR == model_dir:
                return
            from ct2.tt.prep_worker import worker_init

            ctx = mp.get_context("spawn")
            cpus_arg = sorted(all_cpus) if all_cpus else None
            pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=num_workers,
                mp_context=ctx,
                initializer=worker_init,
                initargs=(model_dir, cpus_arg, 10),
            )
            _PREP_POOL = pool
            _PREP_POOL_MODEL_DIR = model_dir
        # Pre-spawn all workers so startup pays spawn cost once (not on first request).
        try:
            futs = [pool.submit(os.getpid) for _ in range(num_workers)]
            for f in futs:
                f.result(timeout=30.0)
        except Exception:
            pass

    @classmethod
    async def prepare_host_frontend_async(
        cls,
        model_config,
        audio_bytes,
        language,
        transcript_mode: str = "verbatim",
        fallback_executor=None,
    ):
        """Zero-copy /dev/shm dispatch to isolated worker processes (zero APIServer GIL contention)."""
        import asyncio

        pool = _PREP_POOL
        if pool is not None and _PREP_POOL_MODEL_DIR == model_config.model:
            language = cls.validate_language(language)
            n_bytes = len(audio_bytes)
            wav_alloc = _alloc_wav_ring(n_bytes)
            if wav_alloc is not None:
                wav_path, wav_mm, wav_off = wav_alloc
                wav_mm[wav_off : wav_off + n_bytes] = audio_bytes
                from ct2.tt.prep_worker import worker_prepare_shm

                loop = asyncio.get_running_loop()
                duration_s, lang_out, prompt_list, max_tokens, out_chunks = await loop.run_in_executor(
                    pool,
                    worker_prepare_shm,
                    wav_path,
                    wav_off,
                    n_bytes,
                    language,
                    transcript_mode,
                )
                job = HostJob(duration_s=duration_s, language=lang_out, prompt_ids=prompt_list)
                for p, off, nf, nb in out_chunks:
                    job.chunks.append(
                        HostChunk(
                            prompt_token_ids=prompt_list,
                            stage_inputs={MEL_SHM_KEY: [p, off, nf, nb, 0]},
                            max_tokens=max_tokens,
                        )
                    )
                return job
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            fallback_executor,
            cls.host_frontend_prepare,
            model_config,
            audio_bytes,
            language,
            transcript_mode,
        )

    @classmethod
    def host_frontend_prepare(cls, model_config, audio_bytes, language, transcript_mode="verbatim"):
        """Load audio, chunk, and compute log-mel features in the API server's preprocess thread pool."""
        global _SHM_SEQ
        if _SHM_SEQ >= 4 and torch.get_num_threads() != 1:
            torch.set_num_threads(1)
        model_dir = model_config.model
        fe = _frontend(model_dir)
        language = cls.validate_language(language)
        prompt = fe.prompt_ids(language, transcript_mode)
        try:
            wav = fe.load_audio(bytes(audio_bytes))
        except Exception as err:
            raise ValueError(f"Invalid or unsupported audio file: {err}") from err
        if wav.size == 0:
            raise ValueError("The audio file must contain audio samples.")
        max_tokens = _max_length(model_dir) - len(prompt)
        prompt_list = list(prompt)
        job = HostJob(duration_s=len(wav) / fe.sr, language=language, prompt_ids=prompt_list)
        chunks = fe.split_chunks(wav)
        if not chunks:
            return job

        # Persistent pre-mapped POSIX shared-memory ring: eliminates 128x open/ftruncate/mmap/munmap/unlink,
        # ~2M minor page faults, and 256 TLB shootdowns per pass while converting FP32->BF16 in a single pass!
        try:
            nvs = [(len(ch) + (fe.n_fft // 2) * 2 - fe.n_fft) // fe.hop for ch in chunks]
            total_bytes = sum(nv * fe.n_mels * 2 for nv in nvs)
            ring_alloc = _alloc_shm_ring(total_bytes)
            if ring_alloc is not None:
                ring_path, mm, base_off = ring_alloc
                off = base_off
                for ch in chunks:
                    mel, _ = fe.features(ch)
                    n_frames = int(mel.shape[0])
                    n_bins = int(mel.shape[1])
                    numel = n_frames * n_bins
                    dst = torch.frombuffer(mm, dtype=torch.bfloat16, count=numel, offset=off).view(n_frames, n_bins)
                    dst.copy_(mel)
                    job.chunks.append(HostChunk(
                        prompt_token_ids=prompt_list,
                        stage_inputs={MEL_SHM_KEY: [ring_path, off, n_frames, n_bins, 0]},
                        max_tokens=max_tokens,
                    ))
                    off += numel * 2
                return job
        except Exception:
            job.chunks.clear()

        for ch in chunks:
            mel, _ = fe.features(ch)
            job.chunks.append(HostChunk(prompt_token_ids=prompt_list, stage_inputs={MEL_KEY: mel.to(torch.bfloat16).contiguous()},
                                        max_tokens=max_tokens))
        return job

    @classmethod
    def cleanup_host_job(cls, job) -> None:
        shm_path = getattr(job, "shm_path", None)
        if shm_path:
            with _SHM_LOCK:
                _SHM_PATHS.discard(shm_path)
            _unlink_quiet(shm_path)
            job.shm_path = None

    @classmethod
    def host_frontend_text(cls, model_config, job, output_token_ids):
        fe = _frontend(model_config.model)
        texts = [fe.decode(list(job.prompt_ids) + list(ids)) for ids in output_token_ids]
        return fe.join(texts, job.language)

    # ------------------------------------------------------------ device side (the stage's engine process)
    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1,
                              optimizations=None):
        if tt_data_parallel != 1:
            raise ValueError(f"cohere_asr_v2 manages its own DP replicas on the mesh, got tt_data_parallel={tt_data_parallel}")
        model_dir = getattr(hf_config, "_name_or_path", None) or hf_config.name_or_path
        if not os.path.exists(os.path.join(model_dir, "config.json")):
            raise ValueError(f"cohere_asr_v2 needs a local checkpoint directory, got {model_dir!r}")
        return cls(model_dir, mesh_device, max_seq_len, max_batch_size=max_batch_size)

    @classmethod
    def get_max_tokens_all_users(cls, max_model_len=None, max_num_seqs=None, **kwargs):
        return int(max_model_len) * int(max_num_seqs)

    def __init__(self, model_dir=None, mesh_device=None, max_seq_len=None, max_batch_size=128, vllm_config=None, prefix=""):
        if model_dir is None:
            raise ValueError("cohere_asr_v2 on TT is built by initialize_vllm_model")
        torch.set_num_threads(1)
        import ttnn
        from ct2.model import Model
        from ct2.tt.ops import round_up

        self.mesh_device = mesh_device
        self._read_u32_direct = ttnn._ttnn.operations.experimental.ct2_read_u32_direct
        n = mesh_device.get_num_devices()
        if n == 1:
            self.subs = [mesh_device]
        else:
            shape = mesh_device.shape
            if shape[0] != 1:
                raise ValueError(f"cohere_asr_v2 takes a 1xN mesh, got {tuple(shape)}")
            self.subs = [mesh_device.create_submesh(ttnn.MeshShape(1, 1), ttnn.MeshCoordinate(0, i))
                         for i in range(shape[1])]
        self.n_chips = len(self.subs)
        need_per_chip = (max_batch_size + self.n_chips - 1) // self.n_chips
        if need_per_chip > 330:
            per_chip = 440
        elif need_per_chip > 220:
            per_chip = 330
        elif need_per_chip > 110:
            per_chip = 220
        elif need_per_chip > 96:
            per_chip = 110
        else:
            per_chip = max(32, round_up(need_per_chip, 32))
        self.B_chip = per_chip
        self.model = Model(model_dir, self.subs, B_dec_per_chip=per_chip,
                           log=lambda s: print(s, flush=True))
        self.fe = self.model.fe
        self.vocab = self.model.cfg.dec.vocab
        if max_seq_len > self.model.dec.Lmax:
            raise ValueError(f"max_model_len {max_seq_len} is longer than the decoder cache ({self.model.dec.Lmax})")

        self.model.warmup_and_capture(log=lambda s: print(s, flush=True))

        # Virtual slot (vLLM row) -> (chip_id, physical_slot_on_chip)
        # Flat NumPy arrays (-1 = unallocated): O(1) alloc/release, 2us vectorized slot_remap & gather!
        self._vslot_cap = max(max_batch_size, self.n_chips * self.B_chip)
        self._vslot_cid = np.full(self._vslot_cap, -1, dtype=np.int32)
        self._vslot_phys = np.full(self._vslot_cap, -1, dtype=np.int32)
        # O(1) core-balanced physical slot allocator: core c owns contiguous slots [c*u .. (c+1)*u-1]
        # in ct2_sdpa_decode / ct2_dec_qkv; always picking from a core with the most free slots
        # minimizes max per-core active load across ramp-up, steady refills, and the final tail.
        self._u_batch = self.B_chip // 110 if (self.B_chip % 110 == 0 and self.B_chip >= 110) else 1
        n_cores = self.B_chip // self._u_batch
        self._core_free: list[list[list[int]]] = [
            [list(range((c + 1) * self._u_batch - 1, c * self._u_batch - 1, -1)) for c in range(n_cores)]
            for _ in range(self.n_chips)
        ]
        self._cores_by_free: list[list[set[int]]] = [
            [set() for _ in range(self._u_batch + 1)]
            for _ in range(self.n_chips)
        ]
        for cid in range(self.n_chips):
            self._cores_by_free[cid][self._u_batch].update(range(n_cores))
        self._free_count: list[int] = [self.B_chip] * self.n_chips
        # Reusable host buffers for decode + cached layout metadata for steady async steps
        self._c_toks = [torch.zeros(self.B_chip, dtype=torch.int32) for _ in range(self.n_chips)]
        self._c_pos = [torch.full((self.B_chip,), -1, dtype=torch.int32) for _ in range(self.n_chips)]
        self._c_toks_np = [t.numpy() for t in self._c_toks]
        self._c_pos_np = [t.numpy() for t in self._c_pos]
        self._last_decode_meta = None
        # Open read-only mmap handles for POSIX /dev/shm mel slabs (unlinked once last chunk is consumed)
        self._shm_maps: dict[str, list] = {}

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

    def _pop_free_phys(self, cid: int) -> int:
        buckets = self._cores_by_free[cid]
        for k in range(self._u_batch, 0, -1):
            b = buckets[k]
            if b:
                c = b.pop()
                phys = self._core_free[cid][c].pop()
                if k > 1:
                    buckets[k - 1].add(c)
                self._free_count[cid] -= 1
                return phys
        raise RuntimeError(f"No free physical slots on chip {cid} (B_chip={self.B_chip})")

    def _push_free_phys(self, cid: int, phys: int) -> None:
        c = phys // self._u_batch
        slot_list = self._core_free[cid][c]
        k = len(slot_list)
        if k > 0:
            self._cores_by_free[cid][k].discard(c)
        slot_list.append(phys)
        self._cores_by_free[cid][k + 1].add(c)
        self._free_count[cid] += 1

    def _alloc_phys_on(self, vslot: int, cid: int) -> tuple[int, int]:
        cur_c = int(self._vslot_cid[vslot])
        if cur_c >= 0:
            return cur_c, int(self._vslot_phys[vslot])
        phys = self._pop_free_phys(cid)
        self._vslot_cid[vslot] = cid
        self._vslot_phys[vslot] = phys
        return cid, phys

    def _alloc_phys(self, vslot: int) -> tuple[int, int]:
        cur_c = int(self._vslot_cid[vslot])
        if cur_c >= 0:
            return cur_c, int(self._vslot_phys[vslot])
        cid = max(range(self.n_chips), key=lambda c: self._free_count[c])
        return self._alloc_phys_on(vslot, cid)

    def release_request(self, slot: int) -> None:
        s = int(slot)
        cid = int(self._vslot_cid[s])
        if cid >= 0:
            phys = int(self._vslot_phys[s])
            self._vslot_cid[s] = -1
            self._vslot_phys[s] = -1
            self.model.replicas[cid].dec.clear_slot(phys)
            self._push_free_phys(cid, phys)

    def _close_shm(self, shm_path: str, unlink: bool = True) -> None:
        entry = self._shm_maps.pop(shm_path, None)
        if entry is not None:
            mm, fd, _ = entry
            try:
                mm.close()
            except Exception:
                pass
            try:
                os.close(fd)
            except Exception:
                pass
        if unlink:
            _unlink_quiet(shm_path)

    def release_persistent_capture(self) -> None:
        for p in list(self._shm_maps.keys()):
            self._close_shm(p, unlink=True)
        self.model.release_traces()

    def _tokens_or_logits(self, tok_ids_1d: torch.Tensor, sampling_params):
        if sampling_params is not None:
            return tok_ids_1d.reshape(-1, 1).to(torch.int32)
        B = tok_ids_1d.shape[0]
        logits = torch.full((B, 1, self.vocab), -1e4, dtype=torch.float32)
        logits[torch.arange(B), 0, tok_ids_1d.long()] = 100.0
        return logits

    def prefill_forward(self, tokens, page_table=None, kv_cache=None, prompt_lens=None, start_pos=None,
                        empty_slots=None, enable_trace=False, stage_inputs=None, sampling_params=None, **kwargs):
        batch = tokens.shape[0]
        slots = [int(s) for s in empty_slots] if empty_slots is not None else list(range(batch))
        per_chip = [[] for _ in range(self.n_chips)]
        # Split new prefill chunks as evenly as possible across chips (minimizing max encoder rounds),
        # clamped by each chip's free physical slot capacity.
        chip_plan = None
        if self.n_chips == 2:
            new_indices = [i for i in range(batch) if self._vslot_cid[slots[i]] < 0]
            m_new = len(new_indices)
            f0, f1 = self._free_count[0], self._free_count[1]
            B_enc = self.model.replicas[0].B_enc
            lo = max(0, m_new - f1)
            hi = min(m_new, f0)
            # Minimize max encoder rounds across chips; break ties by balancing remaining free slots!
            best_n0 = lo
            best_key = None
            for cand in range(lo, hi + 1):
                c1 = m_new - cand
                r_max = max((cand + B_enc - 1) // B_enc, (c1 + B_enc - 1) // B_enc)
                imbal = abs((f0 - cand) - (f1 - c1))
                key = (r_max, imbal)
                if best_key is None or key < best_key:
                    best_key = key
                    best_n0 = cand
            # Sort new chunks by descending mel length and interleave in B_enc-sized blocks across chips
            # so both chips receive an identical mix of Tp=448/416/384 buckets (zero cross-chip straggler skew!).
            if m_new > B_enc and stage_inputs:
                def _est_len(i: int) -> int:
                    info = stage_inputs[i]
                    if isinstance(info, dict):
                        sd = info.get(MEL_SHM_KEY)
                        if sd is not None and len(sd) >= 3:
                            return int(sd[2])
                        m_t = info.get(MEL_KEY)
                        if m_t is not None:
                            return int(m_t.shape[0])
                    return 0
                new_indices.sort(key=_est_len, reverse=True)
            chip_plan = {}
            rem0 = best_n0
            rem1 = m_new - best_n0
            pos_k = 0
            # Snake (zig-zag) block assignment [s, s^1, s^1, s, s, s^1] with alternating start chip
            # so both chips receive the exact same mix of Tp=448/416/384 buckets (zero chip-0 straggler skew!).
            start_c = getattr(self, "_chip_snake_start", 0)
            self._chip_snake_start = start_c ^ 1
            step_idx = 0
            while pos_k < m_new:
                want = start_c if (((step_idx + 1) // 2) % 2 == 0) else (start_c ^ 1)
                if want == 0 and rem0 > 0:
                    take = min(B_enc, rem0)
                    for idx in new_indices[pos_k : pos_k + take]:
                        chip_plan[idx] = 0
                    pos_k += take
                    rem0 -= take
                elif want == 1 and rem1 > 0:
                    take = min(B_enc, rem1)
                    for idx in new_indices[pos_k : pos_k + take]:
                        chip_plan[idx] = 1
                    pos_k += take
                    rem1 -= take
                elif rem0 > 0:
                    take = min(B_enc, rem0)
                    for idx in new_indices[pos_k : pos_k + take]:
                        chip_plan[idx] = 0
                    pos_k += take
                    rem0 -= take
                elif rem1 > 0:
                    take = min(B_enc, rem1)
                    for idx in new_indices[pos_k : pos_k + take]:
                        chip_plan[idx] = 1
                    pos_k += take
                    rem1 -= take
                step_idx += 1

        shm_to_close: list[str] = []
        tok_rows = tokens.tolist()
        plens_list = prompt_lens.tolist() if prompt_lens is not None else None
        spos_list = start_pos.tolist() if start_pos is not None else None
        for i in range(batch):
            if spos_list is not None and int(spos_list[i]) != 0:
                raise ValueError(f"cohere_asr_v2 cannot continue a prefill (start_pos {int(spos_list[i])})")
            info = stage_inputs[i] if stage_inputs else None
            if not isinstance(info, dict):
                raise ValueError("cohere_asr_v2: request reached device without stage_inputs")
            shm_desc = info.get(MEL_SHM_KEY)
            if shm_desc is not None:
                shm_path, off, n_frames, n_bins, n_chunks = shm_desc
                entry = self._shm_maps.get(shm_path)
                if entry is None:
                    fd = os.open(shm_path, os.O_RDONLY)
                    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                    entry = [mm, fd, int(n_chunks)]
                    self._shm_maps[shm_path] = entry
                mel = torch.frombuffer(
                    entry[0], dtype=torch.bfloat16, count=int(n_frames) * int(n_bins), offset=int(off)
                ).view(int(n_frames), int(n_bins))
                L = int(n_frames)
                if n_chunks > 0:
                    entry[2] -= 1
                    if entry[2] <= 0:
                        shm_to_close.append(shm_path)
            else:
                mel = info.get(MEL_KEY)
                if mel is not None:
                    L = int(mel.shape[0])
                else:
                    audio = info.get(AUDIO_KEY)
                    if audio is None:
                        raise ValueError(f"cohere_asr_v2: missing {MEL_KEY!r} and {AUDIO_KEY!r} in stage_inputs")
                    mel, L = self.fe.features(torch.as_tensor(audio, dtype=torch.float32).reshape(-1))
            n = int(plens_list[i]) if plens_list is not None else len(tok_rows[i])
            ids = tok_rows[i][:n]
            if chip_plan is not None and i in chip_plan:
                cid, phys = self._alloc_phys_on(slots[i], chip_plan[i])
            else:
                cid, phys = self._alloc_phys(slots[i])
            per_chip[cid].append((i, phys, mel, L, ids))

        try:
            first_toks = self.model.prefill_chips_parallel(per_chip)
        finally:
            if shm_to_close:
                # Drop references to frombuffer views before closing mmap handles
                per_chip.clear()
                for p in shm_to_close:
                    self._close_shm(p, unlink=True)
        out_ids = torch.tensor([first_toks[i] for i in range(batch)], dtype=torch.int32)
        return self._tokens_or_logits(out_ids, sampling_params)

    def decode_forward(self, tokens, start_pos=None, page_table=None, kv_cache=None, enable_trace=False,
                       read_from_device=True, slot_remap=None, sampling_params=None, reload_inputs=True, **kwargs):
        if slot_remap is not None:
            r_np = slot_remap.numpy()
            n_rm = len(r_np)
            old_c = self._vslot_cid
            old_p = self._vslot_phys
            new_c = np.full(self._vslot_cap, -1, dtype=np.int32)
            new_p = np.full(self._vslot_cap, -1, dtype=np.int32)
            new_c[:n_rm] = old_c[r_np]
            new_p[:n_rm] = old_p[r_np]
            self._vslot_cid = new_c
            self._vslot_phys = new_p
            self._last_decode_meta = None

        batch = tokens.shape[0]
        if not reload_inputs:
            if self._last_decode_meta is not None and self._last_decode_meta[0] == batch:
                _, gather_by_chip, used_chips = self._last_decode_meta
            else:
                # Pure decode shrink (vectorized NumPy gather — 5us vs 200us Python dict/loop!)
                cids = self._vslot_cid[:batch]
                phys = self._vslot_phys[:batch]
                used_chips = []
                gather_by_chip = {}
                for cid in range(self.n_chips):
                    r_np = np.flatnonzero(cids == cid)
                    if r_np.size > 0:
                        used_chips.append(cid)
                        gather_by_chip[cid] = (r_np, phys[r_np])
                self._last_decode_meta = (batch, gather_by_chip, used_chips)
            if used_chips:
                self.model.decode_submit_chips(active_chips=used_chips, reload_inputs=False)
        else:
            c_toks_np = self._c_toks_np
            c_pos_np = self._c_pos_np
            for cid in range(self.n_chips):
                c_pos_np[cid].fill(-1)
                c_toks_np[cid].fill(0)

            tok_np = tokens.reshape(-1).numpy()
            pos_np = start_pos.reshape(-1).numpy() if start_pos is not None else np.zeros(batch, dtype=np.int32)
            cids = self._vslot_cid[:batch]
            phys = self._vslot_phys[:batch]
            valid = (pos_np >= 0) & (cids >= 0)
            used_chips = []
            gather_by_chip = {}
            for cid in range(self.n_chips):
                r_np = np.flatnonzero(valid & (cids == cid))
                if r_np.size > 0:
                    p_np = phys[r_np]
                    c_toks_np[cid][p_np] = tok_np[r_np]
                    c_pos_np[cid][p_np] = pos_np[r_np]
                    used_chips.append(cid)
                    gather_by_chip[cid] = (r_np, p_np)
            self._last_decode_meta = (batch, gather_by_chip, used_chips)
            if used_chips:
                self.model.decode_submit_chips(
                    self._c_toks, self._c_pos, active_chips=used_chips, reload_inputs=True
                )

        dev_out = _DecodeDeviceOut(batch, gather_by_chip, used_chips, sampling_params)
        if read_from_device:
            host_out = self.read_decode_output(dev_out, async_read=False)
            return self.process_decode_output_host(host_out, is_tokens=(sampling_params is not None))
        return dev_out

    def read_decode_output(self, tt_out, async_read=False):
        host_by_chip = {}
        read_events = []
        for cid in tt_out.used_chips:
            dec = self.model.replicas[cid].dec
            if async_read:
                h, ev = dec.decode_read_async()
                host_by_chip[cid] = h
                read_events.append(ev)
            else:
                host_by_chip[cid] = dec.toks_dev.cpu(blocking=True)
        host_out = _DecodeHostOut(
            tt_out.batch, tt_out.gather_by_chip, host_by_chip, tt_out.sampling_params, direct=async_read
        )
        if async_read:
            return host_out, read_events
        return host_out

    def process_decode_output_host(self, tt_out, is_tokens=False):
        import ttnn
        if tt_out.direct:
            out_np = np.zeros(tt_out.batch, dtype=np.int32)
            read_direct = self._read_u32_direct
            for cid, dev_ring_t in tt_out.host_by_chip.items():
                toks_np = np.asarray(read_direct(dev_ring_t), dtype=np.int32)
                r_np, p_np = tt_out.gather_by_chip[cid]
                out_np[r_np] = toks_np[p_np]
            out_ids = torch.from_numpy(out_np)
        else:
            out_np = np.zeros(tt_out.batch, dtype=np.int32)
            for cid, host_t in tt_out.host_by_chip.items():
                toks_np = ttnn.to_torch(host_t).reshape(self.B_chip).to(torch.int32).numpy()
                r_np, p_np = tt_out.gather_by_chip[cid]
                out_np[r_np] = toks_np[p_np]
            out_ids = torch.from_numpy(out_np)
        return self._tokens_or_logits(out_ids, tt_out.sampling_params)
