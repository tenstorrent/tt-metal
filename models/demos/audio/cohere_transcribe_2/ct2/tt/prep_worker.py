# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Isolated multiprocessing worker for host audio preprocessing (ct2/frontend.py).

Keeps heavy log-mel STFT computation off APIServer's Python GIL without importing
vLLM, transformers, or ttnn. Audio WAV bytes arrive via a pre-mapped /dev/shm
input ring and BF16 mel spectrograms are written to each worker's own persistent
/dev/shm output ring (zero pipe serialization, zero cross-process locks).
"""
import atexit
import ctypes
import mmap
import os
import signal

import torch

_SHM_DIR = "/dev/shm"
_WORKER_RING_SIZE = 512 * 1024 * 1024  # 512 MiB per worker (~7x = 3.5 GiB virtual, ~320 MiB used/pass)

_FE = None
_MAX_LEN = 512
_OUT_PATH: str | None = None
_OUT_FD: int = -1
_OUT_MM: mmap.mmap | None = None
_OUT_POS: int = 0
_IN_MAPS: dict[str, tuple[int, mmap.mmap]] = {}


def _unlink_quiet(path: str | None) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def _cleanup_worker() -> None:
    global _OUT_PATH, _OUT_FD, _OUT_MM, _OUT_POS
    path, fd, mm = _OUT_PATH, _OUT_FD, _OUT_MM
    _OUT_PATH, _OUT_FD, _OUT_MM, _OUT_POS = None, -1, None, 0
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass
    if fd >= 0:
        try:
            os.close(fd)
        except Exception:
            pass
    _unlink_quiet(path)
    for in_fd, in_mm in list(_IN_MAPS.values()):
        try:
            in_mm.close()
        except Exception:
            pass
        try:
            os.close(in_fd)
        except Exception:
            pass
    _IN_MAPS.clear()


def _on_sigterm(signum, frame) -> None:
    _cleanup_worker()
    os._exit(0)


def worker_init(model_dir: str, cpus: list[int] | None = None, nice_inc: int = 10) -> None:
    """Initialize one isolated audio preprocessing worker process."""
    global _FE, _MAX_LEN, _OUT_PATH, _OUT_FD, _OUT_MM, _OUT_POS
    # Ensure Linux terminates this worker immediately if APIServer dies for any reason.
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass
    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)
    atexit.register(_cleanup_worker)

    if cpus:
        try:
            os.sched_setaffinity(0, set(cpus))
        except Exception:
            pass
    if nice_inc > 0:
        try:
            os.nice(nice_inc)
        except Exception:
            pass
    torch.set_num_threads(1)

    from ct2.config import ModelCfg
    from ct2.frontend import FrontEnd

    _FE = FrontEnd(model_dir)
    _MAX_LEN = ModelCfg.load(model_dir).max_length

    if os.path.isdir(_SHM_DIR):
        path = f"{_SHM_DIR}/ct2_mel_ring_{os.getpid()}.bin"
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            os.ftruncate(fd, _WORKER_RING_SIZE)
            mm = mmap.mmap(fd, _WORKER_RING_SIZE, access=mmap.ACCESS_WRITE)
        except Exception:
            os.close(fd)
            _unlink_quiet(path)
            raise
        _OUT_PATH = path
        _OUT_FD = fd
        _OUT_MM = mm
        _OUT_POS = 0


def worker_prepare_shm(
    wav_path: str,
    wav_off: int,
    wav_len: int,
    language: str | None,
    transcript_mode: str = "verbatim",
):
    """Load WAV from shared ring, run unmodified ct2.frontend, write BF16 mels to worker ring."""
    global _OUT_POS
    entry = _IN_MAPS.get(wav_path)
    if entry is None:
        fd = os.open(wav_path, os.O_RDONLY)
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        entry = (fd, mm)
        _IN_MAPS[wav_path] = entry
    raw_bytes = entry[1][wav_off : wav_off + wav_len]

    fe = _FE
    prompt = fe.prompt_ids(language, transcript_mode)
    try:
        wav = fe.load_audio(raw_bytes)
    except Exception as err:
        raise ValueError(f"Invalid or unsupported audio file: {err}") from err
    if wav.size == 0:
        raise ValueError("The audio file must contain audio samples.")
    duration_s = len(wav) / fe.sr
    max_tokens = _MAX_LEN - len(prompt)
    prompt_list = list(prompt)
    chunks = fe.split_chunks(wav)
    if not chunks:
        return duration_s, language, prompt_list, max_tokens, []

    nvs = [(len(ch) + (fe.n_fft // 2) * 2 - fe.n_fft) // fe.hop for ch in chunks]
    total_bytes = sum(nv * fe.n_mels * 2 for nv in nvs)
    if _OUT_MM is None or total_bytes > (_WORKER_RING_SIZE // 2):
        raise RuntimeError(f"Worker mel ring cannot hold {total_bytes} bytes")
    if _OUT_POS + total_bytes > _WORKER_RING_SIZE:
        _OUT_POS = 0
    off = _OUT_POS
    _OUT_POS = (off + total_bytes + 4095) & ~4095

    out_chunks = []
    mm = _OUT_MM
    out_path = _OUT_PATH
    for ch in chunks:
        mel, _ = fe.features(ch)
        n_frames = int(mel.shape[0])
        n_bins = int(mel.shape[1])
        numel = n_frames * n_bins
        dst = torch.frombuffer(mm, dtype=torch.bfloat16, count=numel, offset=off).view(n_frames, n_bins)
        dst.copy_(mel)
        out_chunks.append((out_path, off, n_frames, n_bins))
        off += numel * 2
    return duration_s, language, prompt_list, max_tokens, out_chunks
