#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""High-throughput OpenAI-compatible transcription server for Cohere Transcribe 2 on two Blackhole processors.

Architecture:
- High-backlog ThreadingHTTPServer (backlog=512, 256KB read buffer) + zero-copy memoryview multipart parser.
- Pre-forked 4-worker zero-copy MAP_SHARED mmap frontend pool:
  * WAV uploads copied directly into anonymous shared mmap slots (zero pickle IPC of 40MB WAVs).
  * Workers stream extracted log-mel chunks directly into anonymous shared mmap slots (zero pickle IPC
    of 34MB mel tensors) and notify the device queue per chunk, so encoding starts before a whole file is featurized.
- Single main device thread running 1x2 SPMD batched encoder (B_enc=55 per processor = 110 chunks/batch) and
  continuous-batched traced decoder (B_dec=550 per processor = 1100 chunks concurrently) with LPT scheduling.
"""
import argparse
import io
import json
import mmap
import multiprocessing as mp
import os
import queue
import re
import signal
import sys
import threading
import time
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

READY = threading.Event()
STOP = threading.Event()

WAV_SLOTS = 12
WAV_SLOT_BYTES = 64 * 1024 * 1024  # 64 MB per slot (handles >30 min 16kHz WAVs)
MEL_SLOTS = 1280
MEL_ROWS = 3584
MEL_COLS = 128
MEL_SLOT_BYTES = MEL_ROWS * MEL_COLS * 2  # bfloat16


class _MemViewIO(io.RawIOBase):
    """Zero-copy read-only file-like wrapper over a memoryview slice (avoids 40MB BytesIO copy per WAV)."""
    def __init__(self, mv):
        self._mv = mv
        self._pos = 0
        self._len = len(mv)

    def readable(self):
        return True

    def seekable(self):
        return True

    def readinto(self, b):
        n = min(len(b), self._len - self._pos)
        if n <= 0:
            return 0
        b[:n] = self._mv[self._pos:self._pos + n]
        self._pos += n
        return n

    def read(self, size=-1):
        if size is None or size < 0:
            res = self._mv[self._pos:].tobytes()
            self._pos = self._len
            return res
        n = min(size, self._len - self._pos)
        if n <= 0:
            return b""
        res = self._mv[self._pos:self._pos + n].tobytes()
        self._pos += n
        return res

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self._pos = max(0, offset)
        elif whence == io.SEEK_CUR:
            self._pos = max(0, self._pos + offset)
        elif whence == io.SEEK_END:
            self._pos = max(0, self._len + offset)
        return self._pos

    def tell(self):
        return self._pos


class _FastMelExtractor:
    """L2-cache-tiled zero-allocation log-mel extractor, 100% FP32/BF16 bit-exact with FrontEnd.features()."""

    def __init__(self, fe):
        from ct2.frontend import EPSILON, LOG_ZERO_GUARD_VALUE
        self.fe = fe
        self.n_fft = fe.n_fft
        self.hop = fe.hop
        self.pad_h = fe.n_fft // 2
        self.preemph = fe.preemph
        self.dither = fe.dither
        self.eps = EPSILON
        self.log_guard = LOG_ZERO_GUARD_VALUE
        self.mel_f = fe.mel_filters.contiguous()
        self.win_full = torch.zeros(fe.n_fft, dtype=torch.float32)
        pw = (fe.n_fft - fe.win) // 2
        self.win_full[pw:pw + fe.win] = torch.hann_window(fe.win, periodic=False, dtype=torch.float32)
        self.TILE = 256
        self.x_buf = torch.zeros(600000 + 2 * self.pad_h, dtype=torch.float32)
        self.tmp_buf = torch.empty(600000, dtype=torch.float32)
        self.fr_buf = torch.empty((self.TILE, fe.n_fft), dtype=torch.float32)
        self.mag_buf = torch.empty((self.TILE, fe.n_fft // 2 + 1), dtype=torch.float32)
        self.mel_T_buf = torch.empty((fe.n_mels, 4096), dtype=torch.float32)

    def __call__(self, wav):
        w = torch.as_tensor(wav, dtype=torch.float32)
        n = int(w.shape[0])
        nv = (n + self.pad_h * 2 - self.n_fft) // self.hop
        if nv <= 1:
            return self.fe.features(wav)
        if n + 2 * self.pad_h > self.x_buf.shape[0]:
            self.x_buf = torch.zeros(n + 2 * self.pad_h, dtype=torch.float32)
            self.tmp_buf = torch.empty(n, dtype=torch.float32)
        x = self.x_buf[:n + 2 * self.pad_h]
        x[:self.pad_h].zero_()
        x[self.pad_h + n:].zero_()
        mid = x[self.pad_h:self.pad_h + n]
        if self.dither > 0 and n > 0:
            g = torch.Generator(device="cpu")
            g.manual_seed(n)
            torch.randn(n, dtype=torch.float32, generator=g, out=mid)
            mid.mul_(self.dither).add_(w)
        else:
            mid.copy_(w)
        if self.preemph is not None and n > 1:
            prev = self.tmp_buf[:n - 1]
            prev.copy_(mid[:-1])
            prev.mul_(self.preemph)
            mid[1:].sub_(prev)
        frames_all = x.unfold(0, self.n_fft, self.hop)[:nv]
        if nv > self.mel_T_buf.shape[1]:
            self.mel_T_buf = torch.empty((self.fe.n_mels, nv), dtype=torch.float32)
        mel_T = self.mel_T_buf[:, :nv]
        T = self.TILE
        for s in range(0, nv, T):
            e = min(s + T, nv)
            k = e - s
            fr = self.fr_buf[:k]
            torch.mul(frames_all[s:e], self.win_full, out=fr)
            spec = torch.fft.rfft(fr, n=self.n_fft, dim=-1)
            mag = self.mag_buf[:k]
            torch.mul(spec.real, spec.real, out=mag)
            mag.add_(spec.imag * spec.imag)
            mag.sqrt_().square_()
            torch.mm(self.mel_f, mag.t(), out=mel_T[:, s:e])
        mel_T.add_(self.log_guard).log_()
        mel_T.sub_(mel_T.sum(dim=1, keepdim=True).div_(nv))
        std = mel_T.square().sum(dim=1, keepdim=True).div_(nv - 1).sqrt_().add_(self.eps)
        mel_T.div_(std)
        return mel_T.t(), nv


def _fe_worker_loop(model_dir, wav_mm, mel_mm, req_q, wav_free_q, mel_free_q, res_q):
    """Forked worker process: reads WAV from shared mmap, streams log-mel chunks into shared mmap."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    torch.set_num_threads(1)

    from ct2.frontend import FrontEnd
    fe = FrontEnd(model_dir)
    fast_feat = _FastMelExtractor(fe)

    wav_mv = memoryview(wav_mm)
    mel_np = np.frombuffer(mel_mm, dtype=np.uint16).reshape(MEL_SLOTS, MEL_ROWS, MEL_COLS)
    mel_slab = torch.from_numpy(mel_np).view(torch.bfloat16)

    while True:
        task = req_q.get()
        if task is None:
            break
        req_id, wav_slot, payload_off, payload_len = task
        try:
            if wav_slot >= 0:
                off = wav_slot * WAV_SLOT_BYTES + payload_off
                with _MemViewIO(wav_mv[off:off + payload_len]) as bio:
                    audio = fe.load_audio(bio)
                wav_free_q.put(wav_slot)
                wav_slot = -1
            else:
                audio = fe.load_audio(payload_off)
                payload_off = None
            dur = len(audio) / 16000.0
            chunks = fe.split_chunks(audio)
            del audio
            n_chunks = len(chunks)
            res_q.put(("meta", req_id, dur, n_chunks))

            for ci, ch in enumerate(chunks):
                mel, L = fast_feat(ch)
                nc = min(int(mel.shape[0]), MEL_ROWS)
                mslot = mel_free_q.get()
                if nc > 0:
                    mel_slab[mslot, :nc, :] = mel[:nc].bfloat16()
                res_q.put(("chunk", req_id, ci, mslot, nc, int(L)))
        except Exception as err:
            if wav_slot >= 0:
                wav_free_q.put(wav_slot)
            res_q.put(("err", req_id, type(err).__name__, str(err)))


class ShmFrontEndPool:
    """Zero-copy MAP_SHARED mmap multi-process frontend pool forked before ttnn initialization."""

    def __init__(self, model_dir, num_workers=5):
        self.wav_mm = mmap.mmap(-1, WAV_SLOTS * WAV_SLOT_BYTES, flags=mmap.MAP_SHARED)
        self.mel_mm = mmap.mmap(-1, MEL_SLOTS * MEL_SLOT_BYTES, flags=mmap.MAP_SHARED)
        # Pre-fault shared slabs once before the server reports ready (eliminates page-fault storms during burst!)
        np.frombuffer(self.wav_mm, dtype=np.uint8)[::4096] = 0
        np.frombuffer(self.mel_mm, dtype=np.uint8)[::4096] = 0
        self.wav_mv = memoryview(self.wav_mm)
        self.mel_np = np.frombuffer(self.mel_mm, dtype=np.uint16).reshape(MEL_SLOTS, MEL_ROWS, MEL_COLS)
        self.mel_slab = torch.from_numpy(self.mel_np).view(torch.bfloat16)

        ctx = mp.get_context("fork")
        self.req_q = ctx.Queue()
        self.wav_free_q = ctx.Queue()
        self.mel_free_q = ctx.Queue()
        self.res_q = ctx.Queue()

        for i in range(WAV_SLOTS):
            self.wav_free_q.put(i)
        for i in range(MEL_SLOTS):
            self.mel_free_q.put(i)

        self.workers = []
        for _ in range(num_workers):
            p = ctx.Process(
                target=_fe_worker_loop,
                args=(model_dir, self.wav_mm, self.mel_mm, self.req_q, self.wav_free_q, self.mel_free_q, self.res_q),
                daemon=True,
            )
            p.start()
            self.workers.append(p)

        self._lock = threading.Lock()
        self._next_id = 1
        self._pending = {}  # req_id -> dict
        self._model = None
        self._disp_thr = None

    def attach_model(self, model):
        self._model = model
        self._disp_thr = threading.Thread(target=self._dispatch_results, daemon=True)
        self._disp_thr.start()

    def _dispatch_results(self):
        from ct2.model import ChunkJob
        model = self._model
        mel_slab = self.mel_slab
        mel_free_q = self.mel_free_q

        while True:
            msg = self.res_q.get()
            if msg is None:
                break
            kind = msg[0]
            req_id = msg[1]
            with self._lock:
                st = self._pending.get(req_id)
            if st is None:
                if kind == "chunk":
                    mel_free_q.put(msg[3])
                continue

            if kind == "meta":
                _, _, dur, n_chunks = msg
                st["dur"] = dur
                st["n_chunks"] = n_chunks
                st["texts"] = [None] * n_chunks
                if n_chunks == 0:
                    with self._lock:
                        self._pending.pop(req_id, None)
                    model.fe_exit()
                    st["out_q"].put(("", dur, st["language"]))
            elif kind == "chunk":
                _, _, ci, mslot, nc, L = msg
                mel_view = mel_slab[mslot, :nc, :]
                st["enqueued"] += 1
                is_last = (st["enqueued"] == st["n_chunks"])

                def _make_done(state, idx):
                    def _on_done(ids):
                        txt = model.fe.decode(ids)
                        finished = False
                        with state["lock"]:
                            state["texts"][idx] = txt
                            state["done_count"] += 1
                            if state["done_count"] == state["n_chunks"]:
                                finished = True
                        if finished:
                            final_text = model.fe.join(state["texts"], state["language"])
                            dt = time.perf_counter() - state["t0"]
                            dur = state["dur"]
                            print(f"request: {dur:.1f}s audio, lang {state['language']}, {state['n_chunks']} chunk(s), "
                                  f"{dt:.2f}s ({dur / max(dt, 1e-6):.1f}x){' stream' if state['stream'] else ''}", flush=True)
                            state["out_q"].put((final_text, dur, state["language"]))
                    return _on_done

                on_tok = None
                if st["stream"] and st["n_chunks"] == 1:
                    on_tok = lambda cur, oq=st["out_q"]: oq.put(model.fe.decode(cur))

                def _make_rel(slot):
                    return lambda: mel_free_q.put(slot)

                model.chunk_queue.put(ChunkJob(
                    mel_view, L, st["prompt"],
                    on_done=_make_done(st, ci),
                    on_token=on_tok,
                    release=_make_rel(mslot),
                ))

                if is_last:
                    with self._lock:
                        self._pending.pop(req_id, None)
                    model.fe_exit()
            elif kind == "err":
                _, _, etype, emsg = msg
                with self._lock:
                    self._pending.pop(req_id, None)
                model.fe_exit()
                print(f"request failed: {etype}({emsg!r})", file=sys.stderr, flush=True)
                st["out_q"].put(RuntimeError(f"{etype}: {emsg}"))

    def submit_slot(self, wslot, rel_off, length, language, mode, out_q, stream, t0):
        """Zero-copy submit when HTTP handler already read directly into wav_mm[wslot] (0 copies, 0 page faults!)."""
        model = self._model
        prompt = model.fe.prompt_ids(language, mode)
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._pending[req_id] = {
                "t0": t0,
                "language": language,
                "prompt": prompt,
                "out_q": out_q,
                "stream": stream,
                "dur": 0.0,
                "n_chunks": -1,
                "enqueued": 0,
                "done_count": 0,
                "texts": None,
                "lock": threading.Lock(),
            }
        self.req_q.put((req_id, wslot, rel_off, length))

    def submit(self, raw_mv, language, mode, out_q, stream, t0):
        model = self._model
        prompt = model.fe.prompt_ids(language, mode)
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._pending[req_id] = {
                "t0": t0,
                "language": language,
                "prompt": prompt,
                "out_q": out_q,
                "stream": stream,
                "dur": 0.0,
                "n_chunks": -1,
                "enqueued": 0,
                "done_count": 0,
                "texts": None,
                "lock": threading.Lock(),
            }
        n = len(raw_mv)
        if n <= WAV_SLOT_BYTES:
            wslot = self.wav_free_q.get()
            off = wslot * WAV_SLOT_BYTES
            self.wav_mv[off:off + n] = raw_mv
            self.req_q.put((req_id, wslot, 0, n))
        else:
            self.req_q.put((req_id, -1, bytes(raw_mv), 0))

    def shutdown(self):
        for _ in self.workers:
            try:
                self.req_q.put_nowait(None)
            except Exception:
                pass
        for p in self.workers:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
        if self._disp_thr is not None:
            try:
                self.res_q.put_nowait(None)
            except Exception:
                pass
            self._disp_thr.join(timeout=2.0)
        try:
            self.wav_mv.release()
        except Exception:
            pass
        try:
            self.wav_mm.close()
        except Exception:
            pass
        try:
            self.mel_mm.close()
        except Exception:
            pass


def parse_multipart_mmap(ctype, mm, base_off, length):
    """Zero-copy multipart/form-data parser directly over mmap[base_off:base_off+length] (returns (fields, file_spans))."""
    m = re.search(r'boundary=(?:"([^"]+)"|([^\s;]+))', ctype, re.IGNORECASE)
    if not m:
        raise ValueError("expected multipart/form-data with boundary")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delim = b"--" + boundary
    fields, files = {}, {}
    end = base_off + length
    pos = mm.find(delim, base_off, end)
    if pos < 0:
        raise ValueError("multipart boundary not found")
    pos += len(delim)
    while pos < end:
        if mm[pos:pos + 2] == b"--":
            break
        if mm[pos:pos + 2] == b"\r\n":
            pos += 2
        elif mm[pos:pos + 1] == b"\n":
            pos += 1
        hdr_end = mm.find(b"\r\n\r\n", pos, end)
        sep_len = 4
        if hdr_end < 0:
            hdr_end = mm.find(b"\n\n", pos, end)
            sep_len = 2
            if hdr_end < 0:
                break
        hdr_str = mm[pos:hdr_end].decode("latin-1", errors="replace")
        data_start = hdr_end + sep_len
        is_file_hint = ("filename=" in hdr_str) or ('name="file"' in hdr_str)
        next_pos = -1
        if is_file_hint and (end - data_start) > 65536:
            tail_start = max(data_start, end - 4096)
            cand = mm.find(b"\r\n" + delim, tail_start, end)
            if cand >= 0:
                next_pos = cand
        if next_pos < 0:
            next_pos = mm.find(b"\r\n" + delim, data_start, end)
        if next_pos < 0:
            next_pos = mm.find(b"\n" + delim, data_start, end)
            if next_pos < 0:
                next_pos = mm.find(delim, data_start, end)
                if next_pos < 0:
                    break
                data_end = next_pos
                pos = next_pos + len(delim)
            else:
                data_end = next_pos
                pos = next_pos + 1 + len(delim)
        else:
            data_end = next_pos
            pos = next_pos + 2 + len(delim)

        if "content-transfer-encoding" in hdr_str.lower() and "binary" not in hdr_str.lower() and "8bit" not in hdr_str.lower():
            return None, None  # signal fallback
        nm = re.search(r'\bname="([^"]+)"', hdr_str)
        if not nm:
            continue
        name = nm.group(1)
        is_file = ("filename=" in hdr_str) or (name == "file")
        if is_file:
            files[name] = (data_start - base_off, data_end - data_start)
        else:
            fields[name] = mm[data_start:data_end].decode("utf-8", errors="replace").strip()
    return fields, files


def parse_multipart(ctype, body):
    """Fast zero-copy multipart/form-data parser returning memoryview slices for file parts."""
    m = re.search(r'boundary=(?:"([^"]+)"|([^\s;]+))', ctype, re.IGNORECASE)
    if not m:
        raise ValueError("expected multipart/form-data with boundary")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delim = b"--" + boundary
    fields, files = {}, {}
    pos = body.find(delim)
    if pos < 0:
        raise ValueError("multipart boundary not found")
    pos += len(delim)
    n = len(body)
    mv = memoryview(body)
    while pos < n:
        if body[pos:pos + 2] == b"--":
            break
        if body[pos:pos + 2] == b"\r\n":
            pos += 2
        elif body[pos:pos + 1] == b"\n":
            pos += 1
        hdr_end = body.find(b"\r\n\r\n", pos)
        sep_len = 4
        if hdr_end < 0:
            hdr_end = body.find(b"\n\n", pos)
            sep_len = 2
            if hdr_end < 0:
                break
        hdr_bytes = body[pos:hdr_end]
        data_start = hdr_end + sep_len
        hdr_str = hdr_bytes.decode("latin-1", errors="replace")
        is_file_hint = ("filename=" in hdr_str) or ('name="file"' in hdr_str)
        # Fast path for large file uploads: boundary is almost always near the end of body (<4KB tail)
        next_pos = -1
        if is_file_hint and (n - data_start) > 65536:
            tail_start = max(data_start, n - 4096)
            cand = body.find(b"\r\n" + delim, tail_start)
            if cand >= 0:
                next_pos = cand
        if next_pos < 0:
            next_pos = body.find(b"\r\n" + delim, data_start)
        if next_pos < 0:
            next_pos = body.find(b"\n" + delim, data_start)
            if next_pos < 0:
                next_pos = body.find(delim, data_start)
                if next_pos < 0:
                    break
                data_end = next_pos
                pos = next_pos + len(delim)
            else:
                data_end = next_pos
                pos = next_pos + 1 + len(delim)
        else:
            data_end = next_pos
            pos = next_pos + 2 + len(delim)

        if "content-transfer-encoding" in hdr_str.lower() and "binary" not in hdr_str.lower() and "8bit" not in hdr_str.lower():
            return _parse_multipart_fallback(ctype, body)
        nm = re.search(r'\bname="([^"]+)"', hdr_str)
        if not nm:
            continue
        name = nm.group(1)
        is_file = ("filename=" in hdr_str) or (name == "file")
        if is_file:
            files[name] = mv[data_start:data_end]
        else:
            fields[name] = body[data_start:data_end].decode("utf-8", errors="replace").strip()
    return fields, files


def _parse_multipart_fallback(ctype, body):
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
    if not msg.is_multipart():
        raise ValueError("expected multipart/form-data")
    fields, files = {}, {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name is None:
            continue
        data = part.get_payload(decode=True) or b""
        if part.get_filename() is not None or name == "file":
            files[name] = memoryview(data)
        else:
            fields[name] = data.decode("utf-8", errors="replace").strip()
    return fields, files


class Deltas:
    def __init__(self):
        self.sent = ""

    def step(self, cur):
        cur = cur.rstrip().rstrip("\ufffd").rstrip()
        if len(cur) > len(self.sent) and cur.startswith(self.sent):
            d, self.sent = cur[len(self.sent):], cur
            return d
        return ""

    def finish(self, final):
        if not final.startswith(self.sent):
            return None
        d, self.sent = final[len(self.sent):], final
        return d


class HighBacklogHTTPServer(ThreadingHTTPServer):
    request_queue_size = 512
    allow_reuse_address = True
    daemon_threads = True


def make_handler(model, fe_pool):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        rbufsize = 256 * 1024

        def _send(self, code, payload, ctype="application/json"):
            body = payload if isinstance(payload, bytes) else payload.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _start_stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            return True

        def _event(self, event):
            try:
                self.wfile.write(b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()
            except OSError:
                pass

        def _error(self, code, msg):
            self._send(code, json.dumps({"error": {"message": msg, "type": "invalid_request_error" if code < 500 else "server_error"}}))

        def do_GET(self):
            if self.path == "/health":
                self._send(200 if READY.is_set() else 503, json.dumps({"status": "ok" if READY.is_set() else "loading"}))
            else:
                self._error(404, "not found")

        def do_POST(self):
            if self.path.split("?")[0] != "/v1/audio/transcriptions":
                self._error(404, "not found")
                return
            t0 = time.perf_counter()
            wslot = -1
            body = None
            raw_mv = None
            file_span = None
            model.fe_enter()
            try:
                n = int(self.headers.get("Content-Length", "0"))
                ctype = self.headers.get("Content-Type", "")
                if 0 < n <= WAV_SLOT_BYTES:
                    # Zero-copy fast path: read HTTP upload directly into pre-faulted shared wav_mm!
                    wslot = fe_pool.wav_free_q.get()
                    off = wslot * WAV_SLOT_BYTES
                    dst_mv = fe_pool.wav_mv[off:off + n]
                    got = 0
                    while got < n:
                        r = self.rfile.readinto(dst_mv[got:])
                        if not r:
                            break
                        got += r
                    dst_mv.release()
                    fields, fspans = parse_multipart_mmap(ctype, fe_pool.wav_mm, off, got)
                    if fields is None:
                        # Rare encoded transfer fallback
                        body = bytes(fe_pool.wav_mv[off:off + got])
                        fe_pool.wav_free_q.put(wslot)
                        wslot = -1
                        fields, files = _parse_multipart_fallback(ctype, body)
                        if "file" not in files or len(files["file"]) == 0:
                            raise ValueError("missing 'file'")
                        raw_mv = files.pop("file")
                    else:
                        if "file" not in fspans or fspans["file"][1] == 0:
                            raise ValueError("missing 'file'")
                        file_span = fspans["file"]
                else:
                    body = bytearray(n)
                    bmv = memoryview(body)
                    got = 0
                    while got < n:
                        r = self.rfile.readinto(bmv[got:])
                        if not r:
                            break
                        got += r
                    bmv.release()
                    if got < n:
                        del body[got:]
                    fields, files = parse_multipart(ctype, body)
                    if "file" not in files or len(files["file"]) == 0:
                        raise ValueError("missing 'file'")
                    raw_mv = files.pop("file")
                    del files
                fmt = fields.get("response_format", "json") or "json"
                if fmt not in ("json", "text", "verbose_json"):
                    raise ValueError(f"unsupported response_format {fmt!r}")
                language = fields.get("language") or None
                mode = fields.get("transcript_mode", "verbatim") or "verbatim"
                stream = (fields.get("stream", "") or "").lower() in ("true", "1")
                if stream and fmt != "json":
                    raise ValueError("stream=true needs response_format json")
            except Exception as err:
                model.fe_exit()
                if wslot >= 0:
                    fe_pool.wav_free_q.put(wslot)
                if raw_mv is not None:
                    raw_mv.release()
                self._error(400, str(err))
                return

            out = queue.Queue()
            try:
                if wslot >= 0:
                    rel_off, flen = file_span
                    fe_pool.submit_slot(wslot, rel_off, flen, language, mode, out, stream, t0)
                    wslot = -1  # ownership transferred to worker
                else:
                    fe_pool.submit(raw_mv, language, mode, out, stream, t0)
            except Exception as err:
                if wslot >= 0:
                    fe_pool.wav_free_q.put(wslot)
                model.fe_exit()
                self._error(400 if isinstance(err, ValueError) else 500, f"{type(err).__name__}: {err}")
                return
            finally:
                if raw_mv is not None:
                    raw_mv.release()
                del raw_mv, body

            res = out.get()
            deltas, started = Deltas(), False
            while isinstance(res, str):
                d = deltas.step(res)
                if d:
                    started = started or self._start_stream()
                    self._event({"type": "transcript.text.delta", "delta": d})
                res = out.get()
            if isinstance(res, Exception):
                if started:
                    return
                self._error(400 if isinstance(res, ValueError) else 500, f"{type(res).__name__}: {res}")
                return
            text, dur, lang = res
            if stream:
                d = deltas.finish(text)
                if d is None:
                    print(f"stream: final text does not extend the sent text {deltas.sent!r} -> {text!r}", file=sys.stderr, flush=True)
                    if not started:
                        self._error(500, "stream text mismatch")
                    return
                started = started or self._start_stream()
                if d:
                    self._event({"type": "transcript.text.delta", "delta": d})
                self._event({"type": "transcript.text.done", "text": text})
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    pass
                return
            if fmt == "text":
                self._send(200, text + "\n", "text/plain; charset=utf-8")
            elif fmt == "verbose_json":
                self._send(200, json.dumps({"task": "transcribe", "language": lang, "duration": dur, "text": text,
                                            "segments": []}, ensure_ascii=False))
            else:
                self._send(200, json.dumps({"text": text}, ensure_ascii=False))

        def log_message(self, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--weights", default=os.environ.get("MODEL_DIR", ""))
    a = ap.parse_args()
    if not a.weights or not os.path.exists(os.path.join(a.weights, "config.json")):
        print("set MODEL_DIR or --weights to the model directory (with config.json)", file=sys.stderr)
        return 2

    torch.set_num_threads(1)

    # Fork zero-copy MAP_SHARED frontend workers BEFORE importing ttnn / opening device!
    fe_pool = ShmFrontEndPool(a.weights, num_workers=4)

    def stop(*_):
        STOP.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    import ttnn
    from ct2.model import Model

    shape = os.environ.get("CT2_MESH") or "1x2"
    r, c = (int(v) for v in shape.lower().split("x"))
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(r, c),
        num_command_queues=2,
        l1_small_size=32768,
        trace_region_size=512 * 1024 * 1024,
    )
    server = None
    model = None
    try:
        model = Model(a.weights, mesh, use_2cq=True, log=lambda s: print(s, flush=True))
        model.warmup(log=lambda s: print(s, flush=True))
        fe_pool.attach_model(model)
        server = HighBacklogHTTPServer((a.host, a.port), make_handler(model, fe_pool))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        READY.set()
        print(f"READY listening on {a.host}:{a.port}", flush=True)
        model.run_scheduler(model.chunk_queue, STOP)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        fe_pool.shutdown()
        if model is not None:
            model.close()
        ttnn.close_mesh_device(mesh)
        print("device closed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
