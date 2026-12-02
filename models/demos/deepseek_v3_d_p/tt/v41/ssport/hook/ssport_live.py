# ssport live part (12-02): the data port + the post-prefill extraction. Installed at boot by sitecustomize._patch, or into a
# RUNNING server through the control port:  import ssport_live; ssport_live.install(type(M)); ssport_live.start_data_port()
import os
import socket
import threading
import time
import traceback


def _log(msg):
    try:
        with open(os.environ.get("SSPORT_LOG", "/tmp/ssport_hook.log"), "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} pid {os.getpid()} {msg}\n")
    except Exception:
        pass


# ---- data port (SSPORT_DATA_PORT, default 18991, all interfaces: KV bytes only, no code) --------------------------------------
# REG <sha1> <lo> <E>  -> OK         a prompt whose rows [lo, E) the runner wants (sha1 of its int32 ids, length E)
# TAKE <sha1>          -> BLOB <n>\n<n bytes of torch.save>  (blocks until extracted; ERR <msg> on failure)
# PING                 -> PONG
REG, DONE, COND = {}, {}, threading.Condition()


def _kvmod():
    import importlib
    import importlib.util

    spec = importlib.util.spec_from_file_location("ssport_kv", os.path.join(os.path.dirname(__file__), "ssport_kv.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _extract_done(model):
    import hashlib

    import numpy as np

    book = model.book
    n = book.n
    with COND:
        pending = dict(REG)
    if not pending:
        return
    by_len = {}
    for key, (lo, E, t_reg) in pending.items():
        by_len.setdefault(E, []).append(key)
    kv = None
    for p in range(int(n.shape[0])):
        E = int(n[p])
        if E not in by_len:
            continue
        h = hashlib.sha1(book.tok[p, :E].numpy().astype(np.int32).tobytes()).hexdigest()
        if h not in by_len[E]:
            continue
        lo = pending[h][0]
        kv = kv or _kvmod()
        t0 = time.time()
        try:
            blob = kv.extract(model, p, lo, E)
            blob["timing"] = dict(extract=round(time.time() - t0, 3), wait=round(t0 - pending[h][2], 3), user=p)
            import io as _io

            import torch

            buf = _io.BytesIO()
            torch.save(blob, buf)
            res = buf.getvalue()
        except Exception:
            res = ("ERR " + traceback.format_exc()[-1500:].replace("\n", " | ")).encode()
        with COND:
            REG.pop(h, None)
            DONE[h] = res
            COND.notify_all()
        _log(f"extracted user {p} rows [{lo}, {E}) in {time.time() - t0:.2f} s ({len(res)} bytes)")


def _data_serve(port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(16)
    _log(f"data port {port} listening")

    def one(c):
        try:
            line = b""
            while not line.endswith(b"\n"):
                d = c.recv(1)
                if not d:
                    return
                line += d
            w = line.decode().split()
            if w[0] == "PING":
                c.sendall(b"PONG\n")
            elif w[0] == "REG":
                with COND:
                    REG[w[1]] = (int(w[2]), int(w[3]), time.time())
                    DONE.pop(w[1], None)
                c.sendall(b"OK\n")
            elif w[0] == "TAKE":
                t_end = time.time() + float(os.environ.get("SSPORT_TAKE_TIMEOUT", "600"))
                with COND:
                    while w[1] not in DONE and time.time() < t_end:
                        COND.wait(timeout=1.0)
                    res = DONE.pop(w[1], None)
                    REG.pop(w[1], None)
                if res is None:
                    c.sendall(b"ERR timeout (the prompt was never seen finished)\n")
                elif res.startswith(b"ERR "):
                    c.sendall(res[:4000] + b"\n")
                else:
                    c.sendall(f"BLOB {len(res)}\n".encode() + res)
            else:
                c.sendall(b"ERR unknown command\n")
        except Exception as e:
            _log(f"data error {e!r}")
        finally:
            c.close()

    while True:
        c, _ = srv.accept()
        threading.Thread(target=one, args=(c,), daemon=True).start()


_started = [False]


def start_data_port():
    if _started[0]:
        return
    _started[0] = True
    threading.Thread(target=_data_serve, args=(int(os.environ.get("SSPORT_DATA_PORT", "18991")),), daemon=True).start()


def install(cls):
    if getattr(cls, "_ssport_pf", None) is not None:
        return
    pf = cls.prefill_forward
    cls._ssport_pf = pf

    def prefill_wrapped(self, *a, **k):
        out = pf(self, *a, **k)
        if REG:
            try:
                _extract_done(self)
            except Exception:
                _log("extract error " + traceback.format_exc()[-1500:])
        return out

    cls.prefill_forward = prefill_wrapped
    _log("patched prefill_forward")
