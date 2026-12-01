"""P-side TCP sender (fallback transport, TWO_NODE_INTERFACE.md sections 2, 7) and a reference receiver used by the loopback self-test. stdlib only."""
import json
import os
import socket
import threading
import time
import zlib

from . import frames as F


def tune_socket(s, user_timeout_ms=None, keepidle=None, keepintvl=None, keepcnt=None):
    """Fail fast on a stalled TCP path (D reached P 53.5 s late, P idle 54.8 s; 27 s / 113 s outliers): TCP_USER_TIMEOUT aborts the connection
    when sent data stays unacked that long (P -> D data stalls), keepalive probes detect a dead peer while P only receives (idle PREFILL_REQ wait).
    Env: P_TCP_USER_TIMEOUT_MS (default 6000, 0 = off), P_TCP_KEEPIDLE (5 s), P_TCP_KEEPINTVL (2 s), P_TCP_KEEPCNT (3). Returns the applied settings."""
    e = os.environ.get
    ut = int(e("P_TCP_USER_TIMEOUT_MS", "6000")) if user_timeout_ms is None else int(user_timeout_ms)
    idle = int(e("P_TCP_KEEPIDLE", "5")) if keepidle is None else int(keepidle)
    intvl = int(e("P_TCP_KEEPINTVL", "2")) if keepintvl is None else int(keepintvl)
    cnt = int(e("P_TCP_KEEPCNT", "3")) if keepcnt is None else int(keepcnt)
    applied = {}
    if ut > 0:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, ut)
        applied["user_timeout_ms"] = ut
        s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, idle)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, intvl)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, cnt)
        applied.update(keepidle=idle, keepintvl=intvl, keepcnt=cnt)
    if e("P_TCP_THIN", "1") == "1":
        # pf2X 11-30: .45's NIC flaps (321 link down/up in 12 h); after a flap the sparse control stream waited out exponential RTO backoff (13-53 s late PREFILL_REQs).
        # TCP_THIN_LINEAR_TIMEOUTS (Linux option 16): a thin stream (< 4 packets in flight) retransmits on linear timeouts for its first 6 retries.
        try:
            s.setsockopt(socket.IPPROTO_TCP, getattr(socket, "TCP_THIN_LINEAR_TIMEOUTS", 16), 1)
            applied["thin_linear_timeouts"] = 1
        except OSError:
            pass
    return applied


class PSender:
    def __init__(self, host, port, ns=4, hello=None, timeout=60):
        self.ns = ns
        self.cv = threading.Condition()
        self.credit = 0
        self.rr = 0
        self.events = []  # (type, rid, payload) of control frames from D
        self.arrival = {}  # request_id -> (epoch s, perf_counter) when its PREFILL_REQ frame was fully received
        self.done = {}  # request_id -> (perf_counter time REQ_DONE/REQ_NACK arrived, type)
        self.aborted = set()  # pfrate 12-01: request ids D gave up (T_ABORT from D): their remaining frames are not sent
        self.dropped = 0
        self.nbytes = 0
        self.err = None
        self.s0 = socket.create_connection((host, port), timeout=timeout)
        self.s0.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        tune_socket(self.s0)
        self.s0.sendall(F.pack_json(F.T_HELLO, hello or {"proto": 1, "node": "P", "streams_wanted": ns}))
        t, _, p = F.read_frame(self.s0)
        ack = json.loads(bytes(p))
        self.ack = ack  # (P_ZC: HELLO_ACK "zc" = D accepts zero-conversion records)
        assert t == F.T_HELLO_ACK and ack.get("accept"), ack
        self.credit = int(ack["credit_bytes"])
        self.session = ack["session"]
        self.ns = int(ack["streams"])
        self.data = []
        for i in range(self.ns):
            s = socket.create_connection((host, port), timeout=timeout)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
            tune_socket(s)
            s.sendall(F.pack_json(F.T_STREAM_HELLO, {"session": self.session, "stream": i}))
            self.data.append(s)
        self.s0.settimeout(None)
        from . import ctl_relay as _CR

        self.rx_src = _CR.start(self.s0) if _CR.enabled() else self.s0  # (pfrate 12-01: a child process drains D's control frames off the socket at once; P's reader thread reads the relay pipe)
        self.lock0 = threading.Lock()
        self.dlocks = [threading.Lock() for _ in self.data]
        self.th = threading.Thread(target=self._rx, daemon=True)
        self.th.start()

    def _rx(self):
        try:
            while True:
                t, rid, p = F.read_frame(self.rx_src)
                with self.cv:
                    if t == F.T_CREDIT:
                        self.credit += int.from_bytes(bytes(p[:8]), "little")
                    else:
                        self.events.append((t, rid, bytes(p)))
                        if t == F.T_ABORT and rid:
                            self.aborted.add(rid)
                        if t == F.T_PREFILL_REQ:
                            self.arrival[rid] = (time.time(), time.perf_counter())
                        if t in (F.T_REQ_DONE, F.T_REQ_NACK):
                            self.done[rid] = (time.perf_counter(), t)
                    self.cv.notify_all()
        except Exception as e:  # noqa
            with self.cv:
                self.err = e
                self.cv.notify_all()

    def send(self, frame):
        """One complete frame. REC frames go round robin over the data streams and consume credit; control frames use stream 0."""
        ftype = int.from_bytes(frame[6:8], "little")
        if ftype == F.T_REC:
            n = len(frame) - 32
            with self.cv:
                t_w = None
                while self.credit < n and self.err is None:
                    if t_w is None:
                        t_w = time.perf_counter()
                    elif time.perf_counter() - t_w > float(os.environ.get("P_CREDIT_STALL_S", "120")):
                        # pfrate 12-01 (P silent 00:57Z): D stopped returning credit (its leak on cancelled requests); P waited for ever. Fail the session instead: P
                        # reconnects with a fresh window, D re-sends what it still wants.
                        self.err = ConnectionError(f"credit stall: {self.credit} B of credit, a {n} B frame waited {time.perf_counter() - t_w:.0f} s")
                        print(f"PQ SERVE credit stall -> session reset: {self.err}", flush=True)
                        self.cv.notify_all()
                        break
                    self.cv.wait(5)
                if self.err:
                    raise ConnectionError(self.err)
                self.credit -= n
                self.nbytes += n
                i = self.rr % self.ns
                self.rr += 1
            with self.dlocks[i]:  # (pfrate 11-30: several export lanes may send at once; one frame per socket at a time)
                self.data[i].sendall(frame)
        else:
            with self.lock0:
                self.s0.sendall(frame)

    def wait_done(self, rid, timeout=120):
        with self.cv:
            ok = self.cv.wait_for(lambda: rid in self.done or self.err, timeout)
            if rid not in self.done:
                raise TimeoutError(f"no REQ_DONE for {rid}; err={self.err}")
            return self.done[rid]

    def wait_event(self, types, timeout=60):
        with self.cv:
            ok = self.cv.wait_for(lambda: any(e[0] in types for e in self.events) or self.err, timeout)
            if not ok or not any(e[0] in types for e in self.events):
                raise TimeoutError(f"no {types} event; err={self.err}")
            for k, e in enumerate(self.events):
                if e[0] in types:
                    return self.events.pop(k)

    def close(self):
        rx = getattr(self, "rx_src", None)
        for s in self.data + [self.s0]:
            try:
                s.shutdown(socket.SHUT_RDWR)  # wakes the reader thread blocked in recv and sends the FIN (close() alone would not)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        if rx is not None and rx is not self.s0:
            rx.close()


class RefReceiver:
    """Reference D-side receiver (tests / stand-in until pf2D's receiver exists): accepts sessions forever (one at a time), reassembles REC frames per request,
    verifies each request's REQ_END digests once all counted frames arrived, answers REQ_DONE / REQ_NACK, returns credit per consumed REC frame, and
    DISCARDS the records after verification (keep=True keeps them in ``self.kept[rid]``). Per-request timestamps (time.time) in ``self.log``."""

    def __init__(self, port=0, ns=4, credit=1 << 30, host="127.0.0.1", keep=False, zc=None):
        self.ls = socket.socket()
        self.ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.ls.bind((host, port))
        self.ls.listen(64)
        self.port = self.ls.getsockname()[1]
        self.ns, self.credit0, self.keep = ns, credit, keep
        self.save = os.environ.get("FAKE_D_SAVE")  # dir: every frame of every request as received (header + payload), req_<rid>.frames (offline replay into D's writer)
        self.zc = zc  # P_ZC test receiver: dict for HELLO_ACK "zc" (ring_rows, key_cols, ...) or None (v1 only)
        self.req = {}  # rid -> dict(rec, nframes, nacks, nbytes, t_first, t_last, end)
        self.kept = {}
        self.log = []
        self.lk = threading.Lock()
        self.s0 = None
        self.th = threading.Thread(target=self._main, daemon=True)
        self.th.start()

    def _main(self):
        while True:
            try:
                s0, _ = self.ls.accept()
                t, _, p = F.read_frame(s0)
                assert t == F.T_HELLO
                ack = {"proto": 1, "session": 77, "streams": self.ns, "credit_bytes": self.credit0, "accept": True}
                if self.zc:
                    ack["zc"] = dict(self.zc)
                s0.sendall(F.pack_json(F.T_HELLO_ACK, ack))
                self.s0 = s0
                self.slk = threading.Lock()
                ths = [threading.Thread(target=self._conn, args=(s0,), daemon=True)]
                for _ in range(self.ns):
                    s, _ = self.ls.accept()
                    F.read_frame(s)  # STREAM_HELLO
                    ths.append(threading.Thread(target=self._conn, args=(s,), daemon=True))
                for t_ in ths:
                    t_.start()
                for t_ in ths:
                    t_.join()
            except Exception as e:  # noqa
                print("receiver session error", repr(e), flush=True)

    def _state(self, rid):
        return self.req.setdefault(rid, dict(rec={}, nframes=0, nacks=0, nbytes=0, t_first=None, t_last=None, end=None, done=False))

    def _conn(self, s):
        try:
            while True:
                t, rid, p = F.read_frame(s)
                now = time.time()
                with self.lk:
                    if self.save and rid:
                        with open(os.path.join(self.save, f"req_{rid}.frames"), "ab") as fh:
                            fh.write(F.pack_frame(t, bytes(p), rid))
                    st = self._state(rid)
                    if t == F.T_REC and p[0] >= 5:  # P_ZC v2 record (cfg 5-8): kept raw, checked at REQ_END
                        st.setdefault("zc", []).append(bytes(p))
                        st["nframes"] += 1
                        st["nbytes"] += len(p) - 24
                        st["t_first"] = st["t_first"] or now
                        st["t_last"] = now
                        with self.slk:
                            self.s0.sendall(F.pack_frame(F.T_CREDIT, len(p).to_bytes(8, "little")))
                    elif t == F.T_REC:
                        r = F.unpack_rec(p)
                        d = st["rec"].setdefault((r["cfg"], r["layer"]), {})
                        rb = r["rec_bytes"]
                        for i in range(r["n_rec"]):
                            pos = r["pos_start"] + 32 * i
                            assert pos not in d, ("duplicate record", r["cfg"], r["layer"], pos)
                            d[pos] = bytes(r["body"][i * rb : (i + 1) * rb])
                        st["nframes"] += 1
                        st["nbytes"] += len(p) - 24
                        st["t_first"] = st["t_first"] or now
                        st["t_last"] = now
                        with self.slk:
                            self.s0.sendall(F.pack_frame(F.T_CREDIT, len(p).to_bytes(8, "little")))
                    elif t == F.T_LAYER_ACK:
                        st["nacks"] += 1
                    elif t == F.T_REQ_END:
                        st["end"] = json.loads(bytes(p))
                    if st["end"] is not None and not st["done"] and st["nframes"] + st["nacks"] >= st["end"]["total_frames"]:
                        self._verify(rid, st, now)
        except (ConnectionError, OSError):
            pass

    def _verify(self, rid, st, now):
        if st["end"].get("zc"):
            return self._verify_zc(rid, st, now)
        end, bad = st["end"], []
        for key, want in end["digest"].items():
            cfg, layer = map(int, key.split(":"))
            d = st["rec"].get((cfg, layer), {})
            crc = 0
            for pos in sorted(d):
                crc = zlib.crc32(d[pos], crc)
            if f"{crc & 0xFFFFFFFF:08x}" != want:
                bad.append(key)
        nb = sum(len(b) for d in st["rec"].values() for b in d.values())
        ok = not bad and nb == end["total_bytes"]
        st["done"] = True
        self.log.append(dict(rid=rid, ok=ok, bytes=nb, frames=st["nframes"], t_first=st["t_first"], t_last=st["t_last"], t_verified=time.time(), bad=bad))
        if self.keep:
            self.kept[rid] = st["rec"]
        st["rec"] = {}
        with self.slk:
            if ok:
                self.s0.sendall(F.pack_json(F.T_REQ_DONE, {"ok": True}, rid))
            else:
                self.s0.sendall(F.pack_json(F.T_REQ_NACK, {"reason": f"bad {bad} bytes {nb} vs {end['total_bytes']}"}, rid))
        print(f"RECV rid={rid} ok={ok} bytes={nb} frames={st['nframes']} first_rec={st['t_first']:.3f} last_rec={st['t_last']:.3f} verified={time.time():.3f}", flush=True)


def _verify_zc(self, rid, st, now):
    from .zc_emit import ZcCheck

    end = st["end"]
    zc = self.zc or {}
    ck = ZcCheck(end["cap"], end.get("ship_from", 0), geom=zc)
    err = None
    try:
        for p in st.get("zc", []):
            ck.add(p)
    except ValueError as e:
        err = str(e)
    miss = ck.missing()
    if end.get("halo_m") and len(getattr(ck, "halom", ())) != len(ck.layers):
        miss = miss + [f"halo_m {len(getattr(ck, 'halom', ()))} of {len(ck.layers)}"]
    ok = err is None and not miss and ck.bytes == end["total_bytes"]
    st["done"] = True
    self.log.append(dict(rid=rid, ok=ok, bytes=ck.bytes, frames=st["nframes"], t_first=st["t_first"], t_last=st["t_last"], t_verified=time.time(), bad=[err] + miss[:4] if not ok else []))
    if self.keep:
        self.kept[rid] = st.get("zc", [])
    st["zc"] = []
    with self.slk:
        if ok:
            self.s0.sendall(F.pack_json(F.T_REQ_DONE, {"ok": True}, rid))
        else:
            self.s0.sendall(F.pack_json(F.T_REQ_NACK, {"reason": f"zc: {err} missing {miss[:4]} bytes {ck.bytes} vs {end['total_bytes']}"}, rid))
    print(f"RECV ZC rid={rid} ok={ok} bytes={ck.bytes} frames={st['nframes']} missing={miss[:3]} err={err}", flush=True)


RefReceiver._verify_zc = _verify_zc


if __name__ == "__main__":
    import sys

    r = RefReceiver(port=int(sys.argv[1]), ns=int(sys.argv[2]), host="0.0.0.0")
    print("receiver listening", r.port, flush=True)
    while True:
        time.sleep(5)
