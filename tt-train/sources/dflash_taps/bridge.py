"""A TCP bridge between a tap ring on the prefill side and the trainer's ring on another job's host.

The MPI tap world (forwarders + receiver) needs every rank in one allocation. With the bridge, the drafter galaxy can be
a separate job: the receiver runs on a prefill host and fills a local ring the relay creates; the relay streams each
published micro-batch over TCP to the sink on the drafter host, which writes it into the trainer's ring (it is that
ring's writer, as the receiver is otherwise) and publishes it. Ring bytes are moved as they are, so the layout (rows or
per-device) and the trainer are unchanged.

    drafter job:  python -m dflash_taps.bridge sink  --ring <trainer ring> --rendezvous <shared file> ...
    prefill job:  python -m dflash_taps.bridge relay --ring <local ring>   --rendezvous <shared file> ...

The sink listens, writes ``host:port`` to the rendezvous file and accepts one control connection and ``--streams`` data
connections. Per micro-batch the relay sends a JSON header (index and metadata) on the control connection, then the
slot's bytes split into ``--streams`` contiguous parts, one per data connection, received straight into the trainer's
slot. The sink publishes and acknowledges; only then does the relay consume its local slot. The sink beats the ring's
heartbeat while it waits, so the trainer's stall check still names a dead link. Pure Python + numpy.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .shm_ring import ShmTapRing

_HDR = struct.Struct("<Q")  # length prefix of a control message


def _send_msg(sock: socket.socket, obj: dict) -> None:
    b = json.dumps(obj).encode()
    sock.sendall(_HDR.pack(len(b)) + b)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:])
        if not k:
            raise ConnectionError("bridge: peer closed the connection")
        got += k
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> dict:
    (n,) = _HDR.unpack(_recv_exact(sock, _HDR.size))
    return json.loads(_recv_exact(sock, n))


def _recv_into(sock: socket.socket, view: memoryview) -> None:
    got = 0
    while got < len(view):
        k = sock.recv_into(view[got:])
        if not k:
            raise ConnectionError("bridge: peer closed a data connection")
        got += k


def _parts(nbytes: int, streams: int) -> list:
    step = -(-nbytes // streams)
    return [(i * step, min(nbytes, (i + 1) * step)) for i in range(streams) if i * step < nbytes]


def _slot_bytes(ring: ShmTapRing, slot: int) -> memoryview:
    return memoryview(ring.taps[slot].reshape(-1).view(np.uint8))


def _tune(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, 64 << 20)
        except OSError:
            pass


def _ring(a, create: bool) -> ShmTapRing:
    return ShmTapRing(
        a.ring,
        a.slots,
        a.seqs,
        a.taps,
        a.context,
        a.hidden,
        create=create,
        timeout_s=a.timeout_s,
        layout=a.layout,
        dp=a.dp,
    )


def sink(a) -> int:
    """Drafter side: the trainer's ring's writer, fed over TCP."""
    ring = _ring(a, create=False)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.bind, a.port))
    srv.listen(a.streams + 1)
    host = a.advertise or socket.gethostbyname(socket.gethostname())
    tmp = a.rendezvous + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{host}:{srv.getsockname()[1]}\n")
    os.replace(tmp, a.rendezvous)
    print(f"[bridge-sink] listening on {host}:{srv.getsockname()[1]} -> {a.rendezvous}", flush=True)
    srv.settimeout(a.timeout_s)
    conns = {}
    stop = threading.Event()

    def heartbeat():
        while not stop.is_set():
            ring.beat()
            time.sleep(0.5)

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        while len(conns) < a.streams + 1:
            c, peer = srv.accept()
            _tune(c)
            role = _recv_msg(c)
            conns[role["role"]] = c
        ctrl, data = conns["ctrl"], [conns[f"data{i}"] for i in range(a.streams)]
        pool = ThreadPoolExecutor(a.streams)
        t0, total, mb = time.perf_counter(), 0, 0
        while True:
            hdr = _recv_msg(ctrl)
            if hdr.get("end"):
                break
            mb = hdr["mb_index"]
            while not ring.can_fill(mb):  # the trainer still holds this slot's previous micro-batch
                time.sleep(0.0005)
            view = _slot_bytes(ring, ring.slot(mb))
            if hdr["nbytes"] != len(view):
                raise ValueError(
                    f"bridge: micro-batch {mb} carries {hdr['nbytes']} bytes, the trainer's slot {len(view)}"
                )
            parts = _parts(len(view), a.streams)
            list(pool.map(lambda i: _recv_into(data[i], view[parts[i][0] : parts[i][1]]), range(len(parts))))
            seqs = len(hdr["seq_ids"])
            tokens = np.frombuffer(bytes.fromhex(hdr["tokens"]), dtype=np.int32).reshape(seqs, -1)
            ring.publish(
                mb,
                np.asarray(hdr["seq_ids"], np.uint64),
                np.asarray(hdr["dataset_index"], np.uint64),
                np.asarray(hdr["valid_rows"], np.uint32),
                tokens,
            )
            _send_msg(ctrl, {"ack": mb})
            total += len(view)
            if mb % a.log_every == 0:
                dt = time.perf_counter() - t0
                print(f"[bridge-sink] micro-batch {mb} published; {total / 1e9 / dt:.2f} GB/s average", flush=True)
        dt = time.perf_counter() - t0
        print(f"[bridge-sink] end after micro-batch {mb}: {total / 1e9:.1f} GB in {dt:.1f} s", flush=True)
        return 0
    finally:
        stop.set()


def relay(a) -> int:
    """Prefill side: creates the local ring the receiver fills, and streams it to the sink."""
    ring = _ring(a, create=True)
    print(f"[bridge-relay] local ring {a.ring} created; waiting for {a.rendezvous}", flush=True)
    deadline = time.monotonic() + a.timeout_s
    while not os.path.exists(a.rendezvous):
        if time.monotonic() > deadline:
            raise TimeoutError(f"bridge: no sink address in {a.rendezvous}")
        time.sleep(0.2)
    host, port = open(a.rendezvous).read().strip().rsplit(":", 1)

    def connect(role):
        s = socket.create_connection((host, int(port)), timeout=a.timeout_s)
        _tune(s)
        _send_msg(s, {"role": role})
        return s

    ctrl = connect("ctrl")
    data = [connect(f"data{i}") for i in range(a.streams)]
    print(f"[bridge-relay] connected to {host}:{port} with {a.streams} data streams", flush=True)
    pool = ThreadPoolExecutor(a.streams)
    t0, total = time.perf_counter(), 0
    mb = 0
    for mb in range(a.mbs) if a.mbs else iter(int, 1):
        e = ring.wait(mb)
        view = _slot_bytes(ring, ring.slot(mb))
        _send_msg(
            ctrl,
            {
                "mb_index": mb,
                "nbytes": len(view),
                "seq_ids": [int(x) for x in e["seq_ids"]],
                "dataset_index": [int(x) for x in e["dataset_index"]],
                "valid_rows": [int(x) for x in e["valid_rows"]],
                "tokens": np.ascontiguousarray(e["tokens"], dtype=np.int32).tobytes().hex(),
            },
        )
        parts = _parts(len(view), a.streams)
        list(pool.map(lambda i: data[i].sendall(view[parts[i][0] : parts[i][1]]), range(len(parts))))
        ack = _recv_msg(ctrl)
        if ack.get("ack") != mb:
            raise RuntimeError(f"bridge: expected the ack of micro-batch {mb}, got {ack}")
        ring.consume(mb)
        total += len(view)
        if mb % a.log_every == 0:
            print(
                f"[bridge-relay] micro-batch {mb} sent; {total / 1e9 / (time.perf_counter() - t0):.2f} GB/s", flush=True
            )
    _send_msg(ctrl, {"end": True})
    print(f"[bridge-relay] done: {mb + 1} micro-batches, {total / 1e9:.1f} GB", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("role", choices=("sink", "relay"))
    ap.add_argument("--ring", required=True)
    ap.add_argument("--rendezvous", required=True, help="a file both jobs see: the sink writes host:port to it")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--seqs", type=int, default=4)
    ap.add_argument("--taps", type=int, default=6)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--hidden", type=int, default=7168)
    ap.add_argument("--layout", choices=("rows", "device"), default="device")
    ap.add_argument("--dp", type=int, default=4)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--advertise", default="", help="sink: the address the relay should dial (default: hostname)")
    ap.add_argument("--mbs", type=int, default=0, help="relay: micro-batches to send, then end (0: until killed)")
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    ap.add_argument("--log-every", type=int, default=16)
    a = ap.parse_args(argv)
    return sink(a) if a.role == "sink" else relay(a)


if __name__ == "__main__":
    raise SystemExit(main())
