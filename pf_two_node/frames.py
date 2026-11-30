"""Wire framing of the two-node P->D state transfer (pf_bringup/TWO_NODE_INTERFACE.md sections 3, 4.3, 4.4). Pure python + stdlib: no ttnn, no torch."""
import json
import struct
import os
import zlib

MAGIC = b"DSKV"
VERSION = 1
HDR = struct.Struct("<4sHHIQQI")  # magic, ver, type, flags, request_id, payload_len, crc32 -> 32 bytes
assert HDR.size == 32
REC_SUB = struct.Struct("<BBHIIIII")  # cfg, layer, rsv, pos_start, n_rec, rec_bytes, seq, rsv -> 24 bytes
assert REC_SUB.size == 24
ACK_SUB = struct.Struct("<B3xIIII")  # layer, pad3, chunk_start, chunk_end, n_frames, n_bytes -> 20 bytes
assert ACK_SUB.size == 20
MAX_PAYLOAD = 8 << 20
FLAG_CRC = 1

T_HELLO, T_HELLO_ACK, T_STREAM_HELLO = 1, 2, 3
T_PREFILL_REQ, T_REQ_BEGIN, T_REC, T_LAYER_ACK, T_REQ_END, T_REQ_DONE, T_REQ_NACK, T_CREDIT, T_ABORT, T_PING, T_PONG = (
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
)

# cfg id -> (name, rows per record, row bytes, record bytes, ratio or 1)
CFG = {
    0: ("0_window_kv", 32, 1024, 32768),
    1: ("1_compress_kv_r2", 16, 1024, 16384),
    2: ("2_index_k_r2", 16, 192, 3072),
    3: ("3_compress_kv_r1", 32, 1024, 32768),
    4: ("4_index_k_r1", 32, 192, 6144),
}
CFG_ID = {v[0]: k for k, v in CFG.items()}


def pack_frame(ftype, payload=b"", request_id=0, crc=True):
    payload = bytes(payload) if not isinstance(payload, (bytes, bytearray, memoryview)) else payload
    assert len(payload) <= MAX_PAYLOAD + 64, len(payload)
    c = zlib.crc32(payload) & 0xFFFFFFFF if crc else 0
    return HDR.pack(MAGIC, VERSION, ftype, FLAG_CRC if crc else 0, request_id, len(payload), c) + bytes(payload)


def unpack_header(b):
    magic, ver, ftype, flags, rid, plen, crc = HDR.unpack(b)
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"bad frame header magic={magic!r} ver={ver}")
    if plen > MAX_PAYLOAD + 64 and ftype != T_PREFILL_REQ:
        raise ValueError(f"payload_len {plen} over limit")
    return ftype, flags, rid, plen, crc


def check_payload(flags, crc, payload):
    if flags & FLAG_CRC and (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("payload crc mismatch")


def pack_rec(cfg, layer, pos_start, n_rec, rec_bytes, seq, records, request_id=0, crc=True):
    assert len(records) == n_rec * rec_bytes and 24 + len(records) <= MAX_PAYLOAD
    if os.environ.get("P_FAST_FRAME", "1") != "1":
        return pack_frame(
            T_REC, REC_SUB.pack(cfg, layer, 0, pos_start, n_rec, rec_bytes, seq, 0) + bytes(records), request_id, crc
        )
    # one allocation, one copy of the records (the old path copied them 3 times: bytes(records), sub-header + body, header + payload); identical bytes on the wire
    n = len(records)
    out = bytearray(HDR.size + 24 + n)
    REC_SUB.pack_into(out, HDR.size, cfg, layer, 0, pos_start, n_rec, rec_bytes, seq, 0)
    out[HDR.size + 24 :] = records
    c = zlib.crc32(memoryview(out)[HDR.size:]) & 0xFFFFFFFF if crc else 0
    HDR.pack_into(out, 0, MAGIC, VERSION, T_REC, FLAG_CRC if crc else 0, request_id, 24 + n, c)
    return out


def unpack_rec(payload):
    cfg, layer, _r, pos_start, n_rec, rec_bytes, seq, _r2 = REC_SUB.unpack_from(payload, 0)
    body = memoryview(payload)[24:]
    if cfg not in CFG or CFG[cfg][3] != rec_bytes or len(body) != n_rec * rec_bytes:
        raise ValueError(f"bad REC cfg={cfg} rec_bytes={rec_bytes} n_rec={n_rec} body={len(body)}")
    return dict(cfg=cfg, layer=layer, pos_start=pos_start, n_rec=n_rec, rec_bytes=rec_bytes, seq=seq, body=body)


def pack_layer_ack(layer, cs, ce, n_frames, n_bytes, request_id=0, crc=True):
    return pack_frame(T_LAYER_ACK, ACK_SUB.pack(layer, cs, ce, n_frames, n_bytes), request_id, crc)


def unpack_layer_ack(payload):
    layer, cs, ce, nf, nb = ACK_SUB.unpack(payload)
    return dict(layer=layer, chunk_start=cs, chunk_end=ce, n_frames=nf, n_bytes=nb)


def pack_json(ftype, obj, request_id=0, crc=True):
    return pack_frame(ftype, json.dumps(obj, separators=(",", ":")).encode(), request_id, crc)


def pack_prefill_req(request_id, ids, mode="decode", cache_salt=None):
    import numpy as np

    ids = np.asarray(ids, dtype="<u4")
    meta = json.dumps(
        {
            "request_id": request_id,
            "n": int(ids.size),
            "mode": mode,
            "ids_crc32": zlib.crc32(ids.tobytes()) & 0xFFFFFFFF,
            "cache_salt": cache_salt,
        },
        separators=(",", ":"),
    ).encode()
    return pack_frame(T_PREFILL_REQ, struct.pack("<I", len(meta)) + meta + ids.tobytes(), request_id)


def unpack_prefill_req(payload):
    import numpy as np

    (jl,) = struct.unpack_from("<I", payload, 0)
    meta = json.loads(bytes(payload[4 : 4 + jl]))
    ids = np.frombuffer(payload, dtype="<u4", offset=4 + jl)
    assert ids.size == meta["n"] and (zlib.crc32(ids.tobytes()) & 0xFFFFFFFF) == meta["ids_crc32"], "ids mismatch"
    return meta, ids


def recv_exact(sock, n):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(mv[got:], n - got)
        if not k:
            raise ConnectionError(f"peer closed after {got}/{n} bytes")
        got += k
    return buf


def read_frame(sock):
    """-> (type, request_id, payload bytearray); raises on bad magic/crc/closed."""
    ftype, flags, rid, plen, crc = unpack_header(bytes(recv_exact(sock, HDR.size)))
    payload = recv_exact(sock, plen) if plen else bytearray()
    check_payload(flags, crc, payload)
    return ftype, rid, payload


def expected_bytes(cap, layers_by_cfg, window_valid_layers):
    """Section 6.3: history bytes = sum over history cfgs of cap/32 * rec_bytes * n_layers; snapshot = 4 * 32768 * n_valid."""
    hist = sum(cap // 32 * CFG[c][3] * len(ls) for c, ls in layers_by_cfg.items() if c != 0)
    return hist, 4 * CFG[0][3] * len(window_valid_layers)
