"""Replay saved P_ZC record streams (fake D's FAKE_D_SAVE dir, see zc_replay.py) through pf2X's D RECEIVER (tt/two_node_recv.DReceiver: the code D runs) over
TCP, with P's own sender (PSender: HELLO / HELLO_ACK with D's zc geometry / STREAM_HELLO / credit / REC frames round robin over the data streams).
Per request: D sends the PREFILL_REQ (send_prefill_req, the request's ids), P sends the saved frames byte for byte, D's receiver verifies (byte count, per-key
digests, missing()), the model-thread side takes it (poll_complete) and answers done() -> REQ_DONE reaches P. The receiver's ZcState is compared with the
offline ZcAssembler state of the same frames (zc_replay.load).

    python -m pf_two_node.zc_recv_replay <dir> [--d-tree /mnt/tt-data/ssinghal/wt/two_node_full] [--rids 5000,5001] [--ns 4]"""
import glob
import json
import os
import sys
import time

import numpy as np

from pf_two_node import frames as F
from pf_two_node import zc_replay as ZR
from pf_two_node.sender import PSender


def raw_frames(path):
    with open(path, "rb") as f:
        b = f.read()
    i = 0
    while i < len(b):
        _m, _v, t, _fl, rid, plen, _c = ZR.HDR.unpack_from(b, i)
        yield t, rid, b[i : i + 32 + plen]
        i += 32 + plen


def same_state(a, b):
    """-> list of fields that differ between two ZcState objects"""
    bad = []
    for k in ("n_tokens", "ship_from", "k0"):
        if int(getattr(a, k)) != int(getattr(b, k)):
            bad.append(k)
    if not np.array_equal(np.asarray(a.pages), np.asarray(b.pages)):
        bad.append("pages")
    for k in ("halo", "ring", "taps", "prev_cs"):
        da, db = getattr(a, k, {}) or {}, getattr(b, k, {}) or {}
        if sorted(da) != sorted(db) or any(not np.array_equal(np.asarray(da[x]), np.asarray(db[x])) for x in da):
            bad.append(k)
    if sorted(a.keys) != sorted(b.keys) or any(len(a.keys[L]) != len(b.keys[L]) or any(not np.array_equal(x, y) for x, y in zip(a.keys[L], b.keys[L])) for L in a.keys):
        bad.append("keys")
    for k in ("head_x", "head_pres"):
        x, y = getattr(a, k, None), getattr(b, k, None)
        if (x is None) != (y is None) or (x is not None and not np.array_equal(np.asarray(x), np.asarray(y))):
            bad.append(k)
    return bad


def replay(d, d_tree="/mnt/tt-data/ssinghal/wt/two_node_full", rids=None, ns=4, log=print):
    sys.path.insert(0, d_tree)
    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_recv as DR

    geom = json.load(open(os.path.join(d, "geometry.json")))
    rx = DR.DReceiver(port=0, host="127.0.0.1", ns=ns, log=log)
    rx.zc_geom = geom  # (what D's generator sets from geometry_from_model when DSV41_TWO_NODE_ZC=1)
    ps = PSender("127.0.0.1", rx.port, ns=ns, hello={"proto": 1, "node": "P", "streams_wanted": ns, "layers": 40})
    assert ps.ack.get("zc") == geom, (ps.ack.get("zc"), geom)
    assert rx.connected.wait(30), "D receiver: session not complete"
    if rids is None:
        rids = sorted(int(os.path.basename(f)[4:-7]) for f in glob.glob(os.path.join(d, "req_*.frames")))
    out = []
    for rid in rids:
        ids = np.load(os.path.join(d, f"ids_{rid}.npy")).astype(np.int64)
        t0 = time.perf_counter()
        rx.send_prefill_req(rid, ids, cap_align=512, d_hit=0)
        typ, rid_p, payload = ps.wait_event({F.T_PREFILL_REQ}, timeout=30)  # (P's serve loop would plan the request here; the frames are the saved ones)
        assert rid_p == rid, (rid_p, rid)
        nb = nf = 0
        begin = None
        for t, r, fr in raw_frames(os.path.join(d, f"req_{rid}.frames")):
            assert r == rid, (r, rid)
            if t == ZR.T_REQ_BEGIN:
                begin = json.loads(fr[32:])
            ps.send(fr)
            nb += len(fr)
            nf += 1
        r = rx.wait(rid, timeout=300)  # raises on digest mismatch / missing records (D NACKs)
        got = [x for x in rx.poll_complete() if x.rid == rid]
        assert got and got[0].state is not None, "receiver: verified request not handed to the model thread"
        rx.done(got[0], ok=True)
        ps.wait_done(rid, timeout=60)
        assert ps.done[rid][1] == F.T_REQ_DONE, ps.done[rid]
        ref = ZR.load(d, rid, d_tree)[0]
        bad = same_state(r.state, ref)
        st = r.state
        line = (f"rid {rid}: D receiver OK (REQ_DONE at P), state n {st.n_tokens} ship_from {st.ship_from} pages {np.asarray(st.pages).shape[0]} halo {len(st.halo)} "
                f"ring {len(st.ring)} taps {len(st.taps or {})} zc_s3 {begin.get('zc_s3')} zc_end {begin.get('zc_end', 'n')} prompt_n {begin.get('prompt_n')} frames {nf} bytes {nb} "
                f"{time.perf_counter() - t0:.2f} s; vs offline assembler: {'equal' if not bad else 'DIFF ' + str(bad)}")
        log(line)
        out.append((rid, bad))
    ps.close()
    rx.close()
    return out


def main():
    a = sys.argv
    d = a[1]
    dt = a[a.index("--d-tree") + 1] if "--d-tree" in a else "/mnt/tt-data/ssinghal/wt/two_node_full"
    rids = [int(x) for x in a[a.index("--rids") + 1].split(",")] if "--rids" in a else None
    ns = int(a[a.index("--ns") + 1]) if "--ns" in a else 4
    res = replay(d, dt, rids, ns)
    bad = [r for r, b in res if b]
    print(f"ZC_RECV_REPLAY {'OK' if not bad else 'FAIL ' + str(bad)}: {len(res)} requests through {dt} tt/two_node_recv.DReceiver", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
