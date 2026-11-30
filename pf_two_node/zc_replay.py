"""Offline replay of saved P_ZC record streams (fake D's FAKE_D_SAVE dir: req_<rid>.frames = every frame of a request as D receives it, header + payload;
ids_<rid>.npy = the prompt; req_<rid>.json = the PREFILL_REQ; geometry.json = the HELLO_ACK "zc" dict the stream was produced for) into D's ZcAssembler.

    python -m pf_two_node.zc_replay <dir> [--d-tree /mnt/tt-data/ssinghal/wt/two_node_full]

For each request: REQ_BEGIN -> ZcAssembler(n, ship_from, geom, s3=zc_s3); REC (cfg 5-11) -> add(); REQ_END -> total_bytes + per-key digests (D's receiver check) + missing().
``load(dir, rid)`` returns (ZcState, ids, begin, end) for a writer test (pfdec: stage + bind the state, then decode / compare with D's own prefill of ids)."""
import glob
import json
import os
import struct
import sys

import numpy as np

HDR = struct.Struct("<4sHHIQQI")
SUB = struct.Struct("<BBHIIIII")
T_REC, T_REQ_BEGIN, T_REQ_END = 12, 11, 14


def frames(path):
    with open(path, "rb") as f:
        b = f.read()
    i = 0
    while i < len(b):
        magic, ver, t, flags, rid, plen, crc = HDR.unpack_from(b, i)
        assert magic == b"DSKV", (path, i)
        yield t, rid, memoryview(b)[i + 32 : i + 32 + plen]
        i += 32 + plen


def _zc_module(d_tree):
    sys.path.insert(0, d_tree)
    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_zc as ZC

    return ZC


def load(dirpath, rid, d_tree="/mnt/tt-data/ssinghal/wt/two_node_full"):
    ZC = _zc_module(d_tree)
    geom = json.load(open(os.path.join(dirpath, "geometry.json")))
    A = begin = end = None
    for t, r, p in frames(os.path.join(dirpath, f"req_{rid}.frames")):
        if t == T_REQ_BEGIN:
            begin = json.loads(bytes(p))
            kw = {"halo_m": int(begin["halo_m"])} if begin.get("halo_m") else {}  # (P_ZC_HALO_M records: a D assembler with halo_m support, pfrate's ssinghal/dsv4p1-halo-m)
            A = ZC.ZcAssembler(int(begin.get("n") or begin["cap"]), ship_from=int(begin.get("ship_from") or 0), layers=range(40), geom=geom, s3=bool(begin.get("zc_s3")), **kw)
        elif t == T_REC:
            cfg, layer, rsv, pos, n, rb, _s, _r = SUB.unpack_from(p, 0)
            A.add(dict(cfg=cfg, layer=layer, rsv=rsv, pos=pos, n=n, rb=rb, body=p[SUB.size :]))
        elif t == T_REQ_END:
            end = json.loads(bytes(p))
    bad = [k for k, want in end["digest"].items() if f"{A.digest(*map(int, k.split(':'))):08x}" != want]
    miss = A.missing()
    if bad or miss or A.bytes != int(end["total_bytes"]):
        raise ValueError(f"rid {rid}: digest {bad[:3]} missing {miss[:3]} bytes {A.bytes} vs {end['total_bytes']}")
    ids = np.load(os.path.join(dirpath, f"ids_{rid}.npy"))
    return A.state(), ids, begin, end


def main():
    d = sys.argv[1]
    dt = sys.argv[sys.argv.index("--d-tree") + 1] if "--d-tree" in sys.argv else "/mnt/tt-data/ssinghal/wt/two_node_full"
    for f in sorted(glob.glob(os.path.join(d, "req_*.frames"))):
        rid = int(os.path.basename(f)[4:-7])
        st, ids, b, e = load(d, rid, dt)
        print(f"rid {rid}: n {st.n_tokens} ship_from {st.ship_from} ids {ids.size} pages {st.pages.shape[0]} key layers {sorted(st.keys)} halo {len(st.halo)} ring {len(st.ring)} "
              f"taps {len(st.taps)} head_x {None if st.head_x is None else np.asarray(st.head_x).shape} prev_cs {sorted(st.prev_cs)} bytes {e['total_bytes']} OK")


if __name__ == "__main__":
    main()
