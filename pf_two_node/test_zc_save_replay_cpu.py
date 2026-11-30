"""CPU (needs torch + D tree): fake D saves the request stream (FAKE_D_SAVE), zc_replay rebuilds D's ZcState from the file with D's ZcAssembler + digests."""
import json
import os
import sys
import tempfile

import numpy as np
import torch

D_TREE = os.environ.get("D_TREE", "/mnt/tt-data/ssinghal/wt/two_node_full")
sys.path.insert(0, D_TREE)
from models.demos.blackhole.deepseek_v41_flash.tt import two_node_zc as DZ  # noqa: E402

from pf_two_node import frames as F  # noqa: E402
from pf_two_node import zc_emit as Z  # noqa: E402
from pf_two_node import zc_replay as RP  # noqa: E402


def test_save_and_replay():
    d = tempfile.mkdtemp()
    os.environ["FAKE_D_SAVE"] = d
    from pf_two_node.sender import PSender, RefReceiver

    geom = DZ.default_geometry(users_per_row=8, cols=8, ring_rows=160)
    json.dump(geom, open(os.path.join(d, "geometry.json"), "w"))
    rx = RefReceiver(ns=2, zc=geom)
    ps = PSender("127.0.0.1", rx.port, 2, timeout=10)
    rid, n = 5000, 9001
    np.save(os.path.join(d, f"ids_{rid}.npy"), np.arange(n, dtype=np.uint32))
    ps.send(F.pack_json(F.T_REQ_BEGIN, {"request_id": rid, "n": n, "cap": n, "ship_from": 0, "zc": 1, "zc_s3": 1}, rid))
    g = torch.Generator().manual_seed(1)
    ex = Z.ZcExporter(rid, n, 0, ps.send, geom=ps.ack["zc"])
    for lo, hi in ((0, 5120), (5120, 9001)):
        ce = -(-hi // 32) * 32
        for L, r in Z.ZcExporter.RATIO.items():
            ex.on_layer_ack(L, lo, ce, {Z.ZcExporter.LAT_CFG[L]: torch.randn((ce - lo) // r, 512, generator=g).to(torch.bfloat16).view(torch.uint8).numpy().tobytes(),
                                        Z.ZcExporter.KEY_CFG[L]: np.zeros(((ce - lo) // r, 192), dtype=np.uint8).tobytes()})
    ex.window({L: torch.randn(128, 512, generator=g).to(torch.bfloat16) for L in range(40)})
    ex.s3({"taps": {L: torch.randn(128, 5120) for L in (37, 38, 39)}, "headin": (torch.randn(4, 5120), torch.rand(4)), "prevcs": {L: torch.randn(1024) for L in (2, 8, 14)}})
    ps.send(F.pack_json(F.T_REQ_END, ex.end_payload(), rid))
    assert ps.wait_done(rid, timeout=30)[1] == F.T_REQ_DONE
    st, ids, b, e = RP.load(d, rid, D_TREE)
    assert st.n_tokens == n and ids.size == n and len(st.ring) == 40 and np.asarray(st.ring[0]).shape[0] == 160 and len(st.taps) == 3 and len(st.prev_cs) == 3
    print(f"saved stream {os.path.getsize(os.path.join(d, f'req_{rid}.frames'))} B replayed into D's ZcAssembler: complete, digests OK, S3 present")


if __name__ == "__main__":
    test_save_and_replay()
