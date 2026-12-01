#!/usr/bin/env python3
"""Stand-in D for P-side protocol tests (no device): listens like D, sends PREFILL_REQs one after another and checks what P ships.
usage (PYTHONPATH=dir containing pf_two_node): python3 -m pf_two_node.fake_d PORT [json plan]  where plan = [{"n":..,"d_hit":..,"ids_from":k}, ...] (ids = proxy ids offset k*100003... same ids prefix when ids_from equal)
Reports per request: bytes, frames, first/last REC times, ship range seen (min/max record positions per (cfg,layer)), digest result; and, when requests share a prefix, whether the rows of the
shared range are byte-identical between requests."""
import json, sys, time, threading
import numpy as np
from . import frames as F
from .sender import RefReceiver

def main():
    port = int(sys.argv[1]); plan = json.loads(sys.argv[2]); ids_file = sys.argv[3]
    base = np.asarray(json.load(open(ids_file))["token_ids"], dtype=np.int64)
    import os as _os

    if _os.environ.get("FAKE_D_SAVE"):
        _os.makedirs(_os.environ["FAKE_D_SAVE"], exist_ok=True)
    zc = json.loads(_os.environ["FAKE_D_ZC"]) if _os.environ.get("FAKE_D_ZC") else None  # e.g. {"ring_rows": 128, "key_cols": 8}: offer zero-conversion records
    rx = RefReceiver(port=port, ns=4, host="0.0.0.0", keep=not zc, zc=zc)
    print("fake D listening", rx.port, flush=True)
    while rx.s0 is None:
        time.sleep(0.2)
    time.sleep(2)
    for i, p in enumerate(plan):
        if "live" in p:  # marker entry: write the P live-switch file (P_LIVE_FILE on the same host) and go on
            json.dump(p["live"], open(__import__("os").environ["FAKE_D_LIVE"], "w"))
            print(f"FAKE_D live switch {p['live']}", flush=True)
            continue
        rid = int(_os.environ.get("FAKE_D_RID0", "5000")) + i  # (pfrate 11-30: record sets with requested request ids)
        if p.get("ids_file"):  # (pfrate 12-01: exact token ids of a real prompt, e.g. as D tokenized it; n = its length unless given)
            ids = np.load(p["ids_file"]).astype(np.int64).reshape(-1)[: int(p.get("n") or 1 << 40)]
            p = dict(p, n=int(ids.size))
        else:
            ids = np.take(base, p.get("ids_from", 0) + np.arange(p["n"]), mode="wrap")
        if p.get("sys"):  # shared system prompt: the first `sys` tokens are the same for every conversation (as AgentX)
            k_ = min(int(p["sys"]), int(p["n"]))
            ids[:k_] = np.take(base, np.arange(k_), mode="wrap")
        meta = {"cap_align": 512, "d_hit": p.get("d_hit", 0), **({"zc_tail": 1} if p.get("zc_tail") else {}), **({"no_halo_m": 1} if p.get("no_halo_m") else {}), **dict(p.get("meta_extra") or {})}
        payload_json = json.dumps({"request_id": rid, "n": int(ids.size), "mode": "exact", "allow_approx": False, "ids_crc32": __import__("zlib").crc32(ids.astype("<u4").tobytes()) & 0xFFFFFFFF, **meta}, separators=(",", ":")).encode()
        import struct
        fr = F.pack_frame(F.T_PREFILL_REQ, struct.pack("<I", len(payload_json)) + payload_json + ids.astype("<u4").tobytes(), rid)
        if _os.environ.get("FAKE_D_SAVE"):  # the prompt of the saved record stream
            np.save(_os.path.join(_os.environ["FAKE_D_SAVE"], f"ids_{rid}.npy"), ids.astype(np.uint32))
            json.dump(dict(p, rid=rid, n=int(ids.size), cap_align=512), open(_os.path.join(_os.environ["FAKE_D_SAVE"], f"req_{rid}.json"), "w"))
        t0 = time.time()
        with rx.slk:
            rx.s0.sendall(fr)
        while not any(l["rid"] == rid for l in rx.log):
            time.sleep(0.05)
            if time.time() - t0 > 600:
                print(f"FAKE_D rid={rid} TIMEOUT", flush=True); break
        l = [x for x in rx.log if x["rid"] == rid]
        if l:
            l = l[0]
            kept = rx.kept.get(rid, {})
            kept = kept if isinstance(kept, dict) else {}
            rng = {f"{c}:{la}": (min(d), max(d) + 31, len(d)) for (c, la), d in kept.items() if c != 0 and d}
            print(f"FAKE_D rid={rid} n={p['n']} d_hit={p.get('d_hit',0)} ok={l['ok']} bytes={l['bytes']} frames={l['frames']} wall={time.time()-t0:.2f}s ranges(sample)={dict(list(rng.items())[:3])}", flush=True)
    # shared-prefix identity: rows present in both request i and j
    for i in range(len(plan)):
        for j in range(i + 1, len(plan)):
            if "live" in plan[i] or "live" in plan[j] or plan[i].get("ids_from") != plan[j].get("ids_from"):
                continue  # only requests of the same conversation (same ids) can share records
            a, b = rx.kept.get(int(_os.environ.get("FAKE_D_RID0", "5000")) + i, {}), rx.kept.get(int(_os.environ.get("FAKE_D_RID0", "5000")) + j, {})
            same = diff = 0
            for k in a:
                if k[0] == 0 or k not in b:
                    continue
                for pos, v in a[k].items():
                    if pos in b[k]:
                        if b[k][pos] == v: same += 1
                        else: diff += 1
            print(f"FAKE_D overlap rid{5000+i}/rid{5000+j}: identical records {same}, different {diff}", flush=True)
    print("FAKE_D DONE", flush=True)

if __name__ == "__main__":
    main()
