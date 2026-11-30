"""P request queue ORDER (P_SDF=1, default off). D sends every request at once (DSV41_TWO_NODE_INFLIGHT large); they wait in the sender's control-event list in arrival order. With P_SDF=1 the serve loop takes
the SHORTEST-DELTA request first: estimated P work = cap - d_hit (tokens; D's resident hit is the best proxy for what P will not have to recompute; cold = cap), minus AGING (P_SDF_AGE tokens/s, default 2000):
key = est - age * seconds_waited, so a giant overtakes small requests after cap/age seconds (600k: 300 s). Ties: arrival order (FIFO). ABORTs are taken first. Depth of the queue is logged at every pick ('PQ QUEUE')."""
import json
import os
import struct
import time


def meta_of(payload):
    (jl,) = struct.unpack_from("<I", payload, 0)
    return json.loads(bytes(payload[4 : 4 + jl]))


def est_work(meta):
    n, align = int(meta["n"]), int(meta.get("cap_align") or 0)
    cap = (n - 1) // align * align if align else n
    d_hit = min(int(meta.get("d_hit") or 0) // 32 * 32, cap)
    return max(1, cap - d_hit) if d_hit > 0 else max(1, cap)


def wait_best(sender, types, timeout, abort_type, seen, cache, age, sdf, log=print, clock=time.time):
    """Like PSender.wait_event but picks the best queued PREFILL_REQ (sdf) or the oldest (not sdf); logs the queue depth. Raises TimeoutError like wait_event."""
    with sender.cv:
        ok = sender.cv.wait_for(lambda: any(e[0] in types for e in sender.events) or sender.err, timeout)
        if not ok or not any(e[0] in types for e in sender.events):
            raise TimeoutError(f"no {types} event; err={sender.err}")
        for k, e in enumerate(sender.events):
            if e[0] == abort_type:
                return sender.events.pop(k)
        if os.environ.get("P_RESEND_FIRST", "1") == "1":  # pfrate 11-30: a D RESEND_FULL ("resend": 1) goes first (P computed it already: a 'same' that only ships), oldest first
            for k, e in enumerate(sender.events):
                if e[0] in types and e[0] != abort_type:
                    try:
                        rs_ = bool(meta_of(e[2]).get("resend"))
                    except Exception:  # noqa: BLE001
                        rs_ = False
                    if rs_:
                        ev = sender.events.pop(k)
                        log(f"PQ QUEUE pick rid={ev[1]} RESEND first (depth {sum(1 for x in sender.events if x[0] in types) + 1})")
                        seen.pop(ev[1], None)
                        cache.pop(ev[1], None)
                        return ev
        now = clock()
        cand = [(k, e) for k, e in enumerate(sender.events) if e[0] in types]
        best_k, best_key = cand[0][0], None
        for k, e in cand:
            seen.setdefault(e[1], now)
            if sdf:
                if e[1] not in cache:
                    try:
                        cache[e[1]] = est_work(meta_of(e[2]))
                    except Exception:  # noqa: BLE001
                        cache[e[1]] = 1 << 30
                key = cache[e[1]] - age * (now - seen[e[1]])
                if best_key is None or key < best_key:
                    best_k, best_key = k, key
        ev = sender.events.pop(best_k)
        depth = len(cand)
        log(f"PQ QUEUE depth={depth} pick rid={ev[1]} est={cache.get(ev[1])} waited={now - seen.get(ev[1], now):.1f}s sdf={int(bool(sdf))}")
        seen.pop(ev[1], None)
        cache.pop(ev[1], None)
        return ev
