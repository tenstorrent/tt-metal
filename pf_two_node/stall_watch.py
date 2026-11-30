"""P-process stall watch (pf2X 11-30: PREFILL_REQs reached P's reader 22-41 s after D's send returned while P was idle; P's reader thread AND its main loop were silent; cause unknown).

``start(path)``: a heartbeat thread re-arms ``faulthandler.dump_traceback_later(T, repeat=False)`` every second. If the GIL is held for more than T seconds (a long C call that does not
release it) the heartbeat cannot re-arm and faulthandler's own C thread (no GIL needed) dumps every Python stack to ``path``. ``note_arrival_lag(rid, lag_s)``: when D's send-to-P-reader
lag of a PREFILL_REQ exceeds P_STALL_LAG_S (1 s), dump all stacks too (catches a blocked, not GIL-starved, process) and print a 'PQ ARRIVAL_LAG' line. Env: P_STALL_WATCH (default 1),
P_STALL_S (T, default 5), P_STALL_LAG_S (1)."""
import faulthandler
import os
import threading
import time

_f = None


def start(path):
    global _f
    if os.environ.get("P_STALL_WATCH", "1") != "1" or _f is not None:
        return
    _f = open(path, "a", buffering=1)
    t_ = float(os.environ.get("P_STALL_S", "5"))

    def beat():  # (re-arm every T/4: the timer only fires when the GIL was unavailable for most of T)
        while True:
            faulthandler.dump_traceback_later(t_, repeat=False, file=_f, exit=False)
            time.sleep(t_ / 4.0)

    threading.Thread(target=beat, daemon=True, name="p-stall-watch").start()
    print(f"PQ STALL_WATCH on: GIL stalls > {t_:.0f} s dump all stacks to {path}", flush=True)


def note_arrival_lag(rid, lag_s, log=print):
    if lag_s is None:
        return
    if lag_s > float(os.environ.get("P_STALL_LAG_S", "1")):
        log(f"PQ ARRIVAL_LAG rid={rid} {lag_s:.2f} s (D send returned -> P reader)")
        if _f is not None:
            _f.write(f"\n=== ARRIVAL_LAG rid={rid} {lag_s:.2f} s at {time.time():.3f} ===\n")
            faulthandler.dump_traceback(file=_f, all_threads=True)
