"""Per-request host export lanes (pfrate 11-30, P_EXPORT_LANES > 1).

P's export worker did everything for every request in ONE thread, in arrival order: device event waits, the ttnn finalize of the host copies, then the host side (ZC conversion,
framing, crc, send). A request that ships its full state (catch-up of the whole history, e.g. 126k tokens: host conversion 1.8 s + send 1.0 s) held every later request's
records behind it, and its small deltas reported compute_s of seconds although their chunk took 0.2 s on the device [M, run_B16_zc_arm traces].

The device side stays in one thread (the caller of ``put``, in order). The host items of a request go to ONE lane, in order (a request's records keep their order); a new request
takes the least busy lane, so a small delta runs beside a full-state export instead of behind it."""
import queue
import threading


class LaneRouter:
    def __init__(self, n, handle, rid_of, on_error=None):
        self.handle, self.rid_of, self.on_error = handle, rid_of, on_error
        self.lane_of = {}
        self.qs = [queue.Queue() for _ in range(int(n))]
        self.ths = [threading.Thread(target=self._run, args=(q,), daemon=True) for q in self.qs]
        self.failed = []
        for th in self.ths:
            th.start()

    def _run(self, q):
        while True:
            x = q.get()
            if x is None:
                return
            if self.failed:
                continue
            try:
                self.handle(x)
            except Exception as e:  # noqa: BLE001
                self.failed.append(repr(e))
                if self.on_error is not None:
                    self.on_error(e)

    def put(self, item, last=False):
        """route one host item; ``last``: the request's final item (its lane assignment is dropped after it)"""
        r = self.rid_of(item)
        k = self.lane_of.get(r)
        if k is None:
            k = min(range(len(self.qs)), key=lambda i: self.qs[i].qsize())
            self.lane_of[r] = k
        self.qs[k].put(item)
        if last:
            self.lane_of.pop(r, None)

    def close(self, timeout=120):
        for q in self.qs:
            q.put(None)
        for th in self.ths:
            th.join(timeout=timeout)
