import json, subprocess, threading, time
import ttnn

def open_mesh(shape=(1, 4), **kw):
    return ttnn.open_mesh_device(ttnn.MeshShape(*shape), **kw)

def aiclk():
    d = json.loads(subprocess.run(["tt-smi", "-s"], capture_output=True, text=True).stdout)
    return [int(x["telemetry"].get("aiclk")) for x in d["device_info"]]

class Sampler:
    def __init__(self):
        self.s = []; self.stop = False
    def __enter__(self):
        def run():
            while not self.stop:
                try: self.s.append(aiclk())
                except Exception as e: pass
                time.sleep(0.3)
        self.t = threading.Thread(target=run); self.t.start(); return self
    def __exit__(self, *a):
        self.stop = True; self.t.join()

def time_trace(mesh, fn, reps=50, iters=20):
    """fn() enqueues one op. Captures `reps` calls in one trace, runs it `iters` times; returns us per op."""
    fn(); ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(reps): fn()
    finally:
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False); ttnn.synchronize_device(mesh)
    t = time.perf_counter()
    for _ in range(iters): ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = time.perf_counter() - t
    ttnn.release_trace(mesh, tid)
    return dt / (reps * iters) * 1e6
