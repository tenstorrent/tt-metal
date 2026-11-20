# t714 step 1 (CPU only, no ttnn): what one torch OpenMP region costs in the states a request leaves behind.
import os, sys, time, threading
import torch

N = 73728
def region():  # one parallel region, like build_slot_routing's torch.full
    t = time.perf_counter(); torch.full((N,), -1, dtype=torch.long); return (time.perf_counter() - t) * 1e3
def nthreads():
    return len(os.listdir("/proc/self/task"))
def show(label, xs):
    print(f"{label:58s} " + " ".join(f"{x:6.2f}" for x in xs) + f"  ms | os threads {nthreads()}", flush=True)

print("torch", torch.__version__, "threads", torch.get_num_threads(), "affinity", len(os.sched_getaffinity(0)),
      "load", os.getloadavg()[0])
print([l for l in torch.__config__.parallel_info().splitlines() if "OpenMP" in l or "omp" in l.lower()][:4])
D = torch.get_num_threads()
show("first regions of the process", [region() for _ in range(6)])
show("hot, back to back", [region() for _ in range(6)])
for idle in (0.01, 0.1, 1.5):
    xs = []
    for _ in range(3):
        time.sleep(idle); xs += [region(), region()]
    show(f"after {idle}s idle (1st, 2nd) x3", xs)
def vae_toggle(n):
    torch.set_num_threads(n); torch.full((N,), 0, dtype=torch.long); torch.set_num_threads(D)
xs = []
for _ in range(3):
    vae_toggle(8); xs += [region(), region()]
show("after an 8-thread region then restore (1st, 2nd) x3", xs)
xs = []
for _ in range(3):
    vae_toggle(1); xs += [region(), region()]
show("after a 1-thread op then restore (1st, 2nd) x3", xs)
# a region run from another Python thread (its own libgomp pool), then the main thread again
def other(): torch.full((N,), 0, dtype=torch.long)
xs = []
for _ in range(3):
    th = threading.Thread(target=other); th.start(); th.join(); xs += [region(), region()]
show("after a region on another Python thread (1st, 2nd) x3", xs)
# a spinning native thread next to the team (a ttnn poller would look like this)
stop = False
def spin():
    x = torch.ones(8)
    while not stop: torch.add(x, x, out=x)  # releases the GIL each call
th = threading.Thread(target=spin, daemon=True); th.start(); time.sleep(0.05)
show("with one busy GIL-releasing thread", [region() for _ in range(6)])
stop = True; th.join()
torch.set_num_threads(1)
show("torch pinned to 1 thread", [region() for _ in range(6)])
