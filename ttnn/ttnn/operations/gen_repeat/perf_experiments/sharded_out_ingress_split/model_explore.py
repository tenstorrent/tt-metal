"""Offline link-load model over r0_traffic.json (no device): peak per-link / per-NIU bytes of NoC assignments."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from noc_route_model import Load  # noqa: E402

d = json.load(open(Path(__file__).parent / "r0_traffic.json"))
T = {tuple(map(int, k.split(","))): v for k, v in d["traffic"].items()}


def ev(name, f):
    L = Load()
    for (cx, cy), (me, writes, reads) in T.items():
        r, w = f(cx, cy)
        for dst, b in writes:
            L.add(w, tuple(me), tuple(dst), b)
        for src, b in reads:
            L.add(r, tuple(src), tuple(me), b)
    print(f"{name:34s} peak={L.peak():6d} {L.summary()}")


ev("base R0 W1", lambda x, y: (0, 1))
ev("R0 W0", lambda x, y: (0, 0))
ev("R1 W0", lambda x, y: (1, 0))
ev("R1 W1", lambda x, y: (1, 1))
for k in range(1, 10):
    ev(f"W0 rows>={k} else W1, R0", lambda x, y, k=k: (0, 0 if y >= k else 1))
for k in range(1, 10):
    ev(f"W0 rows<{k} else W1, R0", lambda x, y, k=k: (0, 0 if y < k else 1))
ev("W by col parity R0", lambda x, y: (0, x % 2))
ev("W by row parity R0", lambda x, y: (0, y % 2))
for k in range(1, 11):
    ev(f"W0 cols>={k} else W1, R0", lambda x, y, k=k: (0, 0 if x >= k else 1))
print("--- paired readers (R = 1 - W)")
for k in range(1, 10):
    ev(f"W0 rows>={k} else W1, R pair", lambda x, y, k=k: (1 - (0 if y >= k else 1), 0 if y >= k else 1))
for k in range(1, 10):
    ev(f"W0 rows<{k} else W1, R pair", lambda x, y, k=k: (1 - (0 if y < k else 1), 0 if y < k else 1))
for k in range(1, 11):
    ev(f"W0 cols>={k} else W1, R pair", lambda x, y, k=k: (1 - (0 if x >= k else 1), 0 if x >= k else 1))
