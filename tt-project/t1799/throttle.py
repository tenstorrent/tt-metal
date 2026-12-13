"""throttle.py <bytes a second> (task 1799): stdin to stdout at no more than that rate"""
import sys
import time

rate = float(sys.argv[1])
r, w = sys.stdin.buffer, sys.stdout.buffer
t0, n = time.time(), 0
while True:
    b = r.read1(1 << 16)
    if not b:
        break
    w.write(b)
    n += len(b)
    d = n / rate - (time.time() - t0)
    if d > 0:
        w.flush()
        time.sleep(d)
w.flush()
