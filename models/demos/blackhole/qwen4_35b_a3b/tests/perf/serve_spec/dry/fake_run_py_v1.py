#!/usr/bin/env python3
"""fake tt-inference-server run.py for the dry run: starts mock_server_v1.py detached, prints the two lines the windows grep ('log file: ..', 'Created local server process PID: ..'), waits for /health, exits 0 (like run.py --local-server)."""
import os
import subprocess
import sys
import time
import urllib.request

d = os.path.dirname(os.path.abspath(__file__))
log = os.path.join(os.environ["DRY_DIR"], "server.log")
open(log, "w").close()
p = subprocess.Popen(
    [sys.executable, f"{d}/mock_server_v1.py", log],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
print(f"log file: {log}")
print(f"Created local server process PID: {p.pid}")
for _ in range(50):
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1)
        break
    except OSError:
        time.sleep(0.2)
sys.exit(0)
