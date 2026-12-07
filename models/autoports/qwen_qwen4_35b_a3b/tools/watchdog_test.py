"""Test of serve_run.sh's engine-stall watchdog (SERVE_WATCHDOG_S): simulated stalls by SIGSTOP of the EngineCore.

Run as serve_run's EVAL_CMD (URL, MODEL_NAME, QWEN4_STEP_LOG in the environment), with SERVE_WATCHDOG_S (e.g. 60) and
SERVE_WATCHDOG_PREFILL_S (e.g. 180) set for serve_run:
  1. a short request (server works), then idle for SERVE_WATCHDOG_S + 40 s: no restart
  2. prefill stall: a long prompt; SIGSTOP the engine right after its first prefill_start step line. The watchdog must
     NOT restart before SERVE_WATCHDOG_PREFILL_S - margin (a long prefill is progress), and must restart after it;
     the client retries until a reply comes from the restarted server
  3. decode stall: a long generation; SIGSTOP the engine once decode steps flow; the watchdog must restart within
     SERVE_WATCHDOG_S + slack; the client retries until a reply
  4. a short request after the restarts, idle again: still exactly 2 restarts
Prints PASS / FAIL per check and exits 1 on any FAIL.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request

URL = os.environ["URL"].rstrip("/")
MODEL = os.environ["MODEL_NAME"]
STEP_LOG = os.environ["QWEN4_STEP_LOG"]
WD_LOG = os.path.join(os.path.dirname(STEP_LOG), "watchdog.log")
STALL = int(os.environ.get("SERVE_WATCHDOG_S", "60"))
PSTALL = int(os.environ.get("SERVE_WATCHDOG_PREFILL_S", "180"))
fails = []


def log(*a):
    print(f"[wdtest] {time.strftime('%H:%M:%S', time.gmtime())}", *a, flush=True)


def check(ok, what):
    log(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


def chat(prompt, max_tokens, timeout=1800):
    body = json.dumps(dict(model=MODEL, messages=[dict(role="user", content=prompt)], max_tokens=max_tokens,
                           temperature=0, ignore_eos=True)).encode()  # fmt: skip
    req = urllib.request.Request(URL + "/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat_retry(prompt, max_tokens, budget_s=2400):
    """the eval client's behaviour: retry on connection errors / 5xx until a reply"""
    t0, n = time.time(), 0
    while time.time() - t0 < budget_s:
        n += 1
        try:
            out = chat(prompt, max_tokens)
            return out, n, time.time() - t0
        except Exception as e:  # noqa: BLE001 (any transport error = server down: retry)
            log(f"attempt {n}: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(15)
    return None, n, time.time() - t0


def steps():
    try:
        with open(STEP_LOG) as f:
            return [json.loads(x) for x in f if x.strip()]
    except FileNotFoundError:
        return []


def stalls():
    try:
        with open(WD_LOG) as f:
            return [x for x in f if "STALL" in x]
    except FileNotFoundError:
        return []


def engine_pids():
    out = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "EngineCore"], capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


def stop_engine():
    pids = engine_pids()
    for p in pids:
        os.kill(p, signal.SIGSTOP)
    log(f"SIGSTOP engine pids {pids}")
    return bool(pids)


def background(prompt, max_tokens):
    res = {}

    def run():
        try:
            res["out"] = chat(prompt, max_tokens)
        except Exception as e:  # noqa: BLE001
            res["err"] = f"{type(e).__name__}: {str(e)[:120]}"

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, res


def wait_stall(n_before, limit_s):
    t0 = time.time()
    while time.time() - t0 < limit_s:
        if len(stalls()) > n_before:
            return time.time() - t0
        time.sleep(2)
    return None


# 1. the server works
out = chat("Say hello.", 16)
check(bool(out.get("choices")), "short request before the stalls")

# 1b. idle after a finished request: no restart (the last step line is a read, /metrics shows no work)
time.sleep(STALL + 40)
check(len(stalls()) == 0, f"no restart while idle for {STALL + 40} s")

# 2. prefill stall
n0, s0 = len(steps()), len(stalls())
long_prompt = "Count the words in this text. " + " ".join(f"w{i} lorem ipsum dolor" for i in range(6000))
t, res = background(long_prompt, 16)
t0 = time.time()
while time.time() - t0 < 120 and not any(s.get("kind") == "prefill_start" for s in steps()[n0:]):
    time.sleep(0.05)
saw = any(s.get("kind") == "prefill_start" for s in steps()[n0:])
check(saw, "a prefill_start step line before the prefill")
check(stop_engine(), "found the EngineCore to stop (prefill)")
ts = time.time()
dt = wait_stall(s0, PSTALL + 300)
check(
    dt is not None and dt >= PSTALL - 20, f"prefill stall: restart after {dt and round(dt)} s, not before ~{PSTALL} s"
)
t.join(timeout=900)
log(f"in-flight prefill request: {'reply' if 'out' in res else res.get('err')}")
out, n, w = chat_retry("Say hello again.", 16)
check(out is not None, f"reply after the prefill-stall restart ({n} attempts, {w:.0f} s)")

# 3. decode stall
n1, s1 = len(steps()), len(stalls())
t, res = background("Write a long story about a lighthouse.", 4000)
t0 = time.time()
while time.time() - t0 < 300 and sum(s.get("kind") == "decode" for s in steps()[n1:]) < 200:
    time.sleep(0.1)
check(sum(s.get("kind") == "decode" for s in steps()[n1:]) >= 200, "decode steps flow before the decode stall")
check(stop_engine(), "found the EngineCore to stop (decode)")
dt = wait_stall(s1, STALL + 120)
check(dt is not None and dt <= STALL + 60, f"decode stall: restart after {dt and round(dt)} s (limit {STALL} s)")
t.join(timeout=900)
log(f"in-flight decode request: {'reply' if 'out' in res else res.get('err')}")
out, n, w = chat_retry("Say hello a third time.", 16)
check(out is not None, f"reply after the decode-stall restart ({n} attempts, {w:.0f} s)")

# 4. healthy after the restarts: one more request, no extra restart
out = chat("Count to five.", 32)
check(bool(out.get("choices")), "short request after the restarts")
time.sleep(STALL + 40)
check(len(stalls()) == s1 + 1, f"exactly 2 watchdog restarts, none while idle after them ({len(stalls())})")
print("WDTEST", "ALL PASS" if not fails else f"FAIL: {fails}", flush=True)
sys.exit(1 if fails else 0)
