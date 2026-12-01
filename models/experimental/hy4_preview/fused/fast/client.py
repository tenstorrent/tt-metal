#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The client of the Hy4 fast server. Standard library only; run it by path (it starts in a few ms).

    client.py --cell ihc_site --root <tree> --mode check|perf|both [--opt rows=128,512 --opt samples=9 ...]
    client.py --status

``--root``: the candidate's tree (default: the working directory, which is a kernel-agent slot when the tool runs
the command). The request waits in fastd's queue for the window (which may wait for the Galaxy lock behind another
line's job), at most ``--timeout`` seconds.

Output, one line each (the lines a kernel-agent spec's regexes take):
    HY4_FAST <the cell's comparison and timing lines>
    HY4_FAST sample us=<value>                     per sample (perf)
    HY4_FAST metric us=<value>                     the cell's metric (perf); also in the cold cells' own form,
                                                   HY4_PF_CELL sample us=<value> / HY4_PF_CELL <site|routed> us=<value>
    HY4_FAST PASS cell=<c> mode=<m> comparisons=<n> equal in every bit ...      exit 0
    HY4_FAST FAIL cell=<c> mode=<m> ...                                            exit 1
    HY4_FAST HANG: device hang or timeout ... unrecoverable                        exit 3
    HY4_FAST UNAVAILABLE <life | board_down | stopping | busy | no fastd |
                          timeout_waiting (no window within --timeout: the request never ran on the device) |
                          timeout_running (in the worker, no answer yet when --timeout ended: no verdict)>   exit 75
``--json FILE`` also writes the whole reply.

The priority is 1 inside a kernel-agent job (TT_KAGENT_JOB is set), else 2; ``--prio`` overrides it. The client
never starts fastd inside a kernel-agent job (the tool kills a job's descendants: see fastd.py); elsewhere
``--start`` starts it detached when none answers.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MOCK = os.environ.get("HY4_MOCK", "0") == "1"
_BASE = f"/run/user/{os.getuid()}" if os.path.isdir(f"/run/user/{os.getuid()}") else "/tmp"


def run_dir(instance: str = "") -> str:
    """The run directory of an instance of fastd: HY4_FAST_RUN when set; else the default one's, with "-<name>" for a
    named instance (HY4_FAST_INSTANCE, or ``instance``). The kernel agent's instance is the unnamed one; a request
    that needs a window of its own tree (``--tree``: a model cell) goes to the instance "tree" unless one is named:
    one instance has ONE window, and such a request in the kernel agent's queue makes its windows close and reopen
    between the tool's commands (seen twice on 12-01)."""
    name = os.environ.get("HY4_FAST_INSTANCE", "") or instance
    default = f"{_BASE}/hy4-fast-{os.getuid()}" + ("-mock" if MOCK else "") + (f"-{name}" if name else "")
    return os.environ.get("HY4_FAST_RUN", default)


SOCK = os.path.join(run_dir(), "fastd.sock")
UNAVAILABLE = 75


def ask(msg: dict, timeout: float):
    """The reply, or None when no fastd answers on the socket. fastd says when it hands the request to the worker
    (``{"event": "started"}``): a request that gets no reply in ``timeout`` s comes back as ``timeout_waiting`` (it
    never ran on the device) or ``timeout_running`` (it was in the worker)."""
    s = socket.socket(socket.AF_UNIX)
    try:
        s.connect(SOCK)
    except OSError:
        s.close()
        return None
    s.sendall((json.dumps(msg) + "\n").encode())
    deadline, buf, started = time.time() + timeout, b"", False
    try:
        while True:
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                reply = json.loads(line)
                if reply.get("event") == "started":
                    started = True
                    continue
                return reply
            s.settimeout(max(0.05, deadline - time.time()))
            if time.time() >= deadline:
                raise socket.timeout()
            data = s.recv(1 << 20)
            if not data:
                return dict(status="error", error=dict(message="fastd closed the connection without an answer"))
            buf += data
    except socket.timeout:
        return dict(status="timeout_running" if started else "timeout_waiting", waited_s=timeout)
    finally:
        s.close()


PYTHON_OF_A_TREE = (
    "models/experimental/hy4_preview",
    "models/demos/deepseek_v3_d_p",
    "models/demos/deepseek_v3_b1/micro_ops",
)


def window_of(root: str, form: str) -> dict:
    """The window a model cell needs: the root's tree, a hash of its Python (the *.py files under PYTHON_OF_A_TREE,
    this package aside: another content = another window, a process cannot reload a model's package) and the
    environment the window starts with (``form``: a file of KEY=VALUE words; what the model reads at import)."""
    import hashlib
    import shlex

    h = hashlib.sha256()
    for top in PYTHON_OF_A_TREE:
        for base, dirs, files in os.walk(os.path.join(root, top)):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not (d == "fast" and base.endswith("fused")))
            for name in sorted(files):
                if name.endswith(".py"):
                    path = os.path.join(base, name)
                    with open(path, "rb") as f:
                        h.update(os.path.relpath(path, root).encode() + b"\0" + f.read() + b"\0")
    env = {}
    if form:
        with open(form) as f:
            for word in shlex.split(f.read(), comments=True):
                key, _, value = word.partition("=")
                env[key] = value
    return dict(tree=root, py=h.hexdigest()[:24], env=env)


def main() -> int:
    global SOCK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell")
    ap.add_argument("--root", default=".")
    ap.add_argument("--mode", default="check", choices=("check", "perf", "both"))
    ap.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--prio", type=int, default=1 if os.environ.get("TT_KAGENT_JOB") else 2)
    ap.add_argument("--timeout", type=float, default=1500.0)
    ap.add_argument("--budget", type=float, default=0.0, help="seconds the worker may take for this request")
    ap.add_argument("--json")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--start", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="only the verdict and metric lines")
    ap.add_argument(
        "--tree", action="store_true", help="a window of the ROOT's own Python (a model cell): see window_of"
    )
    ap.add_argument("--form", default="", help="with --tree: a file of KEY=VALUE words, the window's environment")
    ap.add_argument(
        "--strict", action="store_true", help="after the request: program cache cleared, allocator against the floor"
    )
    args = ap.parse_args()

    if args.status:
        reply = ask({"op": "status"}, 10)
        print(json.dumps(reply, indent=1) if reply else f"HY4_FAST UNAVAILABLE no fastd on {SOCK}")
        return 0 if reply else UNAVAILABLE
    if not args.cell:
        ap.error("--cell")
    msg = dict(
        op="run",
        cell=args.cell,
        root=os.path.realpath(args.root),
        mode=args.mode,
        prio=args.prio,
        opts=dict(kv.split("=", 1) for kv in args.opt),
        budget_s=args.budget,
        strict=args.strict,
    )
    if args.tree:
        msg["window"] = window_of(msg["root"], args.form)
        SOCK = os.path.join(run_dir("tree"), "fastd.sock")
    t0 = time.time()
    reply = ask(msg, args.timeout)
    if reply is None and args.start and not os.environ.get("TT_KAGENT_JOB"):
        subprocess.run([os.path.join(HERE, "fast.sh"), "start"], check=False)
        reply = ask(msg, args.timeout)
    if reply is None:
        print(f"HY4_FAST UNAVAILABLE no fastd on {SOCK} (start it: [HY4_FAST_INSTANCE=<name>] {HERE}/fast.sh start)")
        return UNAVAILABLE
    if args.json:
        with open(args.json, "w") as f:
            json.dump(reply, f, indent=1)
    status = reply.get("status")
    if status in ("life", "board_down", "stopping", "busy"):
        print(f"HY4_FAST UNAVAILABLE {status}: {reply.get('message', '')}")
        return UNAVAILABLE
    if status == "timeout_waiting":
        # (NOT the candidate's: it never ran. The kernel agent read the old exit 1 as the candidate's fault.)
        print(
            f"HY4_FAST UNAVAILABLE timeout_waiting: no window in {reply['waited_s']:.0f} s (the board was not ours in "
            f"time): the request NEVER RAN on the device and is dropped from the queue; try again"
        )
        return UNAVAILABLE
    if status == "timeout_running":
        print(
            f"HY4_FAST UNAVAILABLE timeout_running: the request was in the worker and had not answered after "
            f"{reply['waited_s']:.0f} s of this client's wait: no verdict (a device timeout would be answered as HANG)"
        )
        return UNAVAILABLE
    if not args.quiet:
        for line in reply.get("lines", []):
            print(f"HY4_FAST {line}")
    for line in (reply.get("extra") or {}).get("raw", []):  # (cell pytest: the test's own lines, unchanged)
        print(line)
    us = reply.get("us") or {}
    for value in us.get("samples", []):
        print(f"HY4_FAST sample us={value:.2f}")
    if "per" in us:
        print("HY4_FAST us a replay: " + ", ".join(f"{k}: {v['median']:.1f}" for k, v in us["per"].items()))
    if "metric" in us:
        print(f"HY4_FAST metric us={us['metric']:.2f}")
        # the cold cells' own metric lines, for a spec whose regexes are theirs
        names = {
            "ihc_site": ("HY4_PF_CELL", "site", 2),
            "ihc_site32": ("HY4_PF_CELL", "site", 2),
            "routed": ("HY4_PF_CELL", "routed", 2),
            "unit": ("HY4_PF_CELL", "routed", 2),
            "sliced": ("HY4_PF_CELL", "sliced", 2),
            "dec_router": ("HY4_RT_CELL", "chip", 3),
            "dec_site": ("HY4_SITE_CELL", "pair", 3),
        }
        if reply.get("cell") in names:
            prefix, name, digits = names[reply["cell"]]
            for value in us.get("samples", []):
                print(f"{prefix} sample us={value:.{digits}f}")
            print(f"{prefix} {name} us={us['metric']:.{digits}f}")
    baseline = reply.get("baseline") or {}
    took = (
        f"wall {reply.get('wall_s')} s (open {reply.get('open_s')}, setup {reply.get('setup_s')}, run "
        f"{reply.get('run_s')}; first builds {reply.get('build_s')}), queued {reply.get('queued_s')} s, client "
        f"{time.time() - t0:.2f} s; window {reply.get('window')} request {reply.get('window_served')}; bundle "
        f"{reply.get('bundle')}; caches {reply.get('caches')}; allocator restored {baseline.get('restored')}"
    )
    head = f"cell={reply.get('cell')} mode={reply.get('mode')}"
    if status == "hang":
        err = (reply.get("error") or {}).get("message") or reply.get("message", "")
        print(f"HY4_FAST HANG: device hang or timeout, the device is unrecoverable until a reset; {head}; {err[-500:]}")
        return 3
    if status == "ok" and reply.get("equal") is True:
        print(f"HY4_FAST PASS {head} comparisons={reply.get('comparisons')} equal in every bit; {took}")
        return 0
    if status == "mock":
        print(f"HY4_FAST MOCK {head} compiled and placed, nothing compared; {took}")
        return 0
    if status == "differ":
        for c in reply.get("checks", []):
            print(f"HY4_FAST DIFFERS {c.get('line')}")
        print(
            f"HY4_FAST FAIL {head} comparisons={reply.get('comparisons')} differing={reply.get('differing')}: "
            f"NOT equal in every bit; {took}"
        )
        return 1
    err = reply.get("error") or {}
    print(f"HY4_FAST ERROR {err.get('message', reply.get('message', ''))}")
    print(f"HY4_FAST FAIL {head} status={status}; {took}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
