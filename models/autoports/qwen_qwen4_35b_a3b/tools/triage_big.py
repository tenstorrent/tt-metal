"""tt-triage with a large Cap'n Proto receive limit (run only inside devjob: triage touches the boards).

The megakernel programs carry multi-MB generated kernel sources, so Inspector's getPrograms reply (every program's
kernels with their source and runtime args) is larger than pycapnp's default 8M-word (64 MiB) traversal limit. The
client then raises a local KjException, which tools/triage/inspector_data.py swallows (only remote exceptions are
re-raised), so getPrograms() returns None and dispatcher_data and every callstack / semaphore / CB dump fails
("'NoneType' object has no attribute 'programs'"). This wrapper raises the limit on the RPC client and runs tt-triage
unchanged.

  python triage_big.py --probe          # connect to the live Inspector RPC, call getPrograms, print size or the error
  python triage_big.py <tt-triage args> # tt-triage with the raised limit
"""

import os
import sys

T = "/home/ubuntu/bringup/tt-metal/tools"
sys.path.insert(0, os.path.join(T, "triage"))

import capnp  # noqa: E402

LIMIT_WORDS = 1 << 32  # 32 GiB: no practical limit
_orig = capnp.TwoPartyClient


def _big(*a, **k):
    k.setdefault("traversal_limit_in_words", LIMIT_WORDS)
    return _orig(*a, **k)


def probe():
    import asyncio
    import time

    import inspector_data as I

    for big in (False, True):
        capnp.TwoPartyClient = _big if big else _orig
        c = I.InspectorRpcController("localhost", 50051)
        t = time.time()
        fut = asyncio.run_coroutine_threadsafe(c._InspectorRpcController__call_rpc("getPrograms"), c.loop)
        try:
            r = fut.result()
            ks = sum(len(p.kernels) for p in r.programs)
            src = sum(len(k.source) for p in r.programs for k in p.kernels)
            print(f"[probe] limit {'raised' if big else 'default'}: getPrograms OK, {len(r.programs)} programs, "
                  f"{ks} kernels, {src / 2**20:.1f} MiB source, {time.time() - t:.1f} s", flush=True)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            print(f"[probe] limit {'raised' if big else 'default'}: getPrograms raised {type(e).__name__}: "
                  f"{str(e)[:300]}", flush=True)  # fmt: skip
        c.stop()
    capnp.TwoPartyClient = _big


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        probe()
        sys.exit(0)
    capnp.TwoPartyClient = _big
    sys.argv[0] = os.path.join(T, "tt-triage.py")
    from triage import main

    main()
