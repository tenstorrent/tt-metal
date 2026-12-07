"""tt-triage with large Cap'n Proto limits (run only inside devjob: triage touches the boards).

The megakernel programs carry multi-MB generated kernel sources, so Inspector's getPrograms reply (every program's
kernels with their source and runtime args) is larger than pycapnp's default 8M-word (64 MiB) traversal limit. The
client then raises a local KjException, which tools/triage/inspector_data.py swallows (only remote exceptions are
re-raised), so getPrograms() returns None and dispatcher_data and every callstack / semaphore / CB dump fails
("'NoneType' object has no attribute 'programs'"). This wrapper raises the limit on the RPC client and runs tt-triage
unchanged.

Live RPC cannot work at that size: Metal's RPC server also refuses to send a message over the 8M-word limit
("Trying to send Cap'n Proto message larger than our single-message size limit", measured: getPrograms = 31.2M
words). The working path is the serialized one: TT_METAL_OPERATION_TIMEOUT_SECONDS makes Metal detect the hang, write
every parameterless RPC reply to $TT_METAL_LOGS_PATH/generated/inspector/<method>.capnp.bin (no size limit on write),
then run TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE while the hung process is still alive. Point triage at those
files with --inspector-log-path and a dead --inspector-rpc-port; their read_packed is patched here to the same large
limit.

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


class _BigStruct(capnp.lib.capnp._StructModule):
    # inspector_data reads inside `with open(...)`: read_packed streams lazily from the fd, which is closed by the time a
    # large reply's later segments are read ("Bad file descriptor", hang_repro4 LOOP_B8_3). Read the bytes up front.
    def read_packed(self, file, *a, **k):
        return self.from_bytes_packed(file.read(), traversal_limit_in_words=LIMIT_WORDS)


def patch():
    capnp.TwoPartyClient = _big
    capnp.lib.capnp._StructModule = _BigStruct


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


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        probe()
        sys.exit(0)
    patch()
    sys.argv[0] = os.path.join(T, "tt-triage.py")
    from triage import main

    main()
