#!/usr/bin/env python3
"""exp1405c.py: CPU only. The raw export (spot1405.py's export: x264 veryfast crf 17, mbtree=0, from the job's lossless frames)
of part C's six orbit clips (label c3, case ex6), so the motion scores can start. A rerun skips what is on disk."""
from pathlib import Path

D = Path("/home/smarton/fasth3/tt-metal/tt-project/t1405")
_src = (D / "spot1405.py").read_text()
_ns = {"__name__": "spot1405", "__file__": str(D / "spot1405.py")}
exec(compile(_src[: _src.index("\ndef main(")], str(D / "spot1405.py"), "exec"), _ns)
for arm in ("m4one", "m4zero"):
    for seed in (42, 43, 44):
        token = f"ex6-10-{arm}-s{seed}"
        r = _ns["rec"]("c3", token)
        print(token, _ns["export"]("c3", token, r), r["crc32"], flush=True)
