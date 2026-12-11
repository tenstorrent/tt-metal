#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Usage: trace_pack.py pack TRACE_DIR            # print the trace dir into the log (gzip tar, base64, between markers)
       trace_pack.py unpack LOGFILE OUT_DIR     # restore it from a CI log (gh run view --log output works as is)

Moves the LLK 2.0 trace hook's files (TT_LLK2_TRACE_DIR) out of a CI job through its log, for jobs that upload no
artifacts. Lines look like `LLK2_TRACE_PACK <n> <base64>` between `LLK2_TRACE_PACK_BEGIN <sha256>` and
`LLK2_TRACE_PACK_END`; anything before the marker on a line (timestamps, job and step names) is ignored.
"""
import base64
import hashlib
import io
import re
import sys
import tarfile
from pathlib import Path

WIDTH = 2000


def pack(trace_dir):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(Path(trace_dir).glob("*.jsonl")):
            tar.add(p, arcname=p.name)
    data = buf.getvalue()
    b64 = base64.b64encode(data).decode()
    print(f"LLK2_TRACE_PACK_BEGIN {hashlib.sha256(data).hexdigest()} {len(data)}", flush=True)
    for i in range(0, len(b64), WIDTH):
        print(f"LLK2_TRACE_PACK {i // WIDTH} {b64[i:i + WIDTH]}")
    print("LLK2_TRACE_PACK_END", flush=True)
    return 0


def unpack(logfile, out_dir):
    text = Path(logfile).read_text(errors="replace")
    begin = re.search(r"LLK2_TRACE_PACK_BEGIN ([0-9a-f]{64}) (\d+)", text)
    if not begin:
        print("error: no LLK2_TRACE_PACK_BEGIN in the log", file=sys.stderr)
        return 1
    chunks = {}
    for m in re.finditer(r"LLK2_TRACE_PACK (\d+) ([A-Za-z0-9+/=]+)", text[begin.end() :]):
        chunks.setdefault(int(m.group(1)), m.group(2))
    data = base64.b64decode("".join(chunks[i] for i in sorted(chunks)))
    if hashlib.sha256(data).hexdigest() != begin.group(1):
        print("error: checksum mismatch (log truncated?)", file=sys.stderr)
        return 1
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or "/" in member.name or member.name.startswith("."):
                continue
            (Path(out_dir) / member.name).write_bytes(tar.extractfile(member).read())
            print(Path(out_dir) / member.name)
    return 0


def main(argv):
    if len(argv) == 2 and argv[0] == "pack":
        return pack(argv[1])
    if len(argv) == 3 and argv[0] == "unpack":
        return unpack(argv[1], argv[2])
    print(__doc__.split("\n\n")[0], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
