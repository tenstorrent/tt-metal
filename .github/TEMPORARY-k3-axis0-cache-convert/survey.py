"""Plan every tensorbin of a source cache without writing anything: classes, counts, bytes, and any file the
transform does not recognize. Reads headers only.

    python3 survey.py <source dir> [--threads 16]
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import flip
import tbin


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def template(name: str) -> str:
    name = re.sub(r"^layer_\d+\.", "layer_N.", name)
    name = re.sub(r"^attn_res\.layers\.\d+\.", "attn_res.layers.N.", name)
    return re.sub(r"routed_expert\.local_\d+_", "routed_expert.local_E_", name)


def survey_one(args):
    source, name = args
    try:
        target = flip.target_name(name)
        if target is None:
            return name, "obsolete", None, os.stat(os.path.join(source, name)).st_size, None
        header, size = tbin.read_header(os.path.join(source, name))
        p = flip.plan(header, size, name)
        return name, p.kind, header, size, None
    except (flip.UnrecognizedFile, tbin.FormatError, OSError, Exception) as error:  # noqa: BLE001 - reported, fatal
        return name, "UNRECOGNIZED", None, 0, f"{type(error).__name__}: {error}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    entries = sorted(e.name for e in os.scandir(args.source))
    markers = [n for n in entries if re.fullmatch(r"\.layer_\d+\.complete", n)]
    tensorbins = [n for n in entries if n.endswith(".tensorbin")]
    other = [n for n in entries if n not in set(markers) and not n.endswith(".tensorbin")]
    print(f"{stamp()} START entries={len(entries)} tensorbins={len(tensorbins)} markers={len(markers)} other={other}", flush=True)

    kinds = collections.Counter()
    kind_bytes = collections.Counter()
    by_template = collections.defaultdict(collections.Counter)
    failures = []
    last = time.time()
    with ThreadPoolExecutor(args.threads) as pool:
        for done, (name, kind, header, size, error) in enumerate(
            pool.map(survey_one, [(args.source, n) for n in tensorbins]), 1
        ):
            kinds[kind] += 1
            kind_bytes[kind] += size
            if error:
                failures.append((name, error))
            detail = ""
            if header is not None:
                detail = f"{header.placement_names()} mesh={header.mesh_shape} hdr={header.header_size} dtype={tbin.DATA_TYPES.get(header.data_type)}"
            by_template[template(name)][(kind, detail)] += 1
            if time.time() - last > 30:
                last = time.time()
                print(f"{stamp()} PROGRESS {done}/{len(tensorbins)} {dict(kinds)}", flush=True)

    for name in sorted(by_template):
        for (kind, detail), count in sorted(by_template[name].items()):
            print(f"TEMPLATE {count:6d} {kind:17s} {name}  {detail}")
    for name, error in failures[:50]:
        print(f"FAIL {name}: {error}")
    summary = " ".join(f"{k}={kinds[k]}({kind_bytes[k] / 1e9:.1f}GB)" for k in sorted(kinds))
    print(f"{stamp()} END {summary} unrecognized={len(failures)}", flush=True)
    return 1 if failures or other else 0


if __name__ == "__main__":
    sys.exit(main())
