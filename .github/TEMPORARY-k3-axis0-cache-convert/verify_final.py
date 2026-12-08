"""Verify derived files in the final cache directory against the source cache and the derive manifests.

    python3 verify_final.py <source dir> <final dir> --manifest <file> [...] [--layers 0-23] [--globals]
                            [--source-listing <ls -la --time-style=+%s output taken before the work>]
                            [--write-markers] [--expect-complete] [--threads 16]

Checks, for the selected layers (and model-level files with --globals):
  1. source unchanged against the initial listing (names, sizes, mtimes; tensorbin and marker counts)
  2. two-way names and sizes: every source tensorbin's twin (flip.target_name; obsolete KDA versions excluded)
     is in the final directory with the source's size, and the final directory holds no other tensorbin of the
     selection
  3. mode 664 and group cache-writers on every selected file
  4. the manifests name exactly the selected files, with their sizes
  5. read-back with O_DIRECT (storage, not the page cache): sha256 of every selected file equals the hash taken
     while it was written
With --write-markers, and only when 1-5 pass, creates `.layer_N.complete` for the selected layers.
With --expect-complete, also requires 93 markers and nothing in the final directory but twins and markers.
"""

from __future__ import annotations

import argparse
import grp
import hashlib
import mmap
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import derive
import flip

NUM_LAYERS = 93
MARKER = re.compile(r"^\.layer_(\d+)\.complete$")


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def sha256_file(path: str) -> str:
    """sha256 of the file read with O_DIRECT, so the bytes come from storage and not from this host's page cache
    (which still holds what the derive wrote). Fails where the filesystem refuses O_DIRECT."""
    digest = hashlib.sha256()
    buffer = mmap.mmap(-1, 16 << 20)  # page-aligned, as O_DIRECT requires
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        view = memoryview(buffer)
        while True:
            count = os.readv(fd, [buffer])
            if count == 0:
                return digest.hexdigest()
            digest.update(view[:count])
    finally:
        view.release()
        os.close(fd)
        buffer.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("final")
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--layers")
    parser.add_argument("--globals", action="store_true", dest="with_globals")
    parser.add_argument("--source-listing")
    parser.add_argument("--write-markers", action="store_true")
    parser.add_argument("--expect-complete", action="store_true")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    layers = None
    if args.layers:
        first, last = (int(x) for x in args.layers.split("-"))
        layers = range(first, last + 1)
    failures: list[str] = []

    def check(ok: bool, message: str) -> None:
        print(f"{stamp()} {'PASS' if ok else 'FAIL'} {message}", flush=True)
        if not ok:
            failures.append(message)

    # 1. source unchanged
    source = {e.name: e.stat() for e in os.scandir(args.source)}
    source_bins = sorted(n for n in source if n.endswith(".tensorbin"))
    source_markers = sorted(n for n in source if MARKER.match(n))
    print(f"{stamp()} SOURCE entries={len(source)} tensorbins={len(source_bins)} markers={len(source_markers)}", flush=True)
    check(len(source) == len(source_bins) + len(source_markers), "source holds only tensorbins and markers")
    if args.source_listing:
        initial = {}
        with open(args.source_listing) as handle:
            for line in handle:
                parts = line.split()
                if len(parts) == 7 and parts[6] not in (".", ".."):
                    initial[parts[6]] = (int(parts[4]), int(parts[5]))
        now = {n: (st.st_size, int(st.st_mtime)) for n, st in source.items()}
        check(now == initial, f"source equals its initial listing ({len(initial)} entries: names, sizes, mtimes)")

    # 2. two-way names and sizes
    selected = derive.select(source_bins, layers, args.with_globals)
    expected = {}
    for name in selected:
        target = flip.target_name(name)
        if target is not None:
            expected[target] = source[name].st_size
    final = {e.name: e.stat() for e in os.scandir(args.final)}
    final_bins = [n for n in final if n.endswith(".tensorbin")]
    final_selected = set(derive.select(sorted(final_bins), layers, args.with_globals))
    missing = sorted(set(expected) - final_selected)
    extra = sorted(final_selected - set(expected))
    wrong_size = sorted(n for n in set(expected) & final_selected if final[n].st_size != expected[n])
    print(f"{stamp()} EXPECTED files={len(expected)} bytes={sum(expected.values())} final_selected={len(final_selected)}", flush=True)
    check(not missing, f"no source twin missing from final (missing={len(missing)} {missing[:3]})")
    check(not extra, f"no tensorbin in final without a source twin (extra={len(extra)} {extra[:3]})")
    check(not wrong_size, f"sizes equal the source's (mismatch={len(wrong_size)} {wrong_size[:3]})")

    # 3. modes
    gid = derive.cache_gid()
    bad_mode = sorted(n for n in final_selected if (final[n].st_mode & 0o7777) != 0o664 or final[n].st_gid != gid)
    check(not bad_mode, f"mode 664 and group cache-writers (bad={len(bad_mode)} {bad_mode[:3]})")

    # 4. manifests
    hashes = {}
    duplicate = 0
    for manifest in args.manifest:
        with open(manifest) as handle:
            for line in handle:
                sha, size, kind, target, source_name = line.split()
                if derive.layer_of(target) is None and not args.with_globals:
                    continue
                if derive.layer_of(target) is not None and (layers is None or derive.layer_of(target) not in layers):
                    continue
                duplicate += target in hashes
                hashes[target] = (sha, int(size))
    check(duplicate == 0 and set(hashes) == set(expected), f"manifests name exactly the selected files ({len(hashes)})")
    check(all(expected.get(n) == size for n, (_, size) in hashes.items()), "manifest sizes equal the source's")

    # 5. read-back
    names = sorted(set(hashes) & final_selected)
    total = sum(final[n].st_size for n in names)
    mismatched = []
    done_bytes = 0
    started = last = time.time()
    with ThreadPoolExecutor(args.threads) as pool:
        results = pool.map(lambda n: (n, sha256_file(os.path.join(args.final, n))), names)
        for done, (name, sha) in enumerate(results, 1):
            done_bytes += final[name].st_size
            if sha != hashes[name][0]:
                mismatched.append(name)
            if time.time() - last > 30:
                last = time.time()
                print(f"{stamp()} PROGRESS readback {done}/{len(names)} {done_bytes / 1e9:.1f}/{total / 1e9:.1f}GB mismatched={len(mismatched)}", flush=True)
    check(not mismatched and len(names) == len(expected), f"sha256 read-back of {len(names)} files, {total} bytes, in {time.time() - started:.0f}s (mismatched={len(mismatched)} {mismatched[:3]})")

    if args.write_markers and not failures and layers is not None:
        created = 0
        for layer in layers:
            path = os.path.join(args.final, f".layer_{layer}.complete")
            if f".layer_{layer}.complete" not in source:
                failures.append(f"source has no marker for layer {layer}")
                continue
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
            if os.fstat(fd).st_gid != gid:  # chgrp only when needed; the setgid parent already sets it
                os.fchown(fd, -1, gid)
            os.fchmod(fd, 0o664)
            os.close(fd)
            created += 1
        print(f"{stamp()} MARKERS created={created} for layers {args.layers}", flush=True)

    if args.expect_complete:
        final_now = {e.name for e in os.scandir(args.final)}
        markers = sorted(int(MARKER.match(n).group(1)) for n in final_now if MARKER.match(n))
        check(markers == list(range(NUM_LAYERS)), f"final has the {NUM_LAYERS} layer markers (found {len(markers)})")
        other = sorted(n for n in final_now if not MARKER.match(n) and n not in expected)
        check(not other, f"final holds nothing but twins and markers (other={len(other)} {other[:3]})")
        check(len(final_now) == len(expected) + NUM_LAYERS, f"final entry count {len(final_now)} = {len(expected)} twins + {NUM_LAYERS} markers")

    print(f"{stamp()} END failures={len(failures)}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
