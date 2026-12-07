# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Build cache of the K2 stream experts' weights: the bfp4 HOST tensors of ``w_gu`` / ``w_dn``, one ``.tensorbin`` pair per (converter unit, chip).

Without it every stream-ON build unpacks the converter's moe_compute-packed bfp4 files to bf16 (``convert.check.unpack_experts``), re-lays them out
(``xs.gate_up_layout`` / ``down_layout``) and quantizes them to bfp4 again (``ttnn.from_torch``), all on the host: ~397 s of a 405 s build, per build.  The
result is a pure function of the converter files and the conversion code, so it is stored once, like the stock weights, as tensorbin and loaded with
``ttnn.load_tensor`` (host, mmap, no device) and uploaded with ``ttnn.to_device(host, mesh, memory_config=stream_memory_config)``: the DRAM-sharded placement is
a property of the chip (bank count), applied at upload, not stored (``convert/store.py``).  The ``mesh_slices`` replay sees the same two uploads per call
whether the cache hits or misses (``_sig`` = shape, dtype, layout, memory config), so a hit, a miss and a mixed set of slices all replay.

What is stored, per (unit, chip), under ``<dir>/<unit>/``:  ``chip<k>.gu.tensorbin`` (``gate_up_layout``: ``[E * 2 I/32 * H/32 * 32, banks * 32]`` bfp4 TILE, 75.5 MB at
E 64, H 2048, I 512, 8 banks), ``chip<k>.dn.tensorbin`` (``down_layout``: 37.7 MB) and ``chip<k>.json`` (the commit marker, written last: the key, the file sizes).
Independent of ``rows`` / ``NBLK`` / ``readers`` / the trim (a kernel define on the routing scores, not on the weights): every stream configuration shares the entry.

The KEY (``StreamWeights.key``; any difference = stale = reconvert and overwrite): the converter files' identity (per-chip sha256 + size of ``experts_w0_w1`` /
``experts_w2``, ``ckpt_id``, recipe + version, flags, config hash: all from the manifests), ``H`` / ``I`` / local experts / DRAM banks, the bfp4 dtype and TILE layout,
``LAYOUT_VERSION`` (bump by hand when something the code digest cannot see changes: ttnn's bfp4 packer, the tensorbin format), ``FORMAT``, and ``code_digest`` (sha256
of the source of every function of the conversion: the layout functions, the moe_compute packer / unpacker, the converter-side loader).

``QWEN4_STREAM_CACHE``: ``1`` (default) read + write on a miss, ``ro`` read only, ``0`` off (the legacy path: convert on every build, upload with
``xs.to_stream_tensor``).  ``QWEN4_STREAM_CACHE_DIR``: the directory (default: ``<weights root>.stream_cache``, a sibling of the converter root so the converter's own units
are not touched).  A cache that cannot be written (read-only / full disk) is a warning, never an error: the build continues on the converted tensors.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import time
from pathlib import Path
from typing import Callable

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import page_cache
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stream as xs

ENV = "QWEN4_STREAM_CACHE"
DIR_ENV = "QWEN4_STREAM_CACHE_DIR"
FORMAT = 1
LAYOUT_VERSION = 1  # bump when the stored bytes change for a reason the code digest does not cover (ttnn's bfp4 packer, the tensorbin format)
STATS = dict(
    hit=0, miss=0, stale=0, written=0, write_failed=0, secs_load=0.0, secs_convert=0.0, secs_write=0.0, bytes_loaded=0
)


def mode() -> str:
    """``rw`` (default), ``ro`` or ``off`` (``QWEN4_STREAM_CACHE`` = 1 / ro / 0)."""
    v = os.environ.get(ENV, "1").strip().lower()
    if v in ("0", "off", "false", "no"):
        return "off"
    return "ro" if v == "ro" else "rw"


def default_dir(weights_root) -> Path:
    env = os.environ.get(DIR_ENV)
    root = Path(weights_root)
    return Path(env) if env else root.with_name(root.name + ".stream_cache")


@functools.lru_cache(maxsize=None)
def code_digest(*extra: Callable) -> str:
    """sha256 of the source of the conversion: layout functions, moe_compute packer / unpacker, plus ``extra`` (the caller's loader)."""
    from models.demos.blackhole.qwen4_35b_a3b.convert import check, recipes

    fns = (xs._tile_columns, xs._bank_columns, xs.gate_up_layout, xs.down_layout)
    fns += (recipes.ring_maps, recipes.pack_experts, check.unpack_experts) + extra
    h = hashlib.sha256(repr((xs.TILE, xs.BFP4_TILE_BYTES)).encode())
    for fn in fns:
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:32]


def _to_host(layout: torch.Tensor):
    """bfp4 TILE host tensor of a stream layout (no device; what ``ttnn.from_torch(..., device=mesh)`` makes before the upload)."""
    return ttnn.from_torch(layout.contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)


def _atomic_json(path: Path, document: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(document, indent=1, sort_keys=True))
    os.replace(tmp, path)


class StreamWeights:
    """One chip's stream-expert weights (``w_gu``, ``w_dn``), converted on a cache miss and loaded from the tensorbin cache otherwise.

    ``convert()`` -> (w0, w1 ``[E, H, I]``, w2 ``[E, I, H]``) bf16 (the unpacked converter files); ``src`` = their identity (JSON dict, see the module docstring);
    ``code`` = the functions whose source ``convert`` depends on beyond the layout functions (hashed into the key); ``geo`` = ``experts_stock.Geo`` (``hidden``,
    ``inter``, ``local_experts``)."""

    def __init__(
        self, name: str, chip: int, geo, src: dict, convert: Callable[[], tuple], cache_dir=None, code: tuple = ()
    ):
        self.name, self.chip, self.geo, self.src, self.convert = name, int(chip), geo, src, convert
        self.dir = None if cache_dir is None else Path(cache_dir) / name
        self.code = tuple(code)
        self.mode = mode()
        self.last = None  # "hit" | "miss" | "stale" (what the last ``hosts`` did)

    # ---- key / files -------------------------------------------------------------------------------------------------
    def key(self, banks: int) -> dict:
        g = self.geo
        return dict(
            format=FORMAT, layout_version=LAYOUT_VERSION, code=code_digest(*self.code), dtype="bfloat4_b", tile=True,
            src=self.src, hidden=int(g.hidden), inter=int(g.inter), experts=int(g.local_experts), banks=int(banks),
        )  # fmt: skip

    def _paths(self):
        d = self.dir
        return d / f"chip{self.chip}.json", {w: d / f"chip{self.chip}.{w}.tensorbin" for w in ("gu", "dn")}

    def _entry(self, key: dict):
        """(meta | None, reason): the entry's marker when it matches ``key`` and its files are intact (``"hit"``), else why not."""
        if self.dir is None:
            return None, "no cache dir"
        meta_path, paths = self._paths()
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):  # missing, unreadable, or a half-written marker
            return None, "no entry"
        if meta.get("format") != FORMAT or meta.get("key") != key:
            old = meta.get("key") or {}
            return None, "stale: " + ",".join(sorted(k for k in set(key) | set(old) if key.get(k) != old.get(k)))
        for w, p in paths.items():
            if not p.is_file() or p.stat().st_size != meta["files"][w]["bytes"]:
                return None, f"torn: {p.name}"
        return meta, "hit"

    def check(self, banks: int) -> str:
        """``"hit"`` or the reason the next build would convert (reads the marker and the file sizes only)."""
        return self._entry(self.key(banks))[1]

    def _load(self, key: dict):
        """(hosts | None, reason): the cached host tensors when the entry matches ``key`` and its files are intact."""
        meta, reason = self._entry(key)
        if meta is None:
            return None, reason
        paths = self._paths()[1]
        t = time.time()
        hosts = tuple(ttnn.load_tensor(str(paths[w])) for w in ("gu", "dn"))
        for p in paths.values():
            page_cache.note(p)  # QWEN4_DROP_WEIGHT_CACHE: dropped with the converter files
        STATS["secs_load"] += time.time() - t
        STATS["bytes_loaded"] += sum(meta["files"][w]["bytes"] for w in paths)
        return hosts, "hit"

    def _store(self, key: dict, hosts) -> None:
        meta_path, paths = self._paths()
        t = time.time()
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            if meta_path.exists():
                meta_path.unlink()  # no entry for the files being replaced (a kill mid-write leaves a miss, never a mismatch)
            files = {}
            for w, host in zip(("gu", "dn"), hosts):
                tmp = paths[w].with_name(
                    f"chip{self.chip}.{w}.{os.getpid()}.tmp.tensorbin"
                )  # ttnn insists on the extension
                ttnn.dump_tensor(str(tmp), host)
                os.replace(tmp, paths[w])
                files[w] = dict(file=paths[w].name, bytes=paths[w].stat().st_size, shape=[int(s) for s in host.shape])
            _atomic_json(
                meta_path,
                dict(
                    format=FORMAT, key=key, files=files, written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                ),
            )
            STATS["written"] += 1
        except OSError as e:
            STATS["write_failed"] += 1
            print(
                f"moe_stream_cache: WARNING {self.name} chip {self.chip}: not written ({e}); continuing without",
                flush=True,
            )
        STATS["secs_write"] += time.time() - t

    # ---- the two hosts / the device tensors ---------------------------------------------------------------------------
    def hosts(self, banks: int):
        """(w_gu, w_dn) bfp4 TILE HOST tensors: the cache's when the key matches, else converted (and stored unless ``ro`` / ``off``)."""
        key = self.key(banks)
        reason = "off"
        if self.mode != "off":
            loaded, reason = self._load(key)
            if loaded is not None:
                STATS["hit"] += 1
                self.last = "hit"
                print(
                    f"moe_stream_cache: {self.name} chip {self.chip} hit ({STATS['bytes_loaded'] / 1e9:.1f} GB loaded so far)",
                    flush=True,
                )
                return loaded
        t = time.time()
        w0, w1, w2 = self.convert()
        hosts = (_to_host(xs.gate_up_layout(w0, w1, banks)), _to_host(xs.down_layout(w2, banks)))
        del w0, w1, w2
        STATS["secs_convert"] += time.time() - t
        STATS["stale" if reason.startswith(("stale", "torn")) else "miss"] += self.mode != "off"
        self.last = "stale" if reason.startswith(("stale", "torn")) else "miss"
        if self.mode == "rw":
            self._store(key, hosts)
        print(
            f"moe_stream_cache: {self.name} chip {self.chip} {self.last} ({reason}): converted in {time.time() - t:.1f} s, mode {self.mode}",
            flush=True,
        )
        return hosts

    def upload(self, mesh):
        """(w_gu, w_dn) on the mesh (replicated; under ``MeshSlices`` the per-slice replay).  ``off`` = the legacy conversion + upload."""
        banks = int(mesh.dram_grid_size().x)
        if self.mode == "off":
            w0, w1, w2 = self.convert()
            return xs.to_stream_tensor(mesh, xs.gate_up_layout(w0, w1, banks)), xs.to_stream_tensor(
                mesh, xs.down_layout(w2, banks)
            )
        return tuple(
            ttnn.to_device(h, mesh, memory_config=xs.stream_memory_config(mesh, int(h.shape[0])))
            for h in self.hosts(banks)
        )


def _drop_pages(path) -> None:
    """Write the file back and drop its pages from the page cache (clean pages, no root)."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def verify(root, units, chips=(0, 1, 2, 3), banks: int = 8) -> dict:
    """{(unit, chip): reason} of every entry the next build would NOT load (``{}`` = all hit); no tensor is read, only the markers and file sizes."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

    bad = {}
    for u in units:
        unit = L.Unit(u, Path(root))
        for chip in chips:
            r = L.stream_weights_source(unit, chip, es.Geo.from_config(CFG, ep=4, chip=chip)).check(banks)
            if r != "hit":
                bad[(unit.dir.name, chip)] = r
    return bad


def prewarm(root, units, chips=(0, 1, 2, 3), banks: int = 8) -> None:
    """Fill the cache of ``units`` (layer numbers / unit names) x ``chips`` WITHOUT a device (host conversion only): the first stream-ON build is then a hit.  ``banks`` =
    ``mesh.dram_grid_size().x`` of the chip the cache is for (8 on Blackhole)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

    for u in units:
        unit = L.Unit(u, Path(root))
        for chip in chips:
            sw = L.stream_weights_source(unit, chip, es.Geo.from_config(CFG, ep=4, chip=chip))
            sw.hosts(banks)
            meta, files = sw._paths()
            for p in (*files.values(), meta):
                _drop_pages(p)  # a 40 GB sweep must not push the PLE table out of the page cache (ttnn/page_cache.py)
        page_cache.drop_noted()


if (
    __name__ == "__main__"
):  # TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> python -m ...experts_stream.cache --root <weights root> [--units 0-39,mtp0] [--chips 0,1,2,3]
    import argparse

    ap = argparse.ArgumentParser(description=prewarm.__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--units", default="0-39,mtp0")
    ap.add_argument("--chips", default="0,1,2,3")
    ap.add_argument("--banks", type=int, default=8)
    ap.add_argument(
        "--verify",
        action="store_true",
        help="only check that every entry is a hit (exit 1 otherwise); converts and writes nothing",
    )
    a = ap.parse_args()
    os.environ.setdefault(page_cache.ENV, "1")  # the converter files read are dropped from the page cache per unit
    if not os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        raise SystemExit(
            "TT_METAL_MOCK_CLUSTER_DESC_PATH is unset: refusing to build tensors where a device may be opened"
        )
    units = []
    for part in a.units.split(","):
        lo, _, hi = part.partition("-")
        units += range(int(lo), int(hi or lo) + 1) if lo.isdigit() else [part]
    chips = [int(c) for c in a.chips.split(",")]
    if a.verify:
        bad = verify(a.root, units, chips, a.banks)
        print(
            f"stream cache: {len(units) * len(chips) - len(bad)} of {len(units) * len(chips)} entries hit, dir {default_dir(a.root)}"
        )
        for k, r in sorted(bad.items()):
            print(f"  {k[0]} chip {k[1]}: {r}")
        raise SystemExit(1 if bad else 0)
    prewarm(a.root, units, chips, a.banks)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import (  # the module the layer code used (this one runs as __main__)
        cache,
    )

    print({k: round(v, 2) if isinstance(v, float) else v for k, v in cache.STATS.items()}, flush=True)
