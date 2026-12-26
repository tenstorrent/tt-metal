# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tier store of the three-tier prefix cache (host DRAM arena + NVMe files behind the device APC; design: tiercache/DESIGN.md, release 0.30.1, lane T1).

Pure Python (stdlib + optional ``crc32c`` / ``xxhash``), no numpy, no torch, no ttnn, no import side effects. Everything is off unless a ``TierConfig`` with ``enabled=True`` is passed to
``make_tier`` (``TierStore`` itself never reads the environment; ``TierConfig.from_env`` does, only when called).

What it holds (all keyed by the existing block hash chain digest of ``apc_paged.Chain``; a key is ``(kind, digest)``, kind ``'k'`` block payload, ``'a'`` / ``'b'`` halo A / B record):
  * host arena: a block arena and a halo arena, each one anonymous mmap carved into fixed 4 KiB-aligned slots (no per-block malloc; optional pre-fault);
  * SSD: one file per entry ``<ssd_path>/<fingerprint16>/<digest[:2]>/<digest>.{blk,ha,hb}``: 4 KiB header (magic, version, kind, key, parent, idx, flags, b_zone, payload length and
    checksum, created, model-config fingerprint, header crc) + padded payload; temp file + fsync + rename, O_DIRECT where the filesystem takes it, mode 0600 (dirs 0700);
  * the content index (host and SSD views of the same entries), pin flags with classes and caps, TTL (host and SSD windows separately, refresh on hit optional), pluggable eviction policy per tier
    (LRU, LRU + leaf-first, cost-aware), write-behind queue (``ssd_delay_s``) on a bounded I/O pool, promotion SSD -> host, boot scan and ``warm_start`` rebuild, ``wipe``.

Failure contract: no public method raises. Corruption, a wrong fingerprint, a full or unwritable SSD, permission errors, a dead worker, an exhausted arena all degrade to a miss (or to a skipped
write) and are counted (``stats()``). The device side is the abstract ``DeviceTierIO`` (T5 implements it; ``FakeDeviceIO`` is the test double).

Threading: one RLock guards the index; file I/O, checksums and the long copies run outside it. Slots of an entry that is dropped while a reader holds a lease stay valid until the lease is released.
"""

import abc
import errno
import functools
import hashlib
import heapq
import json
import logging
import mmap
import os
import re
import struct
import threading
import time
import zlib
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace

log = logging.getLogger("tier_store")

GiB = 1 << 30
MiB = 1 << 20
PAGE_BYTES = 4096
FORMAT_VERSION = 1
MAGIC = b"TIERKV01"

# design sizes (DESIGN.md section 1.2): block payload 829,440 B (640 KiB latents + 170 KiB keys), halo record 20 x 128 x 512 x 2 B
BLOCK_PAYLOAD_BYTES = 829440
HALO_PAYLOAD_BYTES = 20 * 128 * 512 * 2
CHUNK_TOKENS = 512
BYTES_PER_TOKEN = BLOCK_PAYLOAD_BYTES / CHUNK_TOKENS  # 1,620

# one hour of AgentX-like traffic per Galaxy, GiB, halos included (DESIGN.md 3.1; B=4 and B=16 are assumptions: B=16 = 2 x B=8, B=4 = B=8 / 2 rounded)
DEFAULT_RATE_GIB_PER_H = {4: 10.0, 8: 19.9, 16: 40.0}
ASSUMED_RATE_BATCHES = (4, 16)
HALO_OVERHEAD = 4.3 / 15.6  # halo bytes per block byte in the measured hour

KIND_BLOCK, KIND_HALO_A, KIND_HALO_B = "k", "a", "b"
_KIND_CODE = {KIND_BLOCK: 1, KIND_HALO_A: 2, KIND_HALO_B: 3}
_CODE_KIND = {v: k for k, v in _KIND_CODE.items()}
_EXT = {KIND_BLOCK: ".blk", KIND_HALO_A: ".ha", KIND_HALO_B: ".hb"}
_EXT_KIND = {v: k for k, v in _EXT.items()}
BZ_NONE = 1 << 60  # b_zone of a block without halo B (apc_paged._Block.b_zone default)
_KEY_RE = re.compile(r"^[0-9A-Za-z_-]{1,64}$")
_SSD_NONE, _SSD_QUEUED, _SSD_WRITING, _SSD_READY = 0, 1, 2, 3


def _round_up(n, a=PAGE_BYTES):
    return (int(n) + a - 1) // a * a


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# checksums
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
ALGO_CRC32, ALGO_CRC32C, ALGO_XXH3 = 1, 2, 3
_ALGO_NAME = {ALGO_CRC32: "crc32", ALGO_CRC32C: "crc32c", ALGO_XXH3: "xxh3_64"}


def _load_crc32c():
    try:
        import crc32c as m

        return m.crc32c
    except Exception:
        pass
    try:
        import google_crc32c as g

        return g.value
    except Exception:
        return None


def _load_xxh3():
    try:
        import xxhash

        return xxhash.xxh3_64_intdigest
    except Exception:
        return None


_FUNCS = {}


def available_algos():
    if not _FUNCS:
        _FUNCS[ALGO_CRC32] = lambda b: zlib.crc32(b) & 0xFFFFFFFF
        f = _load_crc32c()
        if f is not None:
            _FUNCS[ALGO_CRC32C] = lambda b, f=f: f(b) & 0xFFFFFFFF
        f = _load_xxh3()
        if f is not None:
            _FUNCS[ALGO_XXH3] = f
    return dict(_FUNCS)


def pick_algo(pref="auto"):
    """crc32c, then xxh3_64, then zlib crc32 (always there); an unavailable named choice falls back the same way"""
    av = available_algos()
    names = {v: k for k, v in _ALGO_NAME.items()}
    if pref in names and names[pref] in av:
        return names[pref]
    for a in (ALGO_CRC32C, ALGO_XXH3, ALGO_CRC32):
        if a in av:
            return a
    return ALGO_CRC32


def checksum(algo, view):
    f = available_algos().get(algo)
    if f is None:
        raise KeyError(f"checksum algorithm {algo} not available")
    return int(f(view))


def model_fingerprint(**parts):
    """16 hex chars naming a model/layout configuration: sha256 of the canonical JSON of ``parts`` (checkpoint, build, KV format, part layers, layout constants ...). Anything that changes the bytes
    of a stored block must be in ``parts``; a different fingerprint never restores."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:32]


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# memory: budget rule, MemAvailable, cgroup headroom
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def read_mem_available():
    """-> bytes of MemAvailable from /proc/meminfo, or None"""
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) * 1024
    except Exception:
        pass
    return None


def _cgroup_files():
    return (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat", "file", "shmem"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            "/sys/fs/cgroup/memory/memory.stat",
            "total_cache",
            "total_shmem",
        ),
    )


def read_cgroup_limit():
    """-> the container's memory limit in bytes (cgroup v2 then v1), or None when unlimited / unknown"""
    for lim, _cur, _stat, _f, _s in _cgroup_files():
        try:
            with open(lim) as f:
                s = f.read().strip()
            if s == "max":
                return None
            limit = int(s)
            return None if limit >= 1 << 60 else limit
        except Exception:
            continue
    return None


def read_cgroup_headroom():
    """-> bytes left under the container's memory limit (cgroup v2 then v1), or None when unlimited / unknown. Page cache the kernel can reclaim (file pages that are not shmem) does not
    count as used: ``memory.current`` of a server that read 300 GB of weights is at the limit, and counting it would size the arena to zero (sla_phost: cgroup current 519.6 GB = the cap,
    anon 292.3 GB + file 225.4 GB reclaimable)"""
    for lim, cur, stat, fkey, skey in _cgroup_files():
        try:
            limit = read_cgroup_limit()
            if limit is None:
                return None
            with open(cur) as f:
                used = int(f.read().strip())
            try:
                st = {}
                with open(stat) as f:
                    for ln in f:
                        k, _, v = ln.partition(" ")
                        if k in (fkey, skey):
                            st[k] = int(v)
                used -= max(0, st.get(fkey, 0) - st.get(skey, 0))
            except Exception:
                pass
            return max(0, limit - used)
        except Exception:
            continue
    return None


def read_cgroup_anon():
    """-> the container's anonymous memory in bytes (memory.stat anon, cgroup v2; total_rss, v1), or None"""
    for stat, key in (("/sys/fs/cgroup/memory.stat", "anon"), ("/sys/fs/cgroup/memory/memory.stat", "total_rss")):
        try:
            with open(stat) as f:
                for ln in f:
                    k, _, v = ln.partition(" ")
                    if k == key:
                        return int(v)
        except Exception:
            continue
    return None


def read_cgroup_nonreclaimable():
    """-> (limit, used) of the container in bytes with ``used`` = anonymous + shmem + kernel memory (what an OOM kill cannot reclaim: the page cache is left out), or None without a cap / stat file"""
    lim = read_cgroup_limit()
    if lim is None:
        return None
    try:
        st = {}
        with open("/sys/fs/cgroup/memory.stat") as f:
            for ln in f:
                k, _, v = ln.partition(" ")
                if k in ("anon", "shmem", "kernel"):
                    st[k] = int(v)
        if "anon" not in st:
            return None
        return lim, st["anon"] + st.get("shmem", 0) + st.get("kernel", 0)
    except Exception:
        return None


def mem_available_bytes():
    """MemAvailable, lowered to the cgroup headroom when the container has a limit"""
    a, c = read_mem_available(), read_cgroup_headroom()
    if a is None:
        return c
    return a if c is None else min(a, c)


def arena_budget(configured, mem_available, reserve=40 * GiB, slack=16 * GiB):
    """DESIGN 2.3: ``min(configured, MemAvailable_at_ready - 40 GiB (existing memcap rule) - 16 GiB slack)``, never negative; ``mem_available`` None = unknown = configured"""
    if mem_available is None:
        return max(0, int(configured))
    return max(0, min(int(configured), int(mem_available) - int(reserve) - int(slack)))


def plan_arenas(total_bytes, block_slot_bytes, halo_slot_bytes, halo_fraction=1 / 6):
    """-> (n_block_slots, n_halo_slots) for a host budget split ``halo_fraction`` halo / rest block"""
    halo_b = int(total_bytes * halo_fraction)
    return max(0, (int(total_bytes) - halo_b) // block_slot_bytes), max(0, halo_b // halo_slot_bytes)


def suggest_budgets(batch, retention_h, tokens_per_hour=None, rate_gib_per_h=None, margin=1.0):
    """GiB the host and the SSD tier need to keep ``retention_h`` hours of new prefix state (blocks + halo records) per Galaxy.

    ``retention_h``: one number (host and SSD window) or ``(host_h, ssd_h)``. Rate per hour: ``rate_gib_per_h`` if given; else ``tokens_per_hour`` x 1,620 B/token x (1 + halo overhead 0.276);
    else the design table (B=4 10, B=8 19.9, B=16 40 GiB/h; other B scale linearly from B=8). B=4 and B=16 are ASSUMPTIONS (not measured); ``assumed`` is True for them. ``margin`` multiplies the need.
    -> dict(host_gib, ssd_gib, rate_gib_per_h, host_retention_h, ssd_retention_h, assumed, source)
    """
    if isinstance(retention_h, (tuple, list)):
        host_h, ssd_h = float(retention_h[0]), float(retention_h[1])
    else:
        host_h = ssd_h = float(retention_h)
    if rate_gib_per_h is not None:
        rate, src, assumed = float(rate_gib_per_h), "rate_gib_per_h", False
    elif tokens_per_hour is not None:
        rate, src, assumed = (
            float(tokens_per_hour) * BYTES_PER_TOKEN * (1 + HALO_OVERHEAD) / GiB,
            "tokens_per_hour",
            False,
        )
    else:
        b = int(batch)
        if b in DEFAULT_RATE_GIB_PER_H:
            rate, assumed = DEFAULT_RATE_GIB_PER_H[b], b in ASSUMED_RATE_BATCHES
        else:
            rate, assumed = DEFAULT_RATE_GIB_PER_H[8] * b / 8.0, True
        src = "design"
    return dict(
        host_gib=rate * host_h * margin,
        ssd_gib=rate * ssd_h * margin,
        rate_gib_per_h=rate,
        host_retention_h=host_h,
        ssd_retention_h=ssd_h,
        assumed=assumed,
        source=src,
    )


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# config
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class TierConfig:
    """All knobs, all default off. Sizes in GiB (floats) or explicit slot counts (tests, T5)."""

    enabled: bool = False
    # layout
    block_payload_bytes: int = BLOCK_PAYLOAD_BYTES
    halo_payload_bytes: int = HALO_PAYLOAD_BYTES
    chunk_tokens: int = CHUNK_TOKENS
    fingerprint: str = ""  # model_fingerprint(...); the SSD tier is off without it
    # host DRAM
    host_dram_gib: float = 96.0  # block arena + halo arena
    host_halo_fraction: float = 1 / 6  # 80 + 16 GiB
    host_block_slots: object = None  # explicit slot counts override the GiB split
    host_halo_slots: object = None
    host_retention_h: float = 1.5
    prefault: bool = False
    mem_reserve_gib: float = 40.0  # existing memcap rule
    mem_slack_gib: float = 16.0
    mem_guard_gib: float = 3.0  # inside a container cap: when the room left under it (cap - anonymous - shmem - kernel memory) falls below this, the tier admits no new block (read-only) until it is 2 GiB above; 0 = off
    mem_engine_gib: float = 0.0  # > 0: the process still grows to this many GiB of anonymous memory (Engram tables: 272 GiB at B=8) after the tier is built; the arena then fits under cap - engine - reserve - slack
    # SSD
    ssd_path: object = None
    ssd_gib: float = 1024.0
    ssd_retention_h: float = 2.0  # no hard cap (24 h and beyond are fine)
    ssd_delay_s: float = 120.0  # write-behind delay
    ssd_min_free_gib: float = 1.0  # keep this much free on the filesystem
    ssd_retry_s: float = 300.0  # after a write fault: pause SSD writes this long
    odirect: bool = True
    io_threads: int = 4
    max_inflight_writes: int = 8
    checksum: str = "auto"
    verify: bool = False  # also checksum host blocks at commit and on every lease
    foreign_max_age_h: float = 24.0  # files of other model fingerprints older than this are removed at scan
    # policy
    ttl_refresh_on_hit: bool = True
    min_prefix_tokens: int = 0  # admission: a block of a prompt shorter than this is not stored (pinned puts bypass it)
    host_policy: str = "lru_leaf"
    ssd_policy: str = "lru_leaf"
    device_policy: str = "lru_leaf"
    pin_cap: object = None  # blocks (all classes); None = pin_cap_fraction of the block slots
    pin_cap_fraction: float = 0.10
    pin_class_caps: dict = field(default_factory=dict)  # {class: blocks}, missing class = the total cap
    # sizing hints (warnings only)
    batch: object = None
    tokens_per_hour: object = None
    rate_gib_per_h: object = None
    # background
    tick_s: float = 1.0
    expire_every_s: float = 5.0  # TTL sweep period (it is O(entries))
    fill_rate_bytes_s: float = 512 * MiB
    fill_yield_s: float = 0.05

    @property
    def host_ttl_s(self):
        return self.host_retention_h * 3600.0

    @property
    def ssd_ttl_h(self):
        return self.ssd_retention_h

    @property
    def ssd_ttl_s(self):
        return self.ssd_retention_h * 3600.0

    @property
    def block_slot_bytes(self):
        return _round_up(self.block_payload_bytes)

    @property
    def halo_slot_bytes(self):
        return _round_up(self.halo_payload_bytes)

    @classmethod
    def from_env(cls, env=None, **over):
        """DSV41_TIER (0/1), DSV41_TIER_HOST_GIB, DSV41_TIER_HALO_FRAC, DSV41_TIER_RETENTION_H (host), DSV41_TIER_ENGINE_GIB, DSV41_TIER_SSD_PATH, DSV41_TIER_SSD_GIB, DSV41_TIER_SSD_TTL_H, DSV41_TIER_SSD_DELAY_S,
        DSV41_TIER_PIN_CAP, DSV41_TIER_VERIFY, DSV41_TIER_PREFAULT, DSV41_TIER_IO_THREADS, DSV41_TIER_ODIRECT, DSV41_TIER_MIN_PREFIX, DSV41_TIER_HOST_POLICY / _SSD_POLICY / _DEVICE_POLICY,
        DSV41_TIER_BATCH. Read only here, only when called."""
        e = os.environ if env is None else env
        g = e.get
        kw = {}
        kw["enabled"] = g("DSV41_TIER", "0") == "1"
        for name, key, conv in (
            ("host_dram_gib", "DSV41_TIER_HOST_GIB", float),
            ("host_halo_fraction", "DSV41_TIER_HALO_FRAC", float),
            ("host_retention_h", "DSV41_TIER_RETENTION_H", float),
            ("mem_engine_gib", "DSV41_TIER_ENGINE_GIB", float),
            ("mem_guard_gib", "DSV41_TIER_MEM_GUARD_GIB", float),
            ("ssd_path", "DSV41_TIER_SSD_PATH", str),
            ("ssd_gib", "DSV41_TIER_SSD_GIB", float),
            ("ssd_retention_h", "DSV41_TIER_SSD_TTL_H", float),
            ("ssd_delay_s", "DSV41_TIER_SSD_DELAY_S", float),
            ("pin_cap", "DSV41_TIER_PIN_CAP", int),
            ("io_threads", "DSV41_TIER_IO_THREADS", int),
            ("min_prefix_tokens", "DSV41_TIER_MIN_PREFIX", int),
            ("batch", "DSV41_TIER_BATCH", int),
            ("host_policy", "DSV41_TIER_HOST_POLICY", str),
            ("ssd_policy", "DSV41_TIER_SSD_POLICY", str),
            ("device_policy", "DSV41_TIER_DEVICE_POLICY", str),
        ):
            if g(key):
                try:
                    kw[name] = conv(g(key))
                except ValueError:
                    log.warning("tier: ignoring bad %s=%r", key, g(key))
        for name, key in (
            ("verify", "DSV41_TIER_VERIFY"),
            ("prefault", "DSV41_TIER_PREFAULT"),
            ("odirect", "DSV41_TIER_ODIRECT"),
        ):
            if g(key) is not None:
                kw[name] = g(key) == "1"
        kw.update(over)
        return cls(**kw)


@dataclass
class FitReport:
    host_ok: bool = True
    ssd_ok: bool = True
    host_bytes: int = 0  # effective host budget (blocks + halos)
    ssd_bytes: int = 0  # effective SSD budget
    warnings: list = field(default_factory=list)
    suggest: object = None


def check_fit(cfg, mem_available=None, ssd_free=None, ssd_used_by_us=0, cap_room=None, cap_inputs=None):
    """Do the configured budgets fit this machine? Never over-commits: the effective budgets are clipped to the arena rule (MemAvailable - 40 GiB - 16 GiB) and to the free disk (minus
    ``ssd_min_free_gib``, plus the bytes our own files already use). A host budget below one slot of each arena turns the whole tier off (SSD is only ever written behind the host tier);
    an SSD budget below one block turns the SSD tier off and the host tier continues. Also warns when the budgets are below ``suggest_budgets`` for the configured batch / rate.
    """
    rep = FitReport()
    if cfg.host_block_slots is not None:
        want_host = (
            int(cfg.host_block_slots) * cfg.block_slot_bytes + int(cfg.host_halo_slots or 0) * cfg.halo_slot_bytes
        )
        exact = True
    else:
        want_host, exact = int(cfg.host_dram_gib * GiB), False
    got = arena_budget(want_host, mem_available, cfg.mem_reserve_gib * GiB, cfg.mem_slack_gib * GiB)
    by_host = got
    if (
        cap_room is not None
    ):  # a container memory cap: the room left under it (cap - engine - slack); the 40 GiB host reserve is not applied to it (the cap is MemAvailable - 40 GiB already)
        got = min(got, max(0, int(cap_room)))
    if got < want_host:
        parts = []
        if mem_available is not None:
            parts.append(
                f"host MemAvailable {mem_available / GiB:.1f} GiB - {cfg.mem_reserve_gib:g} reserve - {cfg.mem_slack_gib:g} slack = {by_host / GiB:.2f} GiB"
            )
        if cap_room is not None:
            parts.append(f"container cap room {max(0, cap_room) / GiB:.2f} GiB ({cap_inputs or ''})")
        rate = suggest_budgets(
            cfg.batch or 8, (cfg.host_retention_h, cfg.ssd_retention_h), cfg.tokens_per_hour, cfg.rate_gib_per_h
        )["rate_gib_per_h"]
        rep.warnings.append(
            f"host budget {want_host / GiB:.2f} GiB does not fit: {'; '.join(parts)} -> using {got / GiB:.2f} GiB (holds about {got / GiB / max(rate, 1e-9):.1f} h of B={cfg.batch or 8} traffic at {rate:g} GiB/h: expect retention_shortfall beyond that)"
        )
    rep.host_bytes = got
    nb, nh = plan_arenas(got, cfg.block_slot_bytes, cfg.halo_slot_bytes, cfg.host_halo_fraction)
    if exact and got == want_host:
        nb, nh = int(cfg.host_block_slots), int(cfg.host_halo_slots or 0)
    if nb < 1:
        rep.host_ok = False
        rep.warnings.append("host arena smaller than one block slot: tier disabled")
    want_ssd = int(cfg.ssd_gib * GiB)
    if not cfg.ssd_path:
        rep.ssd_ok, rep.ssd_bytes = False, 0
    elif ssd_free is None:
        rep.ssd_bytes = want_ssd
        rep.warnings.append("SSD free space unknown: budget not checked against the disk")
    else:
        room = max(0, int(ssd_free) - int(cfg.ssd_min_free_gib * GiB) + int(ssd_used_by_us))
        rep.ssd_bytes = min(want_ssd, room)
        if rep.ssd_bytes < want_ssd:
            rep.warnings.append(
                f"SSD budget {want_ssd / GiB:.1f} GiB does not fit: {ssd_free / GiB:.1f} GiB free - {cfg.ssd_min_free_gib:g} GiB reserve -> using {rep.ssd_bytes / GiB:.1f} GiB"
            )
        if rep.ssd_bytes < cfg.block_slot_bytes + PAGE_BYTES:
            rep.ssd_ok, rep.ssd_bytes = False, 0
            rep.warnings.append("SSD budget smaller than one block: SSD tier disabled, host tier continues")
    if cfg.batch is not None or cfg.tokens_per_hour is not None or cfg.rate_gib_per_h is not None:
        s = suggest_budgets(
            cfg.batch or 8, (cfg.host_retention_h, cfg.ssd_retention_h), cfg.tokens_per_hour, cfg.rate_gib_per_h
        )
        rep.suggest = s
        if rep.host_ok and rep.host_bytes / GiB < s["host_gib"]:
            rep.warnings.append(
                f"host tier {rep.host_bytes / GiB:.1f} GiB holds less than {cfg.host_retention_h:g} h of traffic ({s['host_gib']:.1f} GiB needed at {s['rate_gib_per_h']:.1f} GiB/h"
                + (", assumed rate" if s["assumed"] else "")
                + "): expect retention_shortfall"
            )
        if rep.ssd_ok and rep.ssd_bytes / GiB < s["ssd_gib"]:
            rep.warnings.append(
                f"SSD tier {rep.ssd_bytes / GiB:.1f} GiB holds less than {cfg.ssd_retention_h:g} h of traffic ({s['ssd_gib']:.1f} GiB needed): oldest entries are evicted early"
            )
    return rep


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# slot arena
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class SlotArena:
    """One anonymous mmap carved into ``n_slots`` fixed slots of ``slot_bytes`` (a multiple of 4 KiB, so every slot is page aligned and O_DIRECT-able). No per-slot allocation."""

    def __init__(self, slot_bytes, n_slots, prefault=False, name="arena"):
        if slot_bytes <= 0 or slot_bytes % PAGE_BYTES:
            raise ValueError("slot_bytes must be a positive multiple of 4096")
        self.name, self.slot_bytes, self.n_slots = name, int(slot_bytes), int(n_slots)
        self._lock = threading.Lock()
        self._free = list(range(self.n_slots - 1, -1, -1))
        self._used = bytearray(self.n_slots)
        self._mm = mmap.mmap(-1, self.slot_bytes * self.n_slots) if self.n_slots else None
        self._mv = memoryview(self._mm) if self._mm else None
        self.prefaulted = 0
        self._pf_thread = None
        if prefault and self._mm:
            self.prefault(background=True)

    def prefault(self, background=True, chunk=16 * MiB):
        """populate every page now (MADV_POPULATE_WRITE, best effort) so the first restore never pays first-touch cost; background thread by default"""

        def run():
            total, off = len(self._mm), 0
            while off < total:
                n = min(chunk, total - off)
                try:
                    self._mm.madvise(
                        23, off, n
                    )  # MADV_POPULATE_WRITE (Linux 5.14); falls through to a zero fill on older kernels
                except Exception:
                    # zero-filling would clobber slots already in use: only the free ones are touched
                    pass
                off += n
                self.prefaulted = off

        if background:
            self._pf_thread = threading.Thread(target=run, name=f"tier-prefault-{self.name}", daemon=True)
            self._pf_thread.start()
        else:
            run()

    @property
    def used(self):
        with self._lock:
            return self.n_slots - len(self._free)

    @property
    def free(self):
        with self._lock:
            return len(self._free)

    @property
    def total_bytes(self):
        return self.slot_bytes * self.n_slots

    @property
    def used_bytes(self):
        return self.used * self.slot_bytes

    def alloc(self):
        with self._lock:
            if not self._free:
                return -1
            s = self._free.pop()
            self._used[s] = 1
            return s

    def free_slot(self, s):
        with self._lock:
            if not (0 <= s < self.n_slots) or not self._used[s]:
                raise ValueError(f"{self.name}: bad free of slot {s}")
            self._used[s] = 0
            self._free.append(s)

    def view(self, s, n=None):
        n = self.slot_bytes if n is None else int(n)
        if n > self.slot_bytes:
            raise ValueError("view larger than a slot")
        o = s * self.slot_bytes
        return self._mv[o : o + n]

    def close(self):
        try:
            if self._mv is not None:
                self._mv.release()
            if self._mm is not None:
                self._mm.close()
        except Exception:  # live exported views: leave the mapping to the GC
            pass


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# SSD I/O (all file access of the tier goes through one object so tests can inject faults)
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class SsdIO:
    def __init__(self, odirect=True):
        self.odirect = bool(odirect) and hasattr(os, "O_DIRECT")
        self._tl = threading.local()

    def _hdr_buf(self):
        b = getattr(self._tl, "buf", None)
        if b is None:
            b = self._tl.buf = mmap.mmap(-1, PAGE_BYTES)
        return b

    def makedirs(self, path):
        os.makedirs(path, mode=0o700, exist_ok=True)

    def free_bytes(self, path):
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize

    def _open(self, path, flags, direct):
        if direct and self.odirect:
            try:
                return os.open(path, flags | os.O_DIRECT, 0o600)
            except OSError as e:
                if e.errno != errno.EINVAL:  # tmpfs and some filesystems refuse O_DIRECT
                    raise
                self.odirect = False
        return os.open(path, flags, 0o600)

    @staticmethod
    def _write_all(fd, mv):
        off = 0
        while off < len(mv):
            n = os.write(fd, mv[off:])
            if n <= 0:
                raise OSError(errno.EIO, "short write")
            off += n

    def write_file(self, path, header, payload):
        """create ``path`` (exclusively, mode 0600) = 4 KiB header + ``payload`` (a 4 KiB-multiple, page-aligned view), fsync"""
        hb = self._hdr_buf()
        hb[:PAGE_BYTES] = header
        fd = self._open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, True)
        try:
            os.fchmod(fd, 0o600)
            self._write_all(fd, memoryview(hb))
            self._write_all(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)

    def read_header(self, path):
        fd = os.open(path, os.O_RDONLY)
        try:
            b = os.pread(fd, PAGE_BYTES, 0)
        finally:
            os.close(fd)
        return b

    def read_payload(self, path, dst, offset=PAGE_BYTES):
        fd = self._open(path, os.O_RDONLY, True)
        try:
            got = 0
            while got < len(dst):
                n = os.preadv(fd, [dst[got:]], offset + got)
                if n <= 0:
                    raise OSError(errno.EIO, "short read")
                got += n
        finally:
            os.close(fd)

    def stat(self, path):
        st = os.stat(path)
        return st.st_size, st.st_mtime

    def rename(self, a, b):
        os.replace(a, b)

    def unlink(self, path):
        os.unlink(path)

    def utime(self, path, t):
        os.utime(path, (t, t))

    def write_small(self, path, data):
        tmp = f"{path}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            self._write_all(fd, memoryview(data))
        finally:
            os.close(fd)
        os.replace(tmp, path)

    def read_small(self, path):
        with open(path, "rb") as f:
            return f.read(4096)

    def walk(self, root):
        """-> list of (path, dirname_of_file) of every regular file below root"""
        out = []
        for dp, _dn, fn in os.walk(root):
            for f in fn:
                out.append(os.path.join(dp, f))
        return out

    def listdir(self, path):
        return os.listdir(path)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# SSD header codec
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
_HDR = struct.Struct("<8sIBBBxH64sH64sIqQQd32sQ")
_PIN = struct.Struct("<8sdI")


class _Corrupt(Exception):
    pass


def _fp_bytes(fp_hex):
    return bytes.fromhex(fp_hex)[:32].ljust(32, b"\0")


def pack_header(kind, key, parent, idx, tip, b_zone, payload_len, cksum, algo, created, fp_hex, slot_bytes):
    kb, pb = key.encode(), (parent or "").encode()
    raw = _HDR.pack(
        MAGIC,
        FORMAT_VERSION,
        _KIND_CODE[kind],
        1 if tip else 0,
        algo,
        len(kb),
        kb,
        len(pb),
        pb,
        int(idx),
        int(b_zone),
        int(payload_len),
        int(cksum),
        float(created),
        _fp_bytes(fp_hex),
        int(slot_bytes),
    )
    return (raw + struct.pack("<I", zlib.crc32(raw) & 0xFFFFFFFF)).ljust(PAGE_BYTES, b"\0")


def parse_header(buf):
    """-> dict; raises ``_Corrupt`` (reason in args[0]) for a short / torn / foreign / old-version header"""
    n = _HDR.size
    if len(buf) < PAGE_BYTES:
        raise _Corrupt("short")
    raw = bytes(buf[:n])
    (crc,) = struct.unpack("<I", bytes(buf[n : n + 4]))
    if zlib.crc32(raw) & 0xFFFFFFFF != crc:
        raise _Corrupt("header_crc")
    magic, ver, kc, flags, algo, kl, kb, pl, pb, idx, bz, plen, ck, created, fp, sb = _HDR.unpack(raw)
    if magic != MAGIC:
        raise _Corrupt("magic")
    if ver != FORMAT_VERSION:
        raise _Corrupt("version")
    if kc not in _CODE_KIND or kl > 64 or pl > 64:
        raise _Corrupt("fields")
    return dict(
        kind=_CODE_KIND[kc],
        tip=bool(flags & 1),
        algo=algo,
        key=kb[:kl].decode(),
        parent=pb[:pl].decode() or None,
        idx=idx,
        b_zone=bz,
        payload_len=plen,
        cksum=ck,
        created=created,
        fp=fp.hex(),
        slot_bytes=sb,
    )


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# eviction policies
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class VictimInfo:
    """What a policy sees about one candidate (the same record for the device, host and SSD tiers; the device side fills it from its own index)."""

    key: object  # opaque to the policy: (kind, digest) for the tiers, whatever the model uses for the device
    tier: str = "host"
    depth_tokens: int = 0  # prefix length at the end of the block
    size: int = 1  # bytes the eviction frees
    age_s: float = 0.0  # since the last hit
    idle_s: float = 0.0  # since the last use (put or hit)
    hits: int = 0
    pin_class: int = 0
    has_children: bool = False  # a live descendant in this tier
    persisted: bool = False  # another tier holds it (an eviction is a free demotion)


class EvictionPolicy:
    """Pick the victim among candidates listed oldest-use first. ``leaf_first``: the tier offers only blocks without a live descendant in this tier (a parent is never evicted before a live
    child); ``sample``: how many candidates the tier gathers. ``select`` -> index into ``cands`` (-1 = none)."""

    name = "base"
    leaf_first = False
    sample = 1

    def select(self, cands, now):
        raise NotImplementedError


class LruPolicy(EvictionPolicy):
    name = "lru"

    def select(self, cands, now):
        return 0 if cands else -1


class LruLeafFirstPolicy(LruPolicy):
    """default: oldest first among blocks with no live descendant"""

    name = "lru_leaf"
    leaf_first = True


class CostAwarePolicy(EvictionPolicy):
    """keep what is expensive to recompute and likely to be hit again: score = (1 + hits) x depth_tokens / size x 2^(-age / half_life) x (1 + pin_weight x pin_class); the lowest score goes first"""

    name = "cost"
    leaf_first = True

    def __init__(self, half_life_s=1800.0, pin_weight=10.0, sample=64, leaf_first=True):
        self.half_life_s, self.pin_weight, self.sample, self.leaf_first = (
            float(half_life_s),
            float(pin_weight),
            int(sample),
            leaf_first,
        )

    def score(self, c, now):
        decay = 0.5 ** (max(0.0, c.age_s) / self.half_life_s)
        return (1 + c.hits) * max(1, c.depth_tokens) / max(1, c.size) * decay * (1 + self.pin_weight * c.pin_class)

    def select(self, cands, now):
        if not cands:
            return -1
        best, bs = 0, None
        for i, c in enumerate(cands):
            s = self.score(c, now)
            if bs is None or s < bs:
                best, bs = i, s
        return best


POLICIES = {"lru": LruPolicy, "lru_leaf": LruLeafFirstPolicy, "cost": CostAwarePolicy}


def make_policy(p):
    if isinstance(p, EvictionPolicy):
        return p
    try:
        return POLICIES[p or "lru_leaf"]()
    except KeyError:
        log.warning("tier: unknown eviction policy %r, using lru_leaf", p)
        return LruLeafFirstPolicy()


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# device side interface (T5 implements it in the model; FakeDeviceIO for tests)
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class DeviceTierIO(abc.ABC):
    """Raw copies between the device APC and tier slots. All methods return True on success; the tier treats False and any exception as a miss / failed restore (never raises further)."""

    @abc.abstractmethod
    def read_block(self, digest, dst):
        """device -> host: write the block payload (latent pages + key slots) into the writable memoryview ``dst`` (length = payload_len)"""

    @abc.abstractmethod
    def read_halo(self, kind, digest, dst):
        """device -> host: halo record of kind 'a' / 'b'"""

    @abc.abstractmethod
    def write_block(self, digest, src, meta):
        """host -> device: restore a block from the read-only memoryview ``src``; ``meta``: BlockMeta"""

    @abc.abstractmethod
    def write_halo(self, kind, digest, src, meta):
        """host -> device: restore a halo record"""

    def device_has_block(self, digest):
        return False


class FakeDeviceIO(DeviceTierIO):
    """dict-backed device for tests, with failure and latency injection"""

    def __init__(self, payload_len=0):
        self.blocks, self.halos, self.calls = {}, {}, []
        self.fail_reads, self.fail_writes, self.raise_on = set(), set(), set()
        self.latency = 0.0
        self.payload_len = payload_len
        self._lock = threading.Lock()

    def _maybe(self, op, digest):
        with self._lock:
            self.calls.append((op, digest))
        if self.latency:
            time.sleep(self.latency)
        if (op, digest) in self.raise_on or op in self.raise_on:
            raise RuntimeError(f"injected {op}")

    def read_block(self, digest, dst):
        self._maybe("read_block", digest)
        if digest in self.fail_reads or digest not in self.blocks:
            return False
        dst[:] = self.blocks[digest][: len(dst)]
        return True

    def read_halo(self, kind, digest, dst):
        self._maybe("read_halo", digest)
        if digest in self.fail_reads or (kind, digest) not in self.halos:
            return False
        dst[:] = self.halos[(kind, digest)][: len(dst)]
        return True

    def write_block(self, digest, src, meta):
        self._maybe("write_block", digest)
        if digest in self.fail_writes:
            return False
        self.blocks[digest] = bytes(src)
        return True

    def write_halo(self, kind, digest, src, meta):
        self._maybe("write_halo", digest)
        if digest in self.fail_writes:
            return False
        self.halos[(kind, digest)] = bytes(src)
        return True

    def device_has_block(self, digest):
        return digest in self.blocks


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# records handed to callers
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BlockMeta:
    kind: str
    digest: str
    parent: object
    idx: int
    tip: bool
    b_zone: int
    payload_len: int


@dataclass
class ChainHit:
    depth: int = 0  # consecutive resident blocks from ``start``
    tiers: list = field(default_factory=list)  # 'host' | 'ssd' per block
    start: int = 0

    @property
    def host_depth(self):
        n = 0
        for t in self.tiers:
            if t != "host":
                break
            n += 1
        return n


@dataclass
class RestorePlan:
    hit_tokens: int = 0
    hit_blocks: int = 0  # block index of the resume point (1-based count of blocks covered)
    fetch: list = field(
        default_factory=list
    )  # keys, in restore order: blocks beyond the device depth, then halo A (and B) of the resume block
    tiers: dict = field(default_factory=dict)  # key -> 'host' | 'ssd'
    epoch: int = 0
    ssd_keys: list = field(default_factory=list)


@dataclass
class RestoreResult:
    ok: bool = False
    blocks: int = 0
    halos: int = 0
    failed: object = None


class Reservation:
    """A host slot filled by the producer (device-to-host read lands straight in ``view``) and made visible by ``commit``. ``abort`` (or garbage collection of an uncommitted one's slot at close)
    frees it. Never raises."""

    def __init__(self, store, key, meta, slot, arena, epoch, pin_until, pin_class, prompt_tokens):
        self._s, self.key, self.meta, self._slot, self._arena = store, key, meta, slot, arena
        self._epoch, self._pin, self._pc, self._done = epoch, pin_until, pin_class, False
        self.view = arena.view(slot, meta.payload_len)

    def commit(self):
        if self._done:
            return False
        self._done = True
        return self._s._commit(self)

    def abort(self):
        if self._done:
            return
        self._done = True
        self._s._abort(self)

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if not self._done:
            self.abort()
        return False


class Lease:
    """A read lease on a host-resident entry: ``view`` (read-only memoryview of the payload) stays valid until ``release``, even if the entry is wiped meanwhile (``valid`` turns False)."""

    def __init__(self, store, entry, slot, arena):
        self._s, self._e, self._slot, self._arena = store, entry, slot, arena
        self.key = (entry.kind, entry.digest)
        self.meta = entry.meta()
        self.view = arena.view(slot, entry.payload_len).toreadonly()
        self._rel = False

    @property
    def valid(self):
        return not self._e.dead

    def release(self):
        if not self._rel:
            self._rel = True
            self._s._release(self)

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        self.release()
        return False


@dataclass
class WarmChain:
    digests: tuple  # root .. tip
    skip: int  # leading blocks already yielded by an earlier chain of this iterator (not leased again)
    leases: list  # Lease of blocks digests[skip:]
    halos: dict  # digest -> {'a': Lease, 'b': Lease}
    pinned: bool = False

    @property
    def nbytes(self):
        return sum(len(x.view) for x in self.leases) + sum(len(x.view) for h in self.halos.values() for x in h.values())

    def release(self):
        for x in self.leases:
            x.release()
        for h in self.halos.values():
            for x in h.values():
                x.release()


class WarmHandle:
    """progress / ready API of ``warm_start``: ``ready`` is set once the index is usable (it always is, the fill only moves SSD entries into DRAM); ``done`` when the fill has finished"""

    def __init__(self, mode, max_bytes):
        self.mode, self.max_bytes = mode, max_bytes
        self.ready, self.done = threading.Event(), threading.Event()
        self.state = "running"
        self.bytes_total = self.bytes_done = self.entries_total = self.entries_done = self.skipped = 0
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def wait(self, timeout=None):
        return self.done.wait(timeout)

    def progress(self):
        return dict(
            mode=self.mode,
            state=self.state,
            bytes_done=self.bytes_done,
            bytes_total=self.bytes_total,
            entries_done=self.entries_done,
            entries_total=self.entries_total,
            skipped=self.skipped,
            ready=self.ready.is_set(),
            done=self.done.is_set(),
        )


class _Entry:
    __slots__ = (
        "kind", "digest", "parent", "idx", "tip", "b_zone", "payload_len", "cksum", "algo",
        "host_slot", "zslot", "ssd", "ssd_bytes", "created", "ttl_base", "last_use", "last_hit", "hits",
        "pin_until", "pin_class", "refs", "dead", "children", "hchild", "schild", "promo", "pslot", "orphan",
        "mtime_dirty", "pin_dirty", "wtries", "hp", "sp", "fromssd",
    )  # fmt: skip

    def __init__(self, kind, digest, parent, idx, tip, b_zone, payload_len, now):
        self.kind, self.digest, self.parent, self.idx, self.tip, self.b_zone, self.payload_len = (
            kind,
            digest,
            parent,
            idx,
            tip,
            b_zone,
            payload_len,
        )
        self.cksum = None
        self.algo = 0
        self.host_slot = self.zslot = self.pslot = -1
        self.ssd = _SSD_NONE
        self.ssd_bytes = 0
        self.created = self.ttl_base = self.last_use = self.last_hit = now
        self.hits = 0
        self.pin_until = 0.0
        self.pin_class = 0
        self.refs = 0
        self.dead = False
        self.children = set()
        self.hchild = self.schild = 0
        self.promo = None
        self.orphan = False
        self.mtime_dirty = self.pin_dirty = False
        self.wtries = 0
        self.fromssd = False
        self.hp = self.sp = None  # parent entries whose hchild / schild count this entry

    @property
    def key(self):
        return (self.kind, self.digest)

    def meta(self):
        return BlockMeta(self.kind, self.digest, self.parent, self.idx, self.tip, self.b_zone, self.payload_len)


_COUNTERS = (
    "put_refused_memguard", "memguard_trips",
    "put", "put_dup", "put_refused_full", "put_refused_admit", "put_refused_epoch", "put_refused_size", "put_refused_key", "put_adopted",
    "host_evict", "host_evict_young", "retention_shortfall", "host_ttl_expire", "ssd_ttl_expire", "ssd_evict", "ssd_evict_fail",
    "ssd_write_ok", "ssd_write_err", "ssd_write_skipped", "ssd_write_cancelled", "ssd_bytes_written", "ssd_full", "ssd_paused",
    "ssd_read_ok", "ssd_read_err", "ssd_corrupt", "promote_ok", "promote_fail", "promote_no_slot",
    "hit_host", "hit_ssd", "miss", "hit_tokens_host", "hit_tokens_ssd",
    "pin_ok", "pin_refused", "wipe", "scan_loaded", "scan_dropped_corrupt", "scan_dropped_expired", "scan_dropped_version", "scan_dropped_foreign", "scan_dropped_orphan", "scan_tmp_removed",
    "demote_ok", "demote_fail", "restore_ok", "restore_fail", "internal_errors", "unlink_err", "warm_promoted", "warm_skipped", "warm_chain_broken",
)  # fmt: skip


def _safe(default=None, always=False):
    """public methods never raise: an internal error is counted and the call answers ``default`` (a zero-argument callable is called for a fresh value). A disabled tier answers ``default``
    for everything except the ``always`` methods (wipe, stats, close)"""

    def deco(fn):
        @functools.wraps(fn)
        def w(self, *a, **k):
            try:
                if self._disabled and not always:
                    return default() if callable(default) else default
                return fn(self, *a, **k)
            except Exception as ex:  # noqa: BLE001
                self._internal_error(fn.__name__, ex)
                return default() if callable(default) else default
            finally:
                try:
                    self._flush_unlinks()
                except Exception:  # noqa: BLE001
                    pass

        return w

    return deco


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# the store
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class TierStore:
    def __init__(
        self,
        cfg,
        clock=time.time,
        io=None,
        mem_available=None,
        mono=time.monotonic,
        sleep=time.sleep,
        host_policy=None,
        ssd_policy=None,
        device_policy=None,
        mem_probe=None,
    ):
        """``mem_probe``: callable -> (limit, used) bytes or None (tests; default ``read_cgroup_nonreclaimable``); ``mem_available``: bytes (or a callable) overriding MemAvailable (tests); ``clock``: wall seconds (injectable); ``io``: an ``SsdIO`` (tests inject faults)."""
        self.cfg = cfg
        self._clock, self._mono, self._sleep = clock, mono, sleep
        self._lock = threading.RLock()
        self._cnt_lock = threading.Lock()
        self._cnt = {k: 0 for k in _COUNTERS}
        self._mem_probe = mem_probe or read_cgroup_nonreclaimable
        self._ro = False  # memory guard: no new block is admitted
        self._disabled = ""
        self._epoch = 0
        self._closed = False
        self.warnings = []
        self.fit = FitReport()
        self.host_policy = make_policy(host_policy or cfg.host_policy)
        self.ssd_policy = make_policy(ssd_policy or cfg.ssd_policy)
        self.device_policy = make_policy(device_policy or cfg.device_policy)
        self._io = io or SsdIO(cfg.odirect)
        self._algo = pick_algo(cfg.checksum)
        self._index = {}
        self._hlru_k, self._hlru_h, self._slru = OrderedDict(), OrderedDict(), OrderedDict()
        self._pins = set()  # block keys with a pin
        self._waiting = {}  # parent digest -> digests of resident blocks whose parent is not (yet) in the index
        self._heap, self._seq = [], 0
        self._pending_unlink = []
        self._ssd_bytes = self._ssd_reserved = 0
        self._ssd_on = False
        self._ssd_off_until = 0.0
        self._ssd_root = None
        self._ssd_budget = 0
        self._inflight = 0
        self._idle = threading.Condition(self._lock)
        self._live = 0
        self._last_live_end = -1e9
        self._scan_done = threading.Event()
        self._threads = []
        self._wpool = self._rpool = None
        self._bk = self._ha = None
        self._fill = None
        self._maint = None
        self._stop = threading.Event()
        self._consec_ssd_err = 0
        self._warned = set()
        self._pin_cap = 0
        self._dirty = set()
        self._last_expire = -1e18
        self._setup(mem_available() if callable(mem_available) else mem_available)

    # ---- setup ----------------------------------------------------------------------------------------------------------------------------------------------
    def _setup(self, mem_avail):
        cfg = self.cfg
        if (
            cfg.fingerprint
        ):  # the layout is part of the fingerprint: a changed block / halo size or chunk never restores
            fp = hashlib.sha256(
                f"{cfg.fingerprint}|{cfg.block_payload_bytes}|{cfg.halo_payload_bytes}|{cfg.chunk_tokens}|{FORMAT_VERSION}".encode()
            ).hexdigest()[:32]
            cfg = self.cfg = replace(cfg, fingerprint=fp)
        cap_room = cap_inputs = None
        if mem_avail is None:
            lim = read_cgroup_limit() if cfg.mem_engine_gib > 0 else None
            if lim is not None:
                # a container cap with an engine estimate: host MemAvailable gets the 40 GiB reserve, the cap does not (it is MemAvailable - 40 GiB already); the room under the cap is cap - engine - slack, the engine being
                # the larger of the estimate and the cgroup anonymous memory measured now (the engine has not finished loading when the tier is built, so the measure only ever raises it)
                anon = read_cgroup_anon() or 0
                eng = max(int(cfg.mem_engine_gib * GiB), anon)
                cap_room = lim - eng - int(cfg.mem_slack_gib * GiB)
                cap_inputs = f"cap {lim / GiB:.1f} - engine {eng / GiB:.1f} (estimate {cfg.mem_engine_gib:g}, anon now {anon / GiB:.1f}) - slack {cfg.mem_slack_gib:g}"
                mem_avail = read_mem_available()
            else:
                mem_avail = mem_available_bytes()
        ssd_free, own = None, 0
        root = None
        if cfg.ssd_path:
            try:
                self._io.makedirs(cfg.ssd_path)
                ssd_free = self._io.free_bytes(cfg.ssd_path)
                if cfg.fingerprint:
                    root = os.path.join(cfg.ssd_path, cfg.fingerprint[:16])
                    self._io.makedirs(root)
                    own = sum(self._size_of(p) for p in self._io.walk(root))
            except Exception as ex:  # noqa: BLE001
                self._warn(f"SSD path {cfg.ssd_path!r} unusable ({ex!r}): SSD tier off")
                cfg = self.cfg = replace(cfg, ssd_path=None)
        rep = check_fit(cfg, mem_avail, ssd_free, own, cap_room=cap_room, cap_inputs=cap_inputs)
        if not cfg.fingerprint and cfg.ssd_path:
            rep.ssd_ok = False
            rep.warnings.append("no model fingerprint configured: SSD tier off")
        self.fit = rep
        for w in rep.warnings:
            self._warn(w)
        if not rep.host_ok:
            self._disabled = "host budget too small"
            return
        if (
            cfg.host_block_slots is not None
            and rep.host_bytes
            == int(cfg.host_block_slots) * cfg.block_slot_bytes + int(cfg.host_halo_slots or 0) * cfg.halo_slot_bytes
        ):
            nb, nh = int(cfg.host_block_slots), int(cfg.host_halo_slots or 0)
        else:
            nb, nh = plan_arenas(rep.host_bytes, cfg.block_slot_bytes, cfg.halo_slot_bytes, cfg.host_halo_fraction)
        try:
            self._bk = SlotArena(cfg.block_slot_bytes, nb, cfg.prefault, "block")
            self._ha = SlotArena(cfg.halo_slot_bytes, nh, cfg.prefault, "halo")
        except Exception as ex:  # noqa: BLE001
            self._warn(f"host arena allocation failed ({ex!r}): tier off")
            self._disabled = "arena allocation failed"
            return
        cap = cfg.pin_cap if cfg.pin_cap is not None else int(cfg.pin_cap_fraction * nb)
        self._pin_cap = max(0, int(cap))
        self._wpool = ThreadPoolExecutor(max_workers=max(1, cfg.io_threads), thread_name_prefix="tier-w")
        self._rpool = ThreadPoolExecutor(max_workers=max(1, cfg.io_threads), thread_name_prefix="tier-r")
        if rep.ssd_ok and root:
            self._ssd_root, self._ssd_budget, self._ssd_on = root, rep.ssd_bytes, True
        else:
            self._scan_done.set()

    @staticmethod
    def _size_of(p):
        try:
            return os.path.getsize(p)
        except OSError:
            return 0

    def _warn(self, msg):
        self.warnings.append(msg)
        log.warning("tier: %s", msg)

    def _internal_error(self, where, ex):
        self._inc("internal_errors")
        if where not in self._warned:
            self._warned.add(where)
            log.exception("tier: internal error in %s (counted, degraded to a miss): %r", where, ex)

    def _inc(self, name, n=1):
        with self._cnt_lock:
            self._cnt[name] = self._cnt.get(name, 0) + n

    def _disable(self, why):
        self._disabled = why
        log.error("tier: disabled (%s); the device prefix cache continues", why)

    @property
    def disabled(self):
        return self._disabled

    @property
    def epoch(self):
        return self._epoch

    # ---- helpers (lock held unless noted) ----------------------------------------------------------------------------------------------------------------------
    def _now(self):
        return float(self._clock())

    @staticmethod
    def _norm(digest):
        if isinstance(digest, (bytes, bytearray)):
            digest = bytes(digest).hex()
        if not isinstance(digest, str) or not _KEY_RE.match(digest):
            return None
        return digest

    def _arena(self, kind):
        return self._bk if kind == KIND_BLOCK else self._ha

    def _path(self, kind, digest):
        return os.path.join(self._ssd_root, digest[:2], digest + _EXT[kind])

    def _pentry(self, e):
        return self._index.get((KIND_BLOCK, e.parent)) if (e.kind == KIND_BLOCK and e.parent) else None

    def _hlru(self, e):
        return self._hlru_k if e.kind == KIND_BLOCK else self._hlru_h

    def _host_exp(self, e, now):
        return now > max(e.ttl_base + self.cfg.host_ttl_s, e.pin_until)

    def _ssd_exp(self, e, now):
        return now > max(e.ttl_base + self.cfg.ssd_ttl_s, e.pin_until)

    def _alive(self, e, now):
        if e.dead:
            return False
        if e.host_slot >= 0 and not self._host_exp(e, now):
            return True
        return e.ssd == _SSD_READY and not self._ssd_exp(e, now)

    def _pinned(self, e, now):
        return e.pin_until > now

    def _touch(self, e, now, hit):
        """refresh recency (LRU order, mtime) and, on a hit, the TTL base; propagate to the ancestors (a parent is never older than a child: activity anywhere on a chain keeps the whole
        prefix chain alive when ``ttl_refresh_on_hit``)"""
        refresh = self.cfg.ttl_refresh_on_hit
        cur, first = e, True
        while cur is not None:
            if not first and cur.last_use >= now and (not refresh or cur.ttl_base >= now):
                break
            cur.last_use = now
            if refresh and (hit or not first):
                cur.ttl_base = now
            if hit:
                cur.last_hit = now
                if first:
                    cur.hits += 1
            if cur.host_slot >= 0:
                self._hlru(cur).move_to_end(cur.key)
            if cur.ssd == _SSD_READY:
                self._slru.move_to_end(cur.key)
                cur.mtime_dirty = True
                self._dirty.add(cur.key)
            first = False
            cur = self._pentry(cur)

    def _set_host(self, e, slot):
        e.host_slot = slot
        self._hlru(e)[e.key] = e
        p = self._pentry(e)
        if p is not None:
            p.hchild += 1
            e.hp = p

    def _clear_host(self, e):
        slot, e.host_slot = e.host_slot, -1
        self._hlru(e).pop(e.key, None)
        if e.hp is not None:
            e.hp.hchild -= 1
            e.hp = None
        if slot >= 0:
            if e.refs > 0:
                e.zslot = slot  # a lease still reads it; freed at the last release
            else:
                self._arena(e.kind).free_slot(slot)

    def _set_ssd(self, e, nbytes):
        e.ssd, e.ssd_bytes = _SSD_READY, nbytes
        self._slru[e.key] = e
        self._ssd_bytes += nbytes
        p = self._pentry(e)
        if p is not None:
            p.schild += 1
            e.sp = p

    def _clear_ssd(self, e, unlink=True):
        was_ready = e.ssd == _SSD_READY
        if was_ready:
            self._slru.pop(e.key, None)
            self._ssd_bytes -= e.ssd_bytes
            if e.sp is not None:
                e.sp.schild -= 1
                e.sp = None
            if unlink and self._ssd_root:
                self._pending_unlink.append(self._path(e.kind, e.digest))
                self._pending_unlink.append(self._path(e.kind, e.digest) + ".pin")
        e.ssd, e.ssd_bytes = _SSD_NONE, 0

    def _drop(self, e):
        """remove an entry from every tier and the index; its descendants (blocks that name it as parent) and its halo records go first"""
        if e.dead:
            return
        for ck in list(e.children):
            c = self._index.get((KIND_BLOCK, ck))
            if c is not None:
                self._drop(c)
        if e.kind == KIND_BLOCK:
            for hk in (KIND_HALO_A, KIND_HALO_B):
                h = self._index.get((hk, e.digest))
                if h is not None:
                    self._drop(h)
        e.dead = True
        if e.host_slot >= 0:
            self._clear_host(e)
        if e.ssd == _SSD_READY:
            self._clear_ssd(e)
        if e.pslot >= 0 and e.promo is None:
            self._arena(e.kind).free_slot(e.pslot)
            e.pslot = -1
        self._index.pop(e.key, None)
        self._pins.discard(e.key)
        p = self._pentry(e)
        if p is not None:
            p.children.discard(e.digest)
        elif e.kind == KIND_BLOCK and e.parent:
            w = self._waiting.get(e.parent)
            if w is not None:
                w.discard(e.digest)
                if not w:
                    del self._waiting[e.parent]

    def _link_block(self, e):
        """register a new block entry with its parent (or as a waiting orphan) and adopt orphans that were waiting for it"""
        if e.parent:
            p = self._index.get((KIND_BLOCK, e.parent))
            if p is not None:
                p.children.add(e.digest)
                e.orphan = False
            else:
                self._waiting.setdefault(e.parent, set()).add(e.digest)
                e.orphan = True
        for cd in self._waiting.pop(e.digest, ()):
            c = self._index.get((KIND_BLOCK, cd))
            if c is None:
                continue
            e.children.add(cd)
            c.orphan = False
            if c.host_slot >= 0:
                e.hchild += 1
                c.hp = e
            if c.ssd == _SSD_READY:
                e.schild += 1
                c.sp = e

    def _revive(self, e, now):
        """a put of an entry whose window has passed but the sweep has not run yet: a new life (the bytes are the same: the key is their digest)"""
        e.created = e.ttl_base = now

    def _alloc_slot(self, kind, allow_evict, now):
        ar = self._arena(kind)
        for _ in range(4096):
            s = ar.alloc()
            if s >= 0:
                return s
            if not allow_evict:
                return -1
            v = self._pick_host_victim(kind, now)
            if v is None:
                return -1
            self._evict_host(v, now)
        return -1

    def _info(self, e, tier, now):
        persisted = e.ssd == _SSD_READY if tier == "host" else e.host_slot >= 0
        has_ch = (e.hchild if tier == "host" else e.schild) > 0
        return VictimInfo(
            key=e.key, tier=tier, depth_tokens=(e.idx + 1) * self.cfg.chunk_tokens, size=self._arena(e.kind).slot_bytes if tier == "host" else e.ssd_bytes,
            age_s=now - e.last_hit, idle_s=now - e.last_use, hits=e.hits, pin_class=e.pin_class if self._pinned(e, now) else 0, has_children=has_ch, persisted=persisted,
        )  # fmt: skip

    def _host_eligible(self, e, now, leaf_first):
        if e.refs > 0 or self._pinned(e, now) or e.ssd == _SSD_WRITING or e.promo is not None:
            return False
        if leaf_first and e.hchild > 0:
            return False
        if e.ssd != _SSD_READY and e.children and leaf_first:
            return False  # a full drop would orphan a live descendant held by the other tier
        return True

    def _pick_host_victim(self, kind, now):
        pol = self.host_policy
        lru = self._hlru_k if kind == KIND_BLOCK else self._hlru_h
        cands, infos = [], []
        for e in lru.values():
            if self._host_eligible(e, now, pol.leaf_first):
                cands.append(e)
                infos.append(self._info(e, "host", now))
                if len(cands) >= max(1, pol.sample):
                    break
        if not cands:
            return None
        i = pol.select(infos, now)
        return cands[i] if 0 <= i < len(cands) else cands[0]

    def _evict_host(self, e, now):
        self._inc("host_evict")
        young = now <= e.ttl_base + self.cfg.host_ttl_s
        if young:
            self._inc("host_evict_young")
        if e.ssd == _SSD_QUEUED:
            e.ssd = _SSD_NONE
        if e.ssd == _SSD_READY:
            self._clear_host(e)
        else:
            if young:
                self._inc("retention_shortfall")
            self._drop(e)

    def _ssd_eligible(self, e, now, leaf_first):
        if e.refs > 0 or self._pinned(e, now) or e.promo is not None:
            return False
        if leaf_first and e.schild > 0:
            return False
        if e.host_slot < 0 and e.children and leaf_first:
            return False
        return True

    def _ssd_make_room(self, nbytes, now):
        """lock held: evict SSD entries (policy order) until ``nbytes`` more fit the budget; -> False when it cannot"""
        pol = self.ssd_policy
        for _ in range(100000):
            if self._ssd_bytes + self._ssd_reserved + nbytes <= self._ssd_budget:
                return True
            cands, infos = [], []
            for e in self._slru.values():
                if self._ssd_eligible(e, now, pol.leaf_first):
                    cands.append(e)
                    infos.append(self._info(e, "ssd", now))
                    if len(cands) >= max(1, pol.sample):
                        break
            if not cands:
                self._inc("ssd_evict_fail")
                return False
            i = pol.select(infos, now)
            v = cands[i if 0 <= i < len(cands) else 0]
            self._inc("ssd_evict")
            self._clear_ssd(v)
            if v.host_slot < 0:
                self._drop(v)
        return False

    # ---- deferred unlinks ---------------------------------------------------------------------------------------------------------------------------------------
    def _flush_unlinks(self):
        with self._lock:
            paths, self._pending_unlink = self._pending_unlink, []
        for p in paths:
            try:
                self._io.unlink(p)
            except FileNotFoundError:
                pass
            except Exception:  # noqa: BLE001
                self._inc("unlink_err")

    # ---- put ------------------------------------------------------------------------------------------------------------------------------------------------------
    @property
    def read_only(self):
        return self._ro

    def _mem_guard(self):
        """the runtime memory guard (the arena is sized from an estimate early in the boot, the engine grows after it): inside a container cap, when the room under the cap (non-reclaimable use) is below
        ``mem_guard_gib`` the tier turns read-only, serves hits and admits nothing new, and says so; it resumes 2 GiB above the threshold
        """
        g = self.cfg.mem_guard_gib * GiB
        if g <= 0:
            return
        p = self._mem_probe()
        if p is None:
            return
        room = p[0] - p[1]
        if not self._ro and room < g:
            self._ro = True
            self._inc("memguard_trips")
            log.warning(
                "tier: container memory room %.2f GiB (cap %.1f - anon/shmem/kernel %.1f) is below the guard %.1f GiB: tier READ-ONLY (no new blocks admitted, hits still served) until the room is above %.1f GiB",
                room / GiB,
                p[0] / GiB,
                p[1] / GiB,
                g / GiB,
                g / GiB + 2,
            )
        elif self._ro and room >= g + 2 * GiB:
            self._ro = False
            log.warning("tier: container memory room %.2f GiB: tier admits new blocks again", room / GiB)

    def _reserve(self, kind, digest, parent, idx, tip, b_zone, payload_len, pin_until, pin_class, prompt_tokens):
        if self._ro:
            self._inc("put_refused_memguard")
            return None
        d = self._norm(digest)
        if d is None:
            self._inc("put_refused_key")
            return None
        par = self._norm(parent) if parent is not None else None
        ar = self._arena(kind)
        max_len = self.cfg.block_payload_bytes if kind == KIND_BLOCK else self.cfg.halo_payload_bytes
        plen = max_len if payload_len is None else int(payload_len)
        if plen <= 0 or plen > max_len:
            self._inc("put_refused_size")
            return None
        with self._lock:
            now = self._now()
            if pin_until is None and not (
                prompt_tokens is None or self.cfg.min_prefix_tokens <= 0 or prompt_tokens >= self.cfg.min_prefix_tokens
            ):
                self._inc("put_refused_admit")
                return None
            if kind != KIND_BLOCK and self._index.get((KIND_BLOCK, d)) is None:
                self._inc("put_refused_key")  # a halo record needs its block
                return None
            ex = self._index.get((kind, d))
            if ex is not None and ex.host_slot >= 0 and not ex.dead:
                if not self._alive(ex, now):
                    self._revive(ex, now)
                self._touch(ex, now, False)
                self._inc("put_dup")
                return None
            if ar.n_slots == 0:
                self._inc("put_refused_full")
                return None
            slot = self._alloc_slot(kind, True, now)
            if slot < 0:
                self._inc("put_refused_full")
                return None
            meta = BlockMeta(kind, d, par, int(idx), bool(tip), int(b_zone), plen)
            return Reservation(self, (kind, d), meta, slot, ar, self._epoch, pin_until, pin_class, prompt_tokens)

    @_safe(None)
    def reserve_block(
        self,
        digest,
        parent=None,
        idx=0,
        tip=False,
        b_zone=BZ_NONE,
        payload_len=None,
        pin_until=None,
        pin_class=1,
        prompt_tokens=None,
    ):
        """-> Reservation (fill ``.view``, then ``.commit()``) or None (duplicate already in host, arena exhausted, not admitted, bad key). Blocks should be committed parent first."""
        return self._reserve(
            KIND_BLOCK, digest, parent, idx, tip, b_zone, payload_len, pin_until, pin_class, prompt_tokens
        )

    @_safe(None)
    def reserve_halo(self, kind, digest, b_zone=BZ_NONE, payload_len=None):
        """halo A / B record of an existing block"""
        if kind not in (KIND_HALO_A, KIND_HALO_B):
            return None
        with self._lock:
            b = self._index.get((KIND_BLOCK, self._norm(digest) or ""))
            idx = b.idx if b is not None else 0
        return self._reserve(kind, digest, None, idx, False, b_zone, payload_len, None, 1, None)

    def _abort(self, r):
        try:
            with self._lock:
                r._arena.free_slot(r._slot)
        except Exception as ex:  # noqa: BLE001
            self._internal_error("abort", ex)

    def _commit(self, r):
        try:
            return self._commit_inner(r)
        except Exception as ex:  # noqa: BLE001
            self._internal_error("commit", ex)
            try:
                with self._lock:
                    r._arena.free_slot(r._slot)
            except Exception:  # noqa: BLE001
                pass
            return False
        finally:
            self._flush_unlinks()

    def _commit_inner(self, r):
        meta, ar = r.meta, r._arena
        if meta.payload_len < ar.slot_bytes:
            ar.view(r._slot)[meta.payload_len :] = bytes(
                ar.slot_bytes - meta.payload_len
            )  # no stale bytes of another tenant in the padding
        ck = None
        if self.cfg.verify:
            ck = checksum(self._algo, r.view)
        with self._lock:
            now = self._now()
            if r._epoch != self._epoch or self._disabled or self._closed:
                ar.free_slot(r._slot)
                self._inc("put_refused_epoch")
                return False
            key = r.key
            e = self._index.get(key)
            if e is not None and not e.dead:
                if e.host_slot >= 0:
                    ar.free_slot(r._slot)
                    if not self._alive(e, now):
                        self._revive(e, now)
                    self._touch(e, now, False)
                    self._inc("put_dup")
                    return True
                # SSD-only entry: the data is in hand, adopt it as the host copy (a free promotion)
                if not self._alive(e, now):
                    self._revive(e, now)
                e.payload_len, e.cksum = meta.payload_len, ck if ck is not None else e.cksum
                self._set_host(e, r._slot)
                self._touch(e, now, False)
                self._inc("put_adopted")
                return True
            e = _Entry(meta.kind, meta.digest, meta.parent, meta.idx, meta.tip, meta.b_zone, meta.payload_len, now)
            e.cksum, e.algo = ck, self._algo if ck is not None else 0
            self._index[key] = e
            if meta.kind == KIND_BLOCK:
                self._link_block(e)
            self._set_host(e, r._slot)
            self._touch(e, now, False)
            self._inc("put")
            pu = r._pin
            blk = self._index.get((KIND_BLOCK, meta.digest))
            if meta.kind != KIND_BLOCK and blk is not None and blk.pin_until > now:
                e.pin_until, e.pin_class = blk.pin_until, blk.pin_class
            if pu is not None and meta.kind == KIND_BLOCK:
                self._pin_chain(e, pu, r._pc, now)
            if self._ssd_on:
                e.ssd = _SSD_QUEUED
                due = now if self._pinned(e, now) else now + self.cfg.ssd_delay_s
                self._seq += 1
                heapq.heappush(self._heap, (due, self._seq, key, self._epoch))
            return True

    def _put(self, reserve_fn, data, *a, **k):
        r = reserve_fn(*a, **k)
        if r is None:
            return False
        try:
            r.view[:] = data
        except Exception:  # noqa: BLE001
            r.abort()
            return False
        return r.commit()

    @_safe(False)
    def put_block(
        self,
        digest,
        data,
        parent=None,
        idx=0,
        tip=False,
        b_zone=BZ_NONE,
        pin_until=None,
        pin_class=1,
        prompt_tokens=None,
    ):
        """store a block payload (bytes-like). -> True if the entry is (now) host resident"""
        mv = memoryview(data).cast("B")
        r = self._reserve(KIND_BLOCK, digest, parent, idx, tip, b_zone, len(mv), pin_until, pin_class, prompt_tokens)
        if r is None:
            return self._has_host(KIND_BLOCK, digest)
        r.view[:] = mv
        return r.commit()

    @_safe(False)
    def put_halo(self, kind, digest, data, b_zone=BZ_NONE):
        mv = memoryview(data).cast("B")
        r = self.reserve_halo(kind, digest, b_zone, len(mv))
        if r is None:
            return self._has_host(kind, digest)
        r.view[:] = mv
        return r.commit()

    def _has_host(self, kind, digest):
        with self._lock:
            e = self._index.get((kind, self._norm(digest) or ""))
            return bool(e is not None and not e.dead and e.host_slot >= 0)

    # ---- queries ------------------------------------------------------------------------------------------------------------------------------------------------
    @_safe(False)
    def has(self, kind, digest):
        """resident in any alive tier"""
        with self._lock:
            e = self._index.get((kind, self._norm(digest) or ""))
            return bool(e is not None and self._alive(e, self._now()))

    @_safe(False)
    def persisted(self, digest):
        """device eviction hook: True when the block is stored in the host tier or on SSD, so evicting it on the device is a free demotion"""
        return self.has(KIND_BLOCK, digest)

    @_safe(lambda: ChainHit())
    def lookup_chain(self, digests, start=0):
        """consecutive resident blocks of the chain from index ``start`` (the blocks before it are held elsewhere, normally on the device). No side effects."""
        with self._lock:
            now = self._now()
            tiers = []
            for d in digests[start:]:
                e = self._index.get((KIND_BLOCK, d))
                if e is None or not self._alive(e, now):
                    break
                tiers.append("host" if e.host_slot >= 0 else "ssd")
            return ChainHit(len(tiers), tiers, start)

    def _halo_tier(self, kind, digest, now):
        e = self._index.get((kind, digest))
        if e is None or not self._alive(e, now):
            return None, None
        return ("host" if e.host_slot >= 0 else "ssd"), e.b_zone

    @_safe(None)
    def halo_status(self, digest):
        """-> {'a': tier|None, 'b': tier|None, 'b_zone': int}"""
        with self._lock:
            now = self._now()
            a, _ = self._halo_tier(KIND_HALO_A, digest, now)
            b, bz = self._halo_tier(KIND_HALO_B, digest, now)
            return dict(a=a, b=b, b_zone=bz if bz is not None else BZ_NONE)

    @_safe(None)
    def plan_restore(
        self,
        digests,
        num_tokens,
        max_hit=None,
        device_depth=0,
        device_hit_tokens=0,
        device_halos=None,
        margin=128,
        zone=3072,
        chunk=None,
        strict_zone_equal=False,
        min_gain=0,
    ):
        """The tier hit under the same rule as ``apc_paged.BlockIndex._lookup_row``: the deepest block end s <= num_tokens - margin (and <= max_hit, on the chunk grid) whose chain is resident,
        with a halo A record and (when s > p0 = zone_start(num_tokens, zone)) a halo B record with b_zone <= p0 (== when strict). Blocks 1..``device_depth`` are held by the device (their
        halos: ``device_halos[i] = (has_a, has_b, b_zone)`` for 1-based i, else looked up in the tier); only blocks beyond it are fetched. ``min_gain``: the tier hit must beat
        ``device_hit_tokens`` by this many tokens. -> RestorePlan or None. Pure lookup (nothing leased, no recency change).
        """
        chunk = chunk or self.cfg.chunk_tokens
        device_halos = device_halos or {}
        top = int(num_tokens) - margin
        if max_hit is not None:
            top = min(top, int(max_hit))
        top = max(top, 0) // chunk * chunk
        p0 = max(0, (int(num_tokens) - zone) // chunk * chunk)
        with self._lock:
            now = self._now()
            valid, tiers = [], {}
            for i in range(1, min(top // chunk, len(digests)) + 1):
                d = digests[i - 1]
                if i > device_depth:
                    e = self._index.get((KIND_BLOCK, d))
                    if e is None or not self._alive(e, now):
                        break
                    tiers[(KIND_BLOCK, d)] = "host" if e.host_slot >= 0 else "ssd"
                s = i * chunk
                dh = device_halos.get(i)
                ta, _ = self._halo_tier(KIND_HALO_A, d, now)
                tb, bz = self._halo_tier(KIND_HALO_B, d, now)
                has_a = bool(dh and dh[0]) or ta is not None
                if not has_a:
                    continue
                if s <= p0:
                    valid.append((i, False))
                    continue
                if dh and dh[1]:
                    b_ok, use_b = (dh[2] == p0 if strict_zone_equal else dh[2] <= p0), False
                elif tb is not None:
                    b_ok, use_b = (bz == p0 if strict_zone_equal else bz <= p0), True
                else:
                    b_ok = use_b = False
                if b_ok:
                    valid.append((i, use_b))
            if not valid:
                return None
            i, use_b = valid[-1]
            s = i * chunk
            if s <= int(device_hit_tokens) or s < int(device_hit_tokens) + int(min_gain):
                return None
            fetch = [(KIND_BLOCK, digests[j - 1]) for j in range(device_depth + 1, i + 1)]
            d = digests[i - 1]
            ta, _ = self._halo_tier(KIND_HALO_A, d, now)
            dh = device_halos.get(i)
            if ta is not None and not (dh and dh[0]):
                fetch.append((KIND_HALO_A, d))
                tiers[(KIND_HALO_A, d)] = ta
            if use_b:
                tb, _ = self._halo_tier(KIND_HALO_B, d, now)
                fetch.append((KIND_HALO_B, d))
                tiers[(KIND_HALO_B, d)] = tb
            ssd = [k for k in fetch if tiers.get(k) == "ssd"]
            return RestorePlan(s, i, fetch, {k: tiers[k] for k in fetch}, self._epoch, ssd)

    # ---- touch / hits ---------------------------------------------------------------------------------------------------------------------------------------------
    @_safe(0)
    def touch(self, keys, hit=True):
        """refresh recency (and the TTL base when ``ttl_refresh_on_hit``) of ``keys`` ((kind, digest) pairs) and their ancestors. -> entries touched"""
        n = 0
        with self._lock:
            now = self._now()
            for k in keys:
                e = self._index.get(k)
                if e is not None and self._alive(e, now):
                    self._touch(e, now, hit)
                    n += 1
        return n

    @_safe(0)
    def touch_chain(self, digests, hit=True):
        return self.touch([(KIND_BLOCK, d) for d in digests], hit)

    # ---- leases / promotion ------------------------------------------------------------------------------------------------------------------------------------
    def _live_enter(self):
        with self._lock:
            self._live += 1

    def _live_exit(self):
        with self._lock:
            self._live -= 1
            self._last_live_end = self._mono()

    def _start_promotion(self, e, allow_evict, now):
        """lock held; -> Future (shared by concurrent askers) or None when no host slot / not promotable"""
        if e.promo is not None:
            return e.promo
        if e.ssd != _SSD_READY or e.host_slot >= 0 or e.dead or self._rpool is None:
            return None
        slot = self._alloc_slot(e.kind, allow_evict, now)
        if slot < 0:
            self._inc("promote_no_slot")
            return None
        if e.dead or e.ssd != _SSD_READY:  # the eviction that made room dropped this very entry
            self._arena(e.kind).free_slot(slot)
            return None
        fut = Future()
        e.promo, e.pslot = fut, slot
        return fut

    def _submit_promotion(self, e, fut, source):
        slot, epoch = e.pslot, self._epoch
        try:
            self._rpool.submit(self._run_promotion, e, slot, epoch, fut, source)
        except Exception:  # noqa: BLE001 (pool shut down)
            self._finish_promotion(e, slot, epoch, fut, False)

    def _finish_promotion(self, e, slot, epoch, fut, ok, drop=False, now=None):
        with self._lock:
            now = self._now() if now is None else now
            e.promo, e.pslot = None, -1
            if ok and not e.dead and epoch == self._epoch and e.host_slot < 0:
                self._set_host(e, slot)
                e.fromssd = True
                self._touch(e, now, False)
                self._inc("promote_ok")
            else:
                self._arena(e.kind).free_slot(slot)
                if not ok:
                    self._inc("promote_fail")
                    if drop and not e.dead:
                        self._clear_ssd(e)
                        if e.host_slot < 0:
                            self._drop(e)
        if not fut.done():
            fut.set_result(bool(ok))
        self._flush_unlinks()

    def _run_promotion(self, e, slot, epoch, fut, source="read"):
        ok, drop = False, False
        try:
            path = self._path(e.kind, e.digest)
            pad = _round_up(e.payload_len)
            size, _mt = self._io.stat(path)
            if size != PAGE_BYTES + pad:
                raise _Corrupt("size")
            h = parse_header(self._io.read_header(path))
            if (
                h["fp"] != _fp_bytes(self.cfg.fingerprint).hex()
                or h["key"] != e.digest
                or h["kind"] != e.kind
                or h["payload_len"] != e.payload_len
            ):
                raise _Corrupt("mismatch")
            dst = self._arena(e.kind).view(slot, pad)
            self._io.read_payload(path, dst)
            if checksum(h["algo"], dst[: e.payload_len]) != h["cksum"]:
                raise _Corrupt("payload_crc")
            e.cksum, e.algo = h["cksum"], h["algo"]
            self._inc("ssd_read_ok")
            ok = True
        except _Corrupt as ex:
            self._inc("ssd_corrupt")
            drop = True
            log.warning("tier: corrupt SSD entry %s (%s): dropped", e.digest[:12], ex)
        except Exception as ex:  # noqa: BLE001
            self._inc("ssd_read_err")
            drop = True
            log.warning("tier: SSD read of %s failed: %r", e.digest[:12], ex)
        self._finish_promotion(e, slot, epoch, fut, ok, drop)

    def _lease_one(self, key, deadline, epoch, wait):
        promoted = False
        for _ in range(4):
            fut = None
            with self._lock:
                if epoch is not None and epoch != self._epoch:
                    return None
                e = self._index.get(key)
                now = self._now()
                if e is None or not self._alive(e, now):
                    return None
                if e.host_slot >= 0:
                    e.refs += 1
                    slot = e.host_slot
                    self._touch(e, now, True)
                    ar = self._arena(e.kind)
                    if self.cfg.verify and e.cksum is not None:
                        ok = checksum(e.algo or self._algo, ar.view(slot, e.payload_len)) == e.cksum
                        if not ok:
                            e.refs -= 1
                            self._inc("ssd_corrupt")
                            self._drop(e)
                            return None
                    ssd_hit, e.fromssd = e.fromssd or promoted, False
                    self._inc("hit_ssd" if ssd_hit else "hit_host")
                    self._inc(
                        "hit_tokens_ssd" if ssd_hit else "hit_tokens_host",
                        self.cfg.chunk_tokens if e.kind == KIND_BLOCK else 0,
                    )
                    return Lease(self, e, slot, ar)
                existing = e.promo is not None
                fut = self._start_promotion(e, True, now)
                if fut is None:
                    return None
                if not existing:
                    self._submit_promotion(e, fut, "lease")
            if not wait:
                return None
            promoted = True
            try:
                t = None if deadline is None else max(0.0, deadline - self._mono())
                fut.result(timeout=t)
            except Exception:  # noqa: BLE001
                return None
        return None

    @_safe(list)
    def acquire(self, keys, wait=True, timeout=None, epoch=None):
        """Lease the longest prefix of ``keys`` ((kind, digest) pairs, in restore order) that can be made host resident, promoting SSD entries (parallel reads on the read pool). Stops at the first
        key that is missing, expired, corrupt or fails to load: the caller restores a shorter hit. ``epoch`` (from a RestorePlan): a wipe since the plan answers []. ``wait=False``: only host-resident
        leading entries, the rest are prefetched. Release every lease."""
        deadline = None if timeout is None else self._mono() + timeout
        self._live_enter()
        try:
            self._prefetch_keys(keys, epoch)  # start every SSD read first so they run in parallel
            out = []
            for k in keys:
                ls = self._lease_one(k, deadline, epoch, wait)
                if ls is None:
                    self._inc("miss")
                    break
                out.append(ls)
            return out
        finally:
            self._live_exit()

    def _prefetch_keys(self, keys, epoch=None):
        n = 0
        with self._lock:
            if epoch is not None and epoch != self._epoch:
                return 0
            now = self._now()
            held = []
            try:
                for (
                    k
                ) in (
                    keys
                ):  # host-resident members of this very request are protected from the evictions the promotions below may cause
                    e = self._index.get(k)
                    if e is not None and e.host_slot >= 0 and not e.dead:
                        e.refs += 1
                        held.append(e)
                for k in keys:
                    e = self._index.get(k)
                    if e is None or not self._alive(e, now) or e.host_slot >= 0 or e.promo is not None:
                        continue
                    fut = self._start_promotion(e, True, now)
                    if fut is not None:
                        self._submit_promotion(e, fut, "prefetch")
                        n += 1
            finally:
                for e in held:
                    e.refs -= 1
                    if e.refs == 0 and e.zslot >= 0:
                        self._arena(e.kind).free_slot(e.zslot)
                        e.zslot = -1
        return n

    @_safe(0)
    def prefetch(self, keys, epoch=None):
        """start SSD -> host promotions of ``keys`` without waiting (the scheduler thread returns at once). -> reads started"""
        return self._prefetch_keys(keys, epoch)

    def _release(self, lease):
        try:
            with self._lock:
                e = lease._e
                e.refs -= 1
                if e.refs == 0 and e.zslot >= 0:
                    lease._arena.free_slot(e.zslot)
                    e.zslot = -1
        except Exception as ex:  # noqa: BLE001
            self._internal_error("release", ex)

    # ---- device hooks -------------------------------------------------------------------------------------------------------------------------------------------
    @_safe(False)
    def demote_block(
        self, io, digest, parent=None, idx=0, tip=False, b_zone=BZ_NONE, pin_until=None, pin_class=1, prompt_tokens=None
    ):
        """device -> host write-through of one block: reserve a slot, let ``io.read_block`` fill it, commit. A failed or raising device read is a miss (nothing stored)."""
        r = self._reserve(KIND_BLOCK, digest, parent, idx, tip, b_zone, None, pin_until, pin_class, prompt_tokens)
        if r is None:
            return self._has_host(KIND_BLOCK, digest)
        try:
            ok = bool(io.read_block(r.meta.digest, r.view))
        except Exception as ex:  # noqa: BLE001
            log.warning("tier: device read_block failed: %r", ex)
            ok = False
        if not ok:
            r.abort()
            self._inc("demote_fail")
            return False
        ok = r.commit()
        self._inc("demote_ok" if ok else "demote_fail")
        return ok

    @_safe(False)
    def demote_halo(self, io, kind, digest, b_zone=BZ_NONE):
        r = self.reserve_halo(kind, digest, b_zone)
        if r is None:
            return self._has_host(kind, digest)
        try:
            ok = bool(io.read_halo(kind, r.meta.digest, r.view))
        except Exception as ex:  # noqa: BLE001
            log.warning("tier: device read_halo failed: %r", ex)
            ok = False
        if not ok:
            r.abort()
            self._inc("demote_fail")
            return False
        ok = r.commit()
        self._inc("demote_ok" if ok else "demote_fail")
        return ok

    @_safe(lambda: RestoreResult())
    def restore(self, io, plan, timeout=None):
        """host / SSD -> device for a RestorePlan: lease every key (SSD reads in parallel), write them in order with ``io.write_*``. A device write that fails or raises stops the restore;
        ``blocks`` / ``halos`` count what landed (the model re-plans a shorter hit from the blocks that did). Leases are always released.
        """
        leases = self.acquire(plan.fetch, timeout=timeout, epoch=plan.epoch)
        res = RestoreResult(failed=None)
        try:
            if len(leases) < len(plan.fetch):
                res.failed = plan.fetch[len(leases)] if len(leases) < len(plan.fetch) else None
                self._inc("restore_fail")
                return res
            nb = (
                int(getattr(io, "restore_batch", None) or getattr(io, "batch", 0) or 0)
                if hasattr(io, "write_blocks")
                else 0
            )
            k = 0
            while (
                nb > 1 and k < len(leases) and leases[k].key[0] == KIND_BLOCK
            ):  # (the leading block leases in batches of the device IO: one upload / copy for up to ``nb`` blocks)
                grp = []
                while (
                    k + len(grp) < len(leases)
                    and len(grp) < nb
                    and leases[k + len(grp)].key[0] == KIND_BLOCK
                    and leases[k + len(grp)].valid
                ):
                    grp.append(leases[k + len(grp)])
                if not grp:
                    res.failed = leases[k].key
                    break
                try:
                    got = int(io.write_blocks([(ls.key[1], ls.view, ls.meta) for ls in grp]))
                except Exception as ex:  # noqa: BLE001
                    log.warning("tier: device write failed: %r", ex)
                    got = 0
                res.blocks += got
                k += got
                if got < len(grp):
                    res.failed = leases[k].key
                    break
            if res.failed is not None:
                leases_rest = []
            else:
                leases_rest = leases[k:]
            for ls in leases_rest:
                if not ls.valid:
                    res.failed = ls.key
                    break
                try:
                    if ls.key[0] == KIND_BLOCK:
                        ok = bool(io.write_block(ls.key[1], ls.view, ls.meta))
                    else:
                        ok = bool(io.write_halo(ls.key[0], ls.key[1], ls.view, ls.meta))
                except Exception as ex:  # noqa: BLE001
                    log.warning("tier: device write failed: %r", ex)
                    ok = False
                if not ok:
                    res.failed = ls.key
                    break
                if ls.key[0] == KIND_BLOCK:
                    res.blocks += 1
                else:
                    res.halos += 1
            res.ok = res.failed is None
            self._inc("restore_ok" if res.ok else "restore_fail")
            return res
        finally:
            for ls in leases:
                ls.release()

    @_safe(-1)
    def pick_device_victim(self, cands, now=None):
        """device-side victim picker: ``cands`` = VictimInfo list of the device blocks that are evictable (oldest use first). Applies the device policy (``leaf_first`` drops blocks with
        ``has_children``; pinned blocks (pin_class > 0) are never offered), prefers blocks the tier already holds (free demotion: ``persisted`` is filled from ``self.persisted`` when the key is a
        digest string and the caller left it False). -> index into ``cands`` or -1"""
        now = self._now() if now is None else now
        pol = self.device_policy
        ok = []
        for i, c in enumerate(cands):
            if c.pin_class > 0 or (pol.leaf_first and c.has_children):
                continue
            if not c.persisted and isinstance(c.key, str):
                c = replace(c, persisted=self.persisted(c.key))
            ok.append((i, c))
        if not ok:
            return -1
        free = [x for x in ok if x[1].persisted]
        pool = free or ok
        j = pol.select([c for _, c in pool[: max(1, pol.sample)]], now)
        return pool[j if j >= 0 else 0][0]

    # ---- pins ---------------------------------------------------------------------------------------------------------------------------------------------------
    def _pin_count(self, now, cls=None):
        n = 0
        for k in list(self._pins):
            e = self._index.get(k)
            if e is None or not self._pinned(e, now):
                self._pins.discard(k)
            elif cls is None or e.pin_class == cls:
                n += 1
        return n

    def _pin_chain(self, tip, until, pin_class, now):
        chain, cur = [], tip
        while cur is not None:
            chain.append(cur)
            cur = self._pentry(cur)
        new = [b for b in chain if not self._pinned(b, now)]
        cap = self._pin_cap
        if self._pin_count(now) + len(new) > cap or self._pin_count(now, pin_class) + len(
            new
        ) > self.cfg.pin_class_caps.get(pin_class, cap):
            self._inc("pin_refused")
            return 0
        for b in chain:
            b.pin_until = max(b.pin_until if self._pinned(b, now) else 0.0, until)
            b.pin_class = max(b.pin_class if self._pinned(b, now) else 0, pin_class)
            self._pins.add(b.key)
            b.pin_dirty = True
            self._dirty.add(b.key)
            if b.ssd == _SSD_QUEUED:
                self._seq += 1
                heapq.heappush(self._heap, (now, self._seq, b.key, self._epoch))
            for hk in (KIND_HALO_A, KIND_HALO_B):
                h = self._index.get((hk, b.digest))
                if h is not None:
                    h.pin_until, h.pin_class, h.pin_dirty = b.pin_until, b.pin_class, True
                    self._dirty.add(h.key)
                    if h.ssd == _SSD_QUEUED:
                        self._seq += 1
                        heapq.heappush(self._heap, (now, self._seq, h.key, self._epoch))
        self._inc("pin_ok")
        return len(chain)

    @_safe(0)
    def pin(self, digest, until=None, ttl_s=None, pin_class=1):
        """pin the block ``digest`` and every ancestor in the tiers (and their halo records) until the absolute time ``until`` / for ``ttl_s`` seconds / forever. Pinned entries are never evicted
        or expired before their deadline, are written to SSD without the write-behind delay, and survive a restart (SSD sidecar). The pin cap (total and per class) is all or nothing: a request that
        would exceed it pins nothing (counts ``pin_refused``). -> blocks pinned (0 = refused or unknown)"""
        with self._lock:
            now = self._now()
            e = self._index.get((KIND_BLOCK, self._norm(digest) or ""))
            if e is None or not self._alive(e, now):
                return 0
            u = (
                float("inf")
                if (until is None and ttl_s is None)
                else (float(until) if until is not None else now + float(ttl_s))
            )
            return self._pin_chain(e, u, int(pin_class), now)

    @_safe(0)
    def unpin(self, digests):
        n = 0
        with self._lock:
            for d in digests:
                for kind in (KIND_BLOCK, KIND_HALO_A, KIND_HALO_B):
                    e = self._index.get((kind, d))
                    if e is not None and e.pin_until:
                        e.pin_until, e.pin_class, e.pin_dirty = 0.0, 0, True
                        self._dirty.add(e.key)
                        if kind == KIND_BLOCK:
                            self._pins.discard(e.key)
                            n += 1
        return n

    @_safe(0)
    def pinned_blocks(self):
        with self._lock:
            return self._pin_count(self._now())

    # ---- TTL, write-behind, maintenance ------------------------------------------------------------------------------------------------------------------
    def _expire(self, now):
        """TTL sweep, deepest block first and never a parent before a live child (an expired parent waits for its descendants)"""
        host_c = [
            e
            for e in list(self._hlru_k.values()) + list(self._hlru_h.values())
            if e.refs == 0 and self._host_exp(e, now) and e.promo is None and e.ssd != _SSD_WRITING
        ]
        for e in sorted(host_c, key=lambda x: -x.idx):
            if e.dead or e.host_slot < 0 or e.hchild > 0:
                continue
            if e.ssd != _SSD_READY and e.children:
                continue
            if e.ssd == _SSD_QUEUED:
                e.ssd = _SSD_NONE
            self._inc("host_ttl_expire")
            if e.ssd == _SSD_READY:
                self._clear_host(e)
            else:
                self._drop(e)
        ssd_c = [e for e in list(self._slru.values()) if e.refs == 0 and e.promo is None and self._ssd_exp(e, now)]
        for e in sorted(ssd_c, key=lambda x: -x.idx):
            if e.dead or e.ssd != _SSD_READY or e.schild > 0:
                continue
            if e.host_slot < 0 and e.children:
                continue
            self._inc("ssd_ttl_expire")
            self._clear_ssd(e)
            if e.host_slot < 0:
                self._drop(e)

    def _flush_touch_pin(self, now):
        todo = []
        with self._lock:
            keys, self._dirty = self._dirty, set()
            for k in keys:
                e = self._index.get(k)
                if e is None or e.dead:
                    continue
                if e.ssd == _SSD_READY:
                    if e.mtime_dirty or e.pin_dirty:
                        todo.append((e, e.mtime_dirty, e.pin_dirty, e.last_use, e.pin_until))
                        e.mtime_dirty = e.pin_dirty = False
                elif e.pin_dirty:
                    self._dirty.add(k)  # sidecar once the file exists
        for e, md, pd, lu, pu in todo:
            p = self._path(e.kind, e.digest)
            try:
                if md:
                    self._io.utime(p, lu)
                if pd:
                    if pu > now:
                        raw = _PIN.pack(b"TIERPIN1", pu, e.pin_class)
                        self._io.write_small(p + ".pin", raw + struct.pack("<I", zlib.crc32(raw) & 0xFFFFFFFF))
                    else:
                        try:
                            self._io.unlink(p + ".pin")
                        except FileNotFoundError:
                            pass
            except Exception:  # noqa: BLE001 (best effort: mtime / sidecar are recovery hints)
                self._inc("ssd_write_err")

    def _drain_due(self, now, force=False):
        """submit write-behind jobs that are due (bounded in flight)"""
        jobs = []
        with self._lock:
            if not self._ssd_on:
                return 0
            paused = now < self._ssd_off_until
            while self._heap and (force or self._heap[0][0] <= now):
                if paused:
                    self._inc("ssd_paused")
                    break
                if self._inflight >= max(1, self.cfg.max_inflight_writes):
                    break
                due, _s, key, ep = heapq.heappop(self._heap)
                e = self._index.get(key)
                if e is None or e.dead or ep != self._epoch or e.ssd != _SSD_QUEUED or e.host_slot < 0:
                    continue
                e.ssd = _SSD_WRITING
                e.refs += 1  # pins the host slot for the duration of the write
                self._inflight += 1
                jobs.append((e, ep))
        for e, ep in jobs:
            try:
                self._wpool.submit(self._write_task, e, ep)
            except Exception:  # noqa: BLE001
                self._write_done(e, False, None, 0)
        return len(jobs)

    def _write_done(self, e, ok, tmp, nbytes, epoch=None, reserved=0, err=None):
        """finish a write job (also the failure path): publish by rename under the lock when still current, else remove the temp file"""
        with self._lock:
            self._ssd_reserved -= reserved
            e.refs -= 1
            if e.refs == 0 and e.zslot >= 0:
                self._arena(e.kind).free_slot(e.zslot)
                e.zslot = -1
            self._inflight -= 1
            now = self._now()
            if ok and not e.dead and epoch == self._epoch and e.ssd == _SSD_WRITING and e.host_slot >= -1:
                try:
                    final = self._path(e.kind, e.digest)
                    self._io.rename(tmp, final)
                    self._set_ssd(e, nbytes)
                    self._inc("ssd_write_ok")
                    self._inc("ssd_bytes_written", nbytes)
                    self._consec_ssd_err = 0
                    if self._pinned(e, now):
                        e.pin_dirty = True
                        self._dirty.add(e.key)
                    ok = True
                except Exception as ex:  # noqa: BLE001
                    ok, err = False, ex
                    e.ssd = _SSD_NONE
            else:
                if not e.dead and e.ssd == _SSD_WRITING:
                    e.ssd = _SSD_NONE
                if ok:
                    self._inc("ssd_write_cancelled")
                    self._pending_unlink.append(tmp)
            if not ok and err is not None:
                self._ssd_fault(err, now, e)
            self._idle.notify_all()
        self._flush_unlinks()

    def _ssd_fault(self, err, now, e):
        self._inc("ssd_write_err")
        code = getattr(err, "errno", None)
        self._consec_ssd_err += 1
        if code in (errno.ENOSPC, errno.EDQUOT):
            self._inc("ssd_full")
        self._ssd_off_until = now + self.cfg.ssd_retry_s
        if e is not None and not e.dead and e.wtries < 2 and e.host_slot >= 0:
            e.wtries += 1
            e.ssd = _SSD_QUEUED
            self._seq += 1
            heapq.heappush(self._heap, (self._ssd_off_until, self._seq, e.key, self._epoch))
        if self._consec_ssd_err <= 3 or self._consec_ssd_err % 100 == 0:
            log.warning("tier: SSD write failed (%r): SSD writes paused for %.0f s", err, self.cfg.ssd_retry_s)

    def _write_task(self, e, epoch):
        tmp, reserved, nbytes = None, 0, 0
        try:
            with self._lock:
                slot = e.host_slot
                if e.dead or slot < 0 or epoch != self._epoch:
                    raise _Skip()
                now = self._now()
                pad = _round_up(e.payload_len)
                nbytes = PAGE_BYTES + pad
                if not self._ssd_make_room(nbytes, now):
                    self._inc("ssd_write_skipped")
                    raise _Skip()
                self._ssd_reserved += nbytes
                reserved = nbytes
                last_use, created = e.last_use, e.created
                meta = e.meta()
            ar = self._arena(e.kind)
            free = self._io.free_bytes(self._ssd_root)
            if free < nbytes + int(self.cfg.ssd_min_free_gib * GiB):
                raise OSError(errno.ENOSPC, "below the free-space reserve")
            payload = ar.view(slot, pad)
            ck = (
                e.cksum
                if (e.cksum is not None and e.algo == self._algo)
                else checksum(self._algo, payload[: meta.payload_len])
            )
            hdr = pack_header(
                meta.kind,
                meta.digest,
                meta.parent,
                meta.idx,
                meta.tip,
                meta.b_zone,
                meta.payload_len,
                ck,
                self._algo,
                created,
                self.cfg.fingerprint,
                ar.slot_bytes,
            )
            d = os.path.dirname(self._path(e.kind, e.digest))
            self._io.makedirs(d)
            tmp = f"{self._path(e.kind, e.digest)}.{epoch}.{threading.get_ident()}.tmp"
            self._io.write_file(tmp, hdr, payload)
            self._io.utime(tmp, last_use)
            with self._lock:
                e.cksum, e.algo = ck, self._algo
            self._write_done(e, True, tmp, nbytes, epoch, reserved)
        except _Skip:
            self._write_done(e, False, None, 0, epoch, reserved)
        except Exception as ex:  # noqa: BLE001
            if tmp:
                with self._lock:
                    self._pending_unlink.append(tmp)
            self._write_done(e, False, tmp, 0, epoch, reserved, err=ex)

    @_safe(dict)
    def tick(self, now=None):
        """one maintenance pass: TTL sweep, due write-behind jobs, mtime / pin sidecar updates. Called by the maintenance thread every ``tick_s`` (and directly by tests with a fake clock)."""
        now = self._now() if now is None else now
        self._mem_guard()
        with self._lock:
            before = dict(self._cnt)
            if now - self._last_expire >= self.cfg.expire_every_s:
                self._last_expire = now
                self._expire(now)
        n = self._drain_due(now)
        self._flush_touch_pin(now)
        return dict(
            submitted=n,
            host_expired=self._cnt["host_ttl_expire"] - before["host_ttl_expire"],
            ssd_expired=self._cnt["ssd_ttl_expire"] - before["ssd_ttl_expire"],
        )

    @_safe(False)
    def flush_ssd(self, timeout=30.0):
        """write every host entry that has no SSD copy yet, ignoring ``ssd_delay_s`` (graceful shutdown / tests); waits for the writes. -> True when nothing is left pending"""
        end = self._mono() + timeout
        if not self._ssd_on:
            return False
        with self._lock:
            for lru in (self._hlru_k, self._hlru_h):
                for e in lru.values():
                    if e.ssd == _SSD_NONE and e.host_slot >= 0:
                        e.ssd = _SSD_QUEUED
                        self._seq += 1
                        heapq.heappush(self._heap, (0.0, self._seq, e.key, self._epoch))
        while self._mono() < end:
            self._drain_due(self._now(), force=True)
            self.drain(max(0.01, min(1.0, end - self._mono())))
            with self._lock:
                left = any(
                    self._index.get(x[2]) is not None and self._index[x[2]].ssd == _SSD_QUEUED for x in self._heap
                )
                if not left and self._inflight == 0:
                    return True
                if self._ssd_off_until > self._now():
                    return False  # paused after a write fault
        return False

    @_safe(True)
    def drain(self, timeout=10.0):
        """wait until no write job is in flight"""
        end = self._mono() + timeout
        with self._idle:
            while self._inflight > 0:
                left = end - self._mono()
                if left <= 0:
                    return False
                self._idle.wait(min(left, 0.05))
        return True

    # ---- wipe ---------------------------------------------------------------------------------------------------------------------------------------------------
    @_safe(0, always=True)
    def wipe(self, foreign=False):
        """``reset_prefix_cache``: drop every entry of every tier NOW (the index is empty when this returns, under the lock), invalidate in-flight reads and writes (epoch), unlink the files.
        Leases held by readers stay readable but turn ``valid=False``. -> entries dropped"""
        with self._lock:
            n = len(self._index)
            self._epoch += 1
            for e in list(self._index.values()):
                e.dead = True
                if e.host_slot >= 0:
                    self._clear_host(e)
                if e.pslot >= 0 and e.promo is None:
                    self._arena(e.kind).free_slot(e.pslot)
                e.ssd = _SSD_NONE
            self._index.clear()
            self._hlru_k.clear()
            self._hlru_h.clear()
            self._slru.clear()
            self._pins.clear()
            self._heap.clear()
            self._ssd_bytes = 0
            files = []
            if self._ssd_root:
                try:
                    files = self._io.walk(self._ssd_root)
                    if foreign:
                        for d in self._io.listdir(self.cfg.ssd_path):
                            p = os.path.join(self.cfg.ssd_path, d)
                            if re.fullmatch(r"[0-9a-f]{16}", d) and p != self._ssd_root and os.path.isdir(p):
                                files += self._io.walk(p)
                except Exception as ex:  # noqa: BLE001
                    self._internal_error("wipe_walk", ex)
            self._pending_unlink.extend(files)
            self._inc("wipe")
        return n

    # ---- boot scan ------------------------------------------------------------------------------------------------------------------------------------------
    @_safe(0)
    def scan(self, background=False):
        """rebuild the index from the SSD directory: read every header (not the payloads), drop temp files, corrupt / torn files, other format versions, other model fingerprints (kept unless older than
        ``foreign_max_age_h``), expired entries and entries whose parent block is gone; restore last_use from mtime and pins from the ``.pin`` sidecars. -> entries loaded (0 when backgrounded)
        """
        if not self._ssd_on:
            self._scan_done.set()
            return 0
        if background:
            t = threading.Thread(target=lambda: self.scan(False), name="tier-scan", daemon=True)
            self._threads.append(t)
            t.start()
            return 0
        try:
            return self._scan()
        finally:
            self._scan_done.set()

    def _scan(self):
        cfg, io = self.cfg, self._io
        now = self._now()
        want_fp = _fp_bytes(cfg.fingerprint).hex()
        # foreign fingerprints: remove only what is older than foreign_max_age_h
        try:
            for d in io.listdir(cfg.ssd_path):
                p = os.path.join(cfg.ssd_path, d)
                if p != self._ssd_root and re.fullmatch(r"[0-9a-f]{16}", d) and os.path.isdir(p):
                    for f in io.walk(p):
                        try:
                            if now - io.stat(f)[1] > cfg.foreign_max_age_h * 3600:
                                io.unlink(f)
                                self._inc("scan_dropped_foreign")
                        except Exception:  # noqa: BLE001
                            pass
        except Exception as ex:  # noqa: BLE001
            self._internal_error("scan_foreign", ex)
        found, pins = {}, {}
        for p in io.walk(self._ssd_root):
            base = os.path.basename(p)
            try:
                if base.endswith(".tmp"):
                    io.unlink(p)
                    self._inc("scan_tmp_removed")
                    continue
                if base.endswith(".pin"):
                    pins[p[:-4]] = p
                    continue
                stem, ext = os.path.splitext(base)
                kind = _EXT_KIND.get(ext)
                if kind is None:
                    continue
                size, mtime = io.stat(p)
                try:
                    h = parse_header(io.read_header(p))
                except _Corrupt as c:
                    self._inc("scan_dropped_version" if c.args[0] == "version" else "scan_dropped_corrupt")
                    io.unlink(p)
                    continue
                if h["fp"] != want_fp:
                    self._inc("scan_dropped_foreign")
                    io.unlink(p)
                    continue
                if (
                    h["kind"] != kind
                    or h["key"] != stem
                    or size != PAGE_BYTES + _round_up(h["payload_len"])
                    or h["payload_len"] > (cfg.block_payload_bytes if kind == KIND_BLOCK else cfg.halo_payload_bytes)
                ):
                    self._inc("scan_dropped_corrupt")
                    io.unlink(p)
                    continue
                if h["algo"] not in available_algos():
                    self._inc("scan_dropped_version")
                    io.unlink(p)
                    continue
                lu = min(mtime, now)
                base_t = lu if cfg.ttl_refresh_on_hit else min(h["created"], now)
                if now > base_t + cfg.ssd_ttl_s:
                    pf = pins.get(p)
                    if pf is None:
                        self._inc("scan_dropped_expired")
                        io.unlink(p)
                        continue
                found[(kind, stem)] = (h, size, lu, base_t, p)
            except Exception as ex:  # noqa: BLE001
                self._inc("scan_dropped_corrupt")
                log.warning("tier: scan skipped %s: %r", p, ex)
        with self._lock:
            blocks = sorted((v for k, v in found.items() if k[0] == KIND_BLOCK), key=lambda v: v[0]["idx"])
            for h, size, lu, bt, p in blocks:
                par = h["parent"]
                if h["idx"] > 0 and (KIND_BLOCK, par) not in self._index:
                    self._inc("scan_dropped_orphan")
                    self._pending_unlink.append(p)
                    continue
                self._scan_add(h, size, lu, bt, KIND_BLOCK)
            for k, (h, size, lu, bt, p) in found.items():
                if k[0] == KIND_BLOCK:
                    continue
                if (KIND_BLOCK, k[1]) not in self._index:
                    self._inc("scan_dropped_orphan")
                    self._pending_unlink.append(p)
                    continue
                self._scan_add(h, size, lu, bt, k[0])
            for e in self._index.values():
                if e.kind == KIND_BLOCK and e.parent is None:
                    e.orphan = False
            for base, pp in pins.items():
                try:
                    raw = io.read_small(pp)
                    magic, until, cls = _PIN.unpack(raw[: _PIN.size])
                    (crc,) = struct.unpack("<I", raw[_PIN.size : _PIN.size + 4])
                    if magic != b"TIERPIN1" or zlib.crc32(raw[: _PIN.size]) & 0xFFFFFFFF != crc:
                        raise ValueError("pin")
                except Exception:  # noqa: BLE001
                    self._pending_unlink.append(pp)
                    continue
                stem, ext = os.path.splitext(os.path.basename(base))
                e = self._index.get((_EXT_KIND.get(ext), stem))
                if e is not None and until > now:
                    e.pin_until, e.pin_class = until, int(cls)
                    if e.kind == KIND_BLOCK and self._pin_count(now) < self._pin_cap:
                        self._pins.add(e.key)
                    elif e.kind == KIND_BLOCK:
                        e.pin_until, e.pin_class = (
                            0.0,
                            0,
                        )  # over the cap after a restart: the pin is dropped, the entry stays
                elif e is None or until <= now:
                    self._pending_unlink.append(pp)
            n = len(self._index)
            if self._ssd_bytes > self._ssd_budget:
                self._ssd_make_room(0, now)
            self._inc("scan_loaded", n)
        self._flush_unlinks()
        return n

    def _scan_add(self, h, size, lu, bt, kind):
        e = _Entry(
            kind,
            h["key"],
            h["parent"] if kind == KIND_BLOCK else None,
            h["idx"],
            h["tip"],
            h["b_zone"],
            h["payload_len"],
            lu,
        )
        e.created, e.ttl_base, e.last_use, e.last_hit = h["created"], bt, lu, lu
        e.cksum, e.algo = h["cksum"], h["algo"]
        self._index[e.key] = e
        if kind == KIND_BLOCK:
            self._link_block(e)
        self._set_ssd(e, size)

    # ---- warm start / rebuild ---------------------------------------------------------------------------------------------------------------------------------------
    @_safe(None)
    def ready(self):
        """the index is usable (boot scan finished). The server may serve before the warm fill is done."""
        return self._scan_done.is_set()

    def wait_ready(self, timeout=None):
        return self._scan_done.wait(timeout)

    @_safe(None)
    def warm_start(self, mode="lazy", max_bytes=None, rate_bytes_s=None, background=True):
        """Rebuild host DRAM from the SSD index after a restart. Modes: ``lazy`` (index only, nothing is read; entries are promoted on first use), ``pins_only`` (promote the pinned chains),
        ``eager_host`` (promote up to ``max_bytes`` of host slots: pinned chains first, then hottest first by last-hit time; parents before children). Waits for the boot scan, then fills on its own
        thread (``background=True``) at most ``rate_bytes_s`` (default cfg.fill_rate_bytes_s), never evicts live entries to make room, and yields while a restore is running (``acquire`` /
        ``restore`` / ``iter_warm_chains`` in flight, plus ``fill_yield_s`` after). The server may serve as soon as ``handle.ready`` (index usable); ``handle.done`` when the fill ended.
        -> WarmHandle (``progress()``, ``wait()``, ``cancel()``)"""
        h = WarmHandle(mode, max_bytes)
        self._fill = h
        rate = self.cfg.fill_rate_bytes_s if rate_bytes_s is None else rate_bytes_s

        def run():
            try:
                while not self._scan_done.wait(0.05):
                    if h._cancel.is_set() or self._closed:
                        h.state = "cancelled"
                        return
                h.ready.set()
                if mode == "lazy":
                    h.state = "done"
                elif mode in ("pins_only", "eager_host"):
                    self._fill_run(h, mode, max_bytes, rate)
                else:
                    h.state = "bad_mode"
            except Exception as ex:  # noqa: BLE001
                self._internal_error("warm_fill", ex)
                h.state = "error"
            finally:
                h.done.set()

        if background:
            t = threading.Thread(target=run, name="tier-warm", daemon=True)
            self._threads.append(t)
            t.start()
        else:
            run()
        return h

    def _warm_order(self, mode, now):
        with self._lock:
            blocks = [
                e
                for e in self._index.values()
                if e.kind == KIND_BLOCK and e.ssd == _SSD_READY and e.host_slot < 0 and self._alive(e, now)
            ]
            if mode == "pins_only":
                blocks = [e for e in blocks if self._pinned(e, now)]
            blocks.sort(
                key=lambda e: (
                    0 if self._pinned(e, now) else 1,
                    -e.pin_class if self._pinned(e, now) else 0,
                    -e.last_hit,
                    e.idx,
                )
            )
            out = []
            for b in blocks:
                out.append(b)
                for hk in (KIND_HALO_A, KIND_HALO_B):
                    h = self._index.get((hk, b.digest))
                    if h is not None and h.ssd == _SSD_READY and h.host_slot < 0 and self._alive(h, now):
                        out.append(h)
            return out

    def _fill_run(self, h, mode, max_bytes, rate):
        order = self._warm_order(mode, self._now())
        h.entries_total = len(order)
        h.bytes_total = (
            sum(_round_up(e.payload_len) for e in order)
            if max_bytes is None
            else min(max_bytes, sum(_round_up(e.payload_len) for e in order))
        )
        t0 = self._mono()
        for e in order:
            if h._cancel.is_set() or self._closed or self._disabled:
                h.state = "cancelled"
                return
            sz = self._arena(e.kind).slot_bytes
            if max_bytes is not None and h.bytes_done + sz > max_bytes:
                h.state = "max_bytes"
                return
            while (
                self._live > 0 or self._mono() - self._last_live_end < self.cfg.fill_yield_s
            ):  # yield to live restores
                if h._cancel.is_set() or self._closed:
                    h.state = "cancelled"
                    return
                self._sleep(0.005)
            with self._lock:
                now = self._now()
                if e.dead or e.host_slot >= 0 or e.ssd != _SSD_READY or e.promo is not None or not self._alive(e, now):
                    h.skipped += 1
                    self._inc("warm_skipped")
                    continue
                slot = self._alloc_slot(e.kind, False, now)
                if slot < 0:
                    h.state = "arena_full"
                    return
                fut = Future()
                e.promo, e.pslot = fut, slot
                epoch = self._epoch
            self._run_promotion(e, slot, epoch, fut, "warm")
            if fut.result():
                h.bytes_done += sz
                h.entries_done += 1
                self._inc("warm_promoted")
            else:
                h.skipped += 1
            if rate and rate > 0:  # bounded rate
                due = t0 + h.bytes_done / rate
                wait = due - self._mono()
                if wait > 0:
                    self._sleep(wait)
        h.state = "done"

    def iter_warm_chains(self, which="pinned", max_bytes=None):
        """chains the model can pre-warm the device with (callback-driven rebuild: the model feeds each chain to its own ``tier_restore``). ``which``: ``'pinned'`` (chains ending at a pinned tip,
        pin class then last hit first) or ``'hot'`` (chains ending at a host-resident leaf, hottest first). Each item is a WarmChain whose blocks (``digests[skip:]``) and the halo records of those blocks
        are leased (SSD entries promoted on the way); the previous item is released when the next is requested, and when the generator is closed. Chains with a missing ancestor are skipped.
        Generator: it never raises, an internal error ends the iteration."""
        if self._disabled:
            return
        try:
            yield from self._iter_warm(which, max_bytes)
        except Exception as ex:  # noqa: BLE001
            self._internal_error("iter_warm_chains", ex)

    def _iter_warm(self, which, max_bytes):
        with self._lock:
            now = self._now()
            tips = []
            for e in self._index.values():
                if e.kind != KIND_BLOCK or not self._alive(e, now):
                    continue
                pinned = self._pinned(e, now)
                if which == "pinned":
                    if not pinned or any(
                        self._pinned(c, now)
                        for c in (self._index.get((KIND_BLOCK, d)) for d in e.children)
                        if c is not None
                    ):
                        continue
                    tips.append((-e.pin_class, -e.last_hit, e))
                else:
                    if e.host_slot < 0 or e.hchild > 0:
                        continue
                    tips.append((0, -e.last_hit, e))
            tips.sort(key=lambda t: (t[0], t[1]))
            order = [t[2] for t in tips]
        seen, used, cur = set(), 0, None
        try:
            for tip in order:
                if cur is not None:
                    cur.release()
                    cur = None
                with self._lock:
                    chain, c, broken = [], tip, False
                    while c is not None:
                        chain.append(c.digest)
                        if c.parent and (KIND_BLOCK, c.parent) not in self._index:
                            broken = True
                            break
                        c = self._pentry(c)
                    if (
                        broken
                        or self._index.get((KIND_BLOCK, chain[-1])) is None
                        or self._index[(KIND_BLOCK, chain[-1])].idx != 0
                    ):
                        self._inc("warm_chain_broken")
                        continue
                    chain.reverse()
                    now = self._now()
                    pinned = self._pinned(tip, now)
                    skip = 0
                    while skip < len(chain) and chain[skip] in seen:
                        skip += 1
                    if skip == len(chain):
                        continue
                    keys, per = [], []
                    for d in chain[skip:]:
                        keys.append((KIND_BLOCK, d))
                        for hk in (KIND_HALO_A, KIND_HALO_B):
                            if (hk, d) in self._index:
                                keys.append((hk, d))
                    size = sum(self._arena(k[0]).slot_bytes for k in keys)
                if max_bytes is not None and used + size > max_bytes:
                    continue
                ls = self.acquire(keys)
                if len(ls) < len(keys):
                    for x in ls:
                        x.release()
                    continue
                blocks = [x for x in ls if x.key[0] == KIND_BLOCK]
                halos = {}
                for x in ls:
                    if x.key[0] != KIND_BLOCK:
                        halos.setdefault(x.key[1], {})[x.key[0]] = x
                cur = WarmChain(tuple(chain), skip, blocks, halos, pinned)
                used += size
                seen.update(chain)
                yield cur
        finally:
            if cur is not None:
                cur.release()

    # ---- lifecycle ----------------------------------------------------------------------------------------------------------------------------------------------
    @_safe(None)
    def start(self):
        """start the maintenance thread (tick every ``tick_s``) and, when an SSD tier is configured, the boot scan in the background. A maintenance thread that keeps failing disables the tier."""
        if self._maint is not None:
            return
        if self._ssd_on and not self._scan_done.is_set() and not any(t.name == "tier-scan" for t in self._threads):
            self.scan(background=True)

        def loop():
            fails = 0
            while not self._stop.wait(self.cfg.tick_s):
                try:
                    self.tick()
                    if self._cnt["internal_errors"] > 0 and fails == 0:
                        pass
                    fails = 0
                except BaseException as ex:  # noqa: BLE001
                    fails += 1
                    self._inc("internal_errors")
                    log.error("tier: maintenance tick failed (%d): %r", fails, ex)
                    if fails >= 3:
                        self._disable("maintenance thread failed repeatedly")
                        return

        self._maint = threading.Thread(target=loop, name="tier-maint", daemon=True)
        self._maint.start()

    @_safe(None, always=True)
    def close(self, flush=False, timeout=30.0):
        """stop threads; ``flush``: first write the unwritten entries to SSD. The arenas are unmapped when no lease is alive."""
        if flush:
            self.flush_ssd(timeout)
        self._closed = True
        self._stop.set()
        if self._fill is not None:
            self._fill.cancel()
        for t in [self._maint] + self._threads:
            if t is not None and t is not threading.current_thread():
                t.join(2.0)
        self.drain(timeout)
        for p in (self._wpool, self._rpool):
            if p is not None:
                p.shutdown(wait=True)
        self._flush_unlinks()
        for a in (self._bk, self._ha):
            if a is not None:
                a.close()

    # ---- stats -------------------------------------------------------------------------------------------------------------------------------------------------
    @_safe(dict, always=True)
    def stats(self):
        with self._cnt_lock:
            s = dict(self._cnt)
        with self._lock:
            now = self._now()
            s.update(
                disabled=self._disabled,
                read_only=self._ro,
                epoch=self._epoch,
                entries=len(self._index),
                host_blocks=len(self._hlru_k),
                host_halos=len(self._hlru_h),
                host_block_slots=self._bk.n_slots,
                host_halo_slots=self._ha.n_slots,
                arena_bytes=self._bk.used_bytes + self._ha.used_bytes,
                arena_capacity=self._bk.total_bytes + self._ha.total_bytes,
                ssd_entries=len(self._slru),
                ssd_bytes=self._ssd_bytes,
                ssd_budget=self._ssd_budget,
                ssd_on=self._ssd_on and now >= self._ssd_off_until,
                pinned_blocks=self._pin_count(now),
                pin_cap=self._pin_cap,
                inflight_writes=self._inflight,
                queued_writes=len(self._heap),
                warnings=list(self.warnings),
            )
        return s

    def stats_line(self):
        s = self.stats()
        if not s:
            return "tier: off"
        return (
            f"tier: host {s['arena_bytes'] / GiB:.2f}/{s['arena_capacity'] / GiB:.2f} GiB blocks={s['host_blocks']} halos={s['host_halos']} ssd {s['ssd_bytes'] / GiB:.2f} GiB "
            f"hits host={s['hit_host']} ssd={s['hit_ssd']} miss={s['miss']} shortfall={s['retention_shortfall']} pins={s['pinned_blocks']} wr={s['ssd_write_ok']}/{s['ssd_write_err']} "
            f"corrupt={s['ssd_corrupt']} errs={s['internal_errors']}"
        )


class _Skip(Exception):
    pass


def make_tier(cfg=None, **kw):
    """-> a started-less TierStore, or None when the tier is off (default) or cannot be built (never raises). Callers write ``if tier:``"""
    try:
        cfg = TierConfig() if cfg is None else cfg
        if not cfg.enabled:
            return None
        t = TierStore(cfg, **kw)
        return None if t.disabled else t
    except Exception as ex:  # noqa: BLE001
        log.exception("tier: could not build the tier store (off): %r", ex)
        return None
