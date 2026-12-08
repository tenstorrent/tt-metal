# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``kv_disk``: the disk tier behind the host tier (``park.py``). Host threads copy host frames to disk frames in one
file (a SPILL) and back (a LOAD); no chip and no device call takes part, so the serving loop only starts jobs and
polls for their end. No ttnn import: the host tests reach it without a device.

    disk = DiskFrames(host, "/mnt/data/zni/hy4/kv_disk", frames=2000, stamp=kv_stamp(model, kinds, coords, part))
    t = disk.start("spill", [(host frame, disk frame), ...])            # returns at once
    t = disk.start("load", [(disk frame, host frame), ...])
    disk.poll()                                                         # [(ticket, None or error text)]

The directory:

    LOCK          flock(LOCK_EX | LOCK_NB) held for the object's life; never removed; holds "pid start-time"
    stamp.json    what wrote the file (the model, the frame layout, the code), written first
    frames.bin    disk frame d, chip c: PART bytes at offset d * FRAME_SLOT + c * PART_SLOT

``PART`` is one chip's bytes of a host frame (``HostFrames.frame_bytes``, the host frame's own layout); ``PART_SLOT``
rounds it up to 4096, ``FRAME_SLOT`` is the chips' slots of one frame (chip c: the index in ``host.coords``). The
file is sparse (``ftruncate``): only written frames take blocks. Reads and writes go straight between the file and
the pinned host frames (``host.view``), one task per (frame, chip), with O_DIRECT where the file system and the
alignment allow it (``mode``): the page cache would compete with the huge pages for the host's memory.

Rule R1: a job's first error is its result and its tasks that have not started are skipped (the same for ``abort``
and ``close``); a ticket is reported by ``poll`` only when no task of its job is running, so when the caller gives
the job's frames to someone else no host thread is in them. No exception leaves a worker thread.

Integrity: a spill keeps the crc32 of each part; when the job ends without error the checksums and a valid bit per
disk frame are stored in one step (the bits of a job's frames are cleared when it starts). A load checks every part
("crc mismatch: disk frame d, chip c") and a load of a frame without its bit is refused at ``start``. In version 1
no file is ever read by a process that did not write it: opening a directory removes an old ``frames.bin`` unread;
the stamp is what a later warm restart would compare.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from models.experimental.hy4_preview.fused.kv_store import frames as fr

ALIGN = 4096  # a part's slot in the file
DIRECT_ALIGN = 512  # what O_DIRECT needs of a buffer, an offset and a length (the volume's logical sector)
FORMAT, VERSION = "hy4-kv-disk", 1


def _aligned(nbytes: int, align: int = ALIGN) -> np.ndarray:
    raw = np.zeros(nbytes + align, dtype=np.uint8)
    skip = -raw.ctypes.data % align
    return raw[skip : skip + nbytes]


class MemHost:
    """HostFrames without a device: numpy arrays in place of pinned regions (tests and the mock)."""

    def __init__(self, frame_bytes: int, regions: int = 1, coords=((0, 0),), region_bytes: int = 1 << 20):
        self.frame_bytes, self.region_bytes = int(frame_bytes), int(region_bytes)
        self.coords = [tuple(c) for c in coords]
        self.per_region = self.region_bytes // self.frame_bytes
        assert self.per_region >= 1, (region_bytes, frame_bytes)
        self.count = regions
        self.frames = regions * self.per_region
        self.regions = {c: [_aligned(self.region_bytes) for _ in range(regions)] for c in self.coords}

    def view(self, coord, frame: int) -> np.ndarray:
        r, i = divmod(frame, self.per_region)
        return self.regions[tuple(coord)][r][i * self.frame_bytes : (i + 1) * self.frame_bytes]

    def release(self) -> None:
        self.regions = {}


class _NoDisk:
    """The mock's disk tier (no pinned host memory to read), touching nothing. ``delay`` 0: every job ends at once
    (in ``start``). ``delay`` N: a job ends on the N-th ``poll`` after its start, so that a request can abort it
    while it runs; an aborted job ends on the next ``poll`` with error "aborted", as DiskFrames ends it."""

    mode = "mock"

    def __init__(self, frames: int, delay: int = 0):
        self.frames, self.found, self.delay = int(frames), {}, int(delay)
        self._tickets, self._done, self._notify = 0, [], None
        self._jobs = {}  # ticket -> [polls left, error]
        self._aborted = 0

    def _end(self, ticket: int, error) -> None:
        self._done.append((ticket, error))
        if self._notify is not None:
            self._notify()

    def start(self, kind: str, pairs) -> int:
        assert kind in ("spill", "load") and pairs, (kind, pairs)
        self._tickets += 1
        if self.delay <= 0:
            self._end(self._tickets, None)
        else:
            self._jobs[self._tickets] = [self.delay, None]
        return self._tickets

    def poll(self) -> list:
        for ticket, job in list(self._jobs.items()):
            job[0] -= 1
            if job[0] <= 0 or job[1] is not None:
                del self._jobs[ticket]
                self._end(ticket, job[1])
        out, self._done = self._done, []
        return out

    def abort(self, ticket: int) -> None:
        """A running job ends on the next poll with error "aborted"; one that has ended keeps its result."""
        job = self._jobs.get(ticket)
        if job is not None and job[1] is None:
            job[1] = "aborted"
            self._aborted += 1

    def notify(self, fn) -> None:
        self._notify = fn

    def idle(self) -> bool:
        return not self._jobs

    def stats(self) -> dict:
        return dict(jobs=self._tickets, running=len(self._jobs), aborted=self._aborted, mode=self.mode)

    def close(self, keep: bool = False) -> None:
        pass


def kv_stamp(model: dict, kinds, coords, part_bytes: int, code: dict | None = None) -> dict:
    """What a disk file is for: ``model`` (checkpoint id, layers, draft steps, the RoPE pairing, the latent scale),
    the frame layout of ``kinds`` (``frames.Kind``, in the host frame's order) over the chips ``coords``, and the
    code (git revisions, for information). ``digest`` covers format, version, model and layout."""
    coords = [list(map(int, c)) for c in coords]
    part_slot = -(-int(part_bytes) // ALIGN) * ALIGN
    layout = {
        "frame_tokens": fr.FRAME_TOKENS,
        "banks": fr.BANKS,
        "mesh": [max(c[0] for c in coords) + 1, max(c[1] for c in coords) + 1],
        "coords": coords,
        "kinds": [
            {
                "name": k.name,
                "layers": k.layers,
                "width": k.width,
                "shard_bytes": k.shard_bytes,
                "row_stride": k.row_stride,
            }
            for k in kinds
        ],
        "part_bytes": int(part_bytes),
        "part_slot": part_slot,
        "frame_slot": part_slot * len(coords),
    }
    stamp = {"format": FORMAT, "version": VERSION, "model": dict(model), "layout": layout, "code": dict(code or {})}
    stamp["digest"] = _digest(stamp)
    return stamp


def _digest(stamp: dict) -> str:
    keep = {k: stamp[k] for k in ("format", "version", "model", "layout")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _start_time() -> str:
    try:
        with open("/proc/self/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[19]  # (field 22: start time in clock ticks after boot)
    except (OSError, IndexError):
        return f"{time.time():.0f}"


def precheck(directory, frames: int, frame_slot: int) -> dict:
    """Before the build (a wrong launch fails in seconds, not after it): the directory exists or is made, a file can
    be written in it, its LOCK is free, and the file system has room for ``frames`` frames of ``frame_slot`` bytes
    (counting the blocks of a ``frames.bin`` a killed server left, which DiskFrames removes; HY4_DISK_OVERCOMMIT=1
    skips the room). Raises RuntimeError naming the cause. Returns {directory, bytes_needed, bytes_free, left}:
    ``left`` describes such a file ({path, bytes, blocks_bytes, digest}) or is None. Nothing is removed here."""
    where = os.path.abspath(str(directory))
    try:
        os.makedirs(where, exist_ok=True)
    except OSError as e:
        raise RuntimeError(f"disk tier in {where}: the directory cannot be made: {e}") from e
    probe = os.path.join(where, f".precheck-{os.getpid()}")
    try:
        fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.close(fd)
        os.unlink(probe)
    except OSError as e:
        raise RuntimeError(f"disk tier in {where}: the directory is not writable: {e}") from e
    fd = os.open(os.path.join(where, "LOCK"), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
                raise
            holder = os.pread(fd, 200, 0).decode(errors="replace").strip()
            raise RuntimeError(f"disk tier in {where}: the directory is in use (LOCK held by pid {holder})") from e
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
    left = None
    path = os.path.join(where, "frames.bin")
    if os.path.exists(path):
        st = os.stat(path)
        try:
            with open(os.path.join(where, "stamp.json")) as f:
                digest = json.load(f).get("digest")
        except (OSError, ValueError):
            digest = None
        left = {"path": path, "bytes": st.st_size, "blocks_bytes": st.st_blocks * 512, "digest": digest}
    need = int(frames) * int(frame_slot)
    vfs = os.statvfs(where)
    free = vfs.f_bavail * vfs.f_frsize + (left["blocks_bytes"] if left else 0)
    if free < need and os.environ.get("HY4_DISK_OVERCOMMIT", "") != "1":
        raise RuntimeError(
            f"disk tier in {where}: {frames} frames need {need / 1e9:.1f} GB, the file system has {free / 1e9:.1f} GB "
            f"free (no space; HY4_DISK_OVERCOMMIT=1 to start anyway)"
        )
    return {"directory": where, "bytes_needed": need, "bytes_free": free, "left": left}


def _open_direct(path: str) -> int:
    return os.open(path, os.O_RDWR | os.O_DIRECT)


class _Job:
    __slots__ = ("ticket", "kind", "pairs", "left", "running", "error", "skip", "crcs", "nbytes", "seconds")

    def __init__(self, ticket, kind, pairs, tasks):
        self.ticket, self.kind, self.pairs = ticket, kind, pairs
        self.left, self.running = tasks, 0
        self.error = None
        self.skip = False
        self.crcs = {}  # (disk frame, chip index) -> crc32 of the part a spill wrote
        self.nbytes, self.seconds = 0, 0.0


class DiskFrames:
    def __init__(self, host, directory, frames: int, stamp: dict, workers: int = 8, direct: bool = True):
        """``host``: HostFrames or MemHost (``frame_bytes``, ``coords``, ``frames``, ``view``). Refuses (RuntimeError)
        a directory whose lock is held, and a file system with less free space than the file's size (unless
        HY4_DISK_OVERCOMMIT=1). An old ``frames.bin`` is removed unread (``found`` says what it was)."""
        assert frames > 0 and workers > 0
        self.host = host
        self.frames = int(frames)
        self.chips = len(host.coords)
        self.part_bytes = int(host.frame_bytes)
        self.part_slot = -(-self.part_bytes // ALIGN) * ALIGN
        self.frame_slot = self.part_slot * self.chips
        self.dir = os.path.abspath(str(directory))
        self.path = os.path.join(self.dir, "frames.bin")
        self.stamp_path = os.path.join(self.dir, "stamp.json")
        self._lock_fd = self._fd = None
        self._closed = False
        os.makedirs(self.dir, exist_ok=True)
        self._take_lock()
        try:
            self.found = self._clear_old(stamp)
            size = self.frames * self.frame_slot
            free = os.statvfs(self.dir)
            if free.f_bavail * free.f_frsize < size and os.environ.get("HY4_DISK_OVERCOMMIT", "") != "1":
                raise RuntimeError(
                    f"disk tier in {self.dir}: {self.frames} frames need {size / 1e9:.1f} GB, the file system has "
                    f"{free.f_bavail * free.f_frsize / 1e9:.1f} GB free (HY4_DISK_OVERCOMMIT=1 to start anyway)"
                )
            self.stamp = dict(stamp, pid=os.getpid(), created=time.time())
            self.stamp.setdefault("digest", _digest(stamp))
            tmp = self.stamp_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.stamp, f, indent=1, sort_keys=True)
            os.replace(tmp, self.stamp_path)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            os.ftruncate(fd, size)
            os.close(fd)
            self.mode = "buffered"
            if direct and self._direct_ok():
                try:
                    self._fd = _open_direct(self.path)
                    probe = _aligned(ALIGN)
                    os.pwrite(self._fd, probe, 0)  # (frame 0's first bytes: zeros, as the sparse file reads)
                    self.mode = "direct"
                except OSError:
                    if self._fd is not None:
                        os.close(self._fd)
                    self._fd = None
            if self._fd is None:
                self._fd = os.open(self.path, os.O_RDWR)
        except BaseException:
            self._drop_lock()
            raise
        self._lock = threading.Lock()
        self._crc = np.zeros((self.frames, self.chips), dtype=np.uint32)
        self._valid = np.zeros(self.frames, dtype=bool)
        self._jobs = {}  # ticket -> _Job not yet ended
        self._done = []  # (ticket, error) ended since the last poll
        self._tickets = 0
        self._notify = None
        self._stats = dict(bytes_written=0, bytes_read=0, write_s=0.0, read_s=0.0, jobs=0, errors=0, aborted=0)
        self._loads = ThreadPoolExecutor(workers, thread_name_prefix="kv-disk-load")
        self._spills = ThreadPoolExecutor(max(1, workers // 2), thread_name_prefix="kv-disk-spill")

    # ---- the directory -------------------------------------------------------------------------------------------
    def _take_lock(self) -> None:
        path = os.path.join(self.dir, "LOCK")
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            holder = os.pread(fd, 200, 0).decode(errors="replace").strip()
            os.close(fd)
            if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                raise RuntimeError(
                    f"disk tier in {self.dir}: the directory is in use (LOCK held by pid {holder})"
                ) from e
            raise
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{os.getpid()} {_start_time()}\n".encode(), 0)
        self._lock_fd = fd

    def _drop_lock(self) -> None:
        if self._lock_fd is not None:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            self._lock_fd = None

    def _clear_old(self, stamp: dict) -> dict:
        """A file left by a process that ended without close (a killed server): removed unread."""
        found = {}
        if os.path.exists(self.path):
            st = os.stat(self.path)
            found = {"path": self.path, "bytes": st.st_size, "blocks_bytes": st.st_blocks * 512}
            try:
                with open(self.stamp_path) as f:
                    old = json.load(f).get("digest")
            except (OSError, ValueError):
                old = None
            found.update(digest=old, same=old == stamp.get("digest", _digest(stamp)))
            os.unlink(self.path)
        return found

    def _direct_ok(self) -> bool:
        if self.part_bytes % DIRECT_ALIGN:
            return False
        for coord in self.host.coords[:1]:
            for frame in range(min(2, self.host.frames)):
                if self.host.view(coord, frame).ctypes.data % DIRECT_ALIGN:
                    return False
        return True

    # ---- jobs ----------------------------------------------------------------------------------------------------
    def start(self, kind: str, pairs) -> int:
        """kind "spill": (host frame, disk frame) pairs; "load": (disk frame, host frame) pairs. Returns a ticket at
        once. Raises (ValueError) on a pair that cannot be: a frame out of range, a frame twice, a load of a disk
        frame no finished spill of this object wrote."""
        assert kind in ("spill", "load"), kind
        if self._closed:
            raise RuntimeError("disk tier closed")
        pairs = [(int(a), int(b)) for a, b in pairs]
        if not pairs:
            raise ValueError("a disk job without frames")
        spill = kind == "spill"
        disk = [b if spill else a for a, b in pairs]
        hosts = [a if spill else b for a, b in pairs]
        if any(not 0 <= d < self.frames for d in disk) or any(not 0 <= h < self.host.frames for h in hosts):
            raise ValueError(
                f"disk {kind}: a frame out of range in {pairs} ({self.frames} disk, {self.host.frames} host)"
            )
        if len(set(disk)) != len(disk) or len(set(hosts)) != len(hosts):
            raise ValueError(f"disk {kind}: a frame twice in {pairs}")
        with self._lock:
            if not spill and not self._valid[disk].all():
                bad = [d for d in disk if not self._valid[d]]
                raise ValueError(f"disk load of frames {bad}: no finished spill wrote them")
            if spill:
                self._valid[disk] = False
            self._tickets += 1
            job = _Job(self._tickets, kind, pairs, len(pairs) * self.chips)
            self._jobs[job.ticket] = job
            self._stats["jobs"] += 1
        pool = self._spills if spill else self._loads
        for pair in pairs:
            for ci in range(self.chips):
                pool.submit(self._task, job, pair, ci)
        return job.ticket

    def _task(self, job: _Job, pair, ci: int) -> None:
        with self._lock:
            skip = job.skip
            if skip:
                ended = self._part_ended(job, None)
            else:
                job.running += 1
        if skip:
            if ended is not None:
                self._ended(ended)
            return
        error, crc, t0 = None, None, time.perf_counter()
        try:
            if job.kind == "spill":
                h, d = pair
                crc = self._write(self.host.view(self.host.coords[ci], h), d * self.frame_slot + ci * self.part_slot)
            else:
                d, h = pair
                view = self.host.view(self.host.coords[ci], h)
                self._read(view, d * self.frame_slot + ci * self.part_slot)
                if zlib.crc32(view) != int(self._crc[d, ci]):
                    error = f"crc mismatch: disk frame {d}, chip {ci}"
        except BaseException as e:  # (no exception leaves a worker: it is the job's result)
            error = f"{type(e).__name__}: {e}"
        with self._lock:
            job.running -= 1
            if error is None:
                job.seconds += time.perf_counter() - t0
                job.nbytes += self.part_bytes
                if crc is not None:
                    job.crcs[(pair[1], ci)] = crc
            ended = self._part_ended(job, error)
        if ended is not None:
            self._ended(ended)

    def _ended(self, job: _Job) -> None:
        fn = self._notify
        if fn is not None:
            try:
                fn()
            except Exception:  # (a wake-up of the caller's loop; it polls anyway)
                pass

    def _write(self, view: np.ndarray, offset: int) -> int:
        crc = zlib.crc32(view)
        done = 0
        while done < self.part_bytes:
            n = os.pwrite(self._fd, view[done:], offset + done)
            if n <= 0:
                raise OSError(errno.EIO, f"short write at {offset + done}")
            done += n
        if self.mode == "buffered":
            os.posix_fadvise(self._fd, offset, self.part_bytes, os.POSIX_FADV_DONTNEED)
        return crc

    def _read(self, view: np.ndarray, offset: int) -> None:
        done = 0
        while done < self.part_bytes:
            n = os.preadv(self._fd, [view[done:]], offset + done)
            if n <= 0:
                raise OSError(errno.EIO, f"short read at {offset + done}")
            done += n
        if self.mode == "buffered":
            os.posix_fadvise(self._fd, offset, self.part_bytes, os.POSIX_FADV_DONTNEED)

    def _part_ended(self, job: _Job, error):
        """Under the lock: one task of the job ran or was skipped. The job ends with its last task (R1). Returns
        the job when it ended (the caller calls the notifier outside the lock)."""
        if error is not None and job.error is None:
            job.error = error
            job.skip = True
        job.left -= 1
        if job.left:
            return None
        del self._jobs[job.ticket]
        if job.error is None and job.kind == "spill":
            for (d, ci), crc in job.crcs.items():
                self._crc[d, ci] = crc
            self._valid[[d for _, d in job.pairs]] = True
        key = "write" if job.kind == "spill" else "read"
        self._stats[f"bytes_{'written' if key == 'write' else 'read'}"] += job.nbytes
        self._stats[f"{key}_s"] += job.seconds
        if job.error == "aborted":
            self._stats["aborted"] += 1
        elif job.error is not None:
            self._stats["errors"] += 1
        self._done.append((job.ticket, job.error))
        return job

    def poll(self) -> list:
        """[(ticket, None or error text)] of the jobs that ended since the last call; never blocks."""
        with self._lock:
            out, self._done = self._done, []
        return out

    def abort(self, ticket: int) -> None:
        """The job's tasks that have not started are skipped; it ends (error "aborted") when its running ones have
        returned. A job that has ended keeps its result."""
        with self._lock:
            job = self._jobs.get(ticket)
            if job is not None and job.error is None:
                job.error = "aborted"
                job.skip = True

    def notify(self, fn) -> None:
        """fn() is called (from a worker thread) whenever a job ends."""
        self._notify = fn

    def idle(self) -> bool:
        """No job is open: no host thread is in a host view, and none will be."""
        with self._lock:
            return not self._jobs

    def stats(self) -> dict:
        with self._lock:
            return dict(self._stats, running=sum(j.running for j in self._jobs.values()), mode=self.mode)

    def close(self, keep: bool = False) -> None:
        """No new job; every task that has not started is skipped; both pools are joined (in a finally: this never
        returns or raises while a thread is in a host view); then, unless ``keep``, the file and the stamp are
        removed and the lock is dropped (``LOCK`` stays)."""
        if self._lock_fd is None:
            return
        self._closed = True
        try:
            with self._lock:
                for job in self._jobs.values():
                    if job.error is None:
                        job.error = "closed"
                    job.skip = True
        finally:
            self._spills.shutdown(wait=True)
            self._loads.shutdown(wait=True)
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if not keep:
            for path in (self.path, self.stamp_path):
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
        self._drop_lock()
