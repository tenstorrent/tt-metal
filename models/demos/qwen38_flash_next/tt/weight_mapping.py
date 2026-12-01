# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read Qwen3.8-Flash-Next (qwen4_exp) text weights from raw safetensors without holding the model in RAM.

The bf16 checkpoint is ~360 GB (routed experts ~242 GB, the layers.1 n-gram table ~102 GB), so the HF
model path (whole state dict in host RAM) is not an option:

- ``Qwen4ExpCheckpoint.layer(i)`` gives one decoder layer as a lazy mapping: a tensor is read from disk
  only when it is looked up, so a module whose device weights are already cached never reads them.
- ``Qwen4ExpCheckpoint.globals()`` gives the embedding, the final hyper-connection mixer and lm_head.
- ``Qwen4ExpCheckpoint.ngram_table()`` reads rows of the n-gram table through a memory map.

Shard files of a weight-less hub snapshot are downloaded on first use.

Key scheme matches ``load_qwen36_state_dict_fp8``: prefix stripped, embed_tokens -> tok_embeddings,
lm_head -> output, GDN ``linear_attn.*`` kept RAW for the TP loaders. Flash-Next-only tensors
(``*_hyper_connection.*``, ``hyper_connection_mixer.*``, ``ple.*``, ``self_attn.indexer.*``) keep their
names. Vision and MTP weights are not exposed.
"""

import json
import os
import re
import struct
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Dict

import numpy as np
import torch

NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")

# Hub revisions the model is validated on (RFP Appendix A.4). The hub's main has moved past it (only the chat
# template and tokenizer_config changed), and a download without a revision moves refs/main of a shared HF cache.
PINNED_HF_REVISIONS = {"Qwen/Qwen3.8-Flash-Next": "de4b8e4d43b917e7706784d8bb445c9af86a3540"}
HF_REVISION_ENV = "QWEN38_HF_REVISION"  # another revision of the hub id, e.g. to try a newer one


def hub_snapshot(repo_id, allow_patterns=None):
    """Local snapshot dir of a hub id at its pinned revision ($QWEN38_HF_REVISION, else PINNED_HF_REVISIONS; raises
    if neither gives one, never main), downloading the allowed files if needed; from the cache only with
    HF_HUB_OFFLINE=1 or CI."""
    from huggingface_hub import snapshot_download

    revision = os.getenv(HF_REVISION_ENV) or PINNED_HF_REVISIONS.get(repo_id)
    if revision is None:
        raise ValueError(
            f"{repo_id!r} has no pinned revision in PINNED_HF_REVISIONS and {HF_REVISION_ENV} is not set; "
            "add a pin before calling hub_snapshot."
        )
    offline = os.getenv("HF_HUB_OFFLINE") == "1" or os.getenv("CI") == "true"
    return snapshot_download(repo_id, revision=revision, local_files_only=offline, allow_patterns=allow_patterns)


def _hub_snapshot_ids(model_path: Path):
    """(repo_id, revision) for an HF-cache snapshot dir (.../models--Org--Name/snapshots/<sha>), else (None, None)."""
    if model_path.parent.name == "snapshots" and model_path.parent.parent.name.startswith("models--"):
        return model_path.parent.parent.name[len("models--") :].replace("--", "/"), model_path.name
    return None, None


def _short_key(key):
    for prefix in ("model.language_model.", "model."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    if key == "embed_tokens.weight":
        return "tok_embeddings.weight"
    if key == "lm_head.weight":
        return "output.weight"
    return key


class LazyStateDict(Mapping):
    """Read-only {short key: tensor} whose tensors are read from safetensors on lookup (not cached)."""

    def __init__(self, checkpoint, keys):
        self._ckpt = checkpoint
        self._keys = dict(keys)  # short key -> original checkpoint key

    def __getitem__(self, short_key):
        return self._ckpt.read(self._keys[short_key])

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)

    def sub(self, prefix):
        """Lazy view of the keys starting with prefix, with the prefix stripped (e.g. "layers.0.mlp.")."""
        return LazyStateDict(self._ckpt, {k[len(prefix) :]: v for k, v in self._keys.items() if k.startswith(prefix)})

    def materialize(self):
        """Plain dict with every tensor read."""
        return {k: self[k] for k in self}


class Qwen4ExpCheckpoint:
    """A Flash-Next safetensors checkpoint: local dir or weight-less HF-cache snapshot."""

    def __init__(self, model_path, repo_id=None):
        self.path = Path(model_path)
        with open(self.path / "model.safetensors.index.json") as f:
            weight_map = json.load(f)["weight_map"]
        derived_repo, self.revision = _hub_snapshot_ids(self.path)
        self.repo_id = repo_id or derived_repo
        self._file_of = {}  # original key -> shard file
        self._layers: Dict[int, Dict[str, str]] = {}  # layer -> {short key: original key}
        self._globals: Dict[str, str] = {}
        self._ngram: Dict[int, str] = {}  # n-gram shard index -> original key
        self._mtp: Dict[str, str] = {}  # MTP head: key without "mtp." -> original key
        for key, filename in weight_map.items():
            if key.startswith("mtp."):
                self._file_of[key] = filename
                self._mtp[key[len("mtp.") :]] = key
                continue
            if "visual" in key:
                continue
            self._file_of[key] = filename
            short = _short_key(key)
            m = NGRAM_SHARD_RE.search(short)
            if m:
                self._ngram[int(m.group(1))] = key
            elif short.startswith("layers."):
                self._layers.setdefault(int(short.split(".")[1]), {})[short] = key
            else:
                self._globals[short] = key

    @property
    def num_layers(self):
        return len(self._layers)

    @property
    def layer_indices(self):
        return sorted(self._layers)

    def local_file(self, filename):
        """Path of a shard file, downloading it first when the snapshot lacks it."""
        path = self.path / filename
        if path.is_file():
            return path
        assert self.repo_id is not None, f"{path} missing and no hub repo id to fetch it from"
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.repo_id, filename, revision=self.revision))

    def read(self, key):
        from safetensors import safe_open

        with safe_open(str(self.local_file(self._file_of[key])), framework="pt") as sf:
            return sf.get_tensor(key)

    def layer(self, idx):
        """Lazy state dict of decoder layer idx (keys ``layers.<idx>.*``), n-gram table excluded."""
        return LazyStateDict(self, self._layers[idx])

    def globals(self):
        """Lazy state dict of the non-layer weights: tok_embeddings, hyper_connection_mixer.*, output."""
        return LazyStateDict(self, self._globals)

    def mtp(self):
        """Lazy state dict of the MTP head (keys without "mtp.": fc_*, pre_fc_norm_*, layers.0.*,
        hyper_connection_mixer.*); empty for a checkpoint without one."""
        return LazyStateDict(self, self._mtp)

    def model_keys(self, n_layers=None):
        """Original keys of the text model: the globals and every layer below n_layers (all when None); no n-gram
        shards (see ngram_table), MTP or vision keys."""
        layers = self.layer_indices if n_layers is None else [i for i in self.layer_indices if i < n_layers]
        return list(self._globals.values()) + [k for i in layers for k in self._layers[i].values()]

    def mapped(self, key):
        """Tensor of an original key memory-mapped from its shard file, no copy: its pages are read on first touch
        and stay in the page cache (shared, evictable), so a whole-model CPU reference needs no host copy of the
        weights. Copy-on-write: writing to it changes only this process's pages, never the file."""
        torch_dtype, bits = _memmap(self.local_file(self._file_of[key]), key, writable=True)
        return torch.from_numpy(bits).view(torch_dtype)

    def ngram_table(self):
        """The PLE n-gram embedding table, read row-wise through a memory map."""
        assert self._ngram, "checkpoint has no n-gram table"
        files = [self.local_file(self._file_of[self._ngram[i]]) for i in range(len(self._ngram))]
        return NgramTable([(path, self._ngram[i]) for i, path in enumerate(files)])


class NgramTable:
    """Rows of the n-gram embedding table without loading it.

    HF concatenates ``ngram_embedding.shard_0..N-1`` along rows into one ``nn.Embedding``
    (conversion_mapping ``qwen4_exp_text``), so global row r is row r % rows_per_shard of shard
    r // rows_per_shard. Each shard is memory-mapped from its safetensors file; a lookup touches only
    the pages holding the requested rows (~16 rows x 320 B per token).
    """

    def __init__(self, shards):
        self._maps = [_memmap_bf16(path, key) for path, key in shards]
        self.rows_per_shard = self._maps[0].shape[0]
        self.dim = self._maps[0].shape[1]
        assert all(m.shape == self._maps[0].shape for m in self._maps), "n-gram shards differ in shape"
        self.num_rows = self.rows_per_shard * len(self._maps)
        self._byte_rows, self._shard_starts = _byte_rows(self._maps)

    def byte_ranges(self):
        """(file, byte offset, bytes) of every shard's rows in its safetensors file."""
        return tuple((m.filename, m.offset, m.nbytes) for m in self._maps)

    def preload(self, background=True):
        """Read every shard into the page cache (NgramPreload): a decode step's ~500 random rows then come from memory,
        not from disk (with a fresh page cache the lookup took ~110 ms per decode step of 32 users vs ~2 ms warm). Then
        maps them into this process (populate_page_tables), after the preload reports done.
        background: in a daemon thread, so that startup does not wait for it; NgramPreload.wait waits for it.
        -> the NgramPreload (done when it returns, unless background)."""
        return NgramPreload(self.byte_ranges(), after=self.populate_page_tables).start(background=background)

    def resident_fraction(self):
        """The share of the table's pages in the page cache now (mincore over the memory maps); None where mincore
        is not available. A preload that completed does not keep them there: the kernel may evict them."""
        return resident_fraction(self._maps)

    def rows(self, ids):
        """ids: int64 ndarray [n] of global row indices, in any order, repeats allowed -> uint16 [n, dim], the rows'
        bits in that order. One gather for every shard: the row at its byte offset in the address range the maps span
        (_byte_rows), ~0.11 us per row from the page cache. A slice per shard hit costs ~6 us, and a decode step's
        rows touch nearly all 128 shards."""
        if ids.size:
            assert int(ids.min()) >= 0 and int(ids.max()) < self.num_rows, "n-gram row index out of range"
        shard = ids // self.rows_per_shard
        offsets = self._shard_starts[shard] + (ids - shard * self.rows_per_shard) * (2 * self.dim)
        if ids.size < GATHER_THREAD_ROWS:
            return self._byte_rows[offsets].view(np.uint16).reshape(ids.size, self.dim)
        # A prefill pass's rows (8 x 1024 tokens: 131072): the gather waits on memory, and numpy releases the GIL in
        # it, so parts in threads. A decode step's few thousand rows are faster in one call.
        out = np.empty((ids.size,), dtype=self._byte_rows.dtype)
        part = max(-(-ids.size // GATHER_THREADS), GATHER_THREAD_ROWS // 2)

        def gather(lo):
            out[lo : lo + part] = self._byte_rows[offsets[lo : lo + part]]

        list(_gather_pool().map(gather, range(0, ids.size, part)))
        return out.view(np.uint16).reshape(ids.size, self.dim)

    def __getitem__(self, ids):
        """ids: integer tensor of global row indices, any shape -> bf16 tensor [*ids.shape, dim] (rows)."""
        out = self.rows(ids.reshape(-1).long().numpy())
        return torch.from_numpy(out).view(torch.bfloat16).reshape(*ids.shape, self.dim)

    def populate_page_tables(self):
        """Map every page of the table into this process now (madvise MADV_POPULATE_READ, Linux >= 5.14) -> True when
        done. The page cache holding the table is not enough: each first touch of a page by the process is a minor
        fault (~6 us; ~500 per decode step of random rows, about half the lookup time, 2026-11-26 CPU profile). Costs
        ~8-15 s for the 95 GiB table and ~192 MiB of page tables; pages the kernel evicts later fault in again as
        before. Through ctypes, so the GIL is released while it runs (a background preload thread)."""
        import ctypes
        import ctypes.util
        import mmap

        name = ctypes.util.find_library("c")
        if name is None:
            return False
        libc = ctypes.CDLL(name, use_errno=True)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        page = mmap.PAGESIZE
        for m in self._maps:
            start = m.ctypes.data - m.ctypes.data % page
            end = m.ctypes.data + m.nbytes
            for pos in range(start, end, POPULATE_CHUNK_BYTES):
                if libc.madvise(pos, min(POPULATE_CHUNK_BYTES, end - pos), MADV_POPULATE_READ) != 0:
                    return False  # an older kernel (EINVAL) or an unreadable page: lookups fault in as before
        return True


class ResidentNGramTable:
    """Process-owned CPU BF16 copy of a sharded memory-mapped N-gram table."""

    def __init__(self, source, chunk_rows=65536):
        if chunk_rows <= 0:
            raise ValueError("chunk_rows must be positive")

        if not hasattr(source, "_maps"):
            raise TypeError("Expected a sharded N-gram mmap reader")

        self.rows_per_shard = source.rows_per_shard
        self.dim = source.dim
        self.num_rows = source.num_rows
        self._shards = []

        for source_map in source._maps:
            rows, width = source_map.shape

            resident = torch.empty(
                (rows, width),
                dtype=torch.bfloat16,
                device="cpu",
            )

            for start in range(0, rows, chunk_rows):
                end = min(start + chunk_rows, rows)

                # Copy BF16 bits without converting through float32.
                chunk = np.array(
                    source_map[start:end],
                    dtype=np.uint16,
                    copy=True,
                )

                resident[start:end].view(torch.int16).copy_(torch.from_numpy(chunk.view(np.int16)))

            self._shards.append(resident)

        self.resident_table_bytes = sum(shard.numel() * shard.element_size() for shard in self._shards)

    def __getitem__(self, ids):
        ids = torch.as_tensor(ids, dtype=torch.long, device="cpu")
        original_shape = tuple(ids.shape)
        flat = ids.reshape(-1)

        if flat.numel() == 0:
            return torch.empty(
                (*original_shape, self.dim),
                dtype=torch.bfloat16,
            )

        if int(flat.min()) < 0 or int(flat.max()) >= self.num_rows:
            raise IndexError("N-gram row index out of range")

        shard_ids = flat // self.rows_per_shard
        local_rows = flat % self.rows_per_shard

        out = torch.empty(
            (flat.numel(), self.dim),
            dtype=torch.bfloat16,
        )

        for shard_idx in torch.unique(shard_ids).tolist():
            mask = shard_ids == shard_idx
            out[mask] = self._shards[shard_idx][local_rows[mask]]

        return out.reshape(*original_shape, self.dim)


# Bytes per read of the preload: large sequential reads (the disk's best pattern), one reused buffer.
PRELOAD_READ_BYTES = 64 << 20
# The preload's progress is logged at every PRELOAD_LOG_BYTES read (~10 lines for the 95.4 GiB table).
PRELOAD_LOG_BYTES = 10 << 30
# madvise(2) MADV_POPULATE_READ (Linux >= 5.14): fault the table's pages into the process's page tables up front.
MADV_POPULATE_READ = 22
POPULATE_CHUNK_BYTES = 1 << 30


class NgramPreload:
    """Reading byte ranges of files (the n-gram table's shards) into the page cache, with a completion signal.

    For each range: posix_fadvise(WILLNEED) queues the kernel's readahead, then the range is read through once, in
    PRELOAD_READ_BYTES reads, so that completion means every page was read into the page cache (the advice alone
    returns before the disk has read anything). Page cache, not process memory: the kernel may evict pages later under
    memory pressure (NgramTable.resident_fraction tells how much is resident).

    States: started (start() was called), done (the reads finished or failed: wait() returns), failed (error is set).
    bytes_read / total_bytes and seconds give progress and duration."""

    def __init__(self, ranges, read_bytes=PRELOAD_READ_BYTES, after=None):
        self.ranges = tuple(ranges)  # (path, byte offset, bytes)
        self.after = after  # () -> bool, run once the reads are done and reported (NgramTable.populate_page_tables)
        self.after_ok = None  # its result: None until it ran (or with no after / a failed preload)
        self.total_bytes = sum(n for _, _, n in self.ranges)
        self.read_bytes = read_bytes
        self.bytes_read = 0
        self.seconds = None  # from start to done
        self.error = None
        self.started = False
        self._done = threading.Event()
        self._thread = None

    @property
    def done(self):
        return self._done.is_set()

    @property
    def failed(self):
        return self.error is not None

    def state(self):
        """'loading', 'ready' or 'failed' (not 'ready' before start())."""
        if not self.done:
            return "loading"
        return "failed" if self.failed else "ready"

    def describe(self):
        """Progress for a log line: '<read> of <total> GiB in <s> s' (+ the error)."""
        gib = 1 << 30
        took = f" in {self.seconds:.1f} s" if self.seconds is not None else ""
        error = f" ({type(self.error).__name__}: {self.error})" if self.failed else ""
        return f"{self.bytes_read / gib:.1f} of {self.total_bytes / gib:.1f} GiB read{took}{error}"

    def start(self, background=True):
        """Start the reads, in a daemon thread unless not background (then they are done on return). -> self"""
        assert not self.started, "an NgramPreload runs once"
        self.started = True
        if background:
            self._thread = threading.Thread(target=self._run, name="ngram-preload", daemon=True)
            self._thread.start()
        else:
            self._run()
        return self

    def wait(self, timeout=None):
        """Wait up to timeout seconds (None: until done) -> True when it finished without an error."""
        assert self.started, "wait() before start()"
        return self._done.wait(timeout) and not self.failed

    def _run(self):
        from loguru import logger

        t0 = time.perf_counter()
        next_log = PRELOAD_LOG_BYTES
        buf = bytearray(min(self.read_bytes, max(self.total_bytes, 1)))
        view = memoryview(buf)
        try:
            for path, offset, nbytes in self.ranges:
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_WILLNEED)
                    end = offset + nbytes
                    pos = offset
                    while pos < end:
                        got = os.preadv(fd, [view[: min(len(buf), end - pos)]], pos)
                        if got <= 0:
                            raise OSError(f"{path}: end of file at byte {pos}, expected {end}")
                        pos += got
                        self.bytes_read += got
                        if self.bytes_read >= next_log:
                            logger.info(f"n-gram table preload: {self.describe()}")
                            next_log += PRELOAD_LOG_BYTES
                finally:
                    os.close(fd)
        except Exception as e:  # reported by state() / wait() and logged; decode still works from disk
            self.error = e
        finally:
            self.seconds = time.perf_counter() - t0
            self._done.set()
        if self.failed:
            logger.warning(f"n-gram table preload failed: {self.describe()}")
            return
        logger.info(f"n-gram table preload done: {self.describe()}")
        if self.after is not None:
            t1 = time.perf_counter()
            try:
                self.after_ok = bool(self.after())
            except Exception as e:  # an optimisation only: lookups work without it
                self.after_ok = False
                logger.warning(f"n-gram table page tables not populated: {type(e).__name__}: {e}")
            logger.info(f"n-gram table page tables populated: {self.after_ok} in {time.perf_counter() - t1:.1f} s")


def resident_fraction(arrays, chunk_bytes=1 << 30):
    """The share of the pages of these memory-mapped arrays (np.memmap) in the page cache now, by mincore(2) in
    chunk_bytes pieces; None where mincore is not available (not Linux / no libc)."""
    import ctypes
    import ctypes.util
    import mmap

    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        mincore = libc.mincore
    except (OSError, AttributeError):
        return None
    mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
    page = mmap.PAGESIZE
    resident = total = 0
    for a in arrays:
        if a.nbytes == 0:
            continue
        # The map starts on a page boundary at or before the array's data: round the data address down to it.
        start = a.ctypes.data - a.ctypes.data % page
        end = a.ctypes.data + a.nbytes
        for lo in range(start, end, chunk_bytes):
            length = min(chunk_bytes, end - lo)
            pages = -(-length // page)
            vec = (ctypes.c_ubyte * pages)()
            if mincore(ctypes.c_void_p(lo), ctypes.c_size_t(length), vec) != 0:
                return None
            resident += int(np.count_nonzero(np.frombuffer(vec, dtype=np.uint8) & 1))  # bit 0: page resident
            total += pages
    return resident / total if total else 1.0


# safetensors dtype -> (numpy dtype of the same width that holds the bits, torch dtype). numpy has no bf16: int16.
_SAFETENSORS_DTYPES = {
    "BF16": (np.int16, torch.bfloat16),
    "F32": (np.float32, torch.float32),
    "I64": (np.int64, torch.int64),
}


def _memmap(path, key, writable=False):
    """One tensor of a safetensors file as a numpy memmap -> (torch dtype, memmap holding its bits). writable: a
    copy-on-write map (torch.from_numpy needs a writable array; the file is never written), read-only otherwise."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(header_len))[key]
    np_dtype, torch_dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
    start, end = meta["data_offsets"]
    shape = tuple(meta["shape"])
    assert end - start == np.dtype(np_dtype).itemsize * int(np.prod(shape)), f"{key}: size does not match its shape"
    bits = np.memmap(path, dtype=np_dtype, mode="c" if writable else "r", offset=8 + header_len + start, shape=shape)
    return torch_dtype, bits


# NgramTable.rows gathers this many rows or more in parts on threads (at most GATHER_THREADS, each part at least half
# of this): below it the threads' hand-over costs more than the gather.
GATHER_THREAD_ROWS = 16384
GATHER_THREADS = 8
_GATHER_POOL = None


def _gather_pool():
    """The threads of the large gathers, shared by every table and started at the first one."""
    global _GATHER_POOL
    if _GATHER_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _GATHER_POOL = ThreadPoolExecutor(max_workers=GATHER_THREADS, thread_name_prefix="ngram-gather")
    return _GATHER_POOL


def _byte_rows(maps):
    """Every row of the [rows, cols] uint16 maps of a sharded table through one array -> (byte_rows, starts):
    byte_rows[starts[s] + r * row_bytes] is row r of maps[s] as one item of row_bytes bytes. The array covers the
    address range from the lowest map to the end of the highest with an item starting at every byte (stride 1), so a
    gather over any shards is one fancy index. The range also holds whatever lies between the maps: only offsets of
    rows may be read (NgramTable.rows checks its ids). It reads the maps' memory without owning it: keep the maps."""
    import ctypes

    row_bytes = maps[0].shape[1] * maps[0].itemsize
    addresses = np.array([m.ctypes.data for m in maps], dtype=np.int64)
    base = int(addresses.min())
    span = max(int(a) + m.nbytes for a, m in zip(addresses, maps)) - base
    buffer = (ctypes.c_char * span).from_address(base)
    items = max(span - row_bytes + 1, 0)
    byte_rows = np.ndarray(shape=(items,), dtype=np.dtype((np.void, row_bytes)), buffer=buffer, strides=(1,))
    return byte_rows, addresses - base


def _memmap_bf16(path, key):
    """Read-only [rows, cols] uint16 memmap of one BF16 tensor in a safetensors file."""
    torch_dtype, bits = _memmap(path, key)
    assert torch_dtype == torch.bfloat16, f"{key}: expected BF16, got {torch_dtype}"
    return bits.view(np.uint16)


def load_qwen4_exp_state_dict(model_path, n_layers=None, repo_id=None, include_ngram_table=False):
    """Eager state dict of the first n_layers (all when None) plus the non-layer weights.

    For tests and small runs. A full model should stream ``Qwen4ExpCheckpoint.layer(i)`` instead.
    include_ngram_table=True adds the raw ``ple.ple_embedding.ngram_embedding.shard_*`` tensors.
    """
    ckpt = Qwen4ExpCheckpoint(model_path, repo_id=repo_id)
    layers = ckpt.layer_indices if n_layers is None else [i for i in ckpt.layer_indices if i < n_layers]
    state_dict = ckpt.globals().materialize()
    for i in layers:
        state_dict.update(ckpt.layer(i).materialize())
    if include_ngram_table:
        for key in ckpt._ngram.values():
            short = _short_key(key)
            if n_layers is None or int(short.split(".")[1]) < n_layers:
                state_dict[short] = ckpt.read(key)
    return state_dict


class StateDictCheckpoint:
    """The Qwen4ExpCheckpoint interface over an in-memory state dict (HF or short key names), for tests.

    The n-gram table is the single ``layers.<i>.ple.ple_embedding.ngram_embedding.weight`` of an HF module, or the
    raw ``shard_*`` tensors of a checkpoint concatenated along rows (as HF does).
    """

    def __init__(self, state_dict):
        self._sd = {}
        self._layers: Dict[int, Dict[str, str]] = {}
        self._globals: Dict[str, str] = {}
        self._mtp: Dict[str, str] = {}
        ngram = {}
        for key, tensor in state_dict.items():
            if key.startswith("mtp."):
                self._sd[key] = tensor
                self._mtp[key[len("mtp.") :]] = key
                continue
            if "visual" in key:
                continue
            short = _short_key(key)
            m = NGRAM_SHARD_RE.search(short)
            if m or short.endswith(".ngram_embedding.weight"):
                ngram[int(m.group(1)) if m else 0] = tensor
                continue
            self._sd[short] = tensor
            if short.startswith("layers."):
                self._layers.setdefault(int(short.split(".")[1]), {})[short] = short
            else:
                self._globals[short] = short
        self._ngram = torch.cat([ngram[i] for i in sorted(ngram)]) if ngram else None

    @property
    def num_layers(self):
        return len(self._layers)

    @property
    def layer_indices(self):
        return sorted(self._layers)

    def read(self, key):
        return self._sd[key]

    def layer(self, idx):
        return LazyStateDict(self, self._layers[idx])

    def globals(self):
        return LazyStateDict(self, self._globals)

    def mtp(self):
        return LazyStateDict(self, self._mtp)

    def ngram_table(self):
        assert self._ngram is not None, "state dict has no n-gram table"
        return self._ngram


# Every checkpoint tensor the TT model reads, and every one it leaves out on purpose. check_weight_coverage
# fails on any other name, so a renamed or new checkpoint tensor cannot be dropped silently.
LAYER_TENSORS = {
    "hyper-connections": r"(attn|mlp)_hyper_connection\.(hc_norm|input_mix_weight_down|input_mix_weight_up"
    r"|block_inject_weight)\.weight",
    "GDN": r"linear_attn\.(A_log|dt_bias|(conv1d|in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|norm|out_proj)\.weight)",
    "attention": r"self_attn\.(q_proj|k_proj|v_proj|o_proj|q_norm|k_norm)\.weight",
    "QSA indexer": r"self_attn\.indexer\.(index_qk_proj|q_layernorm|k_layernorm)\.weight",
    "MoE": r"mlp\.(gate\.weight|experts\.(gate_up_proj|down_proj)|shared_expert\.(gate_proj|up_proj|down_proj)\.weight"
    r"|shared_expert_gate\.weight)",
    "PLE": r"ple\.(key_proj|value_proj|conv1d|norm_key|norm_query|norm_conv)\.weight",
}
LAYER_TENSORS_IGNORED = {
    # Hash constants that hash_indices derives from the config.
    "n-gram hash constants (recomputed on host)": r"ple\.ple_embedding\.(layer_multipliers|ngram_heads_offsets"
    r"|ngram_heads_vocab_sizes)",
}
GLOBAL_TENSORS = {
    "embedding": r"tok_embeddings\.weight",
    "final mixer": r"hyper_connection_mixer\.(hc_norm|input_mix_weight_down|input_mix_weight_up)\.weight",
    "lm_head": r"output\.weight",
}


def unmapped_tensors(checkpoint, layers=None):
    """Checkpoint tensor names (short keys) of the given layers (all when None) and the globals that neither the TT
    model reads nor are listed as ignored."""
    layer_re = re.compile("|".join(f"(?:{p})" for p in (*LAYER_TENSORS.values(), *LAYER_TENSORS_IGNORED.values())))
    global_re = re.compile("|".join(f"(?:{p})" for p in GLOBAL_TENSORS.values()))
    unmapped = [k for k in checkpoint.globals() if not global_re.fullmatch(k)]
    for i in checkpoint.layer_indices if layers is None else layers:
        prefix = f"layers.{i}."
        unmapped += [prefix + k for k in checkpoint.layer(i).sub(prefix) if not layer_re.fullmatch(k)]
    return unmapped


def check_weight_coverage(checkpoint, layers=None):
    """Raise on checkpoint tensors (MTP and vision excluded) that the TT model would silently drop."""
    unmapped = unmapped_tensors(checkpoint, layers)
    if unmapped:
        shown = ", ".join(unmapped[:20]) + (f" (+{len(unmapped) - 20} more)" if len(unmapped) > 20 else "")
        raise ValueError(f"{len(unmapped)} checkpoint tensors are not mapped to the TT model: {shown}")
