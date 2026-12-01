# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What every cell of the fast server shares: a candidate (a directory of sources and the hash of its bundle), the
scope of a request (everything it allocated, freed whatever happens), the allocator's state as a comparable value,
the comparison in every bit, a trace's capture and timing.

A CANDIDATE is a tree's root (a kernel-agent slot, a worktree, the server's own tree). A cell names the files of that
tree its programs are built from (the BUNDLE); they are copied to a directory named by their content hash and built
from there (``Candidate``).
"""

from __future__ import annotations

import gc
import glob
import hashlib
import importlib.util
import os
import statistics
import sys
import time
from types import SimpleNamespace

import torch

import ttnn

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
HANG_TEXTS = (
    "TIMEOUT: device timeout",
    "Timed out while waiting",
    "device hang or timeout",
    "Timeout waiting for",
    "failed to initialize FW",
    "unrecoverable",
)


def is_hang(text: str) -> bool:
    return any(t in text for t in HANG_TEXTS)


# ------------------------------------------------------------------------------------------------- candidate
SNAP = os.environ.get("HY4_FAST_SNAP", "/mnt/data/zni/hy4/kernel/fast-snap")


class Candidate:
    """The files ``patterns`` (globs relative to ``root``) of a tree, as a SNAPSHOT named by their content.

    A live process can never run a kernel that was edited in place: the program cache is keyed by the kernel's path,
    the JIT build key by the path and the directory of the resolved source, and tt_metal/llrt keeps every ELF it has
    read in a process-wide map keyed by the ELF's path that nothing clears (``binary_cache``): a kernel rebuilt under
    the same key is read from that map, not from the disk. So the candidate's files are COPIED to
    ``SNAP/<sha>/<relative path>`` (sha: SHA-256 over every file's relative path and content) and everything is built
    from there: another content is another path, another key, another ELF; the same content is the same path from
    whichever root it came, so its programs and ELFs are shared.
    """

    _modules: dict = {}
    _serial = 0

    def __init__(self, root: str, patterns):
        self.root = os.path.realpath(root)
        self.patterns = tuple(patterns)
        assert os.path.isdir(self.root), f"{root}: not a directory"
        files = set()
        for pattern in patterns:
            files.update(p for p in glob.glob(os.path.join(self.root, pattern), recursive=True) if os.path.isfile(p))
        assert files, f"{self.root}: none of {list(patterns)} exists there"
        h, content = hashlib.sha256(), []
        for path in sorted(files):
            rel = os.path.relpath(path, self.root)
            with open(path, "rb") as f:
                data = f.read()
            h.update(len(rel).to_bytes(4, "little") + rel.encode() + len(data).to_bytes(8, "little") + data)
            content.append((rel, data))
        self.files = [rel for rel, _ in content]
        self.sha = h.hexdigest()
        self.snap = os.path.join(SNAP, self.sha[:24])
        if not os.path.isdir(self.snap):
            tmp = f"{self.snap}.tmp{os.getpid()}"
            for rel, data in content:  # (the bytes that were hashed, not a second read)
                dest = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "wb") as f:
                    f.write(data)
            try:
                os.rename(tmp, self.snap)
            except OSError:  # (another window made it meanwhile)
                import shutil

                shutil.rmtree(tmp, ignore_errors=True)
                assert os.path.isdir(self.snap), self.snap
        else:
            try:
                os.utime(self.snap)  # (its last use: prune.py's rule)
            except OSError:
                pass

    def path(self, rel: str) -> str:
        """A bundle file IN THE SNAPSHOT."""
        return os.path.join(self.snap, rel)

    def module(self, rel: str):
        """The candidate's Python file ``rel`` as a module of its own, loaded from the snapshot (its ``__file__`` is
        the snapshot's, so a ``Path(__file__).parent / "kernels"`` in it names the snapshot's kernels). One module
        object per content."""
        key = (self.snap, rel)
        mod = Candidate._modules.get(key)
        if mod is None:
            Candidate._serial += 1
            name = f"hy4_fast_candidate_{Candidate._serial}"
            spec = importlib.util.spec_from_file_location(name, self.path(rel))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod  # (a @dataclass in it looks its module up there)
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(name, None)
                raise
            Candidate._modules[key] = mod
        return mod

    @classmethod
    def forget_modules(cls):
        cls._modules.clear()


def load_helper(name: str, path: str):
    """A file of the SERVER's tree as a module (the cold tests' own inputs, references and comparison)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------- scope
class Scope:
    """Everything a request allocates on the device: tensors and traces, released in ``close`` in reverse order
    whatever happened (a tensor already freed is skipped)."""

    def __init__(self, device):
        self.device = device
        self.tensors = []
        self.traces = []

    def keep(self, out):
        """``out``: a tensor or a tuple / list of tensors; returned as given."""
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if t is not None:
                self.tensors.append(t)
        return out

    def capture(self, fn):
        """``fn`` captured as a trace: (trace id, what ``fn`` returned). Both belong to the scope."""
        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
        try:
            try:
                outs = self.keep(fn())
            finally:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
        except BaseException:
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
            raise
        self.traces.append(tid)
        return tid, outs

    def close(self):
        problems = []
        for tid in reversed(self.traces):
            try:
                ttnn.release_trace(self.device, tid)
            except Exception as e:  # noqa: BLE001
                problems.append(f"release_trace: {str(e)[:200]}")
        self.traces.clear()
        for t in reversed(self.tensors):
            try:
                if t.is_allocated():
                    ttnn.deallocate(t)
            except Exception as e:  # noqa: BLE001
                problems.append(f"deallocate: {str(e)[:200]}")
        self.tensors.clear()
        return problems


# ------------------------------------------------------------------------------------------------- allocator
_BUFFER_TYPES = ("DRAM", "L1", "L1_SMALL", "TRACE")


def memory_state(device) -> dict:
    """The allocator's state as a value that is equal exactly when nothing was left behind: per buffer type the
    bytes allocated a bank, the largest free block a bank, and the number of allocated blocks with a hash of their
    addresses and sizes."""
    out = {}
    for name in _BUFFER_TYPES:
        view = ttnn.get_memory_view(device, getattr(ttnn.BufferType, name))
        # the ALLOCATED blocks by (address, size): block ids and the way the free space is cut are not state
        rows = sorted(
            (int(row["address"]), int(row["size"])) for row in view.block_table if str(row["allocated"]) == "yes"
        )
        table = f"{len(rows)}:" + hashlib.sha1(repr(rows).encode()).hexdigest()[:16]
        out[name] = [
            int(view.total_bytes_allocated_per_bank),
            int(view.largest_contiguous_bytes_free_per_bank),
            table,
        ]
    return out


def collect():
    gc.collect()


# ------------------------------------------------------------------------------------------------- comparison
def bits(t: torch.Tensor) -> torch.Tensor:
    """The values' bit patterns (the cold tests' ``bits``): bf16 as int16, everything else as fp32's int32."""
    t = t.contiguous()
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.float().contiguous().view(torch.int32)


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(bits(t).numpy().tobytes()).hexdigest()


class Ref:
    """A reference kept on the host: the tensor as downloaded, its bit patterns and their SHA-256."""

    def __init__(self, name: str, host: torch.Tensor):
        self.name = name
        self.host = host
        self.bits = bits(host)
        self.sha = hashlib.sha256(self.bits.numpy().tobytes()).hexdigest()


def compare(ref: Ref, got: torch.Tensor, tag: str) -> dict:
    """``got`` against the reference IN EVERY BIT. Equal: one memory compare. Not equal: how many values, how many
    rows, the first differing place with both bit patterns, the largest difference."""
    gb = bits(got)
    out = {"name": ref.name, "tag": tag, "of": int(ref.bits.numel())}
    if gb.shape != ref.bits.shape:
        out.update(equal=False, n=out["of"], shape=[list(ref.bits.shape), list(gb.shape)])
        out["line"] = f"{tag} {ref.name}: shape {list(gb.shape)} is not the reference's {list(ref.bits.shape)}"
        return out
    if torch.equal(gb, ref.bits):
        out.update(equal=True, n=0)
        out["line"] = f"{tag} {ref.name}: 0 of {out['of']} values differ in a bit"
        return out
    differ = gb != ref.bits
    n = int(differ.sum())
    flat = int(torch.nonzero(differ.reshape(-1))[0])
    index = [int(v) for v in torch.unravel_index(torch.tensor(flat), differ.shape)]
    d = (ref.host.float() - got.float()).abs()
    d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))
    rows = int(differ.reshape(-1, differ.shape[-2], differ.shape[-1]).any(dim=-1).sum())
    mask = (1 << (8 * gb.element_size())) - 1
    out.update(
        equal=False,
        n=n,
        rows=rows,
        first=dict(
            index=index,
            want=f"{int(ref.bits.reshape(-1)[flat]) & mask:#x}",
            got=f"{int(gb.reshape(-1)[flat]) & mask:#x}",
        ),
        largest=float(d.max()),
        sha_want=ref.sha[:16],
        sha_got=hashlib.sha256(gb.numpy().tobytes()).hexdigest()[:16],
    )
    out["line"] = (
        f"{tag} {ref.name}: {n} of {out['of']} values differ in a bit ({rows} rows; largest difference "
        f"{out['largest']:.3e}; first at {index}: want {out['first']['want']}, got {out['first']['got']})"
    )
    return out


# ------------------------------------------------------------------------------------------------- timing
def samples_us(device, tid, samples: int, replays: int):
    """us a replay, ``samples`` times: ``replays`` replays back to back behind one wait (after one blocking replay)."""
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    ttnn.synchronize_device(device)
    out = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)
        out.append(1e6 * (time.perf_counter() - t0) / replays)
    return out


def summary(times):
    return dict(median=statistics.median(times), min=min(times), max=max(times), samples=list(times))


class Result(SimpleNamespace):
    """What a cell's run collects: comparisons, lines, times."""

    def __init__(self):
        super().__init__(checks=[], lines=[], times={}, build_s={}, extra={})

    def check(self, entry: dict):
        self.checks.append(entry)
        self.lines.append(entry["line"])
        return entry["equal"]

    def note(self, line: str):
        self.lines.append(line)


# ------------------------------------------------------------------------------------------------- kernel paths
class KernelPaths:
    """The server's OWN modules of the fused decode side pointed at a candidate's snapshot for one build.

    A decode program's Python (fused/<part>/*.py) names its kernels and include directories by module globals made
    from ``Path(__file__)``; a candidate of a decode cell edits kernels only, so the server's modules build its
    programs once every such global that has a twin in the snapshot (a path inside the tree's ``fused`` directory)
    is replaced by that twin. ``import_all`` first: a module imported inside a build would still name the tree."""

    FUSED = "models/experimental/hy4_preview/fused"
    PACKAGE = "models.experimental.hy4_preview.fused"

    def __init__(self, tree: str):
        self.tree = os.path.realpath(tree)
        self.moved = []
        self.imported = False

    def import_all(self):
        if self.imported:
            return
        import importlib
        from pathlib import Path

        self.imported = True
        for kernels in sorted((Path(self.tree) / self.FUSED).glob("*/kernels")):
            for py in sorted(kernels.parent.glob("*.py")):
                if py.name != "__init__.py":
                    importlib.import_module(f"{self.PACKAGE}.{kernels.parent.name}.{py.stem}")

    def _globals(self, snap: str):
        from pathlib import Path

        root = f"{self.tree}/{self.FUSED}"
        if os.path.realpath(snap) == self.tree:
            return
        for name, mod in list(sys.modules.items()):
            if mod is None or not name.startswith("models."):
                continue
            for attr, value in list(vars(mod).items()):
                text = str(value) if isinstance(value, (str, Path)) else None
                if text and text.startswith(root) and os.path.exists(snap + text[len(self.tree) :]):
                    yield mod, attr, value

    def point(self, snap: str) -> int:
        """Every such global -> its twin in ``snap``. Returns how many."""
        self.restore()
        for mod, attr, value in list(self._globals(snap)):
            self.moved.append((mod, attr, value))
            setattr(mod, attr, type(value)(snap + str(value)[len(self.tree) :]))
        return len(self.moved)

    def restore(self, snap: str = "") -> int:
        """Back to the tree. With ``snap``: first count the globals that still name the tree (modules imported
        during the build: their kernels were NOT the snapshot's)."""
        late = sum(1 for _ in self._globals(snap)) if snap else 0
        for mod, attr, value in self.moved:
            setattr(mod, attr, value)
        self.moved = []
        return late

    def python_differs(self, root: str, extra=()) -> str:
        """A cell that builds with the server's Python answers for a candidate only when the candidate's Python is
        the same: the first file of the server's loaded modules of models/experimental/hy4_preview (and of
        ``extra``: the cell's helper) that ``root`` does not have with the same content, or ""."""
        root = os.path.realpath(root)
        if root == self.tree:
            return ""
        scope = f"{self.tree}/models/experimental/hy4_preview/"
        files = {os.path.realpath(p) for p in extra}
        for name, mod in list(sys.modules.items()):
            path = getattr(mod, "__file__", None) if name.startswith("models.") else None
            if path and os.path.realpath(path).startswith(scope):
                files.add(os.path.realpath(path))
        for path in sorted(files):
            rel = os.path.relpath(path, self.tree)
            try:
                with open(path, "rb") as a, open(os.path.join(root, rel), "rb") as b:
                    if a.read() != b.read():
                        return rel
            except OSError:
                return rel
        return ""
