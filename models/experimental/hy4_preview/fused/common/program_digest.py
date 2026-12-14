# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A digest of every program a process builds through ``ttnn.MeshProgramDescriptor`` (every fused program is one): to
hold two builds against each other, program for program, on the mock or on the board.

    HY4_PROGRAM_DIGEST=<file.json> pytest -p models.experimental.hy4_preview.fused.common.program_digest <tests>

Per program placed on a chip range (``MeshProgramDescriptor.__setitem__``), in the order they are made:
    text   the kernels' sources (path below the tree and the sha1 of the file), defines, compile-time arguments, the
           processor / NoC / compute configuration, core ranges; the circular buffers' sizes, formats and core
           ranges; the semaphores
    args   the kernels' common runtime arguments and the addresses of the buffers the circular buffers lie over
           (device addresses: equal between two builds only when both allocate alike)
NOT in it: the per-core runtime arguments (a descriptor hands them out as a view whose index makes entries: reading
them could change the program).
The file: {"programs": the count, "text": one sha1 over every program's text, "args": one over every program's
arguments, "list": [[index, the chip range, the kernels' file names, text sha1, args sha1], ..]}. Nothing of the
programs is changed; without HY4_PROGRAM_DIGEST nothing is installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re

_state = None
_HEX = re.compile(r"0x[0-9a-fA-F]+")
_sources = {}


def _source(path: str):
    """(path below the tree, sha1 of the file) of a kernel source (None: not a file, e.g. source text)."""
    if path not in _sources:
        full = path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
        sha = None
        if os.path.isfile(full):
            with open(full, "rb") as f:
                sha = hashlib.sha1(f.read()).hexdigest()
        else:
            sha = "text:" + hashlib.sha1(path.encode()).hexdigest()
        _sources[path] = (os.path.relpath(full, os.getcwd()) if os.path.isfile(full) else "<text>", sha)
    return _sources[path]


def _config(config):
    """A kernel's configuration as text: its type and its plain attributes (no object addresses)."""
    out = {}
    for name in dir(config):
        if not name.startswith("_"):
            try:
                value = getattr(config, name)
            except Exception:
                continue
            if not callable(value):
                out[name] = _HEX.sub("0x", str(value))
    return [type(config).__name__, sorted(out.items())]


def describe(desc):
    """(text, args, the kernels' file names) of one ProgramDescriptor: two JSON strings and a list."""
    text, args = [], []
    for k in desc.kernels:
        name, sha = _source(str(k.kernel_source))
        text.append(
            [
                name,
                sha,
                sorted((str(a), str(b)) for a, b in k.defines),
                [int(v) for v in list(k.compile_time_args)],
                _config(k.config),
                str(k.core_ranges),
            ]
        )
        args.append([name, [int(v) for v in list(k.common_runtime_args)]])
    for cb in desc.cbs:
        formats = [(int(f.buffer_index), int(f.data_format_as_uint8), int(f.page_size)) for f in cb.format_descriptors]
        has = bool(cb.has_buffer())
        text.append(["cb", int(cb.total_size), str(cb.core_ranges), formats, has])
        args.append(["cb", int(cb.buffer_address()) if has else None, int(cb.address_offset)])
    for s in desc.semaphores:
        text.append(["sem", int(s.id), str(s.core_ranges), int(s.initial_value)])
    return json.dumps(text), json.dumps(args), [os.path.basename(t[0]) for t in text if t[0] not in ("cb", "sem")]


class Digest:
    def __init__(self, path: str):
        import ttnn

        self.path, self.rows = path, []
        self.text, self.args = hashlib.sha1(), hashlib.sha1()
        self.cls = ttnn.MeshProgramDescriptor
        self.original = self.cls.__setitem__
        original, this = self.original, self

        def setitem(mesh_desc, where, desc):
            try:
                this.note(where, desc)
            except Exception as error:  # (a report: never the reason a program is not built)
                this.rows.append([len(this.rows), str(where), ["not read"], repr(error)[:200], ""])
            return original(mesh_desc, where, desc)

        self.cls.__setitem__ = setitem

    def note(self, where, desc) -> None:
        text, args, names = describe(desc)
        t, a = hashlib.sha1(text.encode()).hexdigest(), hashlib.sha1(args.encode()).hexdigest()
        self.text.update(t.encode())
        self.args.update(a.encode())
        self.rows.append([len(self.rows), str(where), names, t, a])

    def write(self) -> None:
        out = dict(programs=len(self.rows), text=self.text.hexdigest(), args=self.args.hexdigest(), list=self.rows)
        with open(self.path, "w") as f:
            json.dump(out, f)

    def uninstall(self) -> None:
        self.cls.__setitem__ = self.original


def install(path: str) -> Digest:
    global _state
    if _state is None:
        _state = Digest(path)
    return _state


# ------------------------------------------------------------------------------------------------- the pytest plugin
def pytest_configure(config):
    path = os.environ.get("HY4_PROGRAM_DIGEST")
    if path:
        install(path)


def pytest_unconfigure(config):
    global _state
    if _state is not None:
        _state.write()
        _state.uninstall()
        _state = None


def compare(a: str, b: str) -> str:
    """One line: are the two digest files the same build, and where the first difference is."""
    x, y = json.load(open(a)), json.load(open(b))
    line = (
        f"{x['programs']} / {y['programs']} programs; text {'EQUAL' if x['text'] == y['text'] else 'DIFFERENT'} "
        f"({x['text'][:12]} / {y['text'][:12]}); arguments {'EQUAL' if x['args'] == y['args'] else 'DIFFERENT'} "
        f"({x['args'][:12]} / {y['args'][:12]})"
    )
    for p, q in zip(x["list"], y["list"]):
        if p[3:] != q[3:]:
            what = "text" if p[3] != q[3] else "arguments"
            return line + f"; the first difference: program {p[0]} ({what}) {p[1]} {p[2][:4]}"
    return line


if __name__ == "__main__":
    import sys

    print(compare(sys.argv[1], sys.argv[2]))
