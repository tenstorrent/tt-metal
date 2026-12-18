"""Host-only static check of device kernel sources (no ttnn import, no device). Run before committing kernel changes.

  python3 tools/check_kernels.py [paths...]      (default: tt/sampler_kernels; exit 1 on any finding)

A real JIT build needs ttnn, and importing ttnn opens the boards (doc/AGENT_RULES.md), so this is a text-level check:
  * a file using DeviceZoneScoped* / DeviceTimestampedData / DeviceRecordEvent includes "api/debug/kernel_profiler.hpp",
    and a file using DPRINT* includes "api/debug/dprint.h", directly or through a quoted header in its own directory
    (compute kernels do not get the profiler macros from the compute API headers: e8ee3307138 broke the sampler build
    that way)
  * braces, parentheses and brackets balance outside comments, strings and character literals
  * for tt/sampler_kernels: every kernel file named in tt/sampler_fast.py exists
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

M = Path(__file__).resolve().parents[1]
NEEDS = [
    (re.compile(r"\bDevice(ZoneScoped\w*|TimestampedData|RecordEvent)\s*\("), "api/debug/kernel_profiler.hpp"),
    (re.compile(r"\bDPRINT\w*\b"), "api/debug/dprint.h"),
]
INC = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)


def strip(src: str) -> str:
    """Source with comments, string and char literals blanked (newlines kept)."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            seg = src[i:n if j < 0 else j + 2]
            out.append("\n" * seg.count("\n"))
            i = n if j < 0 else j + 2
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            i = j + 1
            out.append(c + c)
        else:
            out.append(c)
            i += 1
    return "".join(out)


def includes(path: Path, seen=None) -> set[str]:
    """Quoted includes of `path`, following quoted headers that exist in the same directory."""
    seen = set() if seen is None else seen
    if path in seen or not path.exists():
        return set()
    seen.add(path)
    got = set()
    for inc in INC.findall(path.read_text()):
        got.add(inc)
        local = path.parent / inc
        if local.exists():
            got |= includes(local, seen)
    return got


def check_file(path: Path) -> list[str]:
    src = path.read_text()
    code = strip(src)
    bad = []
    inc = includes(path)
    # a macro definition that names the profiler / print macros expands only where it is used: not a use here
    used = re.sub(r"^\s*#\s*define\b.*$", "", code, flags=re.M)
    for pat, header in NEEDS:
        m = pat.search(used)
        if m and header not in inc:
            line = used[: m.start()].count("\n") + 1
            bad.append(f"{path}:{line}: uses {m.group(0).strip('( ')} without #include \"{header}\"")
    for o, c in ("{}", "()", "[]"):
        if code.count(o) != code.count(c):
            bad.append(f"{path}: unbalanced {o}{c}: {code.count(o)} vs {code.count(c)}")
    return bad


def main(argv):
    paths = [Path(a) for a in argv] or [M / "tt" / "sampler_kernels"]
    files = sorted(f for p in paths for f in ([p] if p.is_file() else p.rglob("*")) if f.suffix in (".cpp", ".h", ".hpp"))
    bad = [b for f in files for b in check_file(f)]
    if any(p.resolve() == (M / "tt" / "sampler_kernels").resolve() for p in paths):
        for name in sorted(set(re.findall(r'"(\w+\.cpp)"', (M / "tt" / "sampler_fast.py").read_text()))):
            if not (M / "tt" / "sampler_kernels" / name).exists():
                bad.append(f"tt/sampler_fast.py names sampler_kernels/{name}, which does not exist")
    for b in bad:
        print("FAIL", b)
    print(f"check_kernels: {len(files)} files, {len(bad)} findings")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
