# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Copy an op into one model's fork folder ttnn/ttnn/bringup/<model_ns>/<name> and register it as
ttnn.bringup.<model_ns>.<python name>.

    # from stock TTNN (a C++ op folder under ttnn/cpp)
    python ttnn/ttnn/bringup/fork_op.py ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/dispatch \
        --model <model_ns> --task <task> [--name <dir name>] [--source-sha <sha>]
    # from an existing bring-up op: a legacy flat fork ttnn/ttnn/bringup/<op>, or another model's ttnn/ttnn/bringup/<ns>/<op>
    python ttnn/ttnn/bringup/fork_op.py --from ttnn/ttnn/bringup/rms_norm_ttnn --model <model_ns> --task <task> \
        [--name <dir name>] [--as-is]

<model_ns> is the model's spec `forks: {namespace: <model_ns>}`. Every op of a model enters its folder as a copy, never
shared: forked from stock TTNN, copied from another bring-up op to extend it, or copied to use as-is (--as-is). The
copy is cleaned to what the model uses and named without model history (no "_<model>", no "_v2"); its README.md
records where it came from.

The copy is mechanical. The script then does the following:
- C++: the op's namespace moves under ttnn::operations::bringup::<model_ns>; every other namespace the copy declares
  (ttnn::prim, ...) nests as N::bringup::<model_ns>. A bring-up source's ::bringup (or ::bringup::<its ns>) becomes
  ::bringup::<model_ns>.
- CMake: the target becomes ttnn_op_bringup_<model_ns>_<name>, the alias TTNN::Ops::Bringup::<ModelNs>::<Name>.
- Paths: every kernel path and fork-internal #include points at the copy.
- Python: the op binds under "ttnn.bringup.<model_ns>." (C++, in <model_ns>/namespace_nanobind.cpp; Python ops in
  <model_ns>/__init__.py PYTHON_OPS).
- The model's namespace folder (__init__.py, namespace_nanobind.cpp, CMakeLists.txt), its submodule in
  bringup_nanobind.cpp and its INDEX.md section are created with its first op.
- Records: CHANGELOG.md and README.md (origin: source path and SHA, how it entered), an INDEX.md entry in the model's
  section, tests/source.yaml for a stock source.
The source is not touched. Build afterwards (./build_metal.sh) and run the copied tests.

Refuses to overwrite: if the op is already in the model's folder, extend that copy.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FORKS_REL = Path("ttnn") / "ttnn" / "bringup"
TEXT = {".cpp", ".hpp", ".h", ".txt", ".cmake", ".py", ".md", ".inl"}
CPP = {".cpp", ".hpp", ".h", ".inl"}
BEGIN, END = "// BEGIN FORKED OPS (fork_op.py)", "// END FORKED OPS (fork_op.py)"
NS_BEGIN, NS_END = "// BEGIN MODEL NAMESPACES (fork_op.py)", "// END MODEL NAMESPACES (fork_op.py)"
PY_BEGIN, PY_END = "# BEGIN PYTHON OPS (fork_op.py)", "# END PYTHON OPS (fork_op.py)"
MARKER = "namespace_nanobind.cpp"  # a model namespace folder (models/demos/common/bringup/testing/fork_scope.py MARKER)
NS_RE = re.compile(r"[a-z][a-z0-9_]{0,15}")  # core/spec.py FORKS_NS
NOT_OPS = {"__pycache__", "_testing"}
# Namespaces a copy may declare that belong to libraries (template specializations): never nested.
EXTERNAL_NS = ("std", "nanobind", "nb", "fmt", "tt::stl")


def camel(name: str) -> str:
    return "".join(p.capitalize() for p in name.split("_"))


def target_of(mns: str, name: str) -> str:
    return f"ttnn_op_bringup_{mns}_{name}"


def alias_of(mns: str, name: str) -> str:
    return f"TTNN::Ops::Bringup::{camel(mns)}::{camel(name)}"


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def rel_include(from_file: Path, target: Path) -> str:
    return os.path.relpath(target, from_file.parent).replace(os.sep, "/")


def _cmake_rename(text: str, old_target: str | None, target: str, alias: str) -> str:
    text = re.sub(r"TTNN::Ops::[\w:]+(?=\s+ALIAS\b)", alias, text)
    if old_target:
        # left boundary only: TTNN_OP_BRINGUP_<OP>_API_HEADERS and the like carry the target name as a prefix
        text = re.sub(r"(?<!\w)" + re.escape(old_target.upper()), target.upper(), text)
        text = re.sub(r"(?<!\w)" + re.escape(old_target), target, text)
    return text


def rewrite(
    text: str, path: Path, src: Path, dst: Path, src_inc: str, ns: str, py_prefix: str, name: str, mns: str, root: Path
) -> str:
    """A stock TTNN source file -> the model's copy."""
    src_root = str(src.relative_to(root))  # ttnn/cpp/ttnn/operations/.../<op>
    dst_root = str(dst.relative_to(root))  # ttnn/ttnn/bringup/<model_ns>/<name>
    here = dst / path.relative_to(src)
    fork_ns = f"ttnn::operations::bringup::{mns}"

    # Fork-internal #includes by full path become relative to the including file (host and JIT kernels alike).
    def inc(m):
        target = dst / m.group(2)
        return f'{m.group(1)}"{rel_include(here, target)}"'

    for prefix in (src_root + "/", "cpp/" + src_inc + "/", src_inc + "/"):
        text = re.sub(r'(#include\s*)"' + re.escape(prefix) + r'([^"]+)"', inc, text)
    # Kernel paths and install destinations (root-relative strings) point at the copy.
    text = text.replace(src_root + "/", dst_root + "/").replace(src_root + '"', dst_root + '"')
    text = text.replace("/" + src_root + "\n", "/" + dst_root + "\n")

    # The fork lives in ttnn::operations::bringup::<model_ns> (still inside ttnn::operations, so the source's
    # unqualified lookups such as ccl::common:: keep resolving). `namespace ttnn { using operations::...::<op>::f; }`
    # would put the fork's functions next to the originals in namespace ttnn; they go to ttnn::bringup::<model_ns>.
    rel_ns = ns.split("::", 1)[1]  # operations::experimental::deepseek_prefill

    def using_block(m):
        body = m.group(1).replace(f"using {rel_ns}::", f"using ::{fork_ns}::")
        return f"namespace ttnn::bringup::{mns} {{\n{body}}}  // namespace ttnn::bringup::{mns}"

    text = re.sub(
        r"namespace ttnn \{\n((?:using " + re.escape(rel_ns) + r"::[^\n]*\n)+)\}  // namespace ttnn\b",
        using_block,
        text,
    )
    text = text.replace(ns + "::", fork_ns + "::").replace(ns + " ", fork_ns + " ")
    text = text.replace(ns + "\n", fork_ns + "\n")
    text = text.replace(f'"{py_prefix}"', f'"ttnn.bringup.{mns}."')

    if path.name in ("CMakeLists.txt", "sources.cmake"):
        m = re.search(r"add_library\((\S+) \$\{LIB_TYPE\}\)", text)
        old_target = m.group(1) if m else None
        if path.name == "sources.cmake":
            cm = (src / "CMakeLists.txt").read_text()
            old_target = re.search(r"add_library\((\S+) \$\{LIB_TYPE\}\)", cm).group(1)
        new_target = target_of(mns, name)
        text = re.sub(r"TTNN::Ops::[\w:]+(?=\s+ALIAS\b)", alias_of(mns, name), text)
        text = text.replace(old_target.upper(), new_target.upper()).replace(old_target, new_target)
        text = text.replace("BASE_DIRS ${FixmeOpAPIDir}", "BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}")
        if path.name == "CMakeLists.txt":
            # The source sat under ttnn/cpp and got it as an include dir from its API header set's BASE_DIRS.
            text = re.sub(
                r"(TT_ENABLE_UNITY_BUILD\(" + new_target + r"\)\n)",
                r"\1target_include_directories(" + new_target + r" PRIVATE ${FixmeOpAPIDir})\n",
                text,
            )
    return text


def rewrite_bringup(
    text: str,
    path: Path,
    src_rel: str,
    src_ns: str | None,
    mns: str,
    name: str,
    old_target: str | None,
    own: list[str],
    is_pkg: bool = False,
) -> str:
    """A bring-up source file (legacy flat fork ``src_rel`` = <op>, or another model's ``src_rel`` = <ns>/<op>) -> the
    model's copy ttnn/ttnn/bringup/<mns>/<name>."""
    dst_rel = f"{mns}/{name}"
    # Paths (kernel paths, install destinations, full-path includes) and, for a Python package, its module path (else
    # ttnn.bringup.<folder> is the op of the folder's name, which keeps its name).
    text = re.sub(re.escape(f"ttnn/ttnn/bringup/{src_rel}") + r"(?![\w.-])", f"ttnn/ttnn/bringup/{dst_rel}", text)
    if is_pkg:
        text = re.sub(
            r"\bttnn\.bringup\." + re.escape(src_rel.replace("/", ".")) + r"\b", f"ttnn.bringup.{mns}.{name}", text
        )
    if src_ns:
        # Everything the other model's copy names in its namespace: names, registration prefixes, C++ namespaces.
        text = re.sub(r"\bttnn\.bringup\." + re.escape(src_ns) + r"\.", f"ttnn.bringup.{mns}.", text)
        if path.suffix in CPP:
            text = re.sub(r"\bbringup::" + re.escape(src_ns) + r"\b", f"bringup::{mns}", text)
    else:
        # Registration prefixes ("ttnn.bringup.", f"ttnn.bringup.{name}") and the op's own names (code, tests, docs).
        # Other ttnn.bringup names (another fork, the shared _contract / _testing helpers) stay: printed as leftovers.
        text = re.sub(r'"ttnn\.bringup\.(?=["{])', f'"ttnn.bringup.{mns}.', text)
        if own:
            text = re.sub(
                r"(?<![\w.])ttnn\.bringup\.(" + "|".join(map(re.escape, own)) + r")\b",
                rf"ttnn.bringup.{mns}.\1",
                text,
            )
        if path.suffix in CPP:
            text = re.sub(r"(?<=::)bringup\b(?!::" + re.escape(mns) + r"\b)", f"bringup::{mns}", text)
            text = re.sub(r"(?<![\w:])bringup(?=::)(?!::" + re.escape(mns) + r"\b)", f"bringup::{mns}", text)
    if path.name in ("CMakeLists.txt", "sources.cmake") or path.suffix in CPP | {".cmake"}:
        text = _cmake_rename(text, old_target, target_of(mns, name), alias_of(mns, name))
    return text


def fix_relative_includes(src: Path, dst: Path) -> list[str]:
    """A relative #include that leaves the source folder (``../../common/x.hpp``) points at the same file from the
    copy's place. Fork-internal relative includes are unchanged (the folder moved as a whole)."""
    fixed = []
    for f in sorted(dst.rglob("*")):
        if not f.is_file() or f.suffix not in CPP:
            continue
        orig = src / f.relative_to(dst)

        def sub(m):
            target = os.path.normpath(orig.parent / m.group(2))
            if Path(target).is_relative_to(src):
                return m.group(0)
            fixed.append(str(f.relative_to(dst)))
            return f'{m.group(1)}"{os.path.relpath(target, f.parent).replace(os.sep, "/")}"'

        t = f.read_text()
        n = re.sub(r'(#include\s*)"((?:\.\./)+[^"]+)"', sub, t)
        if n != t:
            f.write_text(n)
    return sorted(set(fixed))


def isolate_namespaces(dst: Path, suffix: str = "bringup", skip_kernels: bool = False) -> list[str]:
    """Nest every other namespace the copy declares (e.g. ttnn::prim, where device ops register their prim function)
    one level deeper, N -> N::<suffix>, and rewrite qualified references to the symbols the copy declares there.
    Otherwise both copies define the same symbols and ttnn fails to link. Library namespaces (EXTERNAL_NS: template
    specializations) stay. Idempotent."""
    files = [
        f
        for f in dst.rglob("*")
        if f.is_file() and f.suffix in CPP and not (skip_kernels and "kernels" in f.relative_to(dst).parts)
    ]
    texts = {f: f.read_text() for f in files}
    decl = re.compile(r"^namespace ((?:\w+::)*\w+) \{", re.M)
    spaces = sorted(
        {
            n
            for t in texts.values()
            for n in decl.findall(t)
            if "::" in n
            and "bringup" not in n.split("::")
            and not any(n == x or n.startswith(x + "::") for x in EXTERNAL_NS)
        },
        key=len,
        reverse=True,
    )
    first = suffix.split("::")[0]
    for n in spaces:
        names = set()
        for t in texts.values():
            for m in re.finditer(
                r"^namespace " + re.escape(n) + r" \{\n(.*?)^\}  // namespace " + re.escape(n), t, re.M | re.S
            ):
                names |= set(re.findall(r"\b([A-Za-z_]\w*)\b", m.group(1)))
        for f, t in texts.items():
            t = re.sub(r"^namespace " + re.escape(n) + r" \{", f"namespace {n}::{suffix} {{", t, flags=re.M)
            t = re.sub(r"^\}  // namespace " + re.escape(n) + r"$", f"}}  // namespace {n}::{suffix}", t, flags=re.M)
            t = re.sub(
                r"(?<![\w:])(::)?" + re.escape(n) + r"::(\w+)",
                lambda m: (
                    f"{m.group(1) or ''}{n}::{suffix}::{m.group(2)}"
                    if m.group(2) in names and m.group(2) != first
                    else m.group(0)
                ),
                t,
            )
            texts[f] = t
    for f, t in texts.items():
        f.write_text(t)
    return spaces


def add_unlisted_sources(dst: Path, target: str) -> list[str]:
    """Host .cpp files the source had compiled from ttnn's central sources.cmake (not its own target) go into the
    fork's target, so the copy links on its own. Idempotent."""
    cm = dst / "CMakeLists.txt"
    listed = cm.read_text() + ((dst / "sources.cmake").read_text() if (dst / "sources.cmake").exists() else "")
    missing = [
        str(f.relative_to(dst))
        for f in sorted(dst.rglob("*.cpp"))
        if "kernels" not in f.relative_to(dst).parts
        and not f.name.endswith("_nanobind.cpp")
        and f.name not in ("bringup_nanobind.cpp", MARKER)
        and str(f.relative_to(dst)) not in listed
    ]
    if missing:
        cm.write_text(
            cm.read_text().rstrip("\n")
            + "\n\n# Compiled from ttnn/sources.cmake for the source op; the fork builds them in its own target.\n"
            + f"target_sources({target} PRIVATE {' '.join(missing)})\n"
        )
    return missing


def write_cmake(dst: Path, target: str, alias: str, root: Path) -> None:
    """The source is a subfolder of a larger op target (e.g. transformer/sdpa inside ttnn_op_transformer), so it has no
    CMakeLists.txt of its own: write one for the fork, in the layout of the single-op targets (sources.cmake lists the
    host sources, the public headers and the nanobind sources)."""
    up = target.upper()
    rel = lambda fs: sorted(str(f.relative_to(dst)) for f in fs)
    host = [f for f in dst.rglob("*.cpp") if "kernels" not in f.relative_to(dst).parts]
    srcs = rel(f for f in host if not f.name.endswith("_nanobind.cpp"))
    nb = rel(f for f in host if f.name.endswith("_nanobind.cpp"))
    api = rel(f for f in dst.glob("*.hpp") if not f.name.endswith("_nanobind.hpp"))
    lst = lambda xs: "\n".join(f"    {x}" for x in xs)
    (dst / "sources.cmake").write_text(
        f"# Source files for {target} (written by fork_op.py: the source op had no target of its own).\n\n"
        f"set({up}_API_HEADERS\n{lst(api)}\n)\n\nset({up}_SRCS\n{lst(srcs)}\n)\n\n"
        f"set({up}_NANOBIND_SRCS\n{lst(nb)}\n)\n"
    )
    (dst / "CMakeLists.txt").write_text(f"""include(sources.cmake)

add_library({target} ${{LIB_TYPE}})
add_library({alias} ALIAS {target})

tt_reuse_precompile_headers({target} TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD({target})
target_include_directories({target} PRIVATE ${{FixmeOpAPIDir}} ${{FixmeOpIncDirs}})

set_target_properties(
    {target}
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

file(
    GLOB_RECURSE kernels
    device/kernels/*.cpp
    device/kernels/*.hpp
    device/kernels/*.h
)

target_sources(
    {target}
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${{CMAKE_CURRENT_SOURCE_DIR}}
        FILES ${{{up}_API_HEADERS}}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${{CMAKE_CURRENT_SOURCE_DIR}}
        FILES ${{kernels}}
    PRIVATE
        ${{{up}_SRCS}}
)

target_link_libraries({target} PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        {target}
    FILE_SET
    kernels
        DESTINATION ${{CMAKE_INSTALL_LIBEXECDIR}}/tt-metalium/{dst.relative_to(root)}
        COMPONENT ttnn-runtime
)

install(TARGETS {target} FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${{{up}_NANOBIND_SRCS}})
endif()
""")


# ---- the model's namespace folder


def namespace_files(mns: str, model: str) -> dict[str, str]:
    """The files of a new model namespace folder ttnn/ttnn/bringup/<mns>/."""
    init = f'''# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.{mns}: {model}'s forks, made for and tested with {model} only (ttnn/ttnn/bringup/INDEX.md, section
{mns}). No other model calls them; another model that needs one copies it (fork_op.py --from).

The C++ forks bind into the nanobind submodule ttnn._ttnn.operations.bringup.{mns} (namespace_nanobind.cpp) and ttnn's
auto-registration attaches them here as ttnn.bringup.{mns}.<op>. The Python forks (a ProgramDescriptor op in a
subfolder) are listed in PYTHON_OPS: ``ttnn.bringup.{mns}.<name>`` loads the subfolder on first use and registers the
function as a ttnn operation of that name. Nothing here imports at ``import ttnn`` time.
"""

NAMESPACE = "{mns}"
MODEL = "{model}"

# python name -> (fork folder in this namespace, function in its package)
PYTHON_OPS = {{
    {PY_BEGIN}
    {PY_END}
}}


def __getattr__(name):
    if name not in PYTHON_OPS:
        raise AttributeError(f"module {{__name__!r}} has no attribute {{name!r}}")
    import importlib

    import ttnn

    folder, fn = PYTHON_OPS[name]
    function = getattr(importlib.import_module(f"{{__name__}}.{{folder}}"), fn)
    op = ttnn.register_python_operation(name=f"{{__name__}}.{{name}}")(function)
    globals()[name] = op
    return op
'''
    nanobind = f"""// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Python bindings of {model}'s forks: the nanobind submodule ttnn._ttnn.operations.bringup.{mns} (bringup_nanobind.cpp
// makes it), attached as ttnn.bringup.{mns}. fork_op.py adds one declaration and one call per fork between the markers.

#include <nanobind/nanobind.h>

namespace nb = nanobind;

{BEGIN}
{END}

namespace ttnn::bringup::{mns} {{

void py_module(nb::module_& mod) {{
    {BEGIN}
    {END}
}}

}}  // namespace ttnn::bringup::{mns}
"""
    cmake = f"""# {model}'s forks (ttnn.bringup.{mns}.*; ttnn/ttnn/bringup/INDEX.md). Written by fork_op.py. Every subfolder with a
# CMakeLists.txt is one fork (target ttnn_op_bringup_{mns}_<folder>); ../CMakeLists.txt links them into
# TTNN::Ops::Bringup.
file(GLOB children RELATIVE ${{CMAKE_CURRENT_SOURCE_DIR}} ${{CMAKE_CURRENT_SOURCE_DIR}}/*/CMakeLists.txt)
list(SORT children)
set(targets "")
foreach(child ${{children}})
    get_filename_component(dir ${{child}} DIRECTORY)
    add_subdirectory(${{dir}})
    list(APPEND targets ttnn_op_bringup_{mns}_${{dir}})
endforeach()
set(BRINGUP_NAMESPACE_TARGETS ${{targets}} PARENT_SCOPE)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${{CMAKE_CURRENT_SOURCE_DIR}}/{MARKER})
endif()
"""
    return {"__init__.py": init, MARKER: nanobind, "CMakeLists.txt": cmake}


def index_header(mns: str, model: str) -> str:
    return f"### `ttnn.bringup.{mns}.*` ({mns}/): {model}"


def _index_section(lines: list[str], mns: str, model: str) -> int:
    """The line of the model's INDEX.md section header, made before "## Retired forks" (else at the end) if missing."""
    head = f"### `ttnn.bringup.{mns}.*`"
    at = next((i for i, ln in enumerate(lines) if ln.startswith(head)), None)
    if at is None:
        at = next((i for i, ln in enumerate(lines) if ln.startswith("## Retired forks")), len(lines))
        lines[at:at] = [index_header(mns, model), ""]
    return at


def index_add(here: Path, mns: str, model: str, entry: str = "") -> None:
    """Add ``entry`` at the end of the model's INDEX.md section (the section is made when missing)."""
    idx = here / "INDEX.md"
    lines = idx.read_text().splitlines() if idx.exists() else ["# Derived TTNN ops (bring-up forks)", ""]
    at = _index_section(lines, mns, model)
    end = next((i for i in range(at + 1, len(lines)) if lines[i].startswith(("## ", "### "))), len(lines))
    body = [ln for ln in lines[at + 1 : end] if ln.strip()] + (entry.rstrip("\n").splitlines() if entry else [])
    lines[at + 1 : end] = [""] + body + ([""] if body and end < len(lines) else [])
    idx.write_text("\n".join(lines).rstrip("\n") + "\n")


def ensure_namespace(here: Path, mns: str, model: str) -> bool:
    """Create ttnn/ttnn/bringup/<mns>/ and its registration (bringup_nanobind.cpp submodule, INDEX.md section) once."""
    d = here / mns
    if (d / MARKER).is_file():
        return False
    d.mkdir(parents=True, exist_ok=True)
    for f, body in namespace_files(mns, model).items():
        (d / f).write_text(body)
    reg = here / "bringup_nanobind.cpp"
    t = reg.read_text()
    if f"ttnn::bringup::{mns}::py_module" not in t:
        if t.count(NS_BEGIN) != 2:
            sys.exit(f"{reg}: no '{NS_BEGIN}' markers; add the model namespace's submodule by hand")
        t = t.replace(
            NS_BEGIN + "\n",
            f"{NS_BEGIN}\nnamespace ttnn::bringup::{mns} {{\nvoid py_module(nb::module_& mod);\n}}\n",
            1,
        )
        t = t.replace(
            f"    {NS_BEGIN}\n",
            f"    {NS_BEGIN}\n"
            f"    {{\n"
            f'        auto sub = mod.def_submodule("{mns}", "{model}\'s forks (ttnn/ttnn/bringup/{mns})");\n'
            f"        ::ttnn::bringup::{mns}::py_module(sub);\n"
            f"    }}\n",
            1,
        )
        reg.write_text(t)
    index_add(here, mns, model)
    return True


def register_cpp(here: Path, mns: str, bns: str, bind: str) -> None:
    reg = here / mns / MARKER
    t = reg.read_text()
    t = t.replace(BEGIN + "\n", f"{BEGIN}\nnamespace {bns} {{\nvoid {bind}(nb::module_& mod);\n}}\n", 1)
    t = t.replace(f"    {BEGIN}\n", f"    {BEGIN}\n    ::{bns}::{bind}(mod);\n", 1)
    reg.write_text(t)


def register_python(here: Path, mns: str, ops: dict[str, tuple[str, str]]) -> None:
    init = here / mns / "__init__.py"
    t = init.read_text()
    rows = "".join(f'    "{k}": ("{f}", "{fn}"),\n' for k, (f, fn) in ops.items())
    t = t.replace(f"    {PY_BEGIN}\n", f"    {PY_BEGIN}\n{rows}", 1)
    init.write_text(t)


def python_ops(init: Path) -> dict[str, tuple[str, str]]:
    """PYTHON_OPS of a package __init__.py (ttnn/ttnn/bringup's, or a model namespace's)."""
    if not init.is_file():
        return {}
    for node in ast.parse(init.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PYTHON_OPS" for t in node.targets):
            return {k: tuple(v) for k, v in ast.literal_eval(node.value).items()}
    return {}


def model_of(root: Path, mns: str) -> str | None:
    """The model whose spec declares forks.namespace == mns (models/demos/*/bringup/spec.yaml), if any."""
    for spec in sorted((root / "models" / "demos").glob("*/bringup/spec.yaml")):
        m = re.search(r"^forks:\s*\{?\s*namespace:\s*(\w+)", spec.read_text(), re.M)
        if m and m.group(1) == mns:
            return spec.parent.parent.name
    return None


def own_names(src: Path, py_ops: dict) -> list[str]:
    """The Python names a bring-up source binds: its C++ ops, enums, classes, functions and submodules, its Python ops."""
    names = set(py_ops)
    for f in src.rglob("*_nanobind.cpp"):
        t = f.read_text()
        names |= set(re.findall(r'bind_function<\s*"(\w+)"', t))
        names |= set(re.findall(r'nb::(?:enum_|class_)<[^;]*?>\(\s*\w+,\s*"(\w+)"', t))
        names |= set(re.findall(r'\bmod\.def\(\s*"(\w+)"', t))
        names |= set(re.findall(r'def_submodule\(\s*"(\w+)"', t))
    return sorted(names, key=len, reverse=True)


def source_binds(here: Path, src: Path, src_ns: str | None, mns: str) -> list[tuple[str, str]]:
    """(namespace, bind function) the source registers (bringup_nanobind.cpp or its namespace's file), renamed into
    the model's C++ namespace; the bind functions defined in the source folder only."""
    reg = here / (f"{src_ns}/{MARKER}" if src_ns else "bringup_nanobind.cpp")
    calls = re.findall(r"^\s*::(ttnn::operations::bringup[\w:]*)::(bind_\w+)\(mod\);", reg.read_text(), re.M)
    defined = "\n".join(f.read_text() for f in src.rglob("*") if f.is_file() and f.suffix in CPP)
    out = []
    for bns, bind in calls:
        if re.search(r"\bvoid " + bind + r"\(", defined):
            new = (
                re.sub(r"\bbringup::" + re.escape(src_ns) + r"\b", f"bringup::{mns}", bns)
                if src_ns
                else bns.replace("ttnn::operations::bringup", f"ttnn::operations::bringup::{mns}", 1)
            )
            out.append((new, bind))
    return out


def index_consider(here: Path, src_rel: str) -> str | None:
    """The source's "Consider instead of" list in INDEX.md."""
    idx = here / "INDEX.md"
    if not idx.exists():
        return None
    for line in idx.read_text().splitlines():
        if "Consider instead of:" in line and re.search(r"->\s*" + re.escape(src_rel) + r"/README\.md", line):
            return line.split("Consider instead of:", 1)[1].rsplit("->", 1)[0].strip().rstrip(".")
    return None


def index_ops(here: Path, src_rel: str) -> str | None:
    """The callables the source's INDEX.md entry lists (the text before its folder), e.g. "`ttnn.bringup.mhc_pre`,
    `mhc_pre_xing`"."""
    idx = here / "INDEX.md"
    if not idx.exists():
        return None
    lines = idx.read_text().splitlines()
    for i, line in enumerate(lines):
        if re.search(r"->\s*" + re.escape(src_rel) + r"/README\.md", line):
            head = next((lines[j] for j in range(i, -1, -1) if lines[j].startswith("- `")), None)
            m = re.match(r"- (.*?) \(" + re.escape(src_rel) + r"[;)]", head or "")
            return m.group(1) if m else None
    return None


def leftover_refs(dst: Path, root: Path, pats: list[str]) -> list[str]:
    left = []
    rx = [re.compile(p) for p in pats]
    for f in sorted(dst.rglob("*")):
        if f.is_file() and f.suffix in TEXT | {""}:
            for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                if any(r.search(line) for r in rx):
                    left.append(f"  {f.relative_to(root)}:{i}: {line.strip()}")
    return left


def write_records(
    dst: Path, mns: str, name: str, model: str, task: str, origin: str, how: str, stock: str, py_was: str
) -> None:
    (dst / "CHANGELOG.md").write_text(
        f"# ttnn.bringup.{mns}.{name}\n\n"
        f"- Origin: {origin}\n"
        f"- Entered as: {how}\n"
        f"- Python: `ttnn.bringup.{mns}.*` (was `{py_was}`)\n"
        f"- Made for: {model} {task}\n\n"
        "Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::"
        f"{mns}`, CMake target `{target_of(mns, name)}`, kernel paths and includes pointing at this folder, Python "
        f"prefix `ttnn.bringup.{mns}.`.\n\n"
        "## Changes\n\n"
        "<!-- One entry per change, newest last:\n"
        "### <short title>\n"
        "- What: the change, and the switch or argument that turns it on.\n"
        "- Why: the symptom it fixes or the feature it adds.\n"
        f"- Needed by: {model} <task>\n"
        "- Files: <paths inside this folder>\n"
        "-->\n"
    )
    # the sections models/demos/common/bringup/testing/ops_lint.py SECTIONS checks (F113), plus the origin
    (dst / "README.md").write_text(
        f"# ttnn.bringup.{mns}.{name}\n\n"
        f"Made for and tested with {model} only (no other model calls it; one that needs it copies it).\n\n"
        f"## Origin\n{origin}. Entered as: {how}.\n\n"
        f"## What it does\nWhat `{stock}` does, plus only what this copy adds or fixes for {model}.\n\n"
        f"## Consider it instead of\n`{stock}`, when <the case this op serves>.\n\n"
        "## Options\n<every option: default, one line each>\n\n"
        "## Measured\nnot measured\n\n"
        "## Limits\n<meshes, dtypes, layouts it refuses or was never tested on; known test failures>\n\n"
        "## How to call\n<one minimal call; the tests in tests/>\n\n"
        f"## Used by\n{model} ({task})\n\n"
        "## History\nCHANGELOG.md\n"
    )


def fork_stock(a, root: Path, here: Path, mns: str, model: str) -> tuple[Path, list[str]]:
    src = (root / a.source).resolve()
    name = a.name or src.name
    dst = here / mns / name
    own_target = (src / "CMakeLists.txt").is_file()
    if not own_target and not any((d / "CMakeLists.txt").is_file() for d in src.parents if d != root):
        sys.exit(f"{src} is not in a C++ op target (no CMakeLists.txt in it or above it)")
    if dst.exists():
        sys.exit(f"{dst.relative_to(root)} exists: extend that copy (INDEX.md, section {mns}) instead")
    src_inc = str(src.relative_to(root / "ttnn" / "cpp"))  # ttnn/operations/.../<op>
    ns = "::".join(src_inc.split("/")[:-1])  # ttnn::operations::experimental::deepseek_prefill
    py_prefix = "ttnn." + ".".join(src_inc.split("/")[2:-1]) + "."  # ttnn.experimental.deepseek_prefill.
    sha = git(root, "rev-parse", a.source_sha or "HEAD")
    ensure_namespace(here, mns, model)

    for f in sorted(src.rglob("*")):
        if f.is_dir() or "__pycache__" in f.parts:
            continue
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix in TEXT or f.name == "CMakeLists.txt":
            out.write_text(rewrite(f.read_text(), f, src, dst, src_inc, ns, py_prefix, name, mns, root))
        else:
            shutil.copy2(f, out)

    isolate_namespaces(dst, f"bringup::{mns}")
    if not own_target:
        write_cmake(dst, target_of(mns, name), alias_of(mns, name), root)
    add_unlisted_sources(dst, target_of(mns, name))
    fix_relative_includes(src, dst)
    left = leftover_refs(dst, root, [re.escape(ns), re.escape(src_inc.rsplit("/", 1)[0] + "/")])

    hpp = next(dst.glob("*_nanobind.hpp"), None)
    found = []
    for m in re.finditer(
        r"namespace (ttnn::operations::bringup::" + mns + r"\b[\w:]*) \{(.*?)\n\}",
        hpp.read_text() if hpp else "",
        re.S,
    ):
        found += [
            (m.group(1), f) for f in re.findall(r"void (bind_\w+)\(\s*(?:::)?(?:nb|nanobind)::module_", m.group(2))
        ]
    if not found:
        sys.exit(f"no bind_* function in a ttnn::operations::bringup::{mns}... namespace of {hpp}; register it by hand")
    bns, bind = found[-1]  # the domain-level wrapper when there is one, else the op's own detail::bind_*
    register_cpp(here, mns, bns, bind)

    # The source op's own tests, run in place against the fork (testing/fork_source.py): the swap map is known here;
    # the test selection is the forking agent's (skill bringup-fork-op, "Carry the source op's tests").
    ops = sorted(
        {m for f in dst.glob("*_nanobind.cpp") for m in re.findall(r'bind_function<\s*"(\w+)"', f.read_text())}
    )
    enums = sorted(
        {m for f in dst.glob("*_nanobind.cpp") for m in re.findall(r'nb::enum_<\w+>\(\s*\w+,\s*"(\w+)"', f.read_text())}
    )
    (dst / "tests").mkdir(exist_ok=True)
    swap = "".join(f"  {py_prefix}{o}: ttnn.bringup.{mns}.{o}\n" for o in ops)
    swap += "".join(
        f"  # ttnn.{e}: ttnn.bringup.{mns}.{e}   (enum: check where the source's tests take it from)\n" for e in enums
    )
    (dst / "tests" / "source.yaml").write_text(
        f"# The source op's own tests, run in place against this fork (models/demos/common/bringup/testing/fork_source.py).\n"
        f'# Best-effort selection: see the bringup-fork-op skill, "Carry the source op\'s tests".\n'
        f"upstream_sha: {sha}\nswap:\n{swap}tests: []\n"
    )
    stock = f"{py_prefix}{name}"  # the source's Python name (the folder names the op)
    origin = f"forked from stock TTNN `{src.relative_to(root)}` @ `{sha}`"
    write_records(dst, mns, name, model, a.task, origin, "a fork of the stock op", stock, f"{py_prefix}*")
    index_add(
        here,
        mns,
        model,
        f"- `ttnn.bringup.{mns}.{name}` ({mns}/{name}): fork of `{stock}` (fill in what it adds).\n"
        f"  Consider instead of: {stock}. -> {mns}/{name}/README.md\n",
    )
    print(f"forked {src.relative_to(root)} -> {dst.relative_to(root)} (source {sha[:11]}), bind {bns}::{bind}")
    return dst, left


def fork_bringup(a, root: Path, here: Path, mns: str, model: str) -> tuple[Path, list[str]]:
    src = (root / a.src_from).resolve()
    try:
        src_rel = str(src.relative_to(here))
    except ValueError:
        sys.exit(f"--from {a.src_from}: not a bring-up op folder under {FORKS_REL}")
    parts = src_rel.split("/")
    if not src.is_dir() or parts[0] in NOT_OPS or (src / MARKER).is_file():
        sys.exit(f"--from {a.src_from}: not a bring-up op folder (ttnn/ttnn/bringup/<op> or <ns>/<op>)")
    if len(parts) == 1:
        src_ns = None
    elif len(parts) == 2 and (here / parts[0] / MARKER).is_file():
        src_ns = parts[0]
    else:
        sys.exit(f"--from {a.src_from}: not a bring-up op folder (ttnn/ttnn/bringup/<op> or <ns>/<op>)")
    if src_ns == mns:
        sys.exit(f"--from {a.src_from}: already {mns}'s own op: extend it there")
    old = parts[-1]
    name = a.name or old
    dst = here / mns / name
    if dst.exists():
        sys.exit(f"{dst.relative_to(root)} exists: extend that copy (INDEX.md, section {mns}) instead")
    sha = git(root, "rev-parse", a.source_sha or "HEAD")
    parent_init = (here / src_ns / "__init__.py") if src_ns else (here / "__init__.py")
    py_ops = {k: (f, fn) for k, (f, fn) in python_ops(parent_init).items() if f == old}
    cm = src / "CMakeLists.txt"
    m = re.search(r"add_library\((\S+) \$\{LIB_TYPE\}\)", cm.read_text()) if cm.is_file() else None
    old_target = m.group(1) if m else None
    own = own_names(src, py_ops)
    if (src / "__init__.py").is_file() and name in own:
        sys.exit(f"--name {name}: the copy is a Python package; named as its op {name} it would shadow the op")
    binds = source_binds(here, src, src_ns, mns) if cm.is_file() else []
    if cm.is_file() and not binds:
        sys.exit(
            f"no registration of {src_rel} found ({'bringup_nanobind.cpp' if not src_ns else MARKER}); copy by hand"
        )
    ensure_namespace(here, mns, model)

    for f in sorted(src.rglob("*")):
        if f.is_dir() or "__pycache__" in f.parts or f.relative_to(src) in (Path("README.md"), Path("CHANGELOG.md")):
            continue
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix in TEXT | {".yaml", ".yml"} or f.name == "CMakeLists.txt":
            out.write_text(
                rewrite_bringup(
                    f.read_text(), f, src_rel, src_ns, mns, name, old_target, own, (src / "__init__.py").is_file()
                )
            )
        else:
            shutil.copy2(f, out)
    fix_relative_includes(src, dst)
    if cm.is_file():
        isolate_namespaces(dst, f"bringup::{mns}", skip_kernels=True)
        for bns, bind in binds:
            register_cpp(here, mns, bns, bind)
    if py_ops:
        register_python(here, mns, {k: (name, fn) for k, (_f, fn) in py_ops.items()})
    pats = [
        r"ttnn/ttnn/bringup/(?!" + re.escape(mns) + r"/)",
        r"(?<![\w.])ttnn\.bringup\.(?!" + re.escape(mns) + r"\b)",
    ]
    left = leftover_refs(dst, root, pats)

    kind = f"{src_ns}'s copy" if src_ns else "the legacy flat fork"
    origin = f"copied from {kind} `{FORKS_REL / src_rel}` @ `{sha}`"
    how = "a copy used as-is" if a.as_is else "a copy to extend"
    stock = index_consider(here, src_rel) or "<the stock op>"
    first = stock.split(",")[0].split(";")[0].strip().strip("`")
    py_was = f"ttnn.bringup.{src_ns}.*" if src_ns else "ttnn.bringup.*"
    write_records(dst, mns, name, model, a.task, origin, how, first, py_was)
    ops = index_ops(here, src_rel) or f"`ttnn.bringup.{name}`"
    old_prefix = f"`ttnn.bringup.{src_ns}." if src_ns else "`ttnn.bringup."
    ops = ops.replace(old_prefix, f"`ttnn.bringup.{mns}.")
    index_add(
        here,
        mns,
        model,
        f"- {ops} ({mns}/{name}): {how} of `{FORKS_REL / src_rel}` (fill in what it does).\n"
        f"  Consider instead of: {stock}. -> {mns}/{name}/README.md\n",
    )
    print(
        f"copied {FORKS_REL / src_rel} -> {dst.relative_to(root)} (source {sha[:11]}, {how})"
        + (f", bind {', '.join(f'{b}::{f}' for b, f in binds)}" if binds else "")
        + (f", Python ops {sorted(py_ops)}" if py_ops else "")
    )
    stale = [p for p in ("tests/cases.py", "tests/source_baseline.json") if (dst / p).exists()]
    if stale:
        print(
            f"copied from the source, other models' records: {stale}: keep only {model}'s cases, re-record the baseline"
        )
    return dst, left


def main(argv=None, root: Path | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "source",
        nargs="?",
        help="a stock C++ op folder, e.g. ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/dispatch",
    )
    ap.add_argument(
        "--from",
        dest="src_from",
        help="an existing bring-up op to copy: ttnn/ttnn/bringup/<op> (legacy flat fork) or ttnn/ttnn/bringup/<ns>/<op>",
    )
    ap.add_argument("--model", required=True, help="the model's fork namespace (its spec's forks.namespace), e.g. ds41")
    ap.add_argument("--task", required=True, help="the task id that needs it")
    ap.add_argument("--name", help="folder name under ttnn/ttnn/bringup/<model> (default: the source folder's name)")
    ap.add_argument("--source-sha", help="commit the source was taken from (default: HEAD)")
    ap.add_argument("--as-is", action="store_true", help="--from: the copy is used unchanged (recorded in its README)")
    a = ap.parse_args(argv)
    root = Path(root or ROOT).resolve()
    here = root / FORKS_REL
    mns = a.model
    if not NS_RE.fullmatch(mns):
        sys.exit(
            f"--model {mns!r}: a model fork namespace is a short lower-case identifier (the spec's forks.namespace)"
        )
    if (here / mns).is_dir() and not (here / mns / MARKER).is_file():
        sys.exit(f"--model {mns}: ttnn/ttnn/bringup/{mns} is a legacy fork folder, not a model namespace")
    if bool(a.source) == bool(a.src_from):
        sys.exit("give one source: a stock op folder (positional) or --from <bring-up op folder>")
    if a.name and not re.fullmatch(r"[a-z][a-z0-9_]*", a.name):
        sys.exit(f"--name {a.name!r}: a lower-case identifier")
    model = model_of(root, mns)
    if model is None:
        print(f"note: no spec declares forks.namespace {mns} yet (models/demos/*/bringup/spec.yaml)")
        model = mns
    dst, left = (fork_bringup if a.src_from else fork_stock)(a, root, here, mns, model)
    if left:
        print("still referencing outside the copy (shared dependencies or other ops, check each):")
        print("\n".join(left))
    print(
        "next: clean the copy to what the model uses, make the change, fill CHANGELOG.md, README.md and the INDEX.md "
        "entry, ./build_metal.sh, run the copied tests"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
