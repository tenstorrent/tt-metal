"""Offline compile check of tt-metal kernels (no device): replays the JIT compiler command (compile only, no link)
for compute (3 TRISCs) or data-movement kernels, so a typo does not cost a device job and a board reset.

python -m ...tt.moe.kcheck compute KERNEL.cpp --ct 0,1,2 [--define NAME=VAL] [--named a=1,b=2]
python -m ...tt.moe.kcheck ncrisc|brisc KERNEL.cpp --ct ... ; for a TensorAccessorArgs of an interleaved DRAM tensor
pass the two words 2,PAGE_BYTES.
The command template is the JIT's trisc command line (tt_metal/jit_build), saved in kcheck_cmd.txt next to this file.
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TT = HERE.parents[4]
DESC = """#pragma once
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_PACK)
#include "llk_defs.h"
constexpr ckernel::MathFidelity MATH_FIDELITY = static_cast<ckernel::MathFidelity>(2);
constexpr bool APPROX = false;
#endif
"""


def base_cmd():
    cmd = (HERE / "kcheck_cmd.txt").read_text().strip()
    cmd = re.sub(r" -o \S+", "", cmd)
    cmd = re.sub(r" -MF \S+", "", cmd)
    cmd = re.sub(r" -MMD", "", cmd)
    cmd = re.sub(r" -flto=1 -flto-partition=one", "", cmd)
    cmd = re.sub(r" -include \S+pch.h", "", cmd)
    cmd = re.sub(r" -DKERNEL_COMPILE_TIME_ARGS=\S+", "", cmd)
    cmd = re.sub(r' -DFULL_KERNEL_NAME=\S+', "", cmd)
    for d in ("PROCESSOR_INDEX", "UCK_CHLKC_\\w+", "COMPILE_FOR_TRISC"):
        cmd = re.sub(rf" -D{d}(=\S+)?", "", cmd)
    cmd = cmd.replace(str(TT / "tt_metal/hw/firmware/src/tt-1xx/trisck.cc"), "")
    return shlex.split(cmd)


def descriptors(src_dir: Path):
    """chlkc_descriptors.h of any compute kernel the JIT built before (the CB format tables), else a minimal one."""
    import glob

    for p in glob.glob(os.path.expanduser("~/.cache/tt-metal-cache/*/kernels/*/*/chlkc_descriptors.h")):
        t = Path(p).read_text()
        if "unpack_src_format" in t and "pack_dst_format" in t and "MATH_FIDELITY" in t:
            return t
    return DESC


def run(kind, src, ct, defines, named=()):
    src = str(Path(src).resolve())
    cmd0 = base_cmd()
    out = []
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "defines_generated.h").write_text("#pragma once\n" + "".join(f"#define {k} {v}\n" for k, v in defines))
        (d / "chlkc_descriptors.h").write_text(descriptors(d))
        common = [f"-DKERNEL_COMPILE_TIME_ARGS={ct}", '-DFULL_KERNEL_NAME="kcheck/0/"']
        if named:  # named compile-time args: the JIT force-includes a header defining the map
            m = ",".join('{"%s",%s}' % (k, v) for k, v in named)
            (d / "named_ct.h").write_text(f"#pragma once\n#define KERNEL_COMPILE_TIME_ARG_MAP {m}\n")
            common += ["-include", str(d / "named_ct.h")]
        if kind == "compute":
            for i, (u, f) in enumerate([("UNPACK", "unpack"), ("MATH", "math"), ("PACK", "pack")]):
                (d / f"chlkc_{f}.cpp").write_text(
                    f'#define TRISC_{u}\n#include "defines_generated.h"\nvoid kernel_main();\n#include "{src}"\n')
                w = d / f"trisc{i}"
                w.mkdir()
                c = cmd0 + common + [f"-DPROCESSOR_INDEX={i + 2}", f"-DUCK_CHLKC_{u}", f"-DCOMPILE_FOR_TRISC={i}",
                                     "-c", "-o", str(w / "k.o"), str(TT / "tt_metal/hw/firmware/src/tt-1xx/trisck.cc")]
                r = subprocess.run(c, cwd=w, capture_output=True, text=True)
                out.append((f"trisc{i}", r.returncode, r.stderr))
        else:
            (d / "kernel_includes.hpp").write_text(f'void kernel_main();\n#include "{src}"\n')
            w = d / kind
            w.mkdir()
            c = [x for x in cmd0 if x != "-mcpu=tt-bh-tensix"] + ["-mcpu=tt-bh"] + common
            if kind == "ncrisc":
                c += ["-DPROCESSOR_INDEX=1", "-DCOMPILE_FOR_NCRISC", "-DNOC_INDEX=1", "-DNOC_MODE=0"]
            else:
                c += ["-DPROCESSOR_INDEX=0", "-DCOMPILE_FOR_BRISC", "-DNOC_INDEX=0", "-DNOC_MODE=0"]
            c += [f"-D{k}={v}" for k, v in defines]
            c += ["-c", "-o", str(w / "k.o"), str(TT / f"tt_metal/hw/firmware/src/tt-1xx/{kind}k.cc")]
            r = subprocess.run(c, cwd=w, capture_output=True, text=True)
            out.append((kind, r.returncode, r.stderr))
    ok = True
    for name, rc, err in out:
        errs = [l for l in err.splitlines() if "error" in l]
        print(f"{Path(src).name} {name}: {'OK' if rc == 0 else 'FAIL'}")
        if rc:
            ok = False
            print("\n".join(errs[:15]) or err[-3000:])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["compute", "ncrisc", "brisc"])
    ap.add_argument("src")
    ap.add_argument("--ct", default="")
    ap.add_argument("--define", action="append", default=[])
    ap.add_argument("--named", default="", help="name=val,name=val (get_named_compile_time_arg_val)")
    a = ap.parse_args()
    defs = [tuple(x.split("=", 1)) if "=" in x else (x, "1") for x in a.define]
    named = [tuple(x.split("=", 1)) for x in a.named.split(",") if x]
    sys.exit(0 if run(a.kind, a.src, a.ct, defs, named) else 1)


if __name__ == "__main__":
    main()
