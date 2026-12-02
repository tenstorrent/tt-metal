# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only check of unary_sfpu.py (the Python port of the C++ unary SFPU define generator). No device is opened.

  python ttnn/ttnn/operations/<op>/check_unary_sfpu.py [--tt-metal-root DIR] [--oracle] [--quiet]

(a) prints sfpu_defines(op, SAMPLE_PARAMS[op], dtype) for every ttnn.UnaryOpType, for bfloat16 and float32;
(b) cross-checks the port against the C++ text: the op-type tables (enum, is_parametrized_type, both switch
    functions' case labels, get_macro_definition), every emitted init/func string against the string literals of
    unary_op_utils.cpp (``{}`` placeholders as wildcards, so the text before the first '(' is checked too), and
    every include macro against sfpu_split_includes.h;
(c) checks normalize_activation on every name string_to_unary_with_param accepts and on UnaryWithParam /
    UnaryOpType / tuple / list inputs, against the stock binding and nanobind's implicit conversion;
(d) with --oracle: compiles a small C++ driver that calls the real get_defines<float> in build/lib/_ttnncpp.so and
    diffs the port against it over ~320k cases (needs clang++/g++; still host only, ~15 s).
Exit status 0 iff every check passes.
"""

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import ttnn

if __package__:
    from . import unary_sfpu as us
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import unary_sfpu as us

UNARY_DIR = "ttnn/cpp/ttnn/operations/eltwise/unary/common"
SPLIT_INCLUDES = "tt_metal/hw/inc/api/compute/eltwise_unary/sfpu_split_includes.h"
DTYPES = (("bf16", ttnn.bfloat16), ("fp32", ttnn.float32))


class Checks:
    def __init__(self):
        self.failures = []
        self.passed = 0

    def check(self, ok, what):
        if ok:
            self.passed += 1
        else:
            self.failures.append(what)
        return ok


def emit(op, dtype):
    try:
        return us.sfpu_defines(op, us.SAMPLE_PARAMS[op], dtype), None
    except (NotImplementedError, ValueError) as e:
        return None, e


def split(defines):
    init = defines["SFPU_OP_INIT_ACTIVATION"]
    func = defines["SFPU_OP_FUNC_ACTIVATION"]
    macros = sorted(k for k in defines if not k.startswith(("SFPU_OP_INIT_", "SFPU_OP_FUNC_")))
    return init, func, macros


# ---------------------------------------------------------------------------------------------------------------
# (a) table
# ---------------------------------------------------------------------------------------------------------------


def print_table(quiet):
    stats = {tag: {"ok": [], "empty": [], "raised": []} for tag, _ in DTYPES}
    rows = []
    for op in ttnn.UnaryOpType:
        for tag, dtype in DTYPES:
            defines, err = emit(op, dtype)
            if err is not None:
                stats[tag]["raised"].append(op.name)
                rows.append((op.name, tag, f"RAISES {type(err).__name__}: {err}", "", ""))
                continue
            init, func, macros = split(defines)
            stats[tag]["ok" if func else "empty"].append(op.name)
            rows.append((op.name, tag, init or '""', func or '""', ",".join(macros)))
    if not quiet:
        print("(a) sfpu_defines(op, SAMPLE_PARAMS[op], dtype), idst='gen_act_dst', id='ACTIVATION'")
        print(f"{'type':<22}{'dtype':<6}{'init':<44}{'func':<58}include macros")
        for name, tag, init, func, macros in rows:
            if func or macros:
                print(f"{name:<22}{tag:<6}{init:<44}{func:<58}{macros}")
            else:
                print(f"{name:<22}{tag:<6}{init}")
        print()
    return stats


# ---------------------------------------------------------------------------------------------------------------
# (b) cross-check against the C++ text
# ---------------------------------------------------------------------------------------------------------------


def function_body(src, signature_regex):
    """Text of the first function whose signature matches, from its opening brace to the matching close."""
    m = re.search(signature_regex, src)
    assert m, signature_regex
    start = src.index("{", m.end() - 1)
    depth = 0
    for i in range(start, len(src)):
        depth += {"{": 1, "}": -1}.get(src[i], 0)
        if depth == 0:
            return src[start : i + 1]
    raise AssertionError("unbalanced braces")


def case_labels(body):
    return set(re.findall(r"case UnaryOpType::(\w+)\s*:", body))


def cpp_templates(src):
    """Regexes of every C++ string literal mentioning 'tile' ({...} placeholders -> wildcard)."""
    out = []
    for lit in re.findall(r'"((?:[^"\\\n]|\\.)*)"', src):
        if "tile" not in lit:
            continue
        parts = re.split(r"(\{[^{}]*\})", lit.replace("{{", "\x00").replace("}}", "\x01"))
        rx = "".join(
            ".+?" if p.startswith("{") else re.escape(p.replace("\x00", "{").replace("\x01", "}")) for p in parts
        )
        out.append((lit, re.compile(rx)))
    return out


def check_cpp_text(root, c, quiet):
    cpp = (root / UNARY_DIR / "unary_op_utils.cpp").read_text()
    hpp = (root / UNARY_DIR / "unary_op_utils.hpp").read_text()
    types_hpp = (root / UNARY_DIR / "unary_op_types.hpp").read_text()
    split_h = (root / SPLIT_INCLUDES).read_text()

    # Op-type tables vs the C++ (catches an upstream change that the port has not picked up).
    enum_body = function_body(types_hpp, r"enum class UnaryOpType\s*\{")
    cpp_enum = re.findall(r"^\s*(\w+)\s*,", enum_body[1:-1], flags=re.M)
    c.check(tuple(cpp_enum) == us.CPP_UNARY_OP_TYPES, f"UnaryOpType enum changed in C++: {cpp_enum}")
    py_enum = [(m.name, m.value) for m in ttnn.UnaryOpType]
    c.check(
        py_enum == [(n, i) for i, n in enumerate(us.CPP_UNARY_OP_TYPES)],
        "ttnn.UnaryOpType names/values differ from CPP_UNARY_OP_TYPES",
    )
    c.check(
        case_labels(function_body(hpp, r"bool is_parametrized_type\(T val\)\s*\{")) == us.PARAMETRIZED_TYPES,
        "is_parametrized_type differs from PARAMETRIZED_TYPES",
    )
    param_body = function_body(cpp, r"get_op_init_and_func_parameterized\([^)]*\)\s*\{")
    c.check(case_labels(param_body) == us.PARAMETERIZED_SWITCH_TYPES, "parameterized switch case labels changed")
    default_body = function_body(cpp, r"get_op_init_and_func_default\([^)]*\)\s*\{")
    c.check(case_labels(default_body) == us.DEFAULT_TYPES, "default switch case labels changed")
    macro_body = function_body(cpp, r"std::string get_macro_definition\(UnaryOpType op_type\)\s*\{")
    cpp_macros, pending = {}, []
    for label, ret in re.findall(r'case UnaryOpType::(\w+):|return "(\w+)";', macro_body):
        if label:
            pending.append(label)
        else:
            cpp_macros.update(dict.fromkeys(pending, ret))
            pending = []
    default_macro = re.search(r'default:\s*return "(\w+)"', macro_body).group(1)
    c.check(cpp_macros == us.MACRO_DEFINITIONS, "get_macro_definition differs from MACRO_DEFINITIONS")
    c.check(default_macro == us._DEFAULT_MACRO, "get_macro_definition default changed")
    tensor_types = (root / "tt_metal/api/tt-metalium/tensor/tensor_types.hpp").read_text()
    dt_body = function_body(tensor_types, r"enum class DataType\s*\{")
    cpp_dt = {n: int(v) for n, v in re.findall(r"(\w+)\s*=\s*(\d+)", dt_body)}
    c.check(cpp_dt == us.CPP_DATATYPE_VALUES, "DataType enum values changed")
    c.check({m.name: m.value for m in ttnn.DataType} == us.CPP_DATATYPE_VALUES, "ttnn.DataType values differ")

    # Every emitted init/func (all op types x {sample params, no params} x every dtype) comes from a C++ literal.
    templates = cpp_templates(cpp)
    prefixes = [re.compile(rx.pattern.split(r"\(", 1)[0]) for _, rx in templates]
    seen, unmatched, bad_prefix, macros_used = set(), [], [], set()
    for op in ttnn.UnaryOpType:
        for params in {us.SAMPLE_PARAMS[op], ()}:
            for dtype in [None, *ttnn.DataType]:
                try:
                    defines = us.sfpu_defines(op, params, dtype)
                except (NotImplementedError, ValueError):
                    continue
                init, func, macros = split(defines)
                macros_used.update(macros)
                for s in (init, func):
                    if not s or s in seen:
                        continue
                    seen.add(s)
                    if not any(rx.fullmatch(s) for _, rx in templates):
                        unmatched.append(s)
                pre = func.split("(", 1)[0]
                if func and not any(p.fullmatch(pre) for p in prefixes):
                    bad_prefix.append(func)
    c.check(not unmatched, f"emitted strings with no matching C++ literal: {unmatched}")
    c.check(not bad_prefix, f"func prefixes (text before '(') not in the C++: {bad_prefix}")
    all_macros = set(us.MACRO_DEFINITIONS.values()) | {us._DEFAULT_MACRO}
    c.check(macros_used <= all_macros, f"unexpected include macros: {macros_used - all_macros}")
    missing_h = sorted(m for m in all_macros if not re.search(rf"#ifdef\s+{m}\b", split_h))
    c.check(not missing_h, f"include macros missing from sfpu_split_includes.h: {missing_h}")
    missing_cpp = sorted(m for m in all_macros if f'"{m}"' not in cpp)
    c.check(not missing_cpp, f"include macros missing from unary_op_utils.cpp: {missing_cpp}")
    if not quiet:
        print(
            f"(b) {len(seen)} distinct init/func strings each match a unary_op_utils.cpp literal; "
            f"{len(all_macros)} include macros all in {SPLIT_INCLUDES}"
        )
    return cpp


# ---------------------------------------------------------------------------------------------------------------
# (c) normalize_activation
# ---------------------------------------------------------------------------------------------------------------


def stock_convert(act):
    """What stock does with fused_activation=act: nanobind's implicit conversion to std::optional<UnaryWithParam>,
    observed through a host-only struct with such a field. None if stock rejects it."""
    try:
        cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(1, 1),
            in0_block_w=1,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=1,
            per_core_N=1,
            fuse_batch=False,
            fused_activation=act,
            mcast_in0=False,
        )
    except TypeError:
        return None
    fa = cfg.fused_activation
    return fa.op_type, tuple(fa.params)


def norm_or_none(act):
    try:
        return us.normalize_activation(act)
    except ValueError:
        return None


def check_normalize(cpp, c, quiet):
    s2u = ttnn._ttnn.activation.string_to_unary_with_param
    body = function_body(cpp, r"UnaryWithParam string_to_unary_with_param\(const std::string& name\)\s*\{")
    names = re.findall(r'if \(name == "(\w+)"\)', body)
    c.check(len(names) > 20, f"parsed only {len(names)} names from string_to_unary_with_param")
    for name in names:
        uwp = s2u(name)
        norm = us.normalize_activation(name)
        c.check(norm == (uwp.op_type, tuple(uwp.params)), f"normalize_activation({name!r}) = {norm}")
        try:
            defines = us.sfpu_defines(*norm, ttnn.bfloat16)
            c.check(bool(defines["SFPU_OP_FUNC_ACTIVATION"]), f"activation {name!r} emits nothing for bf16")
        except (NotImplementedError, ValueError) as e:
            c.check(False, f"activation {name!r} raises for bf16: {e}")
    for bad in ("not_an_activation", "GELU", " relu", ""):
        try:
            us.normalize_activation(bad)
            c.check(False, f"normalize_activation({bad!r}) did not raise")
        except ValueError as e:
            c.check(str(e) == f"Unknown unary op: {bad}", f"normalize_activation({bad!r}) message: {e}")
    c.check(us.normalize_activation(None) is None, "normalize_activation(None) is not None")

    # Every op type, in every form; the result must equal stock's implicit conversion of the same object.
    U = ttnn.UnaryOpType
    accepted = rejected = 0
    for op in U:
        forms = [
            (op, (op, ())),
            (ttnn.UnaryWithParam(op), (op, ())),
            (ttnn.UnaryWithParam(op, 1.5), (op, (1.5,))),
            (ttnn.UnaryWithParam(op, -1.0, 2.0), (op, (-1.0, 2.0))),
            ((op, 0.5), (op, (0.5,))),
            ([op, 0.25], (op, (0.25,))),
            ((op, 2), (op, (2.0,))),
            ((op, True), (op, (1.0,))),
            ((op, 0.1), (op, (struct.unpack("<f", struct.pack("<f", 0.1))[0],))),
        ]
        for act, expected in forms:
            got = norm_or_none(act)
            c.check(got == expected, f"normalize_activation({act!r}) = {got}, expected {expected}")
            if not isinstance(act, ttnn.UnaryWithParam):
                c.check(stock_convert(act) == expected, f"stock conversion of {act!r} != {expected}")
            accepted += 1
    for act in [
        (U.GELU,),
        (U.HARDTANH, -1.0, 1.0),
        (U.GELU, None),
        (U.GELU, "1"),
        ("gelu", 1.0),
        2.5,
        object(),
        [],
        ttnn._ttnn.activation.EltwiseUnaryWithParam(U.RELU),
        {U.GELU: 1.0},
    ]:
        c.check(norm_or_none(act) is None, f"normalize_activation({act!r}) should raise ValueError")
        c.check(stock_convert(act) is None, f"stock accepts {act!r} but normalize_activation rejects it")
        rejected += 1
    # nanobind quirks stock accepts (valid enum ints, other 2-sequences): accepted identically.
    for act in [2, (2, 1.0), range(2), (U.GELU, 2**40), (U.GELU, float("nan"))]:
        got, stock = norm_or_none(act), stock_convert(act)
        same = got == stock or (got and stock and got[0] == stock[0] and repr(got[1]) == repr(stock[1]))
        c.check(stock is not None and same, f"normalize_activation({act!r}) = {got}, stock gives {stock}")
        accepted += 1
    if not quiet:
        print(
            f"(c) normalize_activation: {len(names)} string names, {accepted} accepted and {rejected} rejected "
            "UnaryWithParam/UnaryOpType/tuple/list inputs, all identical to stock"
        )


# ---------------------------------------------------------------------------------------------------------------
# (d) optional oracle: the real get_defines<float>
# ---------------------------------------------------------------------------------------------------------------

ORACLE_CPP = r"""
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>
enum class OpType : int {};
enum class DType : int {};
using Map = std::map<std::string, std::string>;
using Fn = Map (*)(OpType, std::optional<std::span<const float>>, const std::string&, const std::string&,
                   std::optional<DType>);
int main(int argc, char** argv) {
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    Fn fn = reinterpret_cast<Fn>(dlsym(h, argv[2]));
    if (!fn) { std::fprintf(stderr, "dlsym: %s\n", dlerror()); return 2; }
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        int op, dt; std::string idst, id; size_t n;
        is >> op >> dt >> idst >> id >> n;
        std::vector<float> params(n);
        for (auto& p : params) { std::string hx; is >> hx; uint32_t b = std::stoul(hx, nullptr, 16); std::memcpy(&p, &b, 4); }
        std::optional<DType> dtype;
        if (dt >= 0) dtype = static_cast<DType>(dt);
        std::string out;
        try {
            out = "OK\t";
            for (auto& [k, v] : fn(static_cast<OpType>(op), std::span<const float>(params), id, idst, dtype))
                out += k + "=" + v + "\x1f";
        } catch (const std::exception& e) {
            out = "ERR\t";
            for (char ch : std::string(e.what())) out += ch == '\n' ? std::string("\\n") : std::string(1, ch);
        }
        std::cout << out << '\n' << std::flush;
    }
}
"""
GET_DEFINES_FLOAT_SYMBOL = (
    "_ZN4ttnn10operations5unary5utils11get_definesIfEESt3mapINSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEESA_"
    "St4lessISA_ESaISt4pairIKSA_SA_EEENS1_11UnaryOpTypeESt8optionalISt4spanIKNSt13type_identityIT_E4typeELm18446744"
    "073709551615EEERSE_SS_SJ_IN2tt8tt_metal8DataTypeEE"
)
# Ops that read params[1] without a (release-build) size check: the C++ is UB with one param, the port raises.
READS_PARAM1_UNCHECKED = {"SIGMOID", "SOFTPLUS", "XIELU", "TYPECAST", "CLAMP_TSS", "HARDTANH", "THRESHOLD", "POLYGAMMA"}


def f32_bits(x):
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0x7F800000 if x > 0 else 0xFF800000


def run_oracle(root, c, quiet):
    lib = root / "build/lib/_ttnncpp.so"
    if not lib.exists():
        c.check(False, f"--oracle: {lib} not found")
        return
    singles = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 2.5, -2.5, 4.0, 6.0, 0.1, -29.5, 255.0, 256.0, 65535.0, 65536.0]
    singles += [1e7, 16777216.0, 2.0**31, -(2.0**31), 2.0**32, 1e19, -1e19, 3e38, 1e-45, 1e-5]
    singles += [float("nan"), float("inf"), -float("inf")]
    pairs = [(4.0, 0.0), (4.0, 1.0), (2.0, 1.0), (3.0, 0.0), (0.0, 1.0), (1.0, 0.0), (7.0, 5.0), (-1.0, 0.0)]
    pairs += [(18.0, 0.0), (1.0, 2.0), (1.0, 3.0), (-1.0, 1.0), (1.0, 20.0), (0.5, -1.0), (float("nan"), 0.0)]
    cases = []
    for op in ttnn.UnaryOpType:
        psets = [(), us.SAMPLE_PARAMS[op], (1.0, 0.0, 5.0)] + [(s,) for s in singles] + pairs
        for dtype in [None, *ttnn.DataType]:
            for ps in psets:
                if not (op.name in READS_PARAM1_UNCHECKED and len(ps) == 1):
                    cases.append((op, dtype, ps))
    for b in range(0, 1 << 32, 99991):  # a sweep of float32 bit patterns through the {} float formatter and casts
        x = struct.unpack("<f", struct.pack("<I", b))[0]
        for name, dtype in (("SQRT", ttnn.bfloat16), ("GELU", ttnn.bfloat16), ("ROUND", ttnn.bfloat16)):
            cases.append((ttnn.UnaryOpType[name], dtype, (x,)))
        cases.append((ttnn.UnaryOpType.UNARY_GT, ttnn.int32, (x,)))
        cases.append((ttnn.UnaryOpType.HARDSHRINK, ttnn.bfloat16, (x,)))

    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp) / "oracle.cpp", Path(tmp) / "oracle"
        src.write_text(ORACLE_CPP)
        cxx = [os.environ.get("CXX")] if os.environ.get("CXX") else ["clang++-20", "clang++", "g++"]
        for compiler in cxx:
            try:
                build = subprocess.run(
                    [compiler, "-std=c++20", "-O1", str(src), "-o", str(exe), "-ldl"], capture_output=True
                )
            except FileNotFoundError:
                continue
            if build.returncode == 0:
                break
        else:
            c.check(False, "--oracle: could not compile the C++ driver")
            return
        lines = [
            f"{op.value} {-1 if dt is None else dt.value} gen_act_dst ACTIVATION {len(ps)} "
            + " ".join(f"{f32_bits(p):08x}" for p in ps)
            for op, dt, ps in cases
        ]
        env = dict(os.environ, TT_METAL_DISABLE_BACKTRACE="1")
        res = subprocess.run(
            [str(exe), str(lib), GET_DEFINES_FLOAT_SYMBOL],
            input="\n".join(lines) + "\n",
            capture_output=True,
            text=True,
            env=env,
        )
    outs = [line for line in res.stdout.split("\n") if line.startswith(("OK\t", "ERR\t"))]
    if not c.check(len(outs) == len(cases), f"--oracle: got {len(outs)} results for {len(cases)} cases"):
        return
    mismatches = []
    for (op, dt, ps), out in zip(cases, outs):
        kind, payload = out.split("\t", 1)
        try:
            got = ("OK", us.sfpu_defines(op, ps, dt))
        except (NotImplementedError, ValueError) as e:
            got = ("ERR", str(e))
        if kind == "OK":
            want = ("OK", dict(kv.split("=", 1) for kv in payload.split("\x1f") if kv))
        else:
            what = payload.replace("\\n", "\n")
            want = ("ERR", what.split("info:\n", 1)[1].rstrip("\n") if "info:\n" in what else what)
        if got != want:
            mismatches.append(f"{op.name} {dt} {ps}: C++ {want} / port {got}")
    c.check(not mismatches, f"--oracle: {len(mismatches)} mismatches, e.g. {mismatches[:5]}")
    if not quiet:
        print(
            f"(d) oracle: {len(cases)} cases diffed against the real get_defines<float>, {len(mismatches)} mismatches"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tt-metal-root", type=Path, default=Path(__file__).resolve().parents[4])
    ap.add_argument("--oracle", action="store_true", help="also diff against the real C++ (compiles a driver)")
    ap.add_argument("--quiet", action="store_true", help="print only the summary")
    args = ap.parse_args()
    root = args.tt_metal_root.resolve()
    c = Checks()

    stats = print_table(args.quiet)
    cpp = check_cpp_text(root, c, args.quiet)
    check_normalize(cpp, c, args.quiet)
    if args.oracle:
        run_oracle(root, c, args.quiet)

    float_types = us.float_activation_types()
    print()
    print(f"ported from tt-metal {us.PORTED_FROM_COMMIT}; HEAD of {root} is ", end="")
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    print(head.stdout.strip() or "unknown")
    print(f"op types: {len(ttnn.UnaryOpType)} in ttnn.UnaryOpType, {len(us.CPP_UNARY_OP_TYPES)} ported")
    for tag, _ in DTYPES:
        s = stats[tag]
        print(f"  {tag}: {len(s['ok'])} emit an SFPU call, {len(s['empty'])} emit nothing {s['empty']}, ", end="")
        print(f"{len(s['raised'])} raise {s['raised']}")
    print(f"float_activation_types(): {len(float_types)}")
    print(f"checks: {c.passed} passed, {len(c.failures)} failed")
    for f in c.failures[:50]:
        print(f"  FAIL: {f}")
    print("PASS" if not c.failures else "FAIL")
    return 0 if not c.failures else 1


if __name__ == "__main__":
    sys.exit(main())
