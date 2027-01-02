#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
End-to-end tests of extractor/hal_effects.h: what a HAL function does is taken from its
source, so changing the source changes the result and nothing in the tool.

They run the built extractor (extractor/llk_extract, or $LLK_EXTRACT) on a small HAL of
their own, and are skipped without one: run.sh or extractor/build.sh builds it.
Run: python -m pytest tests/test_hal_effects.py
"""

import json
import os
import subprocess
import sys

import pytest

TOOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [TOOL, os.path.join(TOOL, "tests")]

from llkaudit import hal as hal_mod
from llkaudit.checks.hal_coverage import HalCoverage
from llkaudit.factbase import FactBase
from test_checks import HAL_DEFINES, HW, word

EXTRACT = os.environ.get("LLK_EXTRACT") or os.path.join(
    TOOL, "extractor", "llk_extract"
)
pytestmark = pytest.mark.skipif(
    not os.access(EXTRACT, os.X_OK), reason="the extractor is not built"
)

HAL = """
#pragma once
using u32 = unsigned int;
extern "C" void __builtin_rvtt_ttinsn(volatile u32*, u32, u32, u32, u32);
#define TTI_INSN(w) __builtin_rvtt_ttinsn(nullptr, (w), 0, 0, 0)
#include "ckernel.h"
#include "outside.h"
namespace hal
{
enum class Unit : u32 { Math = 0x10, SrcA = 0x80, Cfg = 0x400 };
constexpr Unit operator|(Unit a, Unit b) { return Unit(u32(a) | u32(b)); }
enum class Release : unsigned char { None, A, B, Both };
inline void idle() { ckernel::pc_buf_base[1] = 0; }
constexpr u32 stall_word(u32 target, Unit on) { return (0xa2u << 24) + (target << 15) + u32(on); }

template <Unit On>
inline void stall() { TTI_INSN(stall_word(0x40, On)); }
inline void stall(Unit on) { TTI_INSN(stall_word(0x40, on)); }

template <Release R, u32 Row = 0>
inline void mvmul()
{
    static_assert(Row % 4 == 0);
    TTI_INSN((0x26u << 24) + (u32(R) << 22) + Row);
}
template <u32 Word>
inline void store(u32 v) { reinterpret_cast<volatile u32*>(0xffef0000)[Word] = v; }
template <typename F>
inline void record(F f) { idle(); f(); }
} // namespace hal
"""


# LLK code that is not of the HAL, and a header that is of neither.
COMMON = """
#pragma once
namespace ckernel
{
extern volatile unsigned* pc_buf_base;
inline void common_sync() { pc_buf_base[1] = 0; }
}
"""
OUTSIDE = """
#pragma once
#include "ckernel.h"
namespace outside { inline void sync() { ckernel::pc_buf_base[1] = 0; } }
"""


def extract(tmp_path, llk, hal=HAL):
    lib = tmp_path / "tt_llk_mini" / "llk_lib"
    (lib / "hal").mkdir(parents=True, exist_ok=True)
    (lib / "hal" / "hal.h").write_text(hal)
    common = tmp_path / "tt_llk_mini" / "common"
    common.mkdir(exist_ok=True)
    (common / "ckernel.h").write_text(COMMON)
    (tmp_path / "outside.h").write_text(OUTSIDE)
    (common.parent / "helper.h").write_text("inline void helper() { hal::idle(); }\n")
    path = lib / "llk_math_mini.h"
    path.write_text('#include "hal/hal.h"\n' + llk)
    flags = "-x c++-header --target=riscv32-unknown-elf -std=c++20".split()
    flags += [f"-I{common}", f"-I{tmp_path}"]
    run = subprocess.run(
        [EXTRACT, str(path), "--", "clang++", *flags], capture_output=True, text=True
    )
    assert run.returncode in (0, 1), run.stderr
    fb = FactBase.from_objects("blackhole", [json.loads(run.stdout)])
    fb.addr32 = dict(HAL_DEFINES)
    hal_mod.lower_with(fb, HW)
    return fb


def done(fb, function=None):
    """[what each HAL call does], in source order."""
    facts = [
        f
        for f in fb.facts
        if f.get("hal") and f["family"] != hal_mod.UNRESOLVED_FAMILY
        if function in (None, f["function"])
    ]
    return [
        f.get("text") or f.get("index_text")
        for f in sorted(facts, key=lambda f: f["off"])
    ]


def coverage(fb):
    return [(f.hint, f.function) for f in HalCoverage().run(fb)]


MATH_SRCA = "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD)"
MATH = "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH)"
SRCA = "TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCA_VLD)"
WAIT = "inline void f() { hal::stall<hal::Unit::Math | hal::Unit::SrcA>(); }\n"


def test_the_meaning_of_a_call_follows_the_hal_source(tmp_path):
    fb = extract(tmp_path, WAIT)
    assert done(fb) == [MATH_SRCA] and coverage(fb) == []
    changes = {
        # another body
        "TTI_INSN(stall_word(0x40, On)); }\ninline": "idle(); }\ninline",
        # another encoding, in a function it calls
        "+ u32(on); }": "+ (u32(on) & ~0x80u); }",
        # another enum value
        "Math = 0x10": "Math = 0x800",
    }
    want = ["tensix_sync"], [MATH], None
    for (old, new), expected in zip(changes.items(), want):
        assert HAL.count(old) == 1, old
        got = done(extract(tmp_path, WAIT, HAL.replace(old, new)))
        assert got != [MATH_SRCA] and (expected is None or got == expected), (new, got)


def test_a_new_or_renamed_function_needs_no_entry(tmp_path):
    renamed = HAL.replace("void stall()", "void hold()")
    fb = extract(tmp_path, WAIT.replace("stall<", "hold<"), renamed)
    assert done(fb) == [MATH_SRCA] and coverage(fb) == []
    new = (
        HAL + "namespace hal { inline void both() { idle(); mvmul<Release::A>(); } }\n"
    )
    fb = extract(tmp_path, "inline void f() { hal::both(); }\n", new)
    assert sorted(done(fb)) == ["TTI_MVMUL(p_setrwc::CLR_A, 0, 0, 0)", "tensix_sync"]
    # A function that is gone leaves a call that clang cannot resolve.
    fb = extract(tmp_path, WAIT, renamed)
    assert done(fb) == [] and coverage(fb) != []


def test_run_time_operands_stay_unknown(tmp_path):
    fb = extract(
        tmp_path,
        "inline void f(hal::Unit on) { hal::stall(on | hal::Unit::Math); }\n"
        "inline void g(bool b) { hal::stall(b ? hal::Unit::Math : hal::Unit::Math | hal::Unit::SrcA); }\n",
    )
    # The certain bit is known; the rest is reported. Of a choice, what both have counts.
    assert done(fb) == [MATH, MATH]
    assert coverage(fb) == [("HAL_OPERAND_UNRESOLVED", "f")]


def test_template_instances(tmp_path):
    fb = extract(
        tmp_path,
        "template <bool B> inline void f() { if constexpr (B) { hal::mvmul<hal::Release::A>(); } }\n"
        "template <hal::Release R> inline void g() { hal::mvmul<R>(); }\n"
        "template <hal::Unit On> inline void h() { hal::stall<On>(); }\n"
        "template <unsigned Row> inline void i() { hal::mvmul<hal::Release::B, Row>(); }\n"
        "template <unsigned N> inline void j() { static_assert(N > 1000); hal::idle(); }\n",
    )
    assert done(fb, "f") == ["TTI_MVMUL(p_setrwc::CLR_A, 0, 0, 0)"]
    # Every value of an enum; an enum of flags also takes combinations, so it is open.
    (g,) = done(fb, "g")
    assert all(f"CLR_{x}" in g for x in ("NONE", "A", "B", "AB")), g
    # Rows that the HAL rejects are not instances (Row % 4), and no check reads the row.
    (i,) = done(fb, "i")
    assert i == "TTI_MVMUL(p_setrwc::CLR_B, 0, 0, 0 /* or */ 4 /* or */ 8 /* or */ 16)"
    # No value that was tried is accepted: the call is reported.
    assert coverage(fb) == [
        ("HAL_OPERAND_UNRESOLVED", "h"),
        ("HAL_CALL_UNMODELED", "j"),
    ]


def test_values_of_an_open_parameter_come_from_the_callers(tmp_path):
    fb = extract(
        tmp_path,
        "template <unsigned W> inline void f(unsigned v) { hal::store<W>(v); }\n"
        "inline void g() { f<76>(1); f<77>(2); }\n",
    )
    assert done(fb, "f") == [
        "THCON_SEC0_REG3_Base_address_ADDR32",
        "THCON_SEC0_REG3_Base_cntx1_address_ADDR32",
    ]
    assert coverage(fb) == [("HAL_OPERAND_UNRESOLVED", "f")]
    # One value in use: others are possible, and what they lead to is not taken for a fact.
    fb = extract(
        tmp_path,
        "template <unsigned W> inline void f()\n{\n    hal::store<W>(0);\n"
        "    if constexpr (W == 0) { hal::idle(); }\n}\n"
        "inline void g() { f<76>(); }\n",
    )
    assert done(fb, "f") == ["THCON_SEC0_REG3_Base_address_ADDR32"]
    assert sorted(coverage(fb)) == [
        ("HAL_CALL_UNMODELED", "f"),
        ("HAL_OPERAND_UNRESOLVED", "f"),
    ]


def test_calls_in_a_lambda_and_through_a_helper(tmp_path):
    fb = extract(
        tmp_path,
        "constexpr hal::Unit both = hal::Unit::Math | hal::Unit::SrcA;\n"
        "template <typename T> inline void generic(T) { hal::idle(); hal::idle(); }\n"
        "inline void helper(hal::Unit on) { hal::stall(on); }\n"
        "inline void f()\n{\n    constexpr hal::Unit unit = hal::Unit::SrcA;\n"
        "    hal::record(\n        []\n        {\n            hal::stall<unit>();\n        });\n"
        "    helper(both);\n    generic(1);\n}\n",
    )
    # record() itself, then the call in the lambda at its own place, then the helper as the
    # one instruction it is, then the template, which has no facts of its own.
    calls = [f for f in fb.facts if f.get("hal") and f["function"] != "helper"]
    lines = [(f["line"], f.get("text") or f["name"]) for f in calls if f["line"]]
    assert sorted(lines)[:4] == [
        (8, "tensix_sync"),
        (11, SRCA),
        (13, MATH_SRCA),
        (14, "tensix_sync"),
    ], lines
    assert coverage(fb) == [("HAL_OPERAND_UNRESOLVED", "helper")]


def test_equal_calls_keep_their_places(tmp_path):
    """The optimizer must not merge them: each is a fact at its own line."""
    fb = extract(
        tmp_path,
        "inline void f(int i)\n{\n    switch (i)\n    {\n"
        + "".join(
            f"        case {i}: hal::mvmul<hal::Release::A>(); break;\n"
            for i in range(3)
        )
        + "        default: hal::idle();\n    }\n}\n",
    )
    lines = [f["line"] for f in fb.facts if f.get("hal")]
    assert sorted(lines) == [6, 7, 8, 9] and coverage(fb) == []


def test_code_that_is_not_understood_is_reported(tmp_path):
    odd = HAL + (
        "extern void elsewhere();\nnamespace hal {\n"
        'inline void fence() { asm volatile("fence"); }\n'
        'inline void custom(u32 v) { asm volatile(".insn %0" :: "r"(v)); }\n'
        'inline void raw(volatile u32* p, u32 v) { asm volatile("sw %0, (%1)" :: "r"(v), "r"(p)); }\n'
        "inline void leaves() { elsewhere(); }\n}\n"
    )
    fb = extract(
        tmp_path,
        "inline void a() { hal::fence(); }\n"
        "inline void b() { hal::custom(1); }\n"
        "inline void c() { hal::leaves(); }\n"
        "inline void d() { hal::raw(&ckernel::pc_buf_base[1], 0); }\n"
        "inline void e(volatile unsigned* p) { hal::raw(p, 0); }\n",
        odd,
    )
    assert done(fb) == ["tensix_sync"]
    assert [f for h, f in coverage(fb)] == ["b", "c", "e"]


def test_the_encoding_helper_agrees_with_clang(tmp_path):
    """The words the hermetic tests build are those the C++ macros build."""
    fb = extract(tmp_path, WAIT)
    (f,) = [f for f in fb.family("hal_effects") if f["name"] == "f"]
    ((called, effect),) = [i["effects"] for i in f["instances"]]
    assert called["k"] == "call"
    assert effect["value"] == [word("STALLWAIT", 0x40, 0x90)]


# Each case is one HAL effect in LLK code, in a form that is easy to lose: (HAL source to
# add, LLK source, what is expected). `expected` is the decoded facts, or REPORTED when the
# effect cannot be known and hal-coverage must say so.
REPORTED = "reported"
SYNC, MVMUL_A = ["tensix_sync"], ["TTI_MVMUL(p_setrwc::CLR_A, 0, 0, 0)"]
CALL = "inline void f() { hal::x(); }\n"
NEVER_SILENT = {
    # -- the body of what is called is not there
    "no body": ("void x();", CALL, REPORTED),
    "no body, template": (
        "template <int N> void x();",
        "inline void f() { hal::x<1>(); }",
        REPORTED,
    ),
    "no body, member": (
        "struct S { void x() const; }; inline constexpr S s {};",
        "inline void f() { hal::s.x(); }",
        REPORTED,
    ),
    "no body, extern C": ('extern "C" void x();', CALL, REPORTED),
    "no body, does not return": ("[[noreturn]] void x();", CALL, REPORTED),
    "no body, constructor": (
        "struct G { G(); };",
        "inline void f() { hal::G g; }",
        REPORTED,
    ),
    "no body, destructor": (
        "struct G { ~G(); };",
        "inline void f() { hal::G g; }",
        REPORTED,
    ),
    "no body, conversion": (
        "struct G { operator int() const; };",
        "inline int f(hal::G g) { return g; }",
        REPORTED,
    ),
    "no body, operator": (
        "struct G {}; void operator+(G, G);",
        "inline void f(hal::G g) { g + g; }",
        REPORTED,
    ),
    "no body, value used": (
        "u32 x();",
        "inline void f() { hal::idle(); hal::store<76>(hal::x()); }",
        REPORTED,
    ),
    "no body, behind a helper": (
        "void x();",
        "inline void h() { hal::x(); }\ninline void f() { h(); }",
        REPORTED,
    ),
    "no body, behind a generic helper": (
        "void x();",
        "template <typename T> inline void h(T) { hal::x(); }\ninline void f() { h(1); }",
        REPORTED,
    ),
    "body with an error": ("inline void x() { idle(); undeclared(); }", CALL, REPORTED),
    "body that lost a statement": (
        "inline void x() { int unused = 0; idle(; }",
        CALL,
        REPORTED,
    ),
    "no body, does not return, after another": (
        "[[noreturn]] void x();",
        "inline void f() { hal::idle(); hal::x(); }",
        SYNC,
    ),
    # -- the body is there but the call is not inlined
    "recursion": (
        "inline void x(int n) { idle(); if (n) { x(n - 1); } }",
        "inline void f(int n) { hal::x(n); }",
        REPORTED,
    ),
    "variadic": (
        "inline void x(int n, ...) { __builtin_va_list a; __builtin_va_start(a, n); idle(); __builtin_va_end(a); }",
        "inline void f() { hal::x(1, 2); }",
        REPORTED,
    ),
    "virtual": (
        "struct B { virtual void x() const; };",
        "inline void f(const hal::B& b) { b.x(); }",
        REPORTED,
    ),
    # -- the call goes through a pointer
    "pointer to a HAL function": (
        "",
        "inline void f() { void (*p)() = &hal::idle; p(); }",
        SYNC,
    ),
    "pointer that a helper gets": (
        "",
        "inline void h(void (*p)()) { p(); }\ninline void f() { h(&hal::idle); }",
        REPORTED,
    ),
    "pointer in the HAL": ("extern void (*x)();", CALL, REPORTED),
    "function passed to the HAL": (
        "",
        "inline void g() { ckernel::pc_buf_base[1] = 0; }\ninline void f() { hal::record(g); }",
        SYNC,
    ),
    "no body, object that is called": (
        "struct F { void operator()() const; }; inline constexpr F x {};",
        CALL,
        REPORTED,
    ),
    "instantiated elsewhere": (
        "template <int N> void x(); extern template void x<1>();",
        "inline void f() { hal::x<1>(); }",
        REPORTED,
    ),
    "weak": ("__attribute__((weak)) void x() { idle(); }", CALL, SYNC),
    # -- an effect that is not a volatile access, a word or a call
    "store that is not volatile": (
        "inline void x() { *reinterpret_cast<u32*>(0xffef0130) = 1; }",
        CALL,
        ["THCON_SEC0_REG3_Base_address_ADDR32"],
    ),
    "memcpy": (
        "inline void x(const u32* p) { __builtin_memcpy(reinterpret_cast<void*>(0xffef0130), p, 64); }",
        "inline void f(const unsigned* p) { hal::x(p); }",
        REPORTED,
    ),
    "atomic": (
        "inline void x() { __atomic_fetch_add(ckernel::pc_buf_base + 1, 1, 0); }",
        CALL,
        REPORTED,
    ),
    "atomic store": (
        "inline void x() { __atomic_store_n(ckernel::pc_buf_base + 1, 0, 5); }",
        CALL,
        SYNC,
    ),
    "target intrinsic": (
        "inline void x() { __builtin_riscv_pause(); }",
        CALL,
        REPORTED,
    ),
    "asm on one line": (
        'inline void x(volatile u32* p) { asm volatile("nop ; sw x0, 0(%0)" :: "r"(p)); }',
        "inline void f() { hal::x(ckernel::pc_buf_base + 1); }",
        REPORTED,
    ),
    "load from an unknown address": (
        "inline u32 x(volatile u32* p) { return *p; }",
        "inline void f(volatile unsigned* p) { hal::x(p); }",
        REPORTED,
    ),
    "load of the sync window": (
        "inline void x() { (void)ckernel::pc_buf_base[1]; }",
        CALL,
        REPORTED,
    ),
    # -- the effect is in code that the HAL uses, not in the HAL
    "common function called by the HAL": (
        "inline void x() { ckernel::common_sync(); }",
        CALL,
        SYNC,
    ),
    "function outside the LLK": ("inline void x() { outside::sync(); }", CALL, SYNC),
    # -- the LLK source issues or stores what the HAL gives it
    "word issued by the LLK": (
        "",
        "inline void f() { TTI_INSN(hal::stall_word(0x40, hal::Unit::SrcA)); }",
        ["TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCA_VLD)"],
    ),
    "store through a HAL reference": (
        "inline volatile u32& x() { return ckernel::pc_buf_base[1]; }",
        "inline void f() { hal::x() = 0; }",
        SYNC,
    ),
    "store through a HAL pointer": (
        "inline volatile u32* x() { return ckernel::pc_buf_base; }",
        "inline void f() { hal::x()[1] = 0; }",
        SYNC,
    ),
    "store through an unknown HAL pointer": (
        "volatile u32* x();",
        "inline void f() { *hal::x() = 0; }",
        REPORTED,
    ),
    "store through a plain pointer": (
        "inline void x(u32* p) { *p = 1; }",
        "inline void f(unsigned* p) { hal::x(p); }",
        REPORTED,
    ),
    "raw macro with a HAL operand": (
        "",
        "#define TTI_STALLWAIT(a, b) TTI_INSN((0xa2u << 24) + ((a) << 15) + (b))\ninline void f() { TTI_STALLWAIT(0x40, u32(hal::Unit::SrcA) + hal::stall_word(0, hal::Unit::Math) - (0xa2u << 24)); }",
        ["TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD)"],
    ),
    "macro of the HAL": (
        "}\n#define HAL_SYNC() (ckernel::pc_buf_base[1] = 0)\nnamespace hal {",
        "inline void f() { HAL_SYNC(); }",
        SYNC,
    ),
    "macro of the LLK": (
        "",
        "#define SYNC() hal::idle()\ninline void f() { SYNC(); }",
        SYNC,
    ),
    # -- the function that calls is not seen as one that uses the HAL, or not compiled
    "only a constructor": (
        "struct G { G() { idle(); } };",
        "inline void f() { hal::G g; }",
        SYNC,
    ),
    "only a dependent call": (
        "template <int N> struct D { static void x() { idle(); } void y() { idle(); } };",
        "template <int N> inline void f() { hal::D<N> d; d.y(); }",
        SYNC,
    ),
    "only a generic helper": (
        "",
        "template <typename T> inline void h(T) { hal::idle(); }\ninline void f() { h(1); }",
        SYNC,
    ),
    "dependent call, not compiled": (
        "template <int N> struct D { void y() { idle(); } };",
        "template <int N> inline void f() { static_assert(N > 1000); hal::D<N> d; d.y(); }",
        REPORTED,
    ),
    "dependent static call, not compiled": (
        "template <int N> struct D { static void x() { idle(); } };",
        "template <int N> inline void f() { static_assert(N > 1000); hal::D<N>::x(); }",
        REPORTED,
    ),
    "constructor, not compiled": (
        "struct G { G() { idle(); } };",
        "template <int N> inline void f() { static_assert(N > 1000); hal::G g; }",
        REPORTED,
    ),
    "destructor, not compiled": (
        "struct G { ~G() { idle(); } };",
        "template <int N> inline void f() { static_assert(N > 1000); hal::G g; }",
        REPORTED,
    ),
    "conversion, not compiled": (
        "struct G { operator int() const { idle(); return 1; } };",
        "template <int N> inline int f(hal::G g) { static_assert(N > 1000); return g; }",
        REPORTED,
    ),
    "constant lambda": (
        "",
        "inline void f() { constexpr auto l = [] { hal::idle(); }; l(); }",
        SYNC,
    ),
    "constant lambda, not compiled": (
        "",
        "template <int N> inline void f() { static_assert(N > 1000); constexpr auto l = [] { hal::idle(); }; l(); }",
        REPORTED,
    ),
    "global variable": (
        "inline int x() { idle(); return 1; }",
        "inline int g = hal::x();",
        REPORTED,
    ),
    "static variable": (
        "inline int x() { idle(); return 1; }",
        "inline int f() { static int g = hal::x(); return g; }",
        SYNC,
    ),
    "default argument": (
        "inline int x() { idle(); return 1; }",
        "inline void h(int i = hal::x()) {}\ninline void f() { h(); }",
        SYNC,
    ),
    "member of a class in a template": (
        "",
        "template <typename T> struct A { struct B { void f() { hal::idle(); } }; };",
        REPORTED,
    ),
    "helper in a file that is not audited": (
        "",
        '#include "tt_llk_mini/helper.h"\ninline void f() { helper(); }',
        SYNC,
    ),
    "global object": ("struct G { G() { idle(); } };", "inline hal::G g;", REPORTED),
    "member initializer": (
        "inline int x() { idle(); return 1; }",
        "struct S { int i; S() : i(hal::x()) {} };",
        SYNC,
    ),
    "assert that always fails": (
        "",
        'template <int N> inline void f() { if (N < 1000) { asm volatile("ebreak"); } hal::idle(); }',
        REPORTED,
    ),
    "lost statement": (
        "",
        "namespace gates = hal;\ninline void f()\n{\n    gates::idle(\n        ;\n}",
        REPORTED,
    ),
    "missing header": (
        "",
        '#include "missing.h"\nnamespace m = hal;\ninline void f() { m::gone(); }',
        REPORTED,
    ),
    # -- the operand decides whether there is an effect
    "effect for some values only": (
        "template <int N> inline void x() { if constexpr (N == 0) { idle(); } }",
        "template <int N> inline void f() { hal::x<N>(); }\ninline void g() { f<7>(); }",
        REPORTED,
    ),
    "semaphore condition": (
        "inline void x(bool b) { TTI_INSN((0xa6u << 24) + (2u << 15) + (2u << 2) + (b ? 1u : 2u)); }",
        "inline void f(bool b) { hal::x(b); }",
        REPORTED,
    ),
    "release in a MOP slot": (
        "inline void x(Release r) { *reinterpret_cast<volatile u32*>(0xffb8001c) = (0x26u << 24) + (u32(r) << 22); }",
        "inline void f(hal::Release r) { hal::x(r); }",
        REPORTED,
    ),
    "unknown MopCfg word": (
        "inline void x() { *reinterpret_cast<volatile u32*>(0xffb80040) = 1; }",
        CALL,
        REPORTED,
    ),
}


@pytest.mark.parametrize("name", NEVER_SILENT)
def test_an_effect_is_decoded_or_reported(tmp_path, name):
    extra, llk, expected = NEVER_SILENT[name]
    fb = extract(tmp_path, llk + "\n", f"{HAL}namespace hal {{\n{extra}\n}}\n")
    if expected == REPORTED:
        assert coverage(fb) != [], done(fb)
    else:
        assert set(done(fb)) >= set(expected), (done(fb), coverage(fb))
