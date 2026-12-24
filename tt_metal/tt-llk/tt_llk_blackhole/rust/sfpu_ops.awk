# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# llk_sfpu_types.h to the two C++ files with which eltwise_unary_sfpu_test.cpp picks the Rust test's math build of
# the variant's operation, one block per SfpuType enumerator. (rules.py runs this, with -v out=ops or -v out=math.)
#
# ops:  LLK_RS_SFPU_HAS_<operation>, 1 where rust/gen/ holds eltwise_unary_sfpu_test_math_<operation>.inc, and
#       llk_rs_sfpu_ported, whether it holds the one of the variant's operation.
# math: the operations' builds, each in a branch that only its operation's variants keep.

BEGIN { print "// Generated from llk_sfpu_types.h (tt_llk_blackhole/rust/sfpu_ops.awk); do not edit." }
/enum class SfpuType/ { in_enum = 1; next }
in_enum && /}/ { in_enum = 0 }
in_enum {
    line = $0
    sub(/\/\/.*/, "", line)
    gsub(/[ \t,]/, "", line)
    sub(/=.*/, "", line)
    if (line ~ /^[A-Za-z_][A-Za-z0-9_]*$/) names[++n] = line
}
END {
    for (i = 1; i <= n; i++) {
        op = names[i]
        inc = "eltwise_unary_sfpu_test_math_" op ".inc"
        if (out == "ops") {
            print "#if __has_include(\"" inc "\")"
            print "#define LLK_RS_SFPU_HAS_" op " 1"
            print "#else"
            print "#define LLK_RS_SFPU_HAS_" op " 0"
            print "#endif"
        } else {
            print "#if LLK_RS_SFPU_HAS_" op
            print "if (SFPU_UNARY_OPERATION == SfpuType::" op ")"
            print "{"
            print "#include \"" inc "\""
            print "}"
            print "#endif"
        }
    }
    if (out == "ops") {
        print "constexpr bool llk_rs_sfpu_ported = false"
        for (i = 1; i <= n; i++)
            print "    || (LLK_RS_SFPU_HAS_" names[i] " && SFPU_UNARY_OPERATION == SfpuType::" names[i] ")"
        print "    ;"
    }
}
