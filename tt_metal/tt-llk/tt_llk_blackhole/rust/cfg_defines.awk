# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# cfg_defines.h to Rust: one `Field` per ADDR32/SHAMT/MASK triple, under the header's name. A field wider than a word
# keeps the mask of its first word. (rules.py runs this; helpers/cfg.rs includes the result.)

BEGIN {
    print "// Generated from hw/inc/internal/tt-1xx/blackhole/cfg_defines.h (tt_llk_blackhole/rust/cfg_defines.awk); do not edit."
    print "use super::Field;"
}
$1 == "#define" && $2 ~ /_ADDR32$/ && $3 ~ /^[0-9]+$/ { name = substr($2, 1, length($2) - 7); addr[name] = $3 }
$1 == "#define" && $2 ~ /_SHAMT$/ { name = substr($2, 1, length($2) - 6); shamt[name] = $3 }
$1 == "#define" && $2 ~ /_MASK$/ {
    name = substr($2, 1, length($2) - 5)
    if (name in addr && name in shamt) {
        mask = $3
        if (length(mask) > 10) mask = "0x" substr(mask, length(mask) - 7)
        printf "pub const %s: Field = Field { addr: %s, shamt: %s, mask: %s };\n", name, addr[name], shamt[name], mask
    }
}
