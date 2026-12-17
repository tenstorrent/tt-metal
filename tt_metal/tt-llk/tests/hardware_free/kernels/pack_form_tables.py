# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The form tables of llk_pack_block.h as data, and the generator that renders them into the header.

llk_pack_init_form, llk_pack_reconf_form, llk_pack_next_form and their _dc twins hold, per output class (row), DEST column and tile count, the form a
block of that many tiles takes: T per tile, B closed block, W W offset block. llk_pack_form_cells refines them for single cells (matmul contexts,
fidelity, K).

This is a decision table: it holds the form chosen for each cell, not the timings that chose it. Those timings (the tt-llk crossover sweeps) are not in
the tree. Whether a cell is still the fastest form after a change to the pack code needs a new card sweep; nothing here checks it. Every form gives the
same result, so the tables decide the speed only.

    python pack_form_tables.py --check    compare the header with the tables rendered from this file (exit 1 on a difference)
    python pack_form_tables.py --write    rewrite the header's blocks from this file

test_pack_form_tables.py runs the check: a header that differs from this file fails, and a change to a table shows as a diff of this file.
"""

import pathlib
import sys

HEADER = (
    pathlib.Path(__file__).resolve().parents[4]
    / "hw/ckernels/blackhole/metal/llk_api/llk_pack_block.h"
)

# fmt: off
# rows: the four columns (half sync 16 bit DEST, half sync 32 bit, full sync 16 bit, full sync 32 bit) as 16 forms for 1 to 16 tiles, and the row label
TABLES = {
    "llk_pack_init_form": [
        (("TTBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "tile 16x16"),
        (("TTBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "tile 16x32"),
        (("TTBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "tile 8x32"),
        (("TTBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "tile 4x32"),
        (("TTBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "tile 1x32"),
        (("TTBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB"), "Bfp8_b, Bfp8"),
        (("TTBBBBBBBBBBBBBB", "TTBTBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB"), "Bfp4_b, Bfp2_b"),
        (("TTBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TTBTBTTTTTTTTTTT"), "Bfp4, Bfp2"),
        (("TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "BBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "other 4 byte datums"),
        (("TBBBBBBBBBBBBBBB", "TBBTTTTTTTTTTTTT", "BBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "other plain formats"),
        (("TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "BBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "Float16_b"),
        (("TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "BBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "Float32"),
    ],
    "llk_pack_reconf_form": [
        (("TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "tile 16x16"),
        (("TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "tile 16x32"),
        (("TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "tile 8x32"),
        (("TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "tile 4x32"),
        (("TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "tile 1x32"),
        (("TBBBBBBBBBBBBBBB", "TBTBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB"), "Bfp8_b, Bfp8"),
        (("TBBBBBBBBBBBBBBB", "TBBTTTTTTTTTTTTT", "TBBBBBBBBBBBBBBB", "TTBBBBBBBBBBBBBB"), "Bfp4_b, Bfp2_b"),
        (("TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB", "TBBBBBBBBBBBBBBB"), "Bfp4, Bfp2"),
        (("BBBBBBBBBBBBBBBB", "BBTTTTTTTTTTTTTT", "BBBBBBBBBBBBBBBB", "BBBBBBBBBBBBBBBB"), "other 4 byte datums"),
        (("BBBBBBBBBBBBBBBB", "BBTTTTTTTTTTTTTT", "BBBBBBBBBBBBBBBB", "BBBBBBBBBBBBBBBB"), "other plain formats"),
        (("BBBBBBBBBBBBBBBB", "BBBBBBBBBBBBBBBB", "BBBBBBBBBBBBBBBB", "BBBBBBBBBBBBBBBB"), "Float16_b"),
        (("BBBBBBBBBBBBBBBB", "BBTTTTTTTTTTTTTT", "BBBBBBBBBBBBBBBB", "BBBBBBBBBBBBBBBB"), "Float32"),
    ],
    "llk_pack_next_form": [
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTBBBBTBBBBBBBB", "TTTBBBBBBBBBBBBB"), "tile 16x16"),
        (("TTTTBTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTBBBBBBBBTTTTT", "TTTBBBBBBBBBBBBB"), "tile 16x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTBBBTTBBBBBBBB", "TTTBBBBBBBBBBBBB"), "tile 8x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTBBBTTBBBBBBBB", "TTTBBBBBBBBBBBBB"), "tile 4x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTBBBTTBBBBBBBB", "TTTBBBBTTTTTTTTT"), "tile 1x32"),
        (("TTBBBBTTTTTTTTTT", "TBTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp8_b, Bfp8"),
        (("TTBBTTTTTTTTTTTT", "TBBTBBBBBBBBBBBB", "TTTTTTTTTTTTTTTT", "TBTTTTTTTTTTTTTT"), "Bfp4_b, Bfp2_b"),
        (("TTBBTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp4, Bfp2"),
        (("BTTTBBBBBBBBBBBB", "TBTBBBBBBBBBBBBB", "BTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "other 4 byte datums"),
        (("BBBTTTTTTTTTTTTT", "TBTTTTTTTTTTTTTT", "BBBTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "other plain formats"),
        (("TTTTTTTTTTTTTTTT", "TBBBBBBBBBBBBBBB", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Float16_b"),
        (("TTTTBBBBBBBBBBBB", "TBTBBBBBBBBBBBBB", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Float32"),
    ],
    "llk_pack_init_form_dc": [
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 16x16"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 16x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 8x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 4x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 1x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp8_b, Bfp8"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp4_b, Bfp2_b"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp4, Bfp2"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "other 4 byte datums"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "other plain formats"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Float16_b"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Float32"),
    ],
    "llk_pack_reconf_form_dc": [
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 16x16"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 16x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 8x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 4x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 1x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp8_b, Bfp8"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp4_b, Bfp2_b"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp4, Bfp2"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "other 4 byte datums"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "other plain formats"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Float16_b"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Float32"),
    ],
    "llk_pack_next_form_dc": [
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 16x16"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 16x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 8x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 4x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "tile 1x32"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp8_b, Bfp8"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp4_b, Bfp2_b"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Bfp4, Bfp2"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "other 4 byte datums"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "other plain formats"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Float16_b"),
        (("TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT", "TTTTTTTTTTTTTTTT"), "Float32"),
    ],
}

# llk_pack_form_cells: masks in bits 0-15 (family, fidelity, K, context), fields in bits 16-29 (state, row, column, n - 1, form), sorted by state and row
CELLS = [
    0x070020F9, 0x01C420FE, 0x034420FC, 0x0344410C, 0x070420F9, 0x07082089, 0x070C20F9, 0x04505F7C, 0x045060FC, 0x071020F9, 0x02145F09, 0x02146089,
    0x02545F09, 0x02546089, 0x14D420FC, 0x02182089, 0x02582089, 0x035C2089, 0x13DC20FC, 0x15DC20FC, 0x0160DF8E, 0x0260DF8E, 0x0360C17E, 0x0360DEF6,
    0x0460DFFE, 0x0560DFFE, 0x0660DFFE, 0x0760DFFE, 0x0860DFFE, 0x0960DFFE, 0x0A60DFFE, 0x0B60DFFE, 0x0C60DFFE, 0x0D60DFFE, 0x0E60DFFE, 0x0F60DFFE,
    0x00A84109, 0x032820F1, 0x0468DF7C, 0x0468E0FC, 0x0A68DF7C, 0x0A68E0FC, 0x0F68DF7C, 0x0F68E0FC, 0x1268E08C, 0x136820FC, 0x1368C08C, 0x032C2089,
    0x010120F9, 0x014120F9, 0x010520F9, 0x014520FF, 0x04455F7C, 0x044560FC, 0x010920F9, 0x014920FF, 0x010D20F9, 0x014D20FF, 0x11CD208A, 0x011120F9,
    0x015120FF, 0x11D120C2, 0x0061DF0E, 0x00E120FC, 0x0161DFFE, 0x0261DF8A, 0x0461DFFA, 0x0561DFFA, 0x0661DFFA, 0x0761DFFA, 0x0861DFFA, 0x0961DFFA,
    0x0A61DFFA, 0x0B61DFFA, 0x0C61DFFA, 0x0D61DFFA, 0x0E61DFFA, 0x0F61DFFA, 0x0065410B, 0x0065440A, 0x00A520F9, 0x0069440A, 0x00A920F1, 0x00A94109,
    0x00E94109, 0x032920F1, 0x0A6920FC, 0x006D440A, 0x00AD20F9, 0x00ED20FE, 0x00EDC0FC, 0x032D2089, 0x010220F9, 0x014220FB, 0x030220F9, 0x034220FB,
    0x12426411, 0x128220F9, 0x134220FC, 0x010620F9, 0x014620FB, 0x0246208C, 0x0246410C, 0x030620F9, 0x034620FB, 0x0346410C, 0x11C6660A, 0x128620F9,
    0x170620C1, 0x010A20F9, 0x014A20FB, 0x020A20C1, 0x024A20C3, 0x030A20F9, 0x034A20FB, 0x124A6812, 0x128A20F9, 0x010E20F9, 0x014E20FB, 0x030E20F9,
    0x034E20FB, 0x114E6422, 0x124E6812, 0x134E20FC, 0x134E6E42, 0x150E20C1, 0x160E20C1, 0x011220F9, 0x015220FB, 0x031220F9, 0x035220FB, 0x04525F7C,
    0x045260FC, 0x0A525F7C, 0x0A5260FC, 0x0F525F7C, 0x0F5260FC, 0x135220FC, 0x035620F1, 0x1256408C, 0x1596C0E1, 0x1796C0F1, 0x031A2089, 0x035A2089,
    0x039A8191, 0x11DA20FC, 0x125A20F4, 0x135A20FC, 0x031E2089, 0x031E4109, 0x035E2089, 0x035E4109, 0x039E8191, 0x041E4191, 0x115E20FC, 0x11DE20FC,
    0x125E208A, 0x0162DF8E, 0x0262DF0E, 0x0362C10E, 0x0462DFFE, 0x0562DFFE, 0x0662DFFE, 0x0762DFFE, 0x0862DFFE, 0x0962DFFE, 0x0A62DFFE, 0x0B62DFFE,
    0x0C62DFFE, 0x0D62DFFE, 0x0E62DFFE, 0x0F62DFFE, 0x00E6450A, 0x03664109, 0x03664192, 0x006A440A, 0x00EA450A, 0x016A208A, 0x01AA40A1, 0x032A20F9,
    0x036A20F9, 0x03AAC089, 0x0A6ADF7C, 0x0A6AE0FC, 0x11AA20F9, 0x11AA5F21, 0x11AA5FD9, 0x11EA5F0F, 0x11EA608F, 0x126A408C, 0x12AAC089, 0x12EAC0FC,
    0x136A808C, 0x13AAC0F1, 0x13EAC0FC, 0x15AAC0D9, 0x17AAC0F9, 0x006E440A, 0x00AE4509, 0x00EE450A, 0x01AE5F09, 0x01AE6089, 0x02AE4091, 0x032E2089,
    0x03AE40A1, 0x116E20B2, 0x11EE408C, 0x126EE08C, 0x12AE40C9, 0x12EE408C, 0x13EEC0BC, 0x15AE40C1, 0x17AE40F9
]
# fmt: on


def render_table(name):
    """The header block of one table, as it stands in llk_pack_block.h."""
    lines = ["// clang-format off", f"constexpr char {name}[12][4][17] = {{"]
    for cols, label in TABLES[name]:
        lines.append("    {" + ", ".join(f'"{c}"' for c in cols) + "},  // " + label)
    lines += ["};", "// clang-format on"]
    return "\n".join(lines) + "\n"


def render_cells():
    """The llk_pack_form_cells array of the header: twelve words a line."""
    lines = ["constexpr std::uint32_t llk_pack_form_cells[] = {"]
    for i in range(0, len(CELLS), 12):
        chunk = ", ".join(f"0x{c:08X}" for c in CELLS[i : i + 12])
        lines.append("    " + chunk + ("," if i + 12 < len(CELLS) else ""))
    lines.append("};")
    return "\n".join(lines)


def blocks():
    """(name, text) of every generated block, in header order."""
    return [(n, render_table(n)) for n in TABLES] + [
        ("llk_pack_form_cells", render_cells())
    ]


def locate(src, name):
    """(start, end) of the block of `name` in the header text."""
    if name == "llk_pack_form_cells":
        a = src.index("constexpr std::uint32_t llk_pack_form_cells[] = {")
        return a, src.index("\n};", a) + 3
    a = src.index(f"// clang-format off\nconstexpr char {name}[12][4][17] = {{")
    end = "// clang-format on\n"
    return a, src.index(end, a) + len(end)


def check(header=HEADER):
    """Names of the blocks whose header text differs from the generated one."""
    src = header.read_text()
    return [n for n, text in blocks() if src[slice(*locate(src, n))] != text]


def write(header=HEADER):
    src = header.read_text()
    for n, text in blocks():
        a, b = locate(src, n)
        src = src[:a] + text + src[b:]
    header.write_text(src)


if __name__ == "__main__":
    if "--write" in sys.argv:
        write()
    bad = check()
    for n in bad:
        print(f"{HEADER.name}: {n} differs from pack_form_tables.py")
    sys.exit(1 if bad else 0)
