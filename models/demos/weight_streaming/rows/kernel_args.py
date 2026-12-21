# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel argument layouts used by the LingBot EP4 programs."""


class Layout:
    """An ordered argument list: names, fixed-length runs and at most one trailing variable-length run."""

    def __init__(self, prefix, *fields):
        self.prefix = prefix
        self.index, self.length, self.order = {}, {}, []
        at = 0
        for k, field in enumerate(fields):
            name, n = (field, 1) if isinstance(field, str) else field
            if name in self.index:
                raise ValueError(f"{prefix}: duplicate argument {name}")
            if n is None and k != len(fields) - 1:
                raise ValueError(f"{prefix}: only the last argument may have a variable length ({name})")
            self.index[name], self.length[name] = at, n
            self.order.append(name)
            at += 0 if n is None else n
        self.size = at  # (the fixed part)

    def defines(self):
        """[(define, value)]: the index of every name, and the length of every fixed run."""
        out = [(f"{self.prefix}_{name}", str(i)) for name, i in self.index.items()]
        out += [(f"{self.prefix}_{name}_N", str(n)) for name, n in self.length.items() if n not in (None, 0, 1)]
        return out

    def pack(self, **values):
        """The argument list in declared order. A single value goes as itself, a run as a sequence of its length."""
        missing = [name for name in self.order if name not in values]
        extra = [name for name in values if name not in self.index]
        if missing or extra:
            raise ValueError(f"{self.prefix}: missing {missing}, unknown {extra}")
        out = []
        for name in self.order:
            v, n = values[name], self.length[name]
            if n == 1:
                out.append(int(v))
                continue
            v = [int(x) for x in v]
            if n not in (None, 0) and len(v) != n:
                raise ValueError(f"{self.prefix}_{name}: expected {n} values, got {len(v)}")
            out.extend(v)
        return out


def defines(*layouts):
    """The index defines of several layouts (a kernel's CT and RT lists, and those of the headers it includes)."""
    return [d for layout in layouts for d in layout.defines()]


ZERO_STATE_CT = Layout("CT", "RANGES")

ZERO_STATE_RT = Layout("RT", ("RANGES", None))  # (address, bytes) per range

E4_LISTS_RD_CT = Layout(
    "CT",
    "TOK_BUF",  # (L1) this core's topk rows
    "POS",  # (L1) the stream-position table
    "EPC",
    ("ACCESSORS", None),  # TensorAccessorArgs(grp), (pos)
)

E4_LISTS_RD_RT = Layout("RT", "FIRST", "TOKENS", "GRP_ADDR", "POS_ADDR")  # FIRST: the range's first group token

E4_LISTS_CT = Layout(
    "CT",
    "K",
    "EPC",
    "NOWN",
    "NC",
    "CAP",
    "RS",
    "TX",
    "EPO",
    "TOK_BUF",  # (L1 from here to SB)
    "SRT",
    "CNT_IN",
    "OFF_IN",
    "RECBUF",
    "LA",
    "LB",
    "LC",
    "CNT_ALL",  # 2 EPC + 16 words
    "AUX",  # 3 x 256
    "RSTAGE",  # run staging, 32 x 128 B
    "POS",
    "SB",  # 2 x NC words (core 0's sums in, every source's prefix out), then 4 x 16 B EXPW
    "T",
    "C",  # chips a row
    "SP",  # dispatch piece tokens
    "NSP",  # xbuf rows a piece: chips x SP
    ("ACCESSORS", None),  # TensorAccessorArgs(runs), (idx), (dest), (rdy), (counts), (rcounts), (fence)
)

E4_LISTS_RT = Layout(
    "RT",
    "ME",
    "FIRST",  # first group token
    "TOKENS",
    "RB",  # the row's first chip index r C
    "CS",
    "PADT",
    "PADR",
    "RUNS",  # (DRAM addresses from here to FENCE)
    "IDX",
    "DEST",
    "RDY",
    "COUNTS",
    "RCOUNTS",
    "FENCE",
    "STAMPS",
    ("CORES", None),  # core k's NoC x | y << 8
)

E4_COMB_RD_CT = Layout(
    "CT",
    "NBUF",
    "TAB",  # (L1) the run table
    "TAB_FLAG",  # (L1 word)
    "ROW_BYTES",
    "W_CB_BYTES",  # CB 1 bytes
    ("ACCESSORS", None),  # TensorAccessorArgs(runs), (O), then (R) with E4_RELAY
)

E4_COMB_RD_RT = Layout(
    "RT",
    "RUNS_ADDR",
    "O_ADDR",
    "A",  # first run
    "NT",  # runs
    "STAMPS",
    ("SIDES", 5),  # E4_OSIDE: per local expert, its O side bit
    "CS",  # (E4_RELAY)
    "ME",  # (E4_RELAY) the adder index (E4_LSEL's link)
)

E4_COMB_CP_CT = Layout("CT", "TAB", "TAB_FLAG")  # (L1) the run table, its flag word

E4_COMB_CP_RT = Layout("RT", "NT", "STAMPS")

E4_COMB_WR_CT = Layout(
    "CT",
    "TX",
    "ROW_BYTES",
    "TAB",  # (L1)
    "TAB_FLAG",
    "NPORT",
    "NSL",
    "SLOTB",
    "PORT_RING",  # (L1 on the ports)
    "PORT_FLAGS",  # (L1, 16 B an adder)
    "PORT_ENDS",  # (L1, 16 B an adder)
    "CREDITS",  # (L1 here, 16 B a port)
    "S5",
    "SCRATCH",  # (L1, 16 B a port + 16)
    ("ACCESSORS", None),  # TensorAccessorArgs(P), (fence)
)

E4_COMB_WR_RT = Layout(
    "RT",
    "ME",
    "A",
    "NT",
    "CS",
    "P_ADDR",
    "FENCE_ADDR",
    "STAMPS",
    ("PORTS", 0),  # nports = 2 (S5 - 1) words: 2 h + l the port index for home h on link l (0xFF: none)
    ("PORT_XY", 8),  # (+ nports) port p's NoC x | y << 8
    ("ALT_PORTS", 0),  # (+ nports) nports words: 2 h + l the port the other way round the ring (0xFF: none)
    ("FEEDERS", 8),  # (+ 2 nports) this adder's feeder index in port p
)

E4_COMB_PORT_CT = Layout(
    "CT",
    "NA",
    "NSL",
    "SLOTB",
    "RING",  # (L1)
    "FLAGS",  # (L1)
    "ENDS",  # (L1)
    "ROW_BYTES",
    "S5",
    "COUNTERS",  # (L1 on the gate core)
    "ADDER_CREDITS",  # (L1)
    ("ACCESSORS", None),  # TensorAccessorArgs(P), then (R) with E4C_RELAY
)

E4_COMB_PORT_RT = Layout(
    "RT",
    "P_ADDR",
    "PORT",  # this port's index
    "CS",
    "GATE_XY",  # gate core NoC x | y << 8
    "MESH_ID",  # dst mesh id
    ("CHIPS", 0),  # homes = S5 - 1 words: home h's chip id (0xFF none)
    "STAMPS",  # (+ homes)
    (
        "ADDERS",
        None,
    ),  # (+ homes) adder k's NoC x | y << 8 (NA words), then the fabric connection, then E4_COMB_PORT_TAIL
)

E4_COMB_PORT_TAIL = Layout(
    "RTF",
    "HOMES",  # the homes this port serves (bit mask)
    "LINK",
    "SELF_XY",
    "NF",  # the feeder count
    ("FEEDERS", None),  # each feeder's adder index (NA words), then the homes reached the other way round (bit mask)
)

E4_HOME_RD_CT = Layout(
    "CT",
    "S5",
    "C",
    "ROW_BYTES",
    "EPC",
    "K",
    "NBUF",
    "TKS",  # (L1, 64 B aligned) tk table, 128 B a token of the range
    "COUNTERS",  # (L1, core 0)
    "RCS",  # (L1, 64 B aligned) counts page scratch
    "RC_BYTES",  # page bytes of the ready counts
    ("ACCESSORS", None),  # TensorAccessorArgs(P), (tk), (rcounts)
)

E4_HOME_RD_RT = Layout(
    "RT",
    "P_ADDR",
    "TK_ADDR",
    "RCOUNTS_ADDR",
    "T0",
    "NT",
    "CS",
    "ME",
    "NC",
    "STAMPS",
    ("CORES", None),  # core k's NoC x | y << 8
)

WE_COMPUTE_CT = Layout("CT", "S")  # rows a token

WE_COMPUTE_RT = Layout("RT", "NT", "STAMPS")

WE_WRITER_CT = Layout("CT", "ROW_BYTES", ("Y_ACCESSOR", None))  # then TensorAccessorArgs(y)

WE_WRITER_RT = Layout("RT", "Y_ADDR", "T0", "NT", "STAMPS")

LOCAL_ROWS_CT = Layout("CT", ("ACCESSOR", None))  # TensorAccessorArgs(x), also used for buf

LOCAL_ROWS_RT = Layout(
    "RT",
    "X_ADDR",
    "BUF_ADDR",
    "SCRATCH",  # (L1) one row
    "CHIP",
    "TX",
    "SP",
    "FIRST",  # first token (the core index)
    "STRIDE",  # token stride (the core count)
)
