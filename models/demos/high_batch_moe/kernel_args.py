# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Argument layouts of the kernels, the one place their order is written down.

Every kernel argument list (compile-time "CT" or per-core runtime "RT") is declared here as an ordered list of names.
The Python builders fill a list by name with `Layout.pack`, and the kernels read it by name through the index defines
`Layout.defines` produces (`CT_<NAME>` / `RT_<NAME>`, or the layout's own prefix). Changing an order here moves both
sides at once.

A field is
- a name (one value);
- `(name, n)`: a run of n values (`<PREFIX>_<NAME>_N` is n);
- `(name, None)`: a run of any length, allowed only last (a tensor's TensorAccessorArgs, the fabric connection words).
  Indices after it inside a kernel stay relative to it (`RT_MUX + 12 * d`);
- `(name, 0)`: a run whose length only the kernel knows (a count it derives from its own compile-time args). The
  indices of later fields are those the list would have with the run empty, and the kernel adds the run's length
  (`RT_ADDERS + homes + k`). pack() takes any number of values for it.

This module does not import ttnn. Run it as a script to check the kernels against an earlier copy:

    python3 kernel_args.py --check OLD_KERNELS_DIR

For every kernel listed in FILES it replaces each index define by its value, drops comments and whitespace, and
compares the result with the old source. Equal text means the kernel reads the same argument slots as before.
"""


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


# ---------------------------------------------------------------- layouts
#
# Kernel files and the layouts whose defines they (and the headers they include) read. Filled in per builder module
# below; the checker walks this table.

FILES = {}


def register(name, *layouts):
    FILES[name] = layouts
    return layouts


# common.zero_pending
ZERO_STATE_CT = Layout("CT", "RANGES")
ZERO_STATE_RT = Layout("RT", ("RANGES", None))  # (address, bytes) per range
register("zero_state.cpp", ZERO_STATE_CT, ZERO_STATE_RT)


# ---------------------------------------------------------------- stream.py: the expert stream

# stream.build_stream_fk: the full-K expert stream (fk_writer.cpp, fk_reader.cpp, fk_compute.cpp, fk_feed.cpp)

# A group core's BRISC (fk_writer.cpp)
FK_WRITER_CT = Layout(
    "CT",
    "NXR",  # x ring rows
    "XRING",  # x ring (L1)
    "XFUN",  # the tilizers' flags at the hub, a word a (row, block)
    "XC0",  # the hub's freed x rows (a tilizer)
    "XTILE",  # x tile bytes
    "SCRATCH",  # scratch words (L1)
    "KTD",  # h tiles a row
    "NS",  # h ring rows
    "HRING",  # h ring (L1)
    "HFLAGS",
    "HCRED",
    "HCNT",
    "XCNT",
    "HTILE",  # h tile bytes
    "COUNTS",  # counts (L1)
    "TABLE",  # slot table (L1)
    "BK",  # tiles a K block
    "XB",  # K blocks an x row
    "OWN",  # 1: an owner (rows 0-3)
    "K",  # weight slots
    "WRING",  # the weight slots (L1)
    "WARR",
    "FREEW",
    "CHT",  # tiles a packet
    "WTILE",  # weight tile bytes
    "PKE",
    "RD",  # own chunk reads in flight (StreamConfig.own_reads)
    "RMAX",
    "XROW",  # x row bytes
    "LISTS",  # token lists (L1)
    "X_READS",  # (unused by the kernel) StreamConfig.fk_x_reads
    "WGU",
    "WDN",
    "HCOLF",
    ("ACCESSORS", None),  # TensorAccessorArgs of x, the token lists, the own slices
)
_FK_WRITER_RT_HEAD = (
    "J",
    "NEXP_G",  # the lane's experts
    ("COLS", 5),  # the group's NoC columns
    ("ROWS", 5),  # its NoC rows
    "X",
    "LISTS",  # token lists (DRAM)
    "OWN_SLICES",
    "CH0",  # this core's first chunk of an expert
)
FK_WRITER_RT = Layout(
    "RT",
    *_FK_WRITER_RT_HEAD,
    "X_READS",  # x gather reads in flight (StreamConfig.fk_x_reads / fk_x_rows_top; core 0 reads FK_XW0 instead)
    ("FEEDER", None),  # FK_FEED: the feeder's NoC x | y << 8
)
# FK_FIXED_READS: the same without X_READS (only packed; the kernel reads no index of it)
FK_WRITER_FIXED_RT = Layout("RT", *_FK_WRITER_RT_HEAD, ("FEEDER", None))
register("fk_writer.cpp", FK_WRITER_CT, FK_WRITER_RT)

# A group core's NCRISC (fk_reader.cpp)
FK_READER_CT = Layout(
    "CT",
    "DCOLS",  # down columns
    "OWN",  # 1: an owner (rows 0-3)
    "NXR",  # x ring rows
    "XRING",  # x ring (L1)
    "XFLAGS",
    "XFUN",
    "XTILE",  # x tile bytes
    "SCRATCH",  # scratch words (L1)
    "KTD",  # h tiles a row
    "NS",  # h ring rows
    "HRING",  # h ring (L1)
    "HFLAGS",
    "HCOLF",
    "HCRED",
    "HCNT",
    "HTILE",  # h tile bytes
    "K",  # weight slots
    "WRING",  # the weight slots (L1)
    "WARR",
    "CRED",
    "FREEW",
    "CHT",  # tiles a packet
    "WTILE",  # weight tile bytes
    "PKE",
    "COUNTS",  # counts (L1)
    "TABLE",  # slot table (L1)
    "TB",  # table page bytes
    "RMAX",
    "LISTS",  # token lists (L1)
    "NEXP",
    "HT",
    "MUX_NBUF",  # mux buffers a channel
    "BK",  # tiles a K block
    "XB",  # K blocks an x row
    "WGU",
    "XCNT",
    "XC0",
    ("ACCESSORS", None),  # TensorAccessorArgs of the result buffer, the counts, the tables, the destination lists
)
_FK_READER_RT_HEAD = (
    "J",
    "G",  # the lane
    "NEXP_G",  # the lane's experts
    "OUT",  # result buffer
    "DS",  # first down column
    "MESH",  # mesh id
    "NEIGHBOUR0",  # the next chip in direction 0: chip id | NoC x << 8 | y << 16 (as stream_reader.cpp)
    "NEIGHBOUR1",  # the next chip in direction 1, the same
    ("COLS", 5),  # the group's NoC columns
    ("ROWS", 5),  # its NoC rows
    "COUNTS",
    "TABLES",
    "DEST",  # destination lists
)
FK_READER_RT = Layout(
    "RT", *_FK_READER_RT_HEAD, ("MUX", None)  # fabric mux V2 client args of direction 0 and 1 (12 words each)
)
# FK_FEED: the feeder's NoC x | y << 8 before the mux args
FK_READER_FEED_RT = Layout("RTF", *_FK_READER_RT_HEAD, "FEEDER", ("MUX", None))
register("fk_reader.cpp", FK_READER_CT, FK_READER_RT, FK_READER_FEED_RT)

# A group core's compute (fk_compute.cpp)
FK_COMPUTE_CT = Layout(
    "CT",
    "OWN",  # 1: an owner (rows 0-3)
    "KTD",  # h tiles a row
    "DCOLS",  # down columns
    "DB",  # down block width
    "COUNTS",  # counts (L1)
    "TL",  # rows tilized ahead
    "ORDER",  # the compute order (L1)
    "DN_LAG",
    "BK",  # tiles a K block
    "XB",  # K blocks an x row
    "XSTP",  # CB 8 pages
)
FK_COMPUTE_RT = Layout("RT", "STAMPS", "J", "NEXP_G")  # stamps: word 0 start, 63 end; NEXP_G the lane's experts
register("fk_compute.cpp", FK_COMPUTE_CT, FK_COMPUTE_RT)

# The feeder (fk_feed.cpp): FEED_ROLE 0, its BRISC
FK_FEED_CT = Layout(
    "CT",
    "NXR",  # x ring rows
    "XA",  # the feeder's first K block
    "XB",  # K blocks an x row
    "BK",  # tiles a K block
    "XTILE",  # x tile bytes
    "XRING",  # x ring (L1)
    "XFLAGS2",
    "XCNT",
    "SCRATCH",
    "KTD",  # h tiles a row
    "NS",  # h ring rows
    "HRING",  # h ring (L1)
    "HFLAGS",
    "HCOLF",
    "HCRED",
    "HCNT",
    "HTILE",  # h tile bytes
    "COUNTS",  # counts (L1)
    "TABLE",  # slot table (L1)
    "LISTS",  # token lists (L1)
    "RMAX",
    "NEXP",
    "XROW",  # x row bytes
    "XW",  # gather reads in flight
    "TB",  # table page bytes
    ("ACCESSORS", None),  # TensorAccessorArgs of x, the token lists, the counts, the tables
)
FK_FEED_RT = Layout(
    "RT",
    "G",  # the lane
    "NEXP_G",  # the lane's experts
    ("COLS", 5),  # the group's NoC columns
    ("ROWS", 5),  # its NoC rows
    "X",
    "LISTS",  # token lists (DRAM)
    "COUNTS",
    "TABLES",
    "STAMPS",
)
# FEED_ROLE 1, its compute (the tilize)
FK_FEED_TILIZE_CT = Layout("FT_CT", "W", "COUNTS", "ORDER")  # W: tiles a row; counts, compute order (L1)
FK_FEED_TILIZE_RT = Layout("FT_RT", "NEXP_G", "STAMPS")
register("fk_feed.cpp", FK_FEED_CT, FK_FEED_RT, FK_FEED_TILIZE_CT, FK_FEED_TILIZE_RT)


# ---------------------------------------------------------------- head.py, router.py: the router head

# head.build_head (head_reader.cpp, head_compute.cpp, head_route.cpp + head_exchange.hpp)
HEAD_READER_CT = Layout(
    "CT",
    "KT",  # K tiles (H / 32)
    "BK",  # K tiles an x piece
    "EPC",  # expert tiles a core
    "GS",  # cores a router group
    "X_ROW_BYTES",  # x's row bytes (H * 2)
    "NR",  # the hub's relay slots
    "RELAY_RING",  # relay ring (L1)
    "RELAY_FLAGS",  # relay flags (L1)
    "RELAY_GRANT",  # relay grant word (L1)
    "FLAG_SRC",  # a scratch word: the relay flag's source (L1)
    ("ACCESSORS", None),  # TensorAccessorArgs of x, W_r^T, the id tiles
)
HEAD_READER_RT = Layout(
    "RT",
    "X",  # DRAM addresses: x, W_r^T, the id tiles
    "WRT",
    "IDS",
    "FIRST_ROW_TILE",  # the group's first row tile
    "ROW_TILES",  # the group's row tiles
    "C",  # my index in the group
    "STAMPS",
    "HUB",  # the hub's NoC x | y << 8
)
register("head_reader.cpp", HEAD_READER_CT, HEAD_READER_RT)

HEAD_COMPUTE_CT = Layout("CT", "KT", "BK", "EPC", "GS", "K", "LAG", "NET")  # NET: expert tiles (E / 32)
HEAD_COMPUTE_RT = Layout("RT", "ROW_TILES", "C", "STAMPS")
register("head_compute.cpp", HEAD_COMPUTE_CT, HEAD_COMPUTE_RT)

HEAD_EXCHANGE_CT = Layout(  # first in head_route.cpp's CT list; its own follow at ct_end
    "HX_CT",
    "K",  # picks a token
    "NE",  # experts
    "S",  # result rows a token
    "EPO",  # experts a counter
    "NOWN",  # counter cores
    "NC",  # cores of the chip
    "EPOP",  # a counter row's words (a multiple of 4)
    "RS",  # entries a list page
    "W_STAGING",  # L1 addresses from here (head_exchange.hpp)
    "RECORDS",
    "HIST",
    "STARTS",
    "COUNTS_IN",
    "OFFSETS_IN",
    "REGION",
    "LMAX",  # the record scratch's page words
    "ALL_COUNTS",
    "BASES",
    "GO_OUT",
    "GO_IN",
    "WTAB",
    ("ACCESSORS", None),  # TensorAccessorArgs of w, token lists, result-row lists, counts, fence, record scratch
)
register("head_exchange.hpp", HEAD_EXCHANGE_CT)
HEAD_ROUTE_CT = Layout(  # from head_exchange.hpp's ct_end
    "CT",
    "BK",
    "NX",  # x ring slots
    "KT",
    "GS",
    "NG",  # gather ring slots
    "X_RING",  # L1 addresses: x ring, its flags, x_progress, gather_credits, gather_arrivals, gather ring
    "X_FLAGS",
    "X_PROGRESS",
    "GATHER_CREDITS",
    "GATHER_ARRIVALS",
    "GATHER_RING",
    "ID_MASK",  # the key's expert id bits
    "RTX",  # row tiles of x (unused)
    "NR",  # relay slots
    "RELAY_RING",
    "RELAY_FLAGS",
    "RELAY_GRANT",
    ("LOGITS_ACCESSOR", None),  # TensorAccessorArgs of the debug logits (a placeholder, never written)
)
HEAD_ROUTE_RT = Layout(
    "RT",
    "ME",  # core id on the chip
    "FIRST_ROW_TILE",
    "ROW_TILES",
    "C",
    "T",
    "W",  # DRAM addresses: w, token lists, result-row lists, counts, fence
    "TOKEN_LISTS",
    "ROW_LISTS",
    "COUNTS",
    "FENCE",
    "STAMPS",
    "LOGITS",  # the debug logits (placeholder)
    "MCAST_START_X",  # the group's NOC1 multicast rectangle
    "MCAST_START_Y",
    "MCAST_END_X",
    "MCAST_END_Y",
    "HUB",  # the hub's group index
    ("XY", None),  # NoC x | y << 8 of the GS group cores, then of the NC chip cores, then HEAD_ROUTE_RT_TAIL's words
)
# The words after the GS + NC NoC words: RT_TAIL_<NAME> + GS + NC (FIXED stands for the fixed part before them).
HEAD_ROUTE_RT_TAIL = Layout("RT_TAIL", ("FIXED", HEAD_ROUTE_RT.size), "SCRATCH", "SCRATCH_BYTES")
register("head_route.cpp", HEAD_EXCHANGE_CT, HEAD_ROUTE_CT, HEAD_ROUTE_RT, HEAD_ROUTE_RT_TAIL)


# router.build_router (wsr2_reader.cpp, wsr2_compute.cpp, wsr2_route.cpp + wsr_exchange.hpp)
WSR2_READER_CT = Layout(
    "CT",
    "KT",
    "BK",
    "EPC",
    "GS",
    "X_ROW_BYTES",
    "NR",
    "RELAY_RING",
    "RELAY_FLAGS",
    "RELAY_GRANT",
    "FLAG_SRC",  # a scratch word: the relay flag's source
    ("ACCESSORS", None),  # TensorAccessorArgs of x, W_r^T, the id tiles
)
WSR2_READER_RT = Layout("RT", "X", "WRT", "IDS", "FIRST_ROW_TILE", "ROW_TILES", "C", "STAMPS", "HUB")
register("wsr2_reader.cpp", WSR2_READER_CT, WSR2_READER_RT)

WSR2_COMPUTE_CT = Layout("CT", "KT", "BK", "EPC", "GS", "K", "LAG", "NET")
WSR2_COMPUTE_RT = Layout("RT", "ROW_TILES", "C", "STAMPS")
register("wsr2_compute.cpp", WSR2_COMPUTE_CT, WSR2_COMPUTE_RT)

WSR_EXCHANGE_CT = Layout(  # first in wsr2_route.cpp's CT list; its own follow at ct_end
    "WX_CT",
    "K",
    "NE",
    "S",
    "EPO",
    "NOWN",
    "NC",
    "CAP",  # record capacity (words)
    "RS",
    "WST",  # L1 addresses from here (router.build_router)
    "REC",
    "SRT",
    "CNT_IN",
    "OFF_IN",
    "RECBUF",
    "LA",
    "LB",
    "CNT_ALL",
    "AUX",
    ("ACCESSORS", None),  # TensorAccessorArgs of w, idx, dest, counts, fence
)
register("wsr_exchange.hpp", WSR_EXCHANGE_CT)
WSR2_ROUTE_CT = Layout(  # from wsr_exchange.hpp's ct_end
    "CT",
    "BK",
    "NX",
    "KT",
    "GS",
    "NG",
    "XRING",
    "XFLAGS",
    "XPROG",
    "GCRED",
    "GARR",
    "GRING",
    "IDM",  # id mask
    "RTX",  # row tiles of x (the logits^T pages a row)
    "NR",
    "RELAY",
    "RFLAGS",
    "RGRANT",
    ("ACCESSORS", None),  # TensorAccessorArgs of logits^T, then of a route piece
)
WSR2_ROUTE_RT = Layout(
    "RT",
    "ME",
    "FIRST_ROW_TILE",
    "ROW_TILES",
    "C",
    "T",
    "W",
    "IDX",
    "DEST",
    "COUNTS",
    "FENCE",
    "STAMPS",
    "LOGITS",  # logits^T
    "MCAST_START_X",
    "MCAST_START_Y",
    "MCAST_END_X",
    "MCAST_END_Y",
    "HUB",
    ("XY", None),  # NoC x | y << 8 of the GS group cores, then of the NC chip cores, then WSR2_ROUTE_RT_TAIL's words
)
# The words after the GS + NC NoC words: RT_TAIL_<NAME> + GS + NC (FIXED stands for the fixed part before them).
WSR2_ROUTE_RT_TAIL = Layout("RT_TAIL", ("FIXED", WSR2_ROUTE_RT.size), "RB", "MC", ("PIECES", None))
register("wsr2_route.cpp", WSR_EXCHANGE_CT, WSR2_ROUTE_CT, WSR2_ROUTE_RT, WSR2_ROUTE_RT_TAIL)


# ---------------------------------------------------------------- shared.py: the shared expert and the fold

# shared.shared_parts: wsh_hub.cpp, built once per role (WSH_ROLE); each role reads its own layouts
WSH_HUB_READ_CT = Layout("XR_CT", "KT", "NCL", "XROW", ("X_ACCESSOR", None))  # XROW: x row bytes (H * 2)
WSH_HUB_READ_RT = Layout(
    "XR_RT",
    "X",  # x address
    "CL",  # cluster
    "F",  # feeder index in the cluster
    "NF",  # feeders a cluster
    "ROWS",  # the cluster's row tiles
    ("UNUSED", 3),  # (zeros)
    "STAMPS",
)
WSH_HUB_TILIZE_CT = Layout("XT_CT", "KT")
WSH_HUB_TILIZE_RT = Layout("XT_RT", "ROWS", ("UNUSED", 7), "STAMPS")  # ROWS: this feeder's own row tiles
WSH_HUB_MCAST_CT = Layout(
    "XM_CT",
    "BK",
    "KTD",
    "NX",
    "NS",
    "GC",
    "XRING",
    "XFLAGS",
    "XPROG",
    "HRING",
    "HFLAGS",
    "HCNT",  # L1 addresses
    "XTILE",
    "HTILE",  # tile bytes of x, h
    "KT",
)
WSH_HUB_MCAST_RT = Layout(
    "XM_RT",
    "F",
    "NF",
    "ROWS",
    "MX0",
    "MY0",
    "MX1",
    "MY1",
    "NREC",  # the hub's own NOC1 multicast sub-rectangle and its cores
    "STAMPS",
    "HUB",  # 1: feeder 0 (also multicasts the h rows)
    "NSUB",  # sub-rectangles (the hub's included)
    ("SUBS", None),  # 5 a further sub-rectangle (corners, cores); then the start barrier's master, whether this is
    # it, and (the master) the member count and the members' NoC x | y << 8
)
# role 3 (the h hub, WSH_HHUB): not built by shared.py
WSH_HUB_HHUB_CT = Layout("HH_CT", "KTD", "NS", "GC", "HRING", "HFLAGS", "HCNT", "HTILE")
WSH_HUB_HHUB_RT = Layout("HH_RT", "ROWS", "X0", "Y0", "X1", "Y1", "ND", "STAMPS", "MASTER")  # ND: the other cores
register(
    "wsh_hub.cpp",
    WSH_HUB_READ_CT,
    WSH_HUB_READ_RT,
    WSH_HUB_TILIZE_CT,
    WSH_HUB_TILIZE_RT,
    WSH_HUB_MCAST_CT,
    WSH_HUB_MCAST_RT,
    WSH_HUB_HHUB_CT,
    WSH_HUB_HHUB_RT,
)

# shared.shared_parts: the cluster cores
WSH_WRITER_CT = Layout(
    "CT",
    "KT",
    "GW",
    "WCOLS",  # WCOLS: tile columns of the gate/up matrix
    "KTD",
    "DC",
    "HT",
    ("ACCESSORS", None),  # TensorAccessorArgs(w13), (w2)
)
WSH_WRITER_RT = Layout("RT", "W", "WD", "J", "C0")  # W / WD: gate/up and down weight addresses; C0: first down column
register("wsh_writer.cpp", WSH_WRITER_CT, WSH_WRITER_RT)

WSH_READER_CT = Layout(
    "CT",
    "NPAIR",
    "BK",
    "KTD",
    "DC",
    "NS",
    "NX",
    "XFLAGS",
    "XPROG",
    "HRING",
    "HFLAGS",
    "HCNT",  # L1 addresses
    "HTILE",  # h tile bytes
    "S",
    "KSH",  # result rows a token, this op's row of them
    "ROWB",  # result row bytes
    "NCL",
    "KT",
    ("RESULT", None),  # TensorAccessorArgs(result); WSH_FOLD: then WSH_READER_FOLD_CT
)
WSH_READER_FOLD_CT = Layout(  # (relative to the end of the result's TensorAccessorArgs)
    "FOLD_CT",
    "NE",  # end cores a cluster
    "ERING",
    "EFLAGS",  # the end cores' ring and flags (L1)
    "FCRED",
    "FSCR",  # this core's credit words and flag scratch (L1)
    "GC",
)
WSH_READER_RT = Layout(
    "RT",
    "J",
    "ROWS",
    "NBLK",  # x blocks of the cluster
    "C0",
    "CL",
    "RESULT",  # result address
    "T",
    "NF",
    ("FEEDERS", None),  # NF feeders' NoC x | y << 8; (WSH_FOLD) the NE end cores'; the start barrier's master
)
register("wsh_reader.cpp", WSH_READER_CT, WSH_READER_RT, WSH_READER_FOLD_CT)

WSH_COMPUTE_CT = Layout("CT", "KT", "NPAIR", "BK", "KTD", "DC")
WSH_COMPUTE_RT = Layout("RT", "STAMPS", "ROWS")
register("wsh_compute.cpp", WSH_COMPUTE_CT, WSH_COMPUTE_RT)

# shared.build_fold: the end cores
FOLD_READER_CT = Layout(
    "CT",
    "K",  # routed rows a token
    "ROW_BYTES",
    "W_SCRATCH",  # the weight scratch (L1, 64 B aligned)
    "NBUF",
    "W_CB_BYTES",
    "NE",
    "NCL",
    "R",
    "T",
    "END_RING",
    "END_FLAGS",  # L1 addresses
    "GC",
    "WRITER_CREDITS",  # the writers' FCRED (L1)
    "ROWS_CB",
    "W_CB",
    ("ACCESSORS", None),  # TensorAccessorArgs(routed rows), (w)
)
FOLD_READER_RT = Layout(
    "RT",
    "ROWS",
    "W",  # routed rows and gate weights addresses
    "C",
    "E",  # cluster, end core
    "STAMPS",
    ("WRITERS", None),  # GC writers' NoC x | y << 8, the master's, (the master) member count and members
)
register("fold_reader.cpp", FOLD_READER_CT, FOLD_READER_RT)

FOLD_WRITER_CT = Layout("CT", "ROW_BYTES", "NE", "NCL", "R", "T", "OUT_CB", ("ACCESSORS", None))  # (y), (fence)
FOLD_WRITER_RT = Layout("RT", "Y", "C", "E", "STAMPS", "FENCE")  # Y / FENCE: addresses
register("fold_writer.cpp", FOLD_WRITER_CT, FOLD_WRITER_RT)

FOLD_COMPUTE_CT = Layout("CT", "S")  # rows a token (K + 1)
FOLD_COMPUTE_RT = Layout("RT", "TOKENS", "STAMPS")
register("fold_compute.cpp", FOLD_COMPUTE_CT, FOLD_COMPUTE_RT)


# ---------------------------------------------------------------- ep.py, tree.py: EP lists, combine and the EP32 tree

# ep.build_lists
E4_LISTS_RD_CT = Layout(
    "CT",
    "TOK_BUF",  # (L1) this core's topk rows
    "POS",  # (L1) the stream-position table
    "EPC",
    ("ACCESSORS", None),  # TensorAccessorArgs(grp), (pos)
)
E4_LISTS_RD_RT = Layout("RT", "FIRST", "TOKENS", "GRP_ADDR", "POS_ADDR")  # FIRST: the range's first group token
register("e4_lists_rd.cpp", E4_LISTS_RD_CT, E4_LISTS_RD_RT)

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
register("e4_lists.cpp", E4_LISTS_CT, E4_LISTS_RT)

# ep.build_combine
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
register("e4_comb_rd.cpp", E4_COMB_RD_CT, E4_COMB_RD_RT)

E4_COMB_CP_CT = Layout("CT", "TAB", "TAB_FLAG")  # (L1) the run table, its flag word
E4_COMB_CP_RT = Layout("RT", "NT", "STAMPS")
register("e4_comb_cp.cpp", E4_COMB_CP_CT, E4_COMB_CP_RT)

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
register("e4_comb_wr.cpp", E4_COMB_WR_CT, E4_COMB_WR_RT)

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
# After the fabric connection args (relative to where build_from_args leaves arg_idx).
E4_COMB_PORT_TAIL = Layout(
    "RTF",
    "HOMES",  # the homes this port serves (bit mask)
    "LINK",
    "SELF_XY",
    "NF",  # the feeder count
    ("FEEDERS", None),  # each feeder's adder index (NA words), then the homes reached the other way round (bit mask)
)
register("e4_comb_port.cpp", E4_COMB_PORT_CT, E4_COMB_PORT_RT, E4_COMB_PORT_TAIL)

# ep.build_home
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
register("e4_home_rd.cpp", E4_HOME_RD_CT, E4_HOME_RD_RT)

WE_COMPUTE_CT = Layout("CT", "S")  # rows a token
WE_COMPUTE_RT = Layout("RT", "NT", "STAMPS")
register("we_compute.cpp", WE_COMPUTE_CT, WE_COMPUTE_RT)

WE_WRITER_CT = Layout("CT", "ROW_BYTES", ("Y_ACCESSOR", None))  # then TensorAccessorArgs(y)
WE_WRITER_RT = Layout("RT", "Y_ADDR", "T0", "NT", "STAMPS")
register("we_writer.cpp", WE_WRITER_CT, WE_WRITER_RT)

# ep.local_rows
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
register("local_rows.cpp", LOCAL_ROWS_CT, LOCAL_ROWS_RT)

# tree.lists
LISTS_CT = Layout(
    "CT",
    "T",
    "TX",
    "SP",
    "M",
    "SCRATCH",  # (L1)
    ("ACCESSORS", None),  # TensorAccessorArgs of GRP .. GATES, then META, LOOKUP, STATUS (RT order)
)
LISTS_RT = Layout(
    "RT",
    "GRP",  # (DRAM addresses from here to GATES)
    "X",
    "XB",
    "IDS",
    "DST",
    "CNT",
    "BACK",
    "GATES",
    "ME",
    "CHIP",
    ("CORES", 0),  # PAR + N words: core k's NoC x | y << 8
    "META",  # (+ PAR + N, DRAM addresses from here on)
    "LOOKUP",
    "STATUS",
)
register("lists.cpp", LISTS_CT, LISTS_RT)

# tree.tree_program
REVERSE_TREE_CT = Layout(
    "CT",
    "COUNTER",  # (L1) the counters
    "BUF",  # (L1) scratch: headers, then the table at BUF + 4096
    "PAGES",
    "WAVES",
    ("ACCESSORS", None),  # TensorAccessorArgs(o), (out), (meta)
)
REVERSE_TREE_RT = Layout(
    "RT",
    "O_ADDR",
    "OUT_ADDR",
    "META_ADDR",
    "CHANNEL",
    "PEER_CHIP",
    "MESH_ID",
    "GATE_XY",
    (
        "BANKS",
        None,
    ),  # TREE_CORES staging cores' NoC x | y << 8; TREE_WRITE: then the reverse port's, the fabric connection
)
REVERSE_TREE_GATE_RT = Layout("GATE_RT", ("PORTS", 8))  # TREE_GATE: the channels' port cores' NoC x | y << 8
register("reverse_tree.cpp", REVERSE_TREE_CT, REVERSE_TREE_RT, REVERSE_TREE_GATE_RT)

HOME_COPY_CT = Layout("CT", "TX", "BUF", "COUNTER", ("ACCESSORS", None))  # TensorAccessorArgs(o), (back), (out)
HOME_COPY_RT = Layout("RT", "SRC", "INFO", "OUT", "GATE_XY", "MESH_ID", "LINK", "MASK", "PEERS")
register("home_copy.cpp", HOME_COPY_CT, HOME_COPY_RT)

REDUCE_Y_CT = Layout("CT", "COUNTER", "BUF", "PAGES", "WAVES")  # REVERSE_TREE_CT without the accessors
register("reduce_y_compute.cpp", REDUCE_Y_CT)


# ---------------------------------------------------------------- chip layout values the kernels read by name

DRAM_EAST_X = 6  # first logical column on the chip's east half (DRAM side 1); config.DRAM_EAST_X
CONSTANT_DEFINES = {"STREAM_EAST_X": str(DRAM_EAST_X)}  # (fk_reader.cpp)


# ---------------------------------------------------------------- the equivalence check


def _strip(text):
    import re

    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    text = re.sub(r"\s+", "", text)
    # (a run that starts at 0 reads as NAME + i: "(0+i" is "(i")
    text = re.sub(r"([(<,\[])0\+", r"\1", text)
    return re.sub(r"\+0([)>,\]])", r"\1", text)


def check(old_dir, new_dir):
    import os
    import re

    bad = []
    for name, layouts in FILES.items():
        new = open(os.path.join(new_dir, name)).read()
        old = open(os.path.join(old_dir, name)).read()
        table = dict(defines(*layouts), **CONSTANT_DEFINES)
        sub = re.sub(r"\b[A-Z][A-Z0-9_]*\b", lambda m: table.get(m.group(0), m.group(0)), new)
        if _strip(sub) != _strip(old):
            a, b = _strip(sub), _strip(old)
            i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
            bad.append(f"{name}: differs at ...{b[max(0, i - 60):i + 60]}... (new: ...{a[max(0, i - 60):i + 60]}...)")
    return bad


if __name__ == "__main__":
    import os
    import sys

    if len(sys.argv) != 3 or sys.argv[1] != "--check":
        sys.exit(__doc__)
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
    problems = check(sys.argv[2], here)
    print("\n".join(problems) or f"{len(FILES)} kernels read the same argument slots")
    sys.exit(1 if problems else 0)
