"""Build-time hardware-rule guards (NOC audit, 2026-11-26; DESIGN.md §1.1 / §1.2, §2.18 NOC).

Checked once per built program (at its launcher's construction), never per call:
  * K1  no core runs two data-movement kernels on one NoC (a NoC0 reader and a NoC0 writer on one core hung the
        device, DM s8), nor two on one RISC;
  * K4  no dynamic NoC mode (DM_DYNAMIC_NOC hung chips);
  * coordinates (probe_coords): every worker's NoC0 and NoC1 coordinates are equal (translated coordinates). The
        builders address every NoC target (credits, semaphores, multicast rectangles, shard and partner reads) with
        the NoC0 coordinate on either NoC, so an untranslated die would send NoC1 traffic to another tile; and every
        worker sits in the Tensix area (rows 2-11, never the DRAM / L2CPU columns x = 0, 8, 9), so a raw-xy target
        taken from that map is never a DRAM, ARC, PCIe or Ethernet tile.
  * fabric doors (X7, check_fabric_doors): in a kernel that uses the fabric API, every NoC-address builder
        (get_noc_addr_from_bank_id, page_noc, safe_get_noc_addr, get_noc_addr) names its NoC as noc_index (this RISC's
        own traffic) or FAB_NOC / edm_to_local_chip_noc (an address carried in a fabric header, written by the
        receiving die's router on that NoC), never a literal or another name. A header address built for NoC 0 sends
        the router's NoC1 writes into each bank's NoC0 door (BH-100 / BH-76; X1-X6 did, DESIGN.md §2.17.X7). Source
        check of the kernel file and its local includes, once per file version; it cannot follow a value from a
        noc_index builder into a header (a builder of the issuing RISC's NoC put in a header is not caught).
DRAM is addressed by bank id (get_noc_addr_from_bank_id / TensorAccessor with the issuing kernel's NoC), so D1-D3 hold
by tt-metal's dram_views as long as K1 holds; fabric headers address the receiving router's NoC (X7, above)."""

import os
import re

# tt-metal kernel_types.cpp: ReaderDataMovementConfig = RISCV_1 on preferred_noc_for_dram_read (NOC_0),
# WriterDataMovementConfig = RISCV_0 on preferred_noc_for_dram_write (NOC_1) (Blackhole and Wormhole)
_READER = (1, 0)
_WRITER = (0, 1)
_NOC_NAMES = {"NOC_0": 0, "RISCV_0_default": 0, "NOC_1": 1, "RISCV_1_default": 1}
_PROC_NAMES = {"RISCV_0": 0, "RISCV_1": 1}


def _enum_val(e, names):
    for get in (lambda: int(e), lambda: int(e.value)):
        try:
            return get()
        except Exception:  # noqa: BLE001
            pass
    return names.get(str(e).rsplit(".", 1)[-1])


def dm_slot(cfg):
    """(processor, noc, dynamic) of a kernel config descriptor, or None for compute / unknown configs."""
    n = type(cfg).__name__
    if n == "ReaderConfigDescriptor":
        return _READER + (False,)
    if n == "WriterConfigDescriptor":
        return _WRITER + (False,)
    if n == "DataMovementConfigDescriptor":
        p, q = _enum_val(cfg.processor, _PROC_NAMES), _enum_val(cfg.noc, _NOC_NAMES)
        if p is None or q is None:
            return None
        return p, q, "DYNAMIC" in str(getattr(cfg, "noc_mode", ""))
    return None


def check_dm(entries, what="program"):
    """entries: [(name, cores, processor, noc, dynamic)]. Raises RuntimeError on a K1 / K4 violation."""
    by_core = {}
    for name, cores, p, q, dyn in entries:
        if dyn:
            raise RuntimeError(f"automatmul {what}: kernel {name} uses dynamic NoC mode (DESIGN.md §1.2 K4)")
        for c in cores:
            for n2, p2, q2 in by_core.get(c, ()):
                if q2 == q:
                    raise RuntimeError(f"automatmul {what}: core {c} runs {n2} and {name} on NoC{q} "
                                       f"(DESIGN.md §1.2 K1: never two RISCs of one core on one NoC)")
                if p2 == p:
                    raise RuntimeError(f"automatmul {what}: core {c} runs {n2} and {name} on one RISC")
            by_core.setdefault(c, []).append((name, p, q))


def _cores(kd):
    for r in kd.core_ranges.ranges():
        for y in range(r.start.y, r.end.y + 1):
            for x in range(r.start.x, r.end.x + 1):
                yield x, y


def check_program(prog, what="program", geo=None):
    """K1 / K4 over a ttnn ProgramDescriptor's data-movement kernels, the fabric-door rule (X7) on their sources, and
    (geo: the die's _cost_bands.Geometry, launch_geometry) K5 / K6 / K7 on its broadcasts (check_mcasts)."""
    entries = []
    for i, kd in enumerate(prog.kernels):
        s = dm_slot(kd.config)
        if s is None:
            continue
        name = f"{i}:{str(getattr(kd, 'kernel_source', ''))[-40:]}"
        entries.append((name, list(_cores(kd)), s[0], s[1], s[2]))
        check_kernel_doors(kd, what)
    check_dm(entries, what)
    check_mcasts(prog, geo, what)


# ------------------------------------------------------------------------------------------------ X7 fabric doors
_FABRIC_INC = "tt_metal/fabric/hw/inc"
_NOC_OK = {"noc_index", "FAB_NOC", "edm_to_local_chip_noc", "tt::tt_fabric::edm_to_local_chip_noc"}
# builder -> index of its NoC argument (absent = the default, noc_index)
_NOC_ARG = {"get_noc_addr_from_bank_id": 2, "page_noc": 2, "safe_get_noc_addr": 3, "get_noc_addr": 3}
_CALL = re.compile(r"\b(get_noc_addr_from_bank_id|page_noc|safe_get_noc_addr|get_noc_addr)\s*(<[^<>()]*>)?\s*\(")
_INC = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
_DECL = re.compile(r"\buint8_t\s+(\w+)\s*[,)]")  # uint8_t function parameters: a helper forwarding its NoC
_PARAM = re.compile(r"(const\s+)?(u?int(8|16|32|64)_t|size_t|bool)\s+\w+")
_DOORS_SEEN = {}


def _strip_comments(src):
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n") or " ", src, flags=re.S)  # keep lines
    return re.sub(r"//[^\n]*", "", src)


def _args(src, i):
    """split the argument list opening at src[i] == '(' at top-level commas -> (args, index after ')')"""
    depth, cur, out = 0, [], []
    for j in range(i, len(src)):
        ch = src[j]
        if ch in "([{":
            depth += 1
            if depth == 1:
                continue
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                out.append("".join(cur).strip())
                return [a for a in out if a], j + 1
        elif ch == "," and depth == 1:
            out.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    return out, len(src)


def _sources(path, text=None, seen=None):
    """[(file, comment-free text)] of a kernel and its local includes (resolved next to the including file)."""
    seen = set() if seen is None else seen
    if text is None:
        if path in seen or not os.path.isfile(path):
            return []
        seen.add(path)
        with open(path) as f:
            text = f.read()
    out = [(path, _strip_comments(text))]
    base = os.path.dirname(path) if path else ""
    for inc in _INC.findall(out[0][1]):
        p = os.path.join(base, inc)
        if os.path.isfile(p):
            out += _sources(p, None, seen)
    return out


def door_violations(path, text=None):
    """[(file, line, call, noc argument)] of NoC-address builders with a NoC other than noc_index / FAB_NOC in a kernel
    that uses the fabric API (empty for other kernels). text: the source when it is not a file (path: where its local
    includes resolve)."""
    srcs = _sources(path, text)
    if not any(_FABRIC_INC in s for _, s in srcs):
        return []
    params = {m for _, s in srcs for m in _DECL.findall(s)}  # a helper forwarding its own NoC parameter
    bad = []
    for f, s in srcs:
        for m in _CALL.finditer(s):
            name = m.group(1)
            args, _ = _args(s, m.end() - 1)
            k = _NOC_ARG[name]
            if len(args) <= k:
                continue  # the default NoC (noc_index)
            a = args[k]
            if all(_PARAM.fullmatch(x) for x in args):
                continue  # the helper's own definition, not a call
            if a in _NOC_OK or (re.fullmatch(r"\w+", a) and a in params and not a.isdigit()):
                continue
            bad.append((os.path.basename(f), s.count("\n", 0, m.start()) + 1, name, a))
    return bad


def check_kernel_doors(kd, what="program"):
    """X7 fabric-door rule on one kernel descriptor (file-path kernels, and source kernels' local includes)."""
    src = str(getattr(kd, "kernel_source", "") or "")
    is_file = "FILE_PATH" in str(getattr(kd, "source_type", "FILE_PATH"))
    try:
        key = (src, os.path.getmtime(src)) if is_file else (hash(src), 0)
    except OSError:
        return
    bad = _DOORS_SEEN.get(key)
    if bad is None:
        if is_file:
            bad = door_violations(src)
        else:
            from ._hw import KDIR

            bad = door_violations(os.path.join(KDIR, "_source_.cpp"), src)
        _DOORS_SEEN[key] = bad
    if bad:
        f, ln, call, a = bad[0]
        raise RuntimeError(f"automatmul {what}: {f}:{ln} {call}(..., {a}) in a fabric kernel; NoC addresses there name "
                           f"noc_index (own traffic) or FAB_NOC (fabric headers: the receiving router writes on "
                           f"edm_to_local_chip_noc, so a NoC0-door DRAM address breaks BH-100 / BH-76; DESIGN.md "
                           f"§1.1, §2.17.X7). {len(bad)} site(s): {bad[:6]}")


def check_coords(cmap, what="probe_coords"):
    """cmap: logical (x, y) -> (noc0_x, noc0_y, noc1_x, noc1_y). Raises NotImplementedError when a worker's NoC0 and
    NoC1 coordinates differ or one lies outside the Tensix area (see the module doc)."""
    for c, v in cmap.items():
        x0, y0, x1, y1 = (int(t) for t in v[:4])
        if (x0, y0) != (x1, y1):
            raise NotImplementedError(f"automatmul {what}: logical core {c} has NoC0 ({x0}, {y0}) != NoC1 ({x1}, {y1}); "
                                      "the builders need translated (NoC-independent) worker coordinates")
        if not (2 <= y0 <= 11) or x0 in (0, 8, 9):
            raise NotImplementedError(f"automatmul {what}: logical core {c} maps to ({x0}, {y0}), outside the Tensix "
                                      "area (rows 2-11, not the DRAM / L2CPU columns 0, 8, 9)")


# ------------------------------------------------------------------------------- K5 / K6 / K7: broadcast trees (GRD)
# DESIGN.md §1.2 K6 (GRD, 2026-12-02). The ISA's rule (tt-isa-documentation BlackholeA0/NoC/MemoryMap.md,
# NOC_CMD_PATH_RESERVE): a path-reserving broadcast can lose a flit and hang the NoC when its reservation is refused at a
# router two or more hops past the initiating tile's router because another broadcast holds the virtual channel the
# reservation needs there. A VC is held per link (router -> router, or router -> NIU): the 4-bit number is dateline x
# class x buddy (NoC README "Virtual channels"); every broadcast is class 0b10, so two broadcasts can hold each other's
# VC only on a link both trees use, with equal buddy bits (static VC; tt-metal's kernels: NOC_MULTICAST_WRITE_VC = 4,
# buddy 0; dispatch: 5, buddy 1). The dateline bit is not used to clear a pair (its flip points for broadcasts are not
# documented). A linked run holds its tree's VCs from its reservation until its closing packet has passed; an unlinked
# packet holds each link while it passes.
#   K6 (enforced): two broadcasts on one NoC from different sequencing chains (nothing orders one after the other's
#       last packet has drained) whose trees share a link, with equal VCs, where the link is >= 2 hops past one of the
#       initiators' routers and that one reserves its path. The planner drops such a candidate (BANDS: _bands._build5;
#       the other modes' trees are disjoint by construction and the launch check below proves it per program).
#   K5 (enforced): the same pair without path reservation on either side: any shared link (deadlock rule).
#   K6-chain (reported, not enforced): successive transactions of one chain (the same sender's next chunk or rectangle,
#       a group's next sender after its valid word) are ordered by program order or by one destination's flag only, not
#       by all destinations' acknowledgements; DESIGN.md §4 GRD-1.
#   K7 / SRC_INCLUDE (enforced): every broadcast has a destination other than its initiator (no 1x1 rectangle on the
#       sender: ISA NOC_CMD_BRCST_SRC_INCLUDE), and its destination count is the rectangle's receivers less itself.
# Trees follow the ISA's broadcast route with X as the major axis (tt-metal never sets NOC_CMD_BRCST_XY;
# tt-isa-documentation Diagrams/Src/NoC.lua plot_broadcast_path): X to the rectangle's start column unless the sender's
# column is inside the rectangle, then Y from the sender's row (NoC0 south, NoC1 north; torus), filling each wanted row
# along X from that column until every wanted column is covered (wrapping when the sender sits inside). Only Tensix
# workers eject (firmware masks the other tiles); the initiator does not (no loopback source).
NOC_TORUS = (17, 12)
VC_MC = 4  # NOC_MULTICAST_WRITE_VC: class 0b10, buddy 0, static (every automatmul multicast and semaphore multicast)
_TREES = {}


def bcast_tree(noc, src, rect, rx, gxy=NOC_TORUS):
    """Links of one broadcast as {resource: hops}. noc 0 / 1; src physical (x, y); rect physical (x0, y0, x1, y1) with
    x0 <= x1, y0 <= y1; rx: physical tiles that receive (Tensix workers). Resources: (noc, (x, y), (nx, ny)) a router ->
    router link, valued by the hop count of its downstream router from the initiator's router; (noc, "e", (x, y)) a
    router -> NIU delivery, valued by its router's hop count."""
    key = (noc, src, rect, rx, gxy)  # rx: a frozenset (its hash is cached)
    t = _TREES.get(key)
    if t is not None:
        return t
    GX, GY = gxy
    x0, y0, x1, y1 = rect
    s = 1 if noc == 0 else -1
    sx = x0 if noc == 0 else x1
    nwx, nwy = x1 - x0 + 1, y1 - y0 + 1
    out = {}
    x, y = src
    d = 0
    if not x0 <= x <= x1:  # stage 1: along X to the start column
        while x != sx:
            nx = (x + s) % GX
            d += 1
            out[(noc, (x, y), (nx, y))] = d
            x = nx
    left = nwy
    while True:  # stage 2: along Y, each wanted row filled along X (stage 3)
        if y0 <= y <= y1:
            xx, dd, cnt = x, d, nwx
            while True:
                if x0 <= xx <= x1:
                    if (xx, y) in rx and (xx, y) != tuple(src):
                        out[(noc, "e", (xx, y))] = dd
                    cnt -= 1
                    if cnt == 0:
                        break
                nx = (xx + s) % GX
                dd += 1
                out[(noc, (xx, y), (nx, y))] = dd
                xx = nx
            left -= 1
            if left == 0:
                break
        ny = (y + s) % GY
        d += 1
        out[(noc, (x, y), (x, ny))] = d
        y = ny
    if len(_TREES) > 8192:  # bounded: a tree holds up to ~400 links
        _TREES.clear()
    _TREES[key] = out
    return out


class Mcast:
    """One broadcast stream as a kernel issues it: NoC, initiator and rectangle (physical), static VC, path reservation,
    its sequencing chain (streams of one chain are ordered among themselves; different chains are not), destination
    count as the kernel was given it (None: not checked), and a label for messages."""
    __slots__ = ("noc", "src", "rect", "vc", "pr", "chain", "ndst", "what", "epoch")

    def __init__(self, noc, src, rect, chain, vc=VC_MC, pr=True, ndst=None, what="", epoch=0):
        x0, y0, x1, y1 = rect
        self.noc, self.src, self.chain, self.epoch = int(noc), tuple(src), chain, epoch
        self.rect = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self.vc, self.pr, self.ndst, self.what = vc, pr, ndst, what

    def __repr__(self):
        g = lambda a, d=None: getattr(self, a, d)  # noqa: E731  (also while __init__ runs: traceback rendering)
        return f"{g('what') or 'mc'}[noc{g('noc')} {g('src')}->{g('rect')} chain={g('chain')}]"


def _shared(ta, tb):
    if len(ta) > len(tb):
        ta, tb = tb, ta
    return [k for k in ta if k in tb]


def mcast_violations(mcs, rx, gxy=NOC_TORUS, first=True, chains=False):
    """K5 / K6 / K7 over a program's broadcasts. mcs: [Mcast]; rx: physical receiving tiles. -> [(rule, text)]
    (first: stop at the first violation). chains=True also lists the K6-chain pairs (same chain, report only)."""
    out = []
    trees = []
    for m in mcs:
        t = bcast_tree(m.noc, m.src, m.rect, rx, gxy)
        trees.append(t)
        nd = sum(1 for k in t if k[1] == "e")
        if nd == 0:
            out.append(("K7", f"{m!r}: no destination other than the initiator (NOC_CMD_BRCST_SRC_INCLUDE rule)"))
        elif m.ndst is not None and m.ndst != nd:
            out.append(("K7", f"{m!r}: destination count {m.ndst} != {nd} receivers in the rectangle"))
        if out and first:
            return out
    for i in range(len(mcs)):
        a, ta = mcs[i], trees[i]
        for j in range(i + 1, len(mcs)):
            b, tb = mcs[j], trees[j]
            if a.noc != b.noc or a.vc != b.vc:
                continue
            same = a.chain == b.chain
            if same and not chains:
                continue
            for k in _shared(ta, tb):
                hit = None
                if a.pr and ta[k] >= 2:
                    hit = (a, b, ta[k])
                elif b.pr and tb[k] >= 2:
                    hit = (b, a, tb[k])
                elif not a.pr and not b.pr:
                    out.append(("K5", f"{a!r} and {b!r} share {k} without path reservation"))
                    break
                if hit:
                    rule = "K6-chain" if same else "K6"
                    out.append((rule, f"{hit[0]!r} reserves {k} {hit[2]} hops out while {hit[1]!r} can hold its VC"))
                    break
            if out and first and out[-1][0] != "K6-chain":
                return out
    return out


# ------------------------------------------------------------------------------------- BANDS candidates (planner)
def bands_mcasts(g, pl):
    """The activation broadcasts of a built BANDS candidate (_cost_bands.build): one chain per activation group (its
    senders take the chunks in turn, each after the previous chunk's valid word), every sender into every rectangle of
    its group that has a destination other than itself (_bands.mc_rect_args)."""
    from ._cost_bands import rect_phys

    out = []
    for gi, gr in enumerate(pl["agroups"]):
        for s in gr["senders"]:
            for r in gr["rects"]:
                if len(r["cores"]) - (1 if s in r["cores"] else 0) == 0:
                    continue
                out.append(Mcast(pl["noc_a"], g.phys[s], rect_phys(g, r["noc0"]), ("bands", gi),
                                 what=f"band{gr['band']} sender {s}"))
    return out


def receivers(g):
    """Physical tiles that receive broadcasts on a die (_cost_bands.Geometry): its Tensix workers."""
    rx = g.__dict__.get("_rx")
    if rx is None:
        rx = g.__dict__["_rx"] = frozenset(g.phys.values())
    return rx


def bands_ok(w, pl):
    """K5 / K6 / K7 for one BANDS candidate: False drops it before pricing (DESIGN.md §1.2 K6)."""
    if pl is None or not k6_enabled():
        return True
    from ._cost_bands import geometry

    g = geometry(w)
    return not mcast_violations(bands_mcasts(g, pl), receivers(g))


# ------------------------------------------------------------------------------------- built programs (launch)
# Every kernel that broadcasts, and where its runtime args hold the rectangle (NoC coordinates; NoC1 order is end corner
# first, normalized by Mcast). A kernel whose source (or a local include) calls a broadcast API and is not listed here
# is refused: the launch check would not see its trees. Fabric kernels send NocUnicast* headers only (the receiving
# router's local writes are unicast, class 0b00 / 0b01: they cannot hold a broadcast VC); a NocMulticast header would
# make the router broadcast on FAB_NOC and is refused by the same rule.
_MC_CALL = re.compile(r"\b(noc_async_write_multicast\w*|noc_semaphore_set_multicast\w*|async_write_multicast|"
                      r"set_multicast|to_noc_multicast\w*|NocMulticast\w*)\s*[(<{]")
_ASTREAM = {"astream_out.cpp", "l1s_astream.cpp"}
_IN0 = {"mm2d_in0_sender.cpp": 18, "in0s_wr.cpp": 18, "xfu_in0_sender.cpp": 18, "tt_mm2d_in0_sender.cpp": 18,
        "in0s_tt_wr.cpp": 18, "mm2d_in1_sender_writer.cpp": 13}  # rect at args 2-5; compile arg: destination count
_SKIPPABLE = {"mm2d_in0_sender.cpp", "in0s_wr.cpp", "mm2d_in1_sender_writer.cpp"}  # honour SKIP_MCAST
_MC_SEEN = {}


def _kernel_file(kd):
    src = str(getattr(kd, "kernel_source", "") or "")
    return src if "FILE_PATH" in str(getattr(kd, "source_type", "FILE_PATH")) else ""


def _broadcasts(path):
    """Whether a kernel file (or a local include) calls a broadcast API (cached per file version)."""
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return False
    r = _MC_SEEN.get(key)
    if r is None:
        r = _MC_SEEN[key] = any(_MC_CALL.search(s) for _, s in _sources(path))
    return r


def _args_of(kd, x, y):
    try:
        return [int(v) for v in kd.runtime_args[x][y]]
    except Exception:  # noqa: BLE001  (no args on this core)
        return []


def _list(v):
    try:
        return list(v or [])
    except TypeError:
        return []


def _defines(kd):
    out = {}
    for d in _list(getattr(kd, "defines", None)):
        try:
            k, v = d
        except Exception:  # noqa: BLE001
            continue
        out[str(k)] = str(v)
    return out


def program_mcasts(prog, g):
    """[Mcast] of a ProgramDescriptor as built (per-core runtime args, before the arg-table conversion). g: the die's
    _cost_bands.Geometry (logical -> physical; its translated map inv). Chains: an astream group (its sender list), or
    one sender core (mm2d / 1D / CCL in0 and in1 senders, wdist). Epochs: the fused MLP's phase B runs after every
    phase-A writer has counted (mlp_astream.cpp hidden barrier)."""
    from ._cost_bands import rect_phys

    out = []

    def rect(a, i):
        x0, y0, x1, y1 = a[i:i + 4]
        r = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        return rect_phys(g, r)

    for ki, kd in enumerate(prog.kernels):
        s = dm_slot(kd.config)
        if s is None:
            continue
        noc = s[1]
        path = _kernel_file(kd)
        base = os.path.basename(path)
        if not path or not _broadcasts(path):
            continue
        defs = _defines(kd)
        ct = [int(v) for v in _list(getattr(kd, "compile_time_args", None))]
        phases = None
        if base in _ASTREAM:
            phases = [(0, 0)]
        elif base == "mlp_astream.cpp":
            phases = [(0, 0), (int(defs.get("AMM_RT_B", "0")), 1)]
        elif base not in _IN0 and base != "wdist.cpp":
            raise RuntimeError(f"automatmul program: kernel {base} broadcasts but the K5 / K6 launch check cannot read "
                               f"its rectangles (_guards.program_mcasts; DESIGN.md §1.2 K6)")
        if base in _SKIPPABLE and "SKIP_MCAST" in defs:
            continue
        for x, y in _cores(kd):
            a = _args_of(kd, x, y)
            if not a:
                continue
            src = g.phys[(x, y)]
            if phases is not None:
                for off, ep in phases:
                    if len(a) < off + 24 or a[off] == 0 or a[off + 8] >= a[off + 7]:
                        continue
                    S = a[off + 7]
                    chain = ("astream", ki, ep, tuple(a[off + 9:off + 9 + S]))
                    for r in range(a[off + 23]):
                        i = off + 13 + 5 * r
                        out.append(Mcast(noc, src, rect(a, i), chain, ndst=a[i + 4], what=f"{base}@{(x, y)}",
                                         epoch=ep))
            elif base == "wdist.cpp":
                if a[0] and a[6]:
                    out.append(Mcast(noc, src, rect(a, 2), ("wdist", ki, (x, y)), ndst=a[6], what=f"{base}@{(x, y)}"))
            else:
                nd = ct[_IN0[base]] if len(ct) > _IN0[base] else None
                out.append(Mcast(noc, src, rect(a, 2), (base, ki, (x, y)), ndst=nd, what=f"{base}@{(x, y)}"))
    return out


def launch_geometry(co, device=None):
    """The die geometry the launch check routes on: the probed translated map and tt-metal's east DRAM anchor (as the
    planner's _cost_bands.geometry)."""
    from . import _cost_bands as CB

    anchor = None
    if device is not None:
        try:
            import ttnn

            a = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(device, ttnn.NOC.NOC_0)
            xs = [c.x for b, c in enumerate(a) if CB.EP_NOC0[b][0] == 9]
            anchor = min(xs) if xs else None
        except Exception:  # noqa: BLE001  (an unrecorded device: the translated map's order)
            anchor = None
    gx = 1 + max(c[0] for c in co)
    gy = 1 + max(c[1] for c in co)
    return CB.Geometry(anchor if anchor is not None else 6, gx, gy, co=co)


def k6_enabled():
    from . import _debug

    return _debug.get("K6") != "0"


def check_mcasts(prog, g, what="program"):
    """K5 / K6 / K7 on a built program (DESIGN.md §1.2): raises RuntimeError on the first violation."""
    if g is None or not k6_enabled():
        return
    mcs = program_mcasts(prog, g)
    if not mcs:
        return
    by_ep = {}
    for m in mcs:
        by_ep.setdefault(m.epoch, []).append(m)
    for ms in by_ep.values():
        v = mcast_violations(ms, receivers(g))
        if v:
            rule, text = v[0]
            raise RuntimeError(f"automatmul {what}: {rule} violation: {text} (DESIGN.md §1.2 {rule})")
