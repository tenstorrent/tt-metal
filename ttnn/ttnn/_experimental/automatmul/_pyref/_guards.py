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


def check_program(prog, what="program"):
    """K1 / K4 over a ttnn ProgramDescriptor's data-movement kernels, and the fabric-door rule (X7) on their sources."""
    entries = []
    for i, kd in enumerate(prog.kernels):
        s = dm_slot(kd.config)
        if s is None:
            continue
        name = f"{i}:{str(getattr(kd, 'kernel_source', ''))[-40:]}"
        entries.append((name, list(_cores(kd)), s[0], s[1], s[2]))
        check_kernel_doors(kd, what)
    check_dm(entries, what)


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
