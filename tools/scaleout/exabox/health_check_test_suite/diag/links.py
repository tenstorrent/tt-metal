# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The links stage's pair test and sweep.

pair   every chip-to-chip Ethernet link UMD discovers, tested as a 2-chip all-gather of each linked pair (galaxy/fabric_repro.py,
       data checked bit for bit); pairs run in rounds, no chip in two pairs of a round
sweep  after a link or CCL failure or a hang (in the pair test or a bus-bar step): tt-smi -glx_reset with its rescan and recount,
       then the links are read again and the pair test runs again, no new round past the sweep's cap. Where no reset can
       run (no tt-smi) the sweep runs on the chips as they are; a refused reset gate or a chip still missing after the
       reset ends it

What fails and what only warns follows the port a link is wired to (galaxy.UBB_ETH_PORTS):
  built-in link (board trace, cable cartridge)  a failure under load is a FAIL; a lane that did not train on a tray is a
                                              FAIL, also when on no tray (judged with all 32 chips there)
  QSFP-DD link  a failure under load is a FAIL only when the cabling descriptor the caller passes in (an FSD, the
                --qsfp-descriptor file) cables that link; with none, or one that does not list it, it is a WARN saying so
The layout found (trays, built-in links, QSFP-DD ports with no partner on any tray) is logged and kept in the check's
data. The QSFP-DD cables of ports 9, 10, 13, 14 are also judged against cable layouts the caller passes in as data
(stage config cable_layouts); with none, they are not judged.

Ethernet bandwidth is judged once, by the tests' eth_bandwidth: the pair test judges data and hangs only.
"""
from __future__ import annotations

import json
import importlib.util
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from .busbar import CCL_ERR, GALAXY_DIR, SETUP_ERR, STOP_GRACE_S, hardware_error
from .common import emit_result, emit_running, kill_process_group, log
from .galaxy import UBB_ETH_PORT_OF, UBB_ETH_PORTS, format_bdf, parse_bdf_physical
from .model import FAIL, PASS, SETUP_ERROR, SKIP, WARN, Check, Phase
from .naming import chip, link_end, port_name

LINKS_PAIR, LINKS_SWEEP = "links_pair", "links_sweep"
SETUP_S = 60
PAIR_S, SWEEP_S, OP_TIMEOUT_S, COMPILE_S = 10, 300, 30, 60  # a round waits PAIR_S + OP_TIMEOUT_S + COMPILE_S at most
DATA_MISMATCH_RC = 4  # fabric_repro's exit code for a bit-for-bit mismatch
FIRST_ERR = re.compile(r"(?:TT_THROW|\b\w+(?:Error|Exception)): [^\n]*")
DISCOVER = """import json, tt_umd as u
cd = u.TopologyDiscovery.create_cluster_descriptor()
print(json.dumps({"bdfs": {int(k): v for k, v in cd.get_chip_pci_bdfs().items()},
                  "links": {int(c): {int(ch): [int(rc), int(rch)] for ch, (rc, rch) in v.items()}
                            for c, v in cd.get_ethernet_connections().items()}}))"""


def discover(tt_metal: Path) -> dict:
    """UMD's chips and links, read in a child process so this one holds no device: {"bdfs": {chip: bdf}, "links": ...}."""
    out = subprocess.run([sys.executable, "-c", DISCOVER], capture_output=True, text=True, timeout=SETUP_S, check=True)
    d = json.loads(out.stdout.strip().splitlines()[-1])
    return {
        "bdfs": {int(k): v for k, v in d["bdfs"].items()},
        "links": {int(c): {int(ch): v for ch, v in m.items()} for c, m in d["links"].items()},
    }


NO_DESCRIPTOR = "no cabling descriptor given"


def load_cabling(path: Path | None, hostname: str | None = None) -> tuple[frozenset | None, str]:
    """The links an FSD (factory_system_descriptor.textproto) cables for this host, as (cabled, note): *cabled* is a set
    of frozenset({(tray, asic, channel), (tray, asic, channel)}) for an in-host link and of frozenset({(tray, asic,
    channel)}) for this host's end of a link to another host, None when there is no usable descriptor, and *note*
    says why not. Host ids are the hosts' positions in the descriptor; this host is the one whose hostname (or its first
    label) is *hostname* (default: this machine's). tray_id is the tray 1-4, asic_location 1-8, chan_id the channel."""
    if path is None:
        return None, NO_DESCRIPTOR
    name = (hostname or socket.gethostname()).split(".")[0]
    try:
        spec = importlib.util.spec_from_file_location(
            "_hc_ring_order", Path(__file__).resolve().parents[2] / "resolve_host_ring_order.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fsd = mod.parse_textproto(Path(path).read_text())
        as_list = lambda v: v if isinstance(v, list) else [v] if v else []  # noqa: E731
        mine = {i for i, h in enumerate(as_list(fsd.get("hosts"))) if str(h.get("hostname", "")).split(".")[0] == name}
        cabled = set()
        for c in as_list(fsd.get("eth_connections", {}).get("connection")):
            ends = [c.get("endpoint_a", {}), c.get("endpoint_b", {})]
            here = [e for e in ends if int(e.get("host_id", 0)) in mine]
            if here:
                cabled.add(
                    frozenset(
                        (int(e.get("tray_id", 0)), int(e.get("asic_location", 0)), int(e.get("chan_id", 0)))
                        for e in here
                    )
                )
    except Exception as e:  # a descriptor that cannot be read is as good as none: the stage must not die on it
        return None, f"cabling descriptor {Path(path).name} unreadable ({type(e).__name__}): treated as none given"
    if not mine:
        return None, f"cabling descriptor {Path(path).name} has no host {name}: treated as none given"
    return frozenset(cabled), f"cabling descriptor {Path(path).name}"


def _builtin(port: str | None) -> bool:
    """A link end not on a QSFP-DD cage: a board trace, a cable cartridge (CC) or a channel the map does not name."""
    return "QSFP" not in (port or "")


def _lane(end: dict) -> tuple[int, int, int]:
    return end["tray"], end["asic"], end["channel"]


def layout(disc: dict) -> dict:
    """The layout UMD found, from the trained links alone: {"trays", "builtin" (links up), "qsfp" (QSFP-DD ports with a lane
    up), "unused" (QSFP-DD ports with no lane up on any tray: not cabled in this layout), "absent" (built-in lanes down
    on a tray that has the chip, also when down on every tray: [{port, asic, channel, trays}])}."""
    where = {c: chip(b) for c, b in disc["bdfs"].items()}
    present: dict[int, set[int]] = {}  # asic -> trays with that chip
    up: dict[tuple[int, int], set[int]] = {}  # (asic, channel) -> trays with that lane up
    builtin = set()
    for c, w in where.items():
        if w["tray"]:
            present.setdefault(w["asic"], set()).add(w["tray"])
            for ch, remote in disc["links"].get(c, {}).items():
                up.setdefault((w["asic"], ch), set()).add(w["tray"])
                if _builtin(link_end(disc["bdfs"][c], ch)["port"]):
                    builtin.add(frozenset(((c, ch), tuple(remote))))
    qsfp, unused, absent = [], [], []
    trays = sorted({t for ts in present.values() for t in ts})
    for (ptype, pid), lanes in sorted(UBB_ETH_PORTS.items()):
        name = port_name(ptype, pid)
        if ptype == "QSFP_DD":
            (qsfp.append(pid) if any(up.get(lane) for lane in lanes) else unused.append(name))
            continue
        for asic, ch in lanes:
            # A built-in link is there on every Galaxy: down is a fault, also on every tray. With a chip missing, a lane
            # down everywhere may be one to that chip, so it is judged only against the trays where it is up.
            if not up.get((asic, ch)) and sum(map(len, present.values())) < 32:
                continue
            if gone := sorted(present.get(asic, set()) - up.get((asic, ch), set())):
                absent.append({"port": name, "asic": asic, "channel": ch, "trays": gone})
    return {"trays": trays, "builtin": len(builtin), "qsfp": qsfp,
            "unused": unused, "absent": absent}  # fmt: skip


def layout_line(lay: dict) -> str:
    qs = ", ".join(map(str, lay["qsfp"])) or "none"
    line = f"layout: trays {','.join(map(str, lay['trays'])) or 'none'}, {lay['builtin']} built-in links, QSFP-DD ports with a lane up: {qs}"
    return line + (
        f"; not cabled in this layout (no partner on any tray): {', '.join(lay['unused'])}" if lay["unused"] else ""
    )


class SweepSkipped(Exception):
    """The reset callback's refusal (the reset gate said no): the sweep does not run; the message says why."""


def pairs(links: dict) -> list[list[tuple[int, int, list[int]]]]:
    """Linked chip pairs as rounds of (a, b, a's channels): greedy edge colouring, most-connected chips first."""
    chans: dict[tuple[int, int], set[int]] = {}
    for c, m in links.items():
        for ch, (rc, rch) in m.items():
            a, b = sorted((int(c), int(rc)))
            chans.setdefault((a, b), set()).add(int(ch) if int(c) == a else int(rch))
    deg: dict[int, int] = {}
    for a, b in chans:
        deg[a], deg[b] = deg.get(a, 0) + 1, deg.get(b, 0) + 1
    rounds: list[list[tuple[int, int, list[int]]]] = []
    busy: list[set[int]] = []
    for a, b in sorted(chans, key=lambda e: (-(deg[e[0]] + deg[e[1]]), e)):
        i = next((i for i, r in enumerate(busy) if a not in r and b not in r), len(rounds))
        if i == len(rounds):
            rounds.append([])
            busy.append(set())
        rounds[i].append((a, b, sorted(chans[(a, b)])))
        busy[i].update((a, b))
    return rounds


def umd_index(bdfs: list[str], sys_root: Path = Path("/sys")) -> list[int] | None:
    """The TT_VISIBLE_DEVICES index of each BDF: its rank among the PCI devices with a tt-kmd node, sorted by address
    (UMD's own order, not the /dev number). None when one has no node (off the bus)."""
    root = sys_root / "bus/pci/devices"
    live = (
        sorted(d.name for d in root.iterdir() if any((d / "tenstorrent").glob("tenstorrent!*")))
        if root.is_dir()
        else []
    )
    full = [b if b.count(":") == 2 else f"0000:{b}" for b in bdfs]
    return [live.index(b) for b in full] if all(b in live for b in full) else None


def _short(bdf: str) -> str:
    return bdf.replace("0000:", "")


def _label(disc: dict, a: int, b: int) -> str:
    return f"{_short(disc['bdfs'][a])}-{_short(disc['bdfs'][b])}"


def link_ends(disc: dict, a: int, b: int, channels: list[int]) -> list[dict]:
    """The links of pair (a, b) by their *channels* on chip a, each end named by tray, port, ASIC and BDF (naming.link_end)."""
    return [
        {"a": link_end(disc["bdfs"][a], ch), "b": link_end(disc["bdfs"][b], disc["links"][a][ch][1])} for ch in channels
    ]


def name_chips(report: dict) -> None:
    """Add to every check of the *report*: ``bdf``, ``tray`` and ``asic`` (parallel lists, one entry per Galaxy chip the check
    blames, empty when it blames none) and ``link_ends`` (the links it names). A check blames chips in its data:
    ``blamed_chips`` (only the failing or warned ones, as naming.chip), the ends of ``link_ends`` and its ``parts``
    (the chips as format_bdf names them); nothing is read from its text."""
    for phase in report["phases"].values():
        for c in phase["checks"]:
            d = c["data"]
            ends = d.get("link_ends", [])
            bdfs = [m["bdf"] for m in d.get("blamed_chips", [])] + [e["bdf"] for link in ends for e in link.values()]
            bdfs += [p.split()[0] for p in c.get("parts", [])]
            named = {b: n for b in bdfs if (n := chip(b))["tray"] is not None}
            c["bdf"], c["tray"], c["asic"] = ([n[k] for n in named.values()] for k in ("bdf", "tray", "asic"))
            c["link_ends"] = ends


CABLE_PORTS = (9, 10, 13, 14)
FAMILY_PORTS = range(1, 7)  # the QSFP-DD ports whose cables tell a layout's family


def cable_check(disc: dict, layouts: list[dict]) -> Check:
    """links_cables: the closest of the caller's *layouts* ({"name", "cables": {port: [[tray, tray], ...]}, "ring": [port,
    ...], optional "family": {port: [[tray, tray], ...]} of ports 1-6}) to the lanes up on CABLE_PORTS (fewest expected
    lanes absent plus lanes not its own; a tie to the layout with more lanes), none with fewer cables than the floor the
    box's family sets: the first layout whose "family" lanes hold the box's ports 1-6 lanes (none up: no floor), which wins a tie.
    One WARN per absent cable, both ends by tray, port, ASIC and BDF; FAIL when it is on a ring port of a
    layout not marked "confirmed": false (that layout's absent cables are WARNs, not judged); WARN
    'layout unknown' with the lanes seen when the closest leaves lanes unexplained. A lane is absent only when both its
    chips are on PCIe."""
    on = {c: parse_bdf_physical(b) for c, b in disc["bdfs"].items()}
    bdf = {on[c]: b for c, b in disc["bdfs"].items() if on[c]}

    def lanes(spec: dict) -> set:  # (port, lower tray, higher tray, ASIC, channel)
        return {
            (int(p), a, b, asic, ch)
            for p, pairs_ in spec.items()
            for a, b in pairs_
            for asic, ch in UBB_ETH_PORTS[("QSFP_DD", int(p))]
            if (a, asic) in bdf and (b, asic) in bdf
        }

    def seen_on(ports) -> set:
        found = set()
        for c, m in disc["links"].items():
            for ch, (rc, rch) in m.items():
                if on.get(c) and on.get(rc) and on[c][0] < on[rc][0]:
                    e, f = UBB_ETH_PORT_OF.get((on[c][1], ch)), UBB_ETH_PORT_OF.get((on[rc][1], rch))
                    if e == f and e and e[0] == "QSFP_DD" and e[1] in ports:
                        found.add((e[1], on[c][0], on[rc][0], on[c][1], ch))
        return found

    up, low = seen_on(CABLE_PORTS), seen_on(FAMILY_PORTS)
    cables = [sum(map(len, lay["cables"].values())) for lay in layouts]
    floor = next((i for i, lay in enumerate(layouts) if low and low <= lanes(lay.get("family", {}))), None)
    fits = []
    for i, lay in enumerate(layouts):
        if floor is None or cables[i] >= cables[floor]:
            want = lanes(lay["cables"])
            fits.append((len(want - up) + len(up - want), -len(want), i != floor, i, want))
    *_, i, want = min(fits)
    name, ring = layouts[i]["name"], layouts[i].get("ring", [])
    confirmed = layouts[i].get("confirmed", True)
    missing = []
    for p, a, b in sorted({k[:3] for k in want - up}):
        absent = sorted(k[3:] for k in want - up if k[:3] == (p, a, b))
        ends = [{"a": link_end(bdf[(a, asic)], ch), "b": link_end(bdf[(b, asic)], ch)} for asic, ch in absent]
        missing.append({"port": p, "trays": [a, b], "ring": confirmed and p in ring, "ends": ends})
    unknown = up - want
    seen = ", ".join(f"tray {a}<->{b} port {p} ASIC U{asic} ch {ch}" for p, a, b, asic, ch in sorted(up))
    status = FAIL if any(m["ring"] for m in missing) else WARN if missing or unknown else PASS
    details = (
        f"cable layout {name}{'' if confirmed else ' (not confirmed, absent cables not judged)'}: {len(missing)} cables absent"
        + (f"; layout unknown, lanes up: {seen}" if unknown else "")
    )
    return Check(
        name="links_cables",
        status=status,
        ip="eth",
        details=details[:400],
        data={
            "layout": name,
            "missing": missing,
            "unknown": bool(unknown),
            "seen": seen,
            "link_ends": [e for m in missing for e in m["ends"]],
        },
    )


def _sfpi_without_tree() -> bool:
    """True when this python's ttnn finds its kernel compiler without a tree: its own runtime/sfpi or the system's."""
    spec = importlib.util.find_spec("ttnn")
    own = bool(spec and spec.origin) and (Path(spec.origin).parent / "runtime" / "sfpi").is_dir()
    return own or Path("/opt/tenstorrent/sfpi").is_dir()


def _first_error(text: str) -> str | None:
    """The first TT_THROW or Python exception line of a pair's log, from the error on."""
    m = FIRST_ERR.search(text)
    return m.group(0)[:200] if m else None


def _start_pair(d: Path, lab: str, idx: list[int], seconds: int, tt_metal: Path) -> subprocess.Popen:
    """The 2-chip all-gather of the chips at UMD indices *idx*, logging to <d>/<lab>.log."""
    # A whole-box TT_MESH_GRAPH_DESC_PATH (torus-cabled units) would replace the pair's own discovered 2-chip topology.
    env = {k: v for k, v in os.environ.items() if k != "TT_MESH_GRAPH_DESC_PATH"}
    # The pair runs from the installed wheel or the bundle, as the suite itself does: this python, cwd = galaxy/, and
    # the wheel's own kernels. A source tree's sources (a checkout without the fabric router headers) never JIT-build it.
    # A wheel without its own sfpi (an image that keeps the compiler in the tree's runtime/) builds from the tree.
    for k in ("TT_METAL_HOME", "TT_METAL_RUNTIME_ROOT"):
        if Path(env.get(k, "/")).resolve() == tt_metal.resolve() and _sfpi_without_tree():
            del env[k]
    env.update(TT_VISIBLE_DEVICES=",".join(map(str, idx)), TT_METAL_OPERATION_TIMEOUT_SECONDS=str(OP_TIMEOUT_S))
    argv = [sys.executable, str(GALAXY_DIR / "fabric_repro.py"), "--n", "2", "--seconds", str(seconds)]
    argv += ["--rows", str(d / f"{lab}.rows"), "--beat", str(d / f"{lab}.beat"), "--label", lab]
    with open(d / f"{lab}.log", "w") as f:
        return subprocess.Popen(
            argv, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(GALAXY_DIR), start_new_session=True
        )


def _round(d: Path, r: list, disc: dict, seconds: int, tt_metal: Path, sys_root: Path) -> list[dict]:
    """Run the pairs of round *r* together, *seconds* each; the failed or hung ones."""
    failed, jobs = [], []
    try:
        for a, b, ch in r:
            ba, bb, ends = disc["bdfs"][a], disc["bdfs"][b], link_ends(disc, a, b, ch)
            lab, idx = _label(disc, a, b), umd_index([ba, bb], sys_root)
            fail = {"pair": lab, "channels": ch, "ends": ends, "chips": [ba, bb]}
            if idx is None:
                gone = " and ".join(_short(x) for x in (ba, bb) if umd_index([x], sys_root) is None)
                failed.append({**fail, "why": f"no tt-kmd node on {gone}: not opened"})
                continue
            jobs.append((fail, _start_pair(d, lab, idx, seconds, tt_metal)))
        deadline = time.monotonic() + seconds + OP_TIMEOUT_S + COMPILE_S  # the round's pairs run together: one limit
        for fail, p in jobs:
            try:
                rc = p.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                rc = None
                kill_process_group(p, STOP_GRACE_S)
            if rc is None:
                failed.append({**fail, "why": "hung"})
            elif rc:
                # A kernel build error or a missing option is a gap in the install, not a fault of the pair's links,
                # unless the log also shows an ethernet timeout or a hang error (a traceback comes with a setup error too).
                text = "" if rc == DATA_MISMATCH_RC else (d / f"{fail['pair']}.log").read_text(errors="replace")
                hw = hardware_error(text.splitlines())
                m = None if hw else SETUP_ERR.search(text)
                why = "data mismatch" if rc == DATA_MISMATCH_RC else f"rc {rc}"
                extra = {"setup": m.group(0)[:200]} if m else {}
                # Its beat never got past "open" (fabric_repro writes it before the mesh opens) and its first error is
                # not a fabric or ethernet one (link bring-up is part of the open): no launch, no traffic.
                beat = d / f"{fail['pair']}.beat"
                err = None if hw else _first_error(text)
                if err and not CCL_ERR.search(err) and (not beat.is_file() or beat.read_text().startswith("open")):
                    extra["unopened"] = err
                failed.append({**fail, "why": why, **extra})
    finally:
        for _, p in jobs:
            if p.poll() is None:
                kill_process_group(p, STOP_GRACE_S)
    return failed


def pair_test(
    phase: Phase,
    out: Path,
    name: str,
    seconds: int,
    disc: dict,
    tt_metal: Path,
    dry_run: bool = False,
    sys_root: Path = Path("/sys"),
    cap_s: float | None = None,
    max_rounds: int | None = None,
    cabling: tuple[frozenset | None, str] = (None, NO_DESCRIPTOR),
) -> bool:
    """One 2-chip all-gather per linked pair, *seconds* each, a round at a time; with *cap_s*, no round starts after
    cap_s s and its pairs are reported not reached; with *max_rounds* (smoke), only the first rounds are the test, so
    the later pairs are no pairs of it and are not reported. *cabling* is load_cabling's (cabled links, note). Adds the
    check *name*: FAIL on a built-in pair or one the descriptor cables that failed or hung, or a built-in lane up on some
    trays and not others; else WARN on a QSFP-DD pair that failed and is not known to be cabled; else SKIP when a pair
    was not reached or UMD found no pair at all, else PASS. True when any pair failed or hung."""
    rounds, failed, missed = pairs(disc["links"])[:max_rounds], [], []
    n = sum(len(r) for r in rounds)
    if dry_run:
        cap = f", {cap_s:g} s in total" if cap_s is not None else ""
        log(f"[dry-run] {name}: {n} pairs in {len(rounds)} rounds, {seconds} s each{cap}")
        print(f"  {name:30} (dry-run)")
        phase.add(Check(name=name, status=SKIP, details="dry run", ip="eth"))
        return False
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    emit_running(name)
    start = time.monotonic()
    for r in rounds:
        if cap_s is not None and time.monotonic() - start >= cap_s:
            missed += [
                {"pair": _label(disc, a, b), "channels": ch, "ends": link_ends(disc, a, b, ch)} for a, b, ch in r
            ]
        else:
            failed += _round(d, r, disc, seconds, tt_metal, sys_root)

    cabled, source = cabling
    lay = layout(disc)
    log(f"{name}: {layout_line(lay)}")

    def hard(f: dict) -> bool:
        """A failed pair that is a FAIL: a built-in link, or a QSFP-DD link the descriptor cables."""
        return any(
            _builtin(e["a"]["port"]) or _builtin(e["b"]["port"]) or (cabled is not None and frozenset((_lane(e["a"]), _lane(e["b"]))) in cabled)
            for e in f["ends"]
        )  # fmt: skip

    # The same pair failing on every tray that has it is one cause, not four faulty boards: a layout or setup note.
    def alike(f: dict) -> bool:
        key = lambda x: (x["ends"][0]["a"]["asic"], x["ends"][0]["b"]["asic"], tuple(x["channels"]))  # noqa: E731
        trays = {x["ends"][0]["a"]["tray"] for x in pair_list if key(x) == key(f)}
        return len(trays) > 1 and trays == {x["ends"][0]["a"]["tray"] for x in failed if key(x) == key(f)}

    def fix(f: dict) -> str:
        ends = f["ends"][0]
        kind = "FAIL" if hard(f) else "WARN"
        ports = f"{ends['a']['port']} - {ends['b']['port']}, tray {ends['a']['tray']}"
        if not hard(f):
            how = f"QSFP-DD cable {ports}: {cabled_note}; reseat, then replace, the cable if it is cabled"
        elif _builtin(ends["a"]["port"]) and alike(f):
            how = f"on-board link {ports} fails alike on every tray: a layout or test-setup cause, not one tray's board"
        elif _builtin(ends["a"]["port"]):
            how = f"on-board link {ports}: that tray's board (reseat the cable cartridge (CC) where there is one)"
        else:
            how = f"reseat, then replace, the QSFP-DD cable {ports}"
        return f"{kind} {f['pair']} (channels {','.join(map(str, f['channels']))}): {f['why']}; fix: {how}"

    cabled_note = source if cabled is None else f"not cabled in {source}"
    pair_list = [{"ends": link_ends(disc, a, b, ch), "channels": ch} for r in rounds for a, b, ch in r]
    # Every pair that ran stopped before its mesh opened, none on a link error: the test could not run (no sfpi, say).
    if failed and len(failed) == n - len(missed) and all("unopened" in f for f in failed):
        for f in failed:
            f.setdefault("setup", f["unopened"])
    setup = sorted({f["setup"] for f in failed if "setup" in f})
    failed = [f for f in failed if "setup" not in f]
    lost: dict[tuple, list[int]] = {}
    for m in lay["absent"]:
        lost.setdefault((m["port"], m["asic"], tuple(m["trays"])), []).append(m["channel"])
    every = lay["trays"]
    gone = [
        f"{port} U{asic} ch{','.join(map(str, chs))} "
        + (
            "down on every tray: a setup, firmware or layout cause more likely than one board"
            if list(trays) == every and len(every) > 1
            else f"down on tray {','.join(map(str, trays))}"
        )
        for (port, asic, trays), chs in lost.items()
    ]
    # A QSFP-DD link the descriptor cables inside this host that did not train is no pair of the test: judged here.
    chips = {c: w for c, b in disc["bdfs"].items() if (w := chip(b))["tray"]}
    have = {(w["tray"], w["asic"]) for w in chips.values()}
    trained = {(w["tray"], w["asic"], ch) for c, w in chips.items() for ch in disc["links"].get(c, {})}
    unlinked = sorted(
        f"tray {t} U{a} ch{ch} ({port_name(*UBB_ETH_PORT_OF[a, ch])})"
        for pair in (cabled or ()) if len(pair) == 2 and all(e[:2] in have for e in pair)
        for t, a, ch in pair
        if UBB_ETH_PORT_OF.get((a, ch), ("",))[0] == "QSFP_DD" and (t, a, ch) not in trained
    )  # fmt: skip
    what = "; ".join(
        [fix(f) for f in failed]
        + [f"FAIL built-in link {g}" for g in gone]
        + [f"FAIL QSFP-DD link {u} not linked, cabled in {source}: reseat, then replace, the cable" for u in unlinked]
    )
    if setup:
        what = "; ".join(filter(None, (what, f"setup error: {setup[0]}: the pairs could not run")))
    if missed:
        what = "; ".join(filter(None, (what, f"{len(missed)} of {n} pairs not reached in the {cap_s:g} s cap")))
    status = (
        FAIL if any(hard(f) for f in failed) or gone or unlinked
        else WARN if failed
        else SKIP if missed or setup or not n
        else PASS
    )  # fmt: skip
    parts = sorted({format_bdf(b) for f in failed for b in f["chips"]})
    emit_result(name, status, suffix=f"({time.monotonic() - start:.1f}s, {n} pairs)")
    phase.add(
        Check(
            name=name,
            status=status,
            ip="eth",
            details=what[:400]
            or (
                f"{n} linked pairs, {len(rounds)} rounds; {layout_line(lay)}"
                if n
                else "UMD found no linked chip pair: no link tested"
            ),
            data={
                **({SETUP_ERROR: setup[0]} if setup else {}),
                "pairs": n,
                "rounds": len(rounds),
                "failed": failed,
                "not_reached": missed,
                "link_ends": [e for f in failed for e in f["ends"]],
                "layout": lay,
                "layout_line": layout_line(lay),
                "cabled_unlinked": unlinked,
                "cabling": source,
                "dir": str(d),
            },
            parts=parts,
        )
    )
    return bool(failed or gone or unlinked)


def _discover(phase: Phase, name: str, tt_metal: Path, dry_run: bool, find: Callable[[Path], dict]) -> dict | None:
    """UMD's chips and links, or None after a FAIL check *name* when discovery failed."""
    try:
        return {"bdfs": {}, "links": {}} if dry_run else find(tt_metal)
    except Exception as e:  # a child that printed nothing or junk is as failed as one that exited non-zero
        phase.add(Check(name=name, status=FAIL, details=f"UMD discovery failed: {e!r}"[:400], ip="eth"))
        return None


def run_links(
    tt_metal: Path,
    phase: Phase,
    out: Path,
    pair_s: int,
    sweep_s: float,
    link_fault: bool,
    reset: Callable[[], list[str] | None],
    dry_run: bool,
    sys_root: Path = Path("/sys"),
    find: Callable[[Path], dict] = discover,
    max_rounds: int | None = None,
    cable_layouts: list[dict] | None = None,
    descriptor: Path | None = None,
) -> None:
    """With *cable_layouts*, the cable check, then the pair test, then, when it failed or *link_fault* (a bus-bar step's link or CCL failure or hang) and *sweep_s* is
    set, the sweep. *max_rounds* limits both tests to their first rounds (smoke). *reset* runs tt-smi -glx_reset with
    its rescan and recount: the chips still missing, or None where no reset can run (the sweep then runs without one);
    it raises SweepSkipped when the reset gate refused it. *descriptor* is the cabling descriptor (an FSD): only a QSFP-DD
    link it cables can FAIL. A *link_fault* sweeps even when the first discovery failed (a
    hang can leave the chips unreadable until that reset).
    """
    cabling = load_cabling(descriptor)
    if descriptor is not None:
        log(f"links: {cabling[1]}")
    disc = _discover(phase, LINKS_PAIR, tt_metal, dry_run, find)
    if disc is not None and cable_layouts and not dry_run:
        phase.add(cable_check(disc, cable_layouts))
    failed = disc is not None and pair_test(
        phase, out, LINKS_PAIR, pair_s, disc, tt_metal, dry_run, sys_root, max_rounds=max_rounds, cabling=cabling
    )
    if not (sweep_s and (failed or link_fault)):
        return
    if dry_run:
        phase.add(Check(name=LINKS_SWEEP, status=SKIP, details="dry run", ip="eth"))
        return
    try:
        missing = reset()
    except SweepSkipped as e:
        phase.add(Check(name=LINKS_SWEEP, status=SKIP, details=f"sweep skipped: {e}"[:400], ip="eth"))
        return
    if missing:
        why = f"sweep skipped: {len(missing)} chip(s) missing after tt-smi -glx_reset: {', '.join(missing)}"
        phase.add(Check(name=LINKS_SWEEP, status=SKIP, details=why, ip="eth", parts=missing))
        return
    if missing is None:
        log("links sweep: no reset can run; the sweep runs on the chips as they are")
    disc = _discover(phase, LINKS_SWEEP, tt_metal, dry_run, find)  # the reset may bring back what the first read lacked
    if disc is not None:
        pair_test(
            phase,
            out,
            LINKS_SWEEP,
            pair_s,
            disc,
            tt_metal,
            dry_run,
            sys_root,
            cap_s=sweep_s,
            max_rounds=max_rounds,
            cabling=cabling,
        )
