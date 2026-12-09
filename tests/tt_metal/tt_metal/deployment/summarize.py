#!/usr/bin/env python3
"""Summarize a Blackhole Galaxy deployment test run into one per-chip table.

Usage: summarize.py OUT_DIR [--json-only] [--no-json]

Reads deployment.log (or deployment_<host>_<ts>.log), the files the runner keeps
beside it (eth_gtest_*.log, dram_gtest_*.log, pcie_links_*.txt, pcie_aer_*.txt),
out.json, act_local_*.json, dram_retention/*.json, didt/LOG_*/status.json and
tt-smi-before/after.json from OUT_DIR. Prints one row per chip (one column per
test step) and writes OUT_DIR/summary.json. Any missing file or key gives "n/a" in that cell; the
script only exits non-zero when OUT_DIR itself cannot be read.
"""
import argparse
import glob
import json
import os
import re
import sys
import textwrap
from collections import OrderedDict, defaultdict

NA = "n/a"
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
TS_RE = re.compile(r"^(\d{2}:\d{2}:\d{2}) ")
KV_RE = re.compile(r"(\w+)=(\S+)")
BDF_RE = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
PCIE_RE = re.compile(r"(All MMIO Devices|Device) (Reading|Writing) Host/")
FW_START_RE = re.compile(
    r"Firmware startup error on device (\d+) at core (\S+) over (\w+): (.*?) \(([^)]*)\)(?: \(([^)]*)\))?"
)
COLS = [("dev", 4), ("bdf", 12), ("tray", 4), ("asic", 4), ("RESET", 26), ("ETH", 12), ("DRAM", 14),
        ("ACT", 8), ("RET", 8), ("EDC", 12), ("PCIe", 10), ("DIDT", 44), ("LINK", 14), ("AER", 14)]


def load_json(path):
    """Load a JSON file; return None on any error."""
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def read_log(out_dir):
    """Return [(ts, text)] for the run log (see read_text_lines)."""
    cands = [os.path.join(out_dir, "deployment.log")] + sorted(glob.glob(os.path.join(out_dir, "deployment_*.log")))
    path = next((p for p in cands if os.path.isfile(p)), None)
    return read_text_lines(path) if path else []


def read_text_lines(path):
    """Return [(ts, text)] for a log file: ANSI stripped, CR progress collapsed,
    and every leading 'HH:MM:SS ' prefix (tee wrapper and/or runner) removed."""
    out = []
    with open(path, errors="replace") as fh:
        for raw in fh:
            line = ANSI_RE.sub("", raw.rstrip("\n"))
            m = TS_RE.match(line)
            segs = [s for s in line.split("\r") if s.strip()] or [""]
            text = re.sub(r"^(?:\d{2}:\d{2}:\d{2} )+", "", segs[-1])
            out.append((m.group(1) if m else None, text))
    return out


SIDE_LOGS = (("eth_gtest_*.log", "Ethernet tests"), ("dram_gtest_*.log", "DRAM tests"))


def snapshot_label(path):
    """'baseline', 'iteration3' or 'after_didt' from pcie_links_<label>.txt / pcie_aer_<label>.txt."""
    return os.path.basename(path).split("_", 2)[-1].rsplit(".", 1)[0]


def snapshot_order(path):
    """Sort key that puts the snapshots in run order: baseline, iteration1..N, after_didt."""
    label = snapshot_label(path)
    m = re.match(r"iteration(\d+)$", label)
    return (0, 0) if label == "baseline" else (1, int(m.group(1))) if m else (2, 0)


def read_side_logs(out_dir):
    """[(None, text)] from the files the runner keeps beside the log, in the form the line parsers expect:
    each gtest log behind its step title (so an L1 halt in it is keyed to that step), each PCIe link table
    behind a 'PCIe link state (<label>)' line, the AER tables in run order."""
    out = []
    for pat, title in SIDE_LOGS:
        for path in sorted(glob.glob(os.path.join(out_dir, pat))):
            out.append((None, title))
            out += read_text_lines(path)
    for path in sorted(glob.glob(os.path.join(out_dir, "pcie_links_*.txt")), key=snapshot_order):
        out.append((None, f"PCIe link state ({snapshot_label(path)})"))
        out += read_text_lines(path)
    for path in sorted(glob.glob(os.path.join(out_dir, "pcie_aer_*.txt")), key=snapshot_order):
        out += read_text_lines(path)
    return out


def parse_tables(lines):
    """Find ASCII tables ('+---' border then '| a | b |' rows); return [(title, header, rows)].
    The title is the nearest non-blank, non-table line above the table."""
    tables, i, n = [], 0, len(lines)
    while i < n:
        t = lines[i][1]
        if t.startswith("+-") and i + 1 < n and lines[i + 1][1].startswith("|"):
            j = i - 1
            while j >= 0 and (not lines[j][1].strip() or lines[j][1].startswith(("+", "|"))):
                j -= 1
            title = lines[j][1].strip() if j >= 0 else ""
            header = [c.strip() for c in lines[i + 1][1].strip().strip("|").split("|")]
            rows, i = [], i + 2
            while i < n and lines[i][1].startswith(("+", "|")):
                if lines[i][1].startswith("|"):
                    rows.append([c.strip() for c in lines[i][1].strip().strip("|").split("|")])
                i += 1
            tables.append((title, header, rows))
        else:
            i += 1
    return tables


def col(header, *names):
    """Index of the first header column whose lowercase text equals one of names, else None."""
    low = [h.lower() for h in header]
    return next((i for i, h in enumerate(low) if h in names), None)


def parse_run(lines):
    """Run header, per-step pass counts and iteration verdicts from the log."""
    run, steps, live, iters = {}, OrderedDict(), defaultdict(lambda: [0, 0]), []
    last_ts = None
    for ts, t in lines:
        last_ts = ts or last_ts
        m = re.match(r"^(Host|Date|Number of iterations|Tests|Commit|Mesh graph descriptor):\s+(.*)$", t)
        if m:
            run.setdefault(m.group(1).lower().replace(" ", "_"), m.group(2).strip())
        m = re.match(r"^([A-Z][\w ]+?):\s+(\d+)/(\d+) iterations passed", t)
        if m:
            steps[m.group(1)] = {"passed": int(m.group(2)), "total": int(m.group(3))}
        m = re.match(r"^(NOC tests|DIDT tests):\s{2,}(passed|failed)\s*$", t)  # summary block only
        if m:
            steps[m.group(1)] = m.group(2)
        m = re.match(r"^([A-Z][\w ]+ tests?):\s+(passed|failed)(?: in \d+:\d\d)?\s*$", t)
        if m:
            live[m.group(1)][0 if m.group(2) == "passed" else 1] += 1
        m = re.match(r"^ITERATION (\d+) (PASSED|FAILED)", t)
        if m:
            iters.append({"iteration": int(m.group(1)), "result": m.group(2)})
        m = re.match(r"^Overall:\s+(.*)$", t)
        if m:
            run["overall"] = m.group(1).strip()
        m = re.search(r"RESULTS SUMMARY \((\d+/\d+) iterations ran\)", t)
        if m:
            run["iterations_ran"] = m.group(1)
        m = re.match(r"^run dir (\S+)", t)
        if m:
            run["didt_run_dir"] = m.group(1)
            run.setdefault("commit", m.group(1).rstrip("/").rsplit("_", 1)[-1])
        m = re.match(r"^done: (\d+/\d+) steps passed", t)
        if m:
            run["didt_steps_passed"] = m.group(1)
    run["last_log_ts"] = last_ts
    run["iteration_results"] = iters
    if not steps:  # partial run without the final summary block: use live per-step verdicts
        for name, (p, f) in live.items():
            steps[name] = {"passed": p, "total": p + f}
    return run, steps


def parse_eth(tables):
    """Per-bdf ETH cell from 'Missing links' and '* per chip test summary' tables.
    Also returns chip identity rows (dev, bdf, tray=ubb, asic=chip number)."""
    per, ident = defaultdict(list), OrderedDict()
    for title, header, rows in tables:
        if "Missing links" not in title and "per chip" not in title:
            continue
        ib = col(header, "bdf", "chip bdf")
        ic = col(header, "chip id")
        iu, inum = col(header, "ubb"), col(header, "chip number")
        if inum is None and [h.lower() for h in header].count("chip id") == 2:
            inum = len(header) - 1 - [h.lower() for h in header][::-1].index("chip id")
        ie, ifo = col(header, "expected"), col(header, "found")
        ist, ierr = col(header, "status"), col(header, "errors")
        if ib is None:
            continue
        for r in rows:
            if len(r) <= max(x for x in (ib, ic, iu, inum, ie, ifo, ist, ierr) if x is not None):
                continue
            bdf = r[ib]
            ident.setdefault(bdf, {"dev": r[ic] if ic is not None else NA, "bdf": bdf,
                                   "tray": r[iu] if iu is not None else NA, "asic": r[inum] if inum is not None else NA})
            if ie is not None and ifo is not None:
                per[bdf].append(("links", int(r[ifo]), int(r[ie])))
            elif ist is not None:
                per[bdf].append(("status", r[ist], r[ierr] if ierr is not None else "0"))
    cells = {}
    for bdf, ents in per.items():
        links = [e for e in ents if e[0] == "links"]
        if links:
            found, exp = min((e[1], e[2]) for e in links)
            cells[bdf] = f"{found}/{exp} links"
        else:
            bad = [e for e in ents if e[1].upper() != "OK"]
            cells[bdf] = "PASS" if not bad else f"FAIL({bad[0][1]},err={bad[0][2]})"
    return cells, ident


def parse_dram(out_dir, tables, dev2bdf):
    """Per-bdf DRAM cell from the per-test 'chip id | bdf | D0..D7' tables plus out.json chips{}."""
    fails, seen = defaultdict(list), set()
    for title, header, rows in tables:
        banks = [i for i, h in enumerate(header) if re.fullmatch(r"[Dd]\d+", h)]
        ib = col(header, "bdf")
        if not banks or ib is None:
            continue
        test = title.replace(" summary", "").strip()
        if "bandwidth" in title.lower():
            continue  # per-bank GB/s telemetry table (chunk walker), not a verdict
        for r in rows:
            if len(r) <= max(banks + [ib]):
                continue
            seen.add(r[ib])
            bad = [header[i] for i in banks if r[i].strip().upper() not in ("PASS", "OK")]
            if bad:
                fails[r[ib]].append(f"{test}:{','.join(bad)}")
    # out.json: a list of runs (main), or {"edc": [...], "runs": [...]} (chunk-walker DRAM tests). A run's chips{}
    # maps dev id -> {"banks": {bank: {read_errors, write_errors, checked_bytes, ...}}}: a chip fails only on a
    # non-zero error count (or an explicit non-OK status); the telemetry itself is not a failure.
    data = load_json(os.path.join(out_dir, "out.json"))
    if isinstance(data, dict):
        data = data.get("runs", [])
    for ent in data if isinstance(data, list) else []:
        if not isinstance(ent, dict):
            continue
        chips = ent.get("chips")
        name = str(ent.get("name", "")).split(".")[-1].replace("DramDeployment_", "")
        status = str(ent.get("status", "OK")).upper()
        items = chips.items() if isinstance(chips, dict) else enumerate(chips or [])
        for k, v in items:
            bdf = dev2bdf.get(str(k), str(k))
            if isinstance(v, dict) and "bdf" in v:
                bdf = v["bdf"]
            seen.add(bdf)
            banks = v.get("banks") if isinstance(v, dict) else None
            if isinstance(banks, dict):
                bad = [f"D{b}" for b, bk in sorted(banks.items(), key=lambda kv: str(kv[0]))
                       if isinstance(bk, dict) and (bk.get("read_errors", 0) or bk.get("write_errors", 0))]
                if bad:
                    fails[bdf].append(f"{name}:{','.join(bad)}")
            elif status not in ("OK", "PASS", "PASSED"):
                fails[bdf].append(f"{name}:{status}")
    return {b: ("PASS" if not fails[b] else "FAIL " + ";".join(fails[b])) for b in seen | set(fails)}


def parse_act(out_dir, dev2bdf):
    """Per-bdf ACT hits from act_local_*.json summary.hits (plus results[].bad_words as backup)."""
    files = sorted(glob.glob(os.path.join(out_dir, "act_local_*.json")))
    hits, badw, loose = defaultdict(int), defaultdict(int), []
    for f in files:
        a = load_json(f) or {}
        for h in (a.get("summary") or {}).get("hits") or []:
            key = (h.get("bdf") or dev2bdf.get(str(h.get("chip")))) if isinstance(h, dict) else None
            m = None if key else BDF_RE.search(str(h))
            key = key or (m.group(0) if m else None)
            if key:
                hits[key] += 1
            else:
                loose.append(str(h)[:80])
        for r in a.get("results") or []:
            if isinstance(r, dict) and r.get("bdf"):
                badw[r["bdf"]] += int(r.get("bad_words") or 0) + int(r.get("bad_reads") or 0)
    cells = {}
    for bdf in set(hits) | set(badw):
        cells[bdf] = f"{hits[bdf]} hits" if hits[bdf] else (f"{badw[bdf]} bad" if badw[bdf] else "ok")
    return cells, {"files": len(files), "unassigned_hits": loose}


def parse_retention(out_dir, dev2bdf):
    """Per-bdf retention bad words from dram_retention/*.json results[].totals.*_bad_words + failures."""
    files = sorted(glob.glob(os.path.join(out_dir, "dram_retention", "*.json")))
    bad, seen = defaultdict(int), set()
    for f in files:
        d = load_json(f) or {}
        for r in d.get("results") or []:
            if not isinstance(r, dict):
                continue
            bdf = r.get("bdf") or dev2bdf.get(str(r.get("chip")), str(r.get("chip")))
            seen.add(bdf)
            tot = r.get("totals") or {}
            bad[bdf] += sum(int(v) for k, v in tot.items() if k.endswith("_bad_words") and str(v).lstrip("-").isdigit())
            bad[bdf] += len(r.get("failures") or [])
    return {b: ("ok" if not bad[b] else f"{bad[b]} bad") for b in seen}, {"files": len(files)}


def parse_edc(lines):
    """Per-bdf GDDR EDC counters from 'GDDR_EDC bdf=... module=N corr_*=.. uncorr_*=..' lines."""
    per = defaultdict(lambda: {"max_uncorr": 0, "max_corr": 0, "worst_module": None, "modules": 0})
    for _, t in lines:
        i = t.find("GDDR_EDC ")
        if i < 0:
            continue
        kv = dict(KV_RE.findall(t[i:]))
        bdf = kv.get("bdf")
        if not bdf:
            continue
        ints = {k: int(v) for k, v in kv.items() if v.lstrip("-").isdigit()}
        unc = max([v for k, v in ints.items() if k.startswith("uncorr_")] or [0])
        cor = max([v for k, v in ints.items() if k.startswith("corr_")] or [0])
        e = per[bdf]
        e["modules"] += 1
        e["max_corr"] = max(e["max_corr"], cor)
        if unc > e["max_uncorr"] or e["worst_module"] is None:
            e["max_uncorr"], e["worst_module"] = unc, kv.get("module")
    cells = {b: ("ok" if e["max_uncorr"] == 0 else f"unc={e['max_uncorr']}@m{e['worst_module']}") for b, e in per.items()}
    return cells, dict(per)


def parse_pcie(lines):
    """Galaxy-wide PCIe benchmark numbers (last seen per direction) and the min_dev_id set."""
    res, minids = {}, defaultdict(set)
    for _, t in lines:
        m = PCIE_RE.search(t)
        if not m:
            continue
        kv = dict(KV_RE.findall(t[m.end():]))
        d = m.group(2).lower()
        res[d] = {k: kv.get(k) for k in ("dev_bw", "min_dev_bw", "min_dev_id", "num_mmio_devices")}
        res[d]["scope"] = "all" if m.group(1).startswith("All") else "single"
        if kv.get("min_dev_id") is not None:
            minids[kv["min_dev_id"]].add({"reading": "rd", "writing": "wr"}[d])
    return res, minids


STEP_START_RE = re.compile(r"^(Ethernet tests|DRAM tests|DRAM ACT test|DRAM retention test|PCIe read test|PCIe write test|NOC tests|DIDT tests)$")
L1_HALT_RE = re.compile(r"Chip (\d+) core (\S+): BRISC (?:is )?halted on an L1 double-bit error at bank (\d+)")
STEP_COLUMN = {"Ethernet tests": "ETH", "DRAM tests": "DRAM", "DRAM ACT test": "ACT", "DRAM retention test": "RET",
               "PCIe read test": "PCIe", "PCIe write test": "PCIe"}


def parse_l1_halts(lines):
    """{(column, dev): 'L1 DBE core X-Y bank N'} from metal's L1 ECC halt messages, keyed by the deployment step
    (log section) they appeared in. A core whose L1 has a double-bit error halts every workload that touches it, so
    the step's failure belongs to that chip and core."""
    out, step = {}, None
    for _, t in lines:
        m = STEP_START_RE.match(t.strip())
        if m:
            step = m.group(1)
            continue
        m = L1_HALT_RE.search(t)
        if m and step in STEP_COLUMN:
            out[(STEP_COLUMN[step], m.group(1))] = f"L1 DBE core {m.group(2)} bank {m.group(3)}"
    return out


def parse_reset(lines):
    """Per-dev reset failure from the reset's firmware-startup check, e.g.
    'Firmware startup error on device 19 at core 8-0 over NOC0: scratch_status=0x7, postcode=0xc0de0041,
    smc_init_status=0x10 (GDDR training failure) (Timed out after 300000 ms)'. The last message per device wins."""
    out = {}
    for _, t in lines:
        m = FW_START_RE.search(t)
        if m:
            dev, core, noc, regs, reason, extra = m.groups()
            out[dev] = f"{reason}: {regs} (core {core} {noc}" + (f", {extra})" if extra else ")")
    return out


def parse_link(lines):
    """Per-bdf PCIe link width/speed from 'PCIE_LINK bdf=.. width=.. speed=..' lines, grouped by header."""
    per, when = defaultdict(list), "?"
    for _, t in lines:
        m = re.search(r"PCIe link state \(([^)]*)\)", t)
        if m:
            when = m.group(1)
            continue
        i = t.find("PCIE_LINK ")
        if i < 0:
            continue
        kv = dict(KV_RE.findall(t[i:]))
        if kv.get("bdf"):
            per[kv["bdf"]].append({"when": when, "width": kv.get("width"), "speed": kv.get("speed")})
    cells = {}
    for bdf, ents in per.items():
        last = ents[-1]
        changed = len({(e["width"], e["speed"]) for e in ents}) > 1
        cells[bdf] = f"{last['width']}/{last['speed']}" + ("*" if changed else "")
    return cells, dict(per)


def parse_aer(lines):
    """Per-bdf AER growth from 'PCIE_AER <bdf> cor=.. nonfatal=.. fatal=.. rp=.. rp_cor=..' lines (first vs last
    sample). Warning only: the cell says which counter grew; nothing here is a verdict."""
    per = defaultdict(list)
    klog = []
    for _, t in lines:
        i = t.find("PCIE_AER ")
        if i >= 0:
            parts = t[i:].split()
            if len(parts) > 2 and BDF_RE.fullmatch(parts[1]):
                per[parts[1]].append(dict(KV_RE.findall(" ".join(parts[2:]))))
            continue
        i = t.find("PCIE_KLOG ")
        if i >= 0:
            kv = dict(KV_RE.findall(t[i:]))
            klog.append(kv.get("aer_lines"))
    cells, raw = {}, {}
    for bdf, ents in per.items():
        first, last = ents[0], ents[-1]
        grew = []
        for k in ("cor", "nonfatal", "fatal", "rp_cor", "rp_nonfatal", "rp_fatal"):
            try:
                d = int(last.get(k, 0)) - int(first.get(k, 0))
            except ValueError:
                continue
            if d > 0:
                grew.append(f"{k}+{d}")
        cells[bdf] = " ".join(grew) if grew else "ok"
        raw[bdf] = ents
    return cells, raw, klog


def fmt_cores(cores, limit=3):
    """Compact core list: '(x,y)(x,y)+N'."""
    cores = cores or []
    s = "".join(f"({c.get('x')},{c.get('y')})" for c in cores[:limit] if isinstance(c, dict))
    return s + (f"+{len(cores) - limit}" if len(cores) > limit else "")


def parse_didt(out_dir):
    """DIDT status.json: chips[] identity, steps list with status, and per-bdf HANG/ND cells."""
    pats = ["didt/LOG_*/status.json", "LOG_*/status.json", "*/LOG_*/status.json", "didt/*/status.json"]
    found = sorted({p for pat in pats for p in glob.glob(os.path.join(out_dir, pat))}, key=os.path.getmtime)
    st = load_json(found[-1]) if found else None
    if not isinstance(st, dict):
        return None, [], {}, {}
    per, steps = defaultdict(list), []
    for s in st.get("steps") or []:
        short = str(s.get("key", "?")).split(":", 1)[-1]
        fbs = [f for f in s.get("fallbacks") or [] if isinstance(f, dict)]
        fb_txt = [f"{f.get('name')} {f.get('status')}" for f in fbs if f.get("status") not in (None, "SKIP")]
        steps.append({"key": s.get("key"), "status": s.get("status"), "reason": s.get("reason"),
                      "devices": [d.get("dev") for d in s.get("devices") or [] if isinstance(d, dict)],
                      "fallbacks": [{"name": f.get("name"), "status": f.get("status"), "reason": f.get("reason")} for f in fbs]})
        named = set()
        for d in s.get("devices") or []:
            if not isinstance(d, dict) or not d.get("bdf"):
                continue
            named.add(d["bdf"])
            per[d["bdf"]].append(didt_tag(d, short) + (f" ({', '.join(fb_txt)})" if fb_txt else ""))
        for f in fbs:  # a chip only the fallback caught
            for d in f.get("devices") or []:
                if isinstance(d, dict) and d.get("bdf") and d["bdf"] not in named:
                    per[d["bdf"]].append(f"{didt_tag(d, short)} (found by {f.get('name')})")
    return st, steps, {b: ", ".join(v) for b, v in per.items()}, {"status_json": found[-1]}


def didt_tag(device, step):
    """'HANG <step>' or 'ND <step> (x,y)...' for one failing chip of a DIDT step."""
    if device.get("hung"):
        return f"HANG {step}"
    return f"ND {step} {fmt_cores(device.get('cores'))}".rstrip()


def build_identity(st, eth_ident, out_dir):
    """Ordered bdf -> {dev, bdf, tray, asic} from status.json chips[], else ETH tables, else tt-smi."""
    chips = OrderedDict()
    for c in (st or {}).get("chips") or []:
        if isinstance(c, dict) and c.get("bdf"):
            chips[c["bdf"]] = {"dev": c.get("dev", NA), "bdf": c["bdf"], "tray": c.get("tray", NA),
                               "asic": c.get("asic", NA), "asic_id": c.get("asic_id")}
    if not chips:
        chips.update(eth_ident)
    if not chips:
        smi = load_json(os.path.join(out_dir, "tt-smi-before.json")) or {}
        for i, d in enumerate(smi.get("device_info") or []):
            bdf = ((d or {}).get("board_info") or {}).get("bus_id")
            if bdf:
                chips[bdf] = {"dev": i, "bdf": bdf, "tray": NA, "asic": NA}
    return chips


def summarize(out_dir):
    """Collect everything into {"run": {...}, "chips": [...], "steps": {...}}."""
    lines = read_log(out_dir)
    tables = parse_tables(lines)
    run, steps = parse_run(lines)
    st, didt_steps, didt_cells, didt_meta = parse_didt(out_dir)
    eth_cells, eth_ident = parse_eth(tables)
    chips = build_identity(st, eth_ident, out_dir)
    dev2bdf = {str(c["dev"]): b for b, c in chips.items()}
    dram = parse_dram(out_dir, tables, dev2bdf)
    act, act_meta = parse_act(out_dir, dev2bdf)
    ret, ret_meta = parse_retention(out_dir, dev2bdf)
    lines_with_files = lines + read_side_logs(out_dir)
    edc, edc_raw = parse_edc(lines_with_files)
    pcie, minids = parse_pcie(lines)
    link, link_raw = parse_link(lines_with_files)
    aer, aer_raw, klog = parse_aer(lines_with_files)
    reset = parse_reset(lines)
    l1 = parse_l1_halts(lines_with_files)
    for src in (eth_cells, dram, act, ret, edc, link, aer, didt_cells):  # chips seen only in a sub-source
        for bdf in src:
            if BDF_RE.fullmatch(str(bdf)) and bdf not in chips:
                chips[bdf] = {"dev": NA, "bdf": bdf, "tray": NA, "asic": NA}
    eth_step, pcie_step = steps.get("Ethernet tests"), steps.get("PCIe read test") or steps.get("PCIe write test")
    reset_step = steps.get("Board resets")
    known_devs = {str(c["dev"]) for c in chips.values()}
    for dev in reset:  # a chip named only by the reset failure (no snapshot, no test table): its own row
        if dev not in known_devs:
            chips[f"dev{dev}"] = {"dev": dev, "bdf": NA, "tray": NA, "asic": NA}
    rows = []
    for bdf, c in chips.items():
        dev = str(c["dev"])
        row = dict(c)
        row["RESET"] = reset.get(dev) or ("ok" if isinstance(reset_step, dict) and reset_step["passed"] > 0 else NA)
        row["ETH"] = eth_cells.get(bdf) or ("passed" if isinstance(eth_step, dict) and eth_step["passed"] == eth_step["total"] > 0 else NA)
        row["DRAM"] = dram.get(bdf, NA)
        row["ACT"] = l1.get(("ACT", dev)) or act.get(bdf, "ok" if act_meta["files"] else NA)
        row["RET"] = l1.get(("RET", dev)) or ret.get(bdf, NA)
        for col in ("ETH", "DRAM", "PCIe"):
            if ("" + col, dev) in l1 and row.get(col) in (NA, "ok", "PASS", "passed"):
                row[col] = "FAIL " + l1[(col, dev)] if col == "DRAM" else l1[(col, dev)]
        row["EDC"] = edc.get(bdf, NA)
        row["PCIe"] = ("min(" + ",".join(sorted(minids[dev])) + ")") if dev in minids else ("ok" if pcie else NA)
        row["DIDT"] = didt_cells.get(bdf, "ok" if st else NA)
        row["LINK"] = link.get(bdf, NA)
        row["AER"] = aer.get(bdf, NA)
        row["edc_raw"], row["link_raw"], row["aer_raw"] = edc_raw.get(bdf), link_raw.get(bdf), aer_raw.get(bdf)
        rows.append(row)
    rows.sort(key=lambda r: (not str(r["dev"]).isdigit(), int(r["dev"]) if str(r["dev"]).isdigit() else 0, r["bdf"]))
    before = load_json(os.path.join(out_dir, "tt-smi-before.json")) or {}
    after = load_json(os.path.join(out_dir, "tt-smi-after.json")) or {}
    run.update({"out_dir": os.path.abspath(out_dir),
                "host": run.get("host") or (st or {}).get("host") or (before.get("host_info") or {}).get("Hostname") or NA,
                "commit": (st or {}).get("commit") or run.get("commit") or NA,
                "start": before.get("time") or run.get("date") or NA,
                "end": after.get("time") or run.get("last_log_ts") or NA,
                "iterations": run.get("number_of_iterations") or NA, "chips": len(rows),
                "pcie": pcie, "didt_steps": didt_steps, "didt_status_json": didt_meta.get("status_json"),
                "act_files": act_meta["files"], "act_unassigned_hits": act_meta["unassigned_hits"],
                "retention_files": ret_meta["files"], "kernel_log_aer_lines": klog})
    run["warnings"] = [{"subsystem": "AER", "dev": r["dev"], "bdf": r["bdf"], "tray": r["tray"], "asic": r["asic"],
                        "signature": r["AER"]} for r in rows if r["AER"] not in (NA, "ok")]
    if klog and klog[-1] not in (None, "unreadable") and klog[0] not in (None, "unreadable") and int(klog[-1]) > int(klog[0]):
        run["warnings"].append({"subsystem": "AER", "dev": NA, "bdf": NA, "tray": NA, "asic": NA,
                                "signature": f"kernel log AER lines {klog[0]} -> {klog[-1]}"})
    run["failures"] = collect_failures(rows, steps, run, started_steps(lines))
    counts = OrderedDict()
    for f in run["failures"]:
        k = f["subsystem"]
        counts.setdefault(k, [0, None])
        if str(f["dev"]) != NA:
            counts[k][0] += 1
        else:
            counts[k][1] = f["signature"].split(":", 1)[1].split("(")[0].strip()
    parts = []
    for k, (n, step_sig) in counts.items():
        what = [f"{n} chip{'s' if n != 1 else ''}"] if n else []
        what += [f"step {step_sig}"] if step_sig else []
        parts.append(f"{k} ({', '.join(what)})")
    run["verdict"] = ("FAIL: " + ", ".join(parts)) if counts else "PASS (no failure attributed to any chip or step)"
    if run["not_run"]:
        run["verdict"] += f"; {len(run['not_run'])} step(s) not run (the run stopped before them): " + ", ".join(run["not_run"])
    return {"run": run, "chips": rows, "steps": steps}


LINKS_RE = re.compile(r"^(\d+)/(\d+) links")
SUBSYSTEMS = ("RESET", "ETH", "DRAM", "ACT", "RET", "EDC", "PCIe", "DIDT", "LINK")


def cell_failure(name, value):
    """The failure signature a per-chip cell carries, or None when the cell is a pass / unknown."""
    v = str(value)
    if v in (NA, "ok", "PASS", "passed", ""):
        return None
    if name == "RESET":
        return v
    if name == "ETH":
        m = LINKS_RE.match(v)
        if m:
            return v if int(m.group(1)) < int(m.group(2)) else None
        return v if ("FAIL" in v.upper() or v.startswith("L1 DBE")) else None
    if name == "DRAM":
        return v[5:] if v.startswith("FAIL ") else (v if "FAIL" in v.upper() else None)
    if name in ("ACT", "RET"):
        return v
    if name == "EDC":
        return v if v.startswith("unc") else None
    if name == "PCIe":
        return v if v.startswith("L1 DBE") else None  # "min(rd,wr)" only marks the slowest chip
    if name == "DIDT":
        return v if v.startswith(("HANG", "ND", "FAIL")) else None
    if name == "LINK":
        return f"link changed during the run, now {v.rstrip('*')}" if v.endswith("*") else None
    return None


def started_steps(lines):
    """Step names whose banner line appears in the log (the runner prints the bare name when a step starts)."""
    return {m.group(1) for _, t in lines for m in [STEP_START_RE.match(t.strip())] if m}


def collect_failures(rows, steps, run, started=None):
    """One entry per failing (subsystem, chip) from the table, plus run-level step failures no chip explains.
    Steps that never started (the reset before them failed) are listed in run["not_run"], not as failures."""
    found = []
    run["not_run"] = []
    for r in rows:
        for name in SUBSYSTEMS:
            sig = cell_failure(name, r.get(name))
            if sig:
                found.append({"subsystem": name, "dev": r["dev"], "bdf": r["bdf"], "tray": r["tray"],
                              "asic": r["asic"], "signature": sig})
    chip_subsys = {f["subsystem"] for f in found}
    explained_by = {"DRAM": {"DRAM", "EDC"}}  # the DRAM step also fails on an EDC error
    step_subsys = {"Board resets": "RESET", "Ethernet tests": "ETH", "DRAM tests": "DRAM", "DRAM ACT test": "ACT",
                   "DRAM retention": "RET", "PCIe read test": "PCIe", "PCIe write test": "PCIe",
                   "PCIe link check": "LINK", "NOC tests": "NOC", "DIDT tests": "DIDT"}
    for step, v in steps.items():
        if step == "Overall":
            continue
        sub = step_subsys.get(step, step)
        failed = (v["passed"] < v["total"]) if isinstance(v, dict) else (str(v).lower() == "failed")
        banner = {"DRAM retention": "DRAM retention test", "PCIe link check": "PCIe link check"}.get(step, step)
        if failed and started is not None and step != "Board resets" and banner not in started and step != "PCIe link check":
            run["not_run"].append(step)
            continue
        if failed and step == "PCIe link check" and started is not None and "PCIe write test" not in started:
            run["not_run"].append(step)
            continue
        if failed and not (explained_by.get(sub, {sub}) & chip_subsys):
            sig = f"{v['passed']}/{v['total']} iterations passed" if isinstance(v, dict) else "failed"
            if sub == "PCIe":
                mins = {d: (p or {}).get("min_dev_id") for d, p in run.get("pcie", {}).items()}
                sig += ", slowest device " + "/".join(f"{d}={i}" for d, i in mins.items() if i is not None)
            found.append({"subsystem": sub, "dev": NA, "bdf": NA, "tray": NA, "asic": NA,
                          "signature": f"{step}: {sig} (no chip named in the log)"})
    return found


def render(summary):
    """Fixed-width text report: run header, per-step counts, DIDT steps, then the chip table."""
    run, steps = summary["run"], summary["steps"]
    wrap = lambda s: textwrap.fill(s, 160, subsequent_indent="    ")
    out = [f"Run: {run['out_dir']}", f"Host: {run['host']}  commit: {run['commit']}  start: {run['start']}  end: {run['end']}",
           f"Iterations: {run['iterations']} (ran {run.get('iterations_ran', NA)})  Overall: {run.get('overall', NA)}"]
    out.append(wrap("Steps: " + ("  ".join(f"{k}={v['passed']}/{v['total']}" if isinstance(v, dict) else f"{k}={v}" for k, v in steps.items()) or NA)))
    for d in ("reading", "writing"):
        p = run["pcie"].get(d)
        out.append(f"PCIe {d}: " + (" ".join(f"{k}={v}" for k, v in p.items() if v is not None) if p else NA))
    out.append(wrap("DIDT: " + (", ".join(f"{s['key']} {s['status']}" + (" [" + ", ".join(f"{f['name']} {f['status']}" for f in s["fallbacks"]) + "]"
                                     if s["status"] != "PASS" and s["fallbacks"] else "") for s in run["didt_steps"]) or NA)))
    out.append(f"Verdict: {run.get('verdict', NA)}")
    out.append("Failures:" + ("" if run.get("failures") else " none"))
    per_sub = defaultdict(list)
    for f in run.get("failures", []):
        per_sub[f["subsystem"]].append(f)
    for sub, fl in per_sub.items():
        for f in fl[:8]:
            where = f"dev {f['dev']} {f['bdf']} tray {f['tray']} asic {f['asic']}" if str(f["dev"]) != NA else "run level"
            out.append(f"  {sub:<5} {where}: {f['signature']}")
        if len(fl) > 8:
            out.append(f"  {sub:<5} ... +{len(fl) - 8} more chips (all rows in the table below and in summary.json)")
    out.append("Warnings (not a verdict):" + ("" if run.get("warnings") else " none"))
    for w in run.get("warnings", [])[:16]:
        where = f"dev {w['dev']} {w['bdf']} tray {w['tray']} asic {w['asic']}" if w["bdf"] != NA else "run level"
        out.append(f"  {w['subsystem']:<5} {where}: {w['signature']}")
    if len(run.get("warnings", [])) > 16:
        out.append(f"  ... +{len(run['warnings']) - 16} more (table below, summary.json)")
    names = [c[0] for c in COLS]
    widths = [min(mx, max(len(n), max((len(str(r[n])) for r in summary["chips"]), default=0))) for n, mx in COLS]
    fmt = lambda vals: " | ".join((str(v)[:w - 1] + "~" if len(str(v)) > w else str(v)).ljust(w) for v, w in zip(vals, widths))
    out += ["", fmt(names), "-+-".join("-" * w for w in widths)]
    out += [fmt([r[n] for n in names]) for r in summary["chips"]]
    return "\n".join(out)


def main(argv=None):
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("--json-only", action="store_true", help="write summary.json, print nothing")
    ap.add_argument("--no-json", action="store_true", help="print the table, do not write summary.json")
    args = ap.parse_args(argv)
    if not os.path.isdir(args.out_dir) or not os.access(args.out_dir, os.R_OK):
        print(f"summarize: cannot read directory {args.out_dir}", file=sys.stderr)
        return 2
    summary = summarize(args.out_dir)
    if not args.json_only:
        print(render(summary))
    if not args.no_json:
        try:
            with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
                json.dump(summary, fh, indent=1, default=str)
        except OSError as exc:
            print(f"summarize: could not write summary.json: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
