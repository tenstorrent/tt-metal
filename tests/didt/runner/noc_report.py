# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The NOC integrity tool's end-of-run "NOC link report" lines (tools/diagnostics/noc_integrity): per chip and NOC the
kernels ran on, the failing pairs counted per destination and source kind, the endpoints with 2 or more failing pairs,
and the transaction types that failed. They become the noc_links and txn fields of that chip's nd_report device."""

import re

# "NOC link report: chip <metal id> (<where>) NOC<n> <scope>: <k>/<n> pairs fail; types <mask>: <signature>", scope
# "all", "dst <kind>", "src <kind>", "shape <name>" (multicast) or "endpoint dst|src <label>"; and, when the test lists
# only the first endpoints,
# "NOC link report: chip <metal id> (<where>) NOC<n> endpoints: <k> fail on 2 or more pairs, the first <m> listed".
_LINE = re.compile(
    r"NOC link report: chip (?P<chip>\d+) \([^)]*\) NOC(?P<noc>[01]) "
    r"(?P<scope>all|dst \S+|src \S+|shape (?P<shape>.+?)|endpoint (?P<side>dst|src) (?P<label>.+?)): "
    r"(?P<k>\d+)/(?P<n>\d+) pairs fail; types (?P<mask>0x[0-9a-f]+): (?P<types>.*?)\s*$",
    re.MULTILINE,
)
_MORE = re.compile(
    r"NOC link report: chip (\d+) \([^)]*\) NOC([01]) endpoints: (\d+) fail on 2 or more pairs", re.MULTILINE
)


def noc_link_report(text: str) -> dict[int, dict]:
    """Per logged chip id: {"noc_links": [one entry per NOC], "txn": {...}}. An entry has the NOC's own counts
    (fail, pairs, mask, types), dst and src per kind, shape per multicast shape (only where the test multicast),
    endpoints (each with 2 or more failing pairs, most failing first: side, endpoint, ...; fail = pairs when it failed
    on every pair) and endpoints_failing (how many such endpoints, listed or not). txn: the OR of every NOC's mask, with
    the NOCs' signatures."""
    per: dict[int, dict[int, dict]] = {}
    for m in _LINE.finditer(text):
        counts = {"fail": int(m["k"]), "pairs": int(m["n"]), "mask": m["mask"], "types": m["types"]}
        entry = per.setdefault(int(m["chip"]), {}).setdefault(
            int(m["noc"]), {"noc": int(m["noc"]), "dst": {}, "src": {}, "endpoints": []}
        )
        scope = m["scope"]
        if scope == "all":
            entry.update(counts)
        elif m["side"]:
            entry["endpoints"].append({"side": m["side"], "endpoint": m["label"], **counts})
        elif m["shape"]:
            entry.setdefault("shape", {})[m["shape"]] = counts
        else:
            side, kind = scope.split(" ", 1)
            entry[side][kind] = counts
    more = {(int(c), int(n)): int(k) for c, n, k in _MORE.findall(text)}
    out = {}
    for chip, nocs in per.items():
        links = []
        for noc, entry in sorted(nocs.items()):
            entry["endpoints_failing"] = more.get((chip, noc), len(entry["endpoints"]))
            links.append(entry)
        mask = 0
        for e in links:
            mask |= int(e.get("mask", "0x0"), 16)
        signatures = {e["types"] for e in links if "types" in e}
        types = (
            signatures.pop()
            if len(signatures) == 1
            else "; ".join(f"NOC{e['noc']}: {e['types']}" for e in links if "types" in e)
        )
        out[chip] = {"noc_links": links, "txn": {"mask": f"{mask:#06x}", "types": types}}
    return out


def add_noc_links(devices: list[dict], text: str, dev_override: int | None = None) -> None:
    """Add each device's NOC link report (noc_links, txn) to its nd_report entry, joined on the metal id both lines
    log. dev_override: a per-chip child sees itself as chip 0, and its log has only its own report."""
    report = noc_link_report(text)
    for d in devices:
        if dev_override is None:
            found = report.get(d["dev"])
        else:
            found = next(iter(report.values())) if len(report) == 1 else None
        if found:
            d.update(found)
