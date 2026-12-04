# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""GDDR6 training margins per controller, from the training-status block that the controller's RISC-V (MRISC), which
runs GDDR training, keeps in its L1.

Each pin's eye is (left, right) edges and the trained point between them, in PHY delay steps. width = left - right,
margin = distance from the trained point to the nearer edge. Pins are judged against their siblings: a pin far below
its byte lane's median width is the marginal one, whatever the absolute number.

The block is written at boot training and at every retrain. Device open puts the chip in the BUSY power state, which
holds the trained eye, so a read right after open is the eye the run uses.
"""

import statistics
import struct

import ttnn
from loguru import logger

GDDRS = 8
PORTS = 3
# MRISC L1 is reached via the controller's AXI window; only one of its three NOC tiles serves it.
TRAIN_ADDR = (1 << 37) | 0x14000
TRAIN_SIZE = 0x864
STS_WORDS = 8
# (pos, left, right) offsets and entry count. RD/WR index = (channel * 2 + byte) * 10 + pin, pins DQ0-7, DBI, EDC.
FIELDS = {
    "ca": (0x030, 0x080, 0x0D0, 20),
    "wck": (0x130, 0x140, 0x150, 4),
    "rd": (0x170, 0x210, 0x2B0, 40),
    "wr": (0x4B0, 0x550, 0x5F0, 40),
}
LANE_PINS = 10
PIN_NAMES = [f"dq{i}" for i in range(8)] + ["dbi", "edc"]
# WCK's trained point sits on an alignment edge, so only its width means anything.
WIDTH_ONLY = {"wck"}
# Write training leaves EDC untrained by design.
SKIP = {"wr": {i for i in range(40) if i % LANE_PINS == 9}}


def tile(gddr, port):
    """Translated NOC coords of a controller's port on a Blackhole with all 8 GDDRs: west column x 17, east x 18."""
    return 17 + gddr // 4, 12 + PORTS * (gddr % 4) + port


def full_dram(chip):
    table = ttnn.cluster.get_dram_bank_table(chip)
    return len(table) == GDDRS and all(e["noc_x"] in (17, 18) for e in table)


def s11(w):
    v = w & 0x7FF
    return v - 0x800 if v & 0x400 else v


def entry_name(field, i):
    if field in ("rd", "wr"):
        lane = i // LANE_PINS
        return f"ch{lane // 2}b{lane % 2}.{PIN_NAMES[i % LANE_PINS]}"
    return f"{field}[{i}]"


def decode_field(buf, field):
    pos_off, l_off, r_off, n = FIELDS[field]
    pos, left, right = ([s11(w) for w in struct.unpack_from(f"<{n}I", buf, o)] for o in (pos_off, l_off, r_off))
    skip = SKIP.get(field, set())
    eyes, untrained = {}, 0
    for i in range(n):
        if i in skip:
            continue
        width = left[i] - right[i]
        if width <= 0 or not right[i] <= pos[i] <= left[i]:
            untrained += 1
            continue
        eyes[i] = (width, min(left[i] - pos[i], pos[i] - right[i]))
    out = {"untrained": untrained}
    if not eyes:
        return out
    out["min_width"] = min(w for w, _ in eyes.values())
    if field not in WIDTH_ONLY:
        out["min_margin"] = min(m for _, m in eyes.values())
    # CA and WCK have no byte lanes, so they are compared against the whole field.
    group = (lambda i: i // LANE_PINS) if field in ("rd", "wr") else (lambda i: 0)
    medians = {g: statistics.median(w for i, (w, _) in eyes.items() if group(i) == g) for g in {group(i) for i in eyes}}
    worst = min(eyes, key=lambda i: eyes[i][0] / medians[group(i)])
    out["worst"] = {"pin": entry_name(field, worst), "width": eyes[worst][0], "lane_median": medians[group(worst)]}
    return out


def decode(buf):
    out = {"sts": [f"{w:#x}" for w in struct.unpack_from(f"<{STS_WORDS}I", buf, 0)]}
    out.update({f: decode_field(buf, f) for f in FIELDS})
    return out


def read_block(chip, gddr):
    """(port, block) for the port that serves MRISC L1; the other two read back zeros."""
    for port in range(PORTS):
        x, y = tile(gddr, port)
        buf = ttnn.cluster.read_from_core(chip, x, y, TRAIN_ADDR, TRAIN_SIZE)
        if any(buf[: 4 * STS_WORDS]):
            # A retrain can land mid-read; take the block only once two reads agree.
            for _ in range(3):
                again = ttnn.cluster.read_from_core(chip, x, y, TRAIN_ADDR, TRAIN_SIZE)
                if again == buf:
                    return port, buf
                buf = again
            return port, None
    return None, None


def field_str(field, d):
    if "min_width" not in d:
        return f"{field} untrained {d['untrained']}"
    s = f"{field}"
    if "min_margin" in d:
        s += f" m{d['min_margin']}"
    s += f" w{d['min_width']}"
    if field not in WIDTH_ONLY:
        w = d["worst"]
        s += f" low {w['pin']} {w['width']}/{w['lane_median']:g}"
    if d["untrained"]:
        s += f" untrained {d['untrained']}"
    return s


def snapshot(chips, label, prev=None):
    """{chip: {gddr: summary}} with one log line per GDDR. With prev, logs only the GDDRs whose block changed.

    A chip whose blocks cannot be read is logged and left out; the margins are diagnostics, never the verdict.
    """
    out, same = {}, 0
    for chip in chips:
        try:
            if not full_dram(chip):
                logger.warning(
                    f"gddr margins {label}: chip {chip} has harvested DRAM, translated tiles unknown, skipped"
                )
                continue
            per = {}
            for g in range(GDDRS):
                port, buf = read_block(chip, g)
                if buf is None:
                    reason = "no MRISC block on any port" if port is None else "block kept changing"
                    logger.warning(f"gddr margins {label}: chip {chip} g{g}: {reason}")
                    continue
                d = {"port": port, **decode(buf)}
                per[g] = d
                if prev is not None and prev.get(chip, {}).get(g, {}).get("raw") == buf.hex():
                    # The open snapshot already holds these bytes; a Galaxy's 256 raw blocks are ~1 MB of JSON.
                    d["unchanged"] = True
                    same += 1
                    continue
                d["raw"] = buf.hex()
                logger.info(
                    f"gddr margins {label}: chip {chip} g{g} port {port} sts {','.join(s[2:] for s in d['sts'])} | "
                    + " | ".join(field_str(f, d[f]) for f in FIELDS)
                )
            out[chip] = per
        except Exception as e:
            logger.warning(f"gddr margins {label}: chip {chip} unreadable: {type(e).__name__}: {e}")
    if prev is not None:
        logger.info(f"gddr margins {label}: {same} of {sum(len(p) for p in out.values())} blocks unchanged since open")
    return out
