# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Per-die AICLK contour for the planner's clock model (_cost2d.clock, used by 2D, 1D and BANDS).

The TDP contour (AICLK vs busy core-cycles per second G, per precision) differs by die: at G ~ 87 die qb2-120-p01t01
runs 0.80 GHz where the default contour (die p03t08) gives 0.96, while at G ~ 42 the two agree (W8b, job 221597). The
contour is measured with automatmul's own L1-resident 2D compute kernel (kernels/clk_*.cpp, copies of the fp probes
cp_feed / cp_drain / cp_mm2d): operands resident in L1, randn inputs (activation x 0.5, weight / sqrt(K)), sub 1x4,
pcm 4 x pcn 8 x ibw 8 x 8 K blocks, on 32 / 55 / 88 / 99 / 110 cores. AICLK = RISC-V wall-clock cycles between a short and a
long run over the host time between them (0.15 s / 0.3 s: W8b found these within 0.3 % median, 1.2 % worst, of 1 s / 2 s
runs). _cost2d.contour_from_mb1a converts (cores, f, cycles per tile pair) into the contour's (f, G) points.

Source of the contour, per process:
  1. AMM_DIE_CONTOUR=path: that file (this module's cache format, or {"dtype|fid": [[f, G], ...]});
  2. else the cache ~/.cache/automatmul/contour_<chip id>.json (AMM_CACHE_DIR overrides the directory), keyed by the
     chip's 64-bit unique id (one read of the cluster descriptor, no telemetry) and checked against the firmware
     bundle version recorded in it when that version can be read;
  3. else the default (_cost2d.TDP_P03T08).
calibrate_clock(device) measures the die(s) (~1 s per point, 30 points, plus one kernel compile per precision) and writes
the cache; it is opt-in and never runs on its own. On a mesh the program runs on every die at once and the host time is
the slowest die's, so the mesh is measured as one unit (its slowest die), cached under the joined chip ids: one plan
serves every die, and the slowest die sets the time. With several devices in one process the installed contour is the
pointwise minimum of theirs.
"""
import datetime
import json
import math
import os
import re
import statistics
import time

import ttnn

from . import _cost2d
from ._hw import KDIR, num_devices

PRECISIONS_FP32 = (("bf8", "LoFi"), ("bf8", "HiFi2"), ("bf8", "HiFi4"), ("bf16", "HiFi2"), ("bf16", "HiFi4"), ("bf4", "LoFi"))
# ISR-7: the same probe with a bf16 Dst and bf16 partials (a caller's fp32_dest_acc_en=False), key "dtype|fid|d16":
# its own contour points (_cost2d.clock(..., dst16=True) reads them; without them the fp32 points)
PRECISIONS_D16 = tuple((d, f + "|d16") for d, f in PRECISIONS_FP32)
PRECISIONS = PRECISIONS_FP32 + PRECISIONS_D16
# 66 / 77 (ISR item 4, 2026-12-05): a 75 W Galaxy chip reaches the clamp between 55 and 88 cores.
CORES = (16, 32, 55, 66, 77, 88, 99, 110, 120)  # 99 (CLK): a die whose 110-core point sits on the 0.800 GHz clamp still has a
# measured point between 88 cores and the clamp (_cost2d.censor turns the clamped one into a bound). 16 and 120 (GLX,
# 2026-11-27) run only on a 12-column grid (BH Galaxy chips: 12 x 10 workers): 120 is that grid's full load, and 16
# gives a measured point below the 32-core one, where clock() otherwise assumes 1.35 GHz up to half the 32-core activity
# (true at 125 W, not at a Galaxy's 75 W site cap, where the 32-core point is already far below 1.35)
SECS = (0.15, 0.3)
# GLX (2026-11-27): f = (W_long - W_short) / (H_long - H_short) cancels the start transient only when both runs start
# from the same clock. The short run followed the ~20 ms sizing run at once, the long one followed 0.3 s idle; a 75 W
# Galaxy chip descends from ~1.35 to 0.800 GHz in ~75 ms after load starts (clkramp.py), so the long run carried
# more of that descent and the contour read 0.833 instead of 0.800 GHz at 88-120 cores (bf8 LoFi). A load whose
# equilibrium is above the clamp converges much more slowly (55 cores bf8 LoFi: 1.19 -> 0.90 GHz over ~0.6 s; the
# firmware's step is proportional to the power error), so (0.15, 0.3) also reads mid-descent there (0.976 vs 0.90).
# On a Galaxy chip both runs start after the same idle (SETTLE_S) and last SECS_GLX; QB2 keeps its sequence (its stored
# contours and prices do not change; whether its 125 W points carry the same bias: DESIGN.md §4 GLX-3).
SETTLE_S = 0.3
SECS_GLX = (1.0, 2.0)
FORMAT = 1
_GRIDS = {16: (8, 2), 32: (8, 4), 55: (11, 5), 66: (11, 6), 77: (11, 7), 88: (11, 8), 99: (11, 9), 110: (11, 10), 120: (12, 10)}
_WIDE_ONLY = (16, 120)  # points measured only on grids wider than 11 columns (GLX): QB2 calibrations are unchanged
_TB = {"bf16": 2048, "bf8": 1088, "bf4": 576}

_SEEN = {}  # id(device) -> (key, contour or None)
# GLX (2026-11-27): measured Galaxy contour records by chip TDP limit (W), the default for a Galaxy chip with no cache
# entry. A 75 W chip sits on the 0.800 GHz clamp from the probe's 88-core load up (every precision) where the 125 W
# p300c default (p03t08) gives 0.97-1.03 GHz at 88 cores and 0.85-0.92 at 110: priced on it a Galaxy chip would be
# over-clocked by 21-26 % at 88 cores, 5-13 % at 110 and ~30 % at 55 (1.17 vs 0.90 GHz bf8 LoFi).
# Points [cores, GHz, cycles per pair] of calibrate_clock (the shipped Galaxy procedure: 1.0 / 2.0 s runs from equal
# starts) on bh-glx-110-a08u02 chip 0 (exabox job 257468, fw 19.17.1.0, 2026-12-05), with 66 and 77 cores measured
# between 55 and 88 (ISR item 4): at 75 W the probe sits on the 0.800 GHz clamp from 66 cores in every precision (bf16
# HiFi2 from 55). The earlier record (a08u08, fw 19.16, job 239956) had no point between 55 and 88, and the contour
# interpolated across that gap: Llama-70B wo M=1024 priced at 0.859 GHz on 88 cores, measured 0.801. DESIGN.md 2.21, 2.24.
# ISR-7: the "dtype|fid|d16" points (a caller's bf16 Dst, PRECISIONS_D16) are the same probe with a bf16 Dst and bf16
# partials on the same chip (exabox job 257942, 2026-12-05); clock(..., dst16) reads them. DESIGN.md 2.24 ISR-7.
GLX_DEFAULT = {
    75.0: {"fw": "19.17.1.0", "chip": "bh-glx-110-a08u02 chip 0 (6655572297407282638)", "probe": "1.0 / 2.0 s runs, equal start", "points": {
        "bf8|LoFi": [[16, 1.34733, 20.1883], [32, 1.14806, 20.1885], [55, 0.83604, 20.1886], [66, 0.80026, 20.1887], [77, 0.80015, 20.1888], [88, 0.80001, 20.1889], [99, 0.79992, 20.1891], [110, 0.79975, 20.189], [120, 0.80041, 20.1892]],
        "bf8|HiFi2": [[16, 1.34745, 36.1609], [32, 1.16288, 36.1611], [55, 0.86356, 36.1614], [66, 0.79912, 36.1614], [77, 0.79929, 36.1616], [88, 0.80016, 36.1616], [99, 0.79591, 36.1618], [110, 0.80019, 36.1618], [120, 0.79965, 36.1619]],
        "bf8|HiFi4": [[16, 1.34806, 68.1529], [32, 1.18105, 68.1531], [55, 0.90012, 68.1536], [66, 0.80004, 68.1537], [77, 0.79992, 68.1539], [88, 0.79946, 68.1542], [99, 0.79941, 68.1543], [110, 0.79954, 68.1546], [120, 0.80068, 68.1547]],
        "bf16|HiFi2": [[16, 1.32938, 36.097], [32, 1.10684, 36.1002], [55, 0.8001, 36.0977], [66, 0.80025, 36.1006], [77, 0.7991, 36.098], [88, 0.79951, 36.101], [99, 0.80006, 36.0983], [110, 0.79932, 36.1012], [120, 0.79947, 36.0985]],
        "bf16|HiFi4": [[16, 1.34495, 68.0931], [32, 1.14382, 68.0932], [55, 0.83366, 68.0944], [66, 0.79992, 68.094], [77, 0.79992, 68.0948], [88, 0.79997, 68.0947], [99, 0.80007, 68.0954], [110, 0.80074, 68.0952], [120, 0.79931, 68.0958]],
        "bf4|LoFi": [[16, 1.34716, 20.1081], [32, 1.17794, 20.1137], [55, 0.89854, 20.1116], [66, 0.80342, 20.1156], [77, 0.79947, 20.1117], [88, 0.80006, 20.1156], [99, 0.79957, 20.1118], [110, 0.8, 20.1157], [120, 0.79988, 20.1119]],
        "bf8|LoFi|d16": [[16, 1.34894, 18.4722], [32, 1.15032, 18.4724], [55, 0.8383, 18.4725], [66, 0.80093, 18.4725], [77, 0.79985, 18.4726], [88, 0.80006, 18.4726], [99, 0.80099, 18.4727], [110, 0.80006, 18.4727], [120, 0.80038, 18.4728]],
        "bf8|HiFi2|d16": [[16, 1.34898, 34.3291], [32, 1.18842, 34.3171], [55, 0.91553, 34.3269], [66, 0.79962, 34.3173], [77, 0.79994, 34.3233], [88, 0.80012, 34.3175], [99, 0.79606, 34.3231], [110, 0.79944, 34.3177], [120, 0.80057, 34.3186]],
        "bf8|HiFi4|d16": [[16, 1.34974, 66.244], [32, 1.19806, 66.2443], [55, 0.98276, 66.2442], [66, 0.85507, 66.2448], [77, 0.79929, 66.2447], [88, 0.80039, 66.2454], [99, 0.80018, 66.2453], [110, 0.79995, 66.2458], [120, 0.80017, 66.2458]],
        "bf16|HiFi2|d16": [[16, 1.34495, 34.2351], [32, 1.13759, 34.2355], [55, 0.81886, 34.236], [66, 0.80014, 34.2358], [77, 0.8, 34.2361], [88, 0.80406, 34.2362], [99, 0.79975, 34.2365], [110, 0.80011, 34.2364], [120, 0.79899, 34.2366]],
        "bf16|HiFi4|d16": [[16, 1.34878, 66.2309], [32, 1.19012, 66.2314], [55, 0.92006, 66.232], [66, 0.79988, 66.2322], [77, 0.80008, 66.2325], [88, 0.80032, 66.2329], [99, 0.79969, 66.2331], [110, 0.79979, 66.2334], [120, 0.79985, 66.2335]],
        "bf4|LoFi|d16": [[16, 1.34811, 18.3856], [32, 1.1828, 18.3857], [55, 0.9057, 18.3858], [66, 0.79638, 18.3859], [77, 0.80028, 18.3858], [88, 0.80037, 18.386], [99, 0.80008, 18.3858], [110, 0.80011, 18.386], [120, 0.79975, 18.3859]]
    }},
}


# ----------------------------------------------------------------------------------------------------- cache logic
def cache_dir():
    return os.environ.get("AMM_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "automatmul")


def cache_path(key):
    return os.path.join(cache_dir(), f"contour_{re.sub(r'[^0-9A-Za-z_.+-]', '_', str(key))}.json")


def _key_of(chip_ids):
    return "+".join(f"{int(c):016x}" for c in chip_ids)


def contour_from_record(rec):
    """A cache record or a plain {"dtype|fid": [[f, G], ...]} -> {(dtype, fid): ((f, G), ...)}. A record with measured
    points is converted afresh (so a later duty_k change applies to old caches)."""
    if "points" in rec:
        pts = {tuple(k.split("|", 1)): tuple(tuple(p) for p in v) for k, v in rec["points"].items() if v}
        return _cost2d.contour_from_mb1a(pts)
    src = rec.get("contour", rec)
    out = {}
    for k, v in src.items():
        if "|" not in k or not v:
            continue
        pts = tuple(sorted((tuple(map(float, p)) for p in v), key=lambda p: p[1]))
        if all(len(p) == 2 and 0.2 < p[0] < 3.0 and p[1] > 0 for p in pts):
            out[tuple(k.split("|", 1))] = _cost2d.censor(pts)  # points on the 0.800 GHz clamp are bounds (CLK)
    return out


def read_cache(path, fw=None, tdp=None):
    """-> contour or None (missing, unreadable, wrong format, or a firmware version that differs from fw, or a chip
    TDP limit that differs from tdp: the contour is the activity at which vcore power reaches that limit, so a
    contour measured under one site cap is wrong under another, GLX)."""
    try:
        with open(path) as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict):
        return None
    if "format" in rec and rec["format"] != FORMAT:
        return None
    if fw and rec.get("fw") and rec["fw"] != fw:
        return None
    if tdp and rec.get("tdp_w") and abs(float(rec["tdp_w"]) - float(tdp)) > 0.5:
        return None
    c = contour_from_record(rec)
    return c or None


def write_cache(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, path)


def merge_min(contours):
    """Pointwise minimum AICLK of several contours at the union of their G points (several dies in one process: the
    slowest sets the time of an SPMD program)."""
    contours = [c for c in contours if c]
    if len(contours) == 1:
        return dict(contours[0])
    out = {}
    for k in set().union(*contours):
        have = [c[k] for c in contours if k in c]
        gs = sorted({g for pts in have for _, g in pts})
        out[k] = tuple((min(_interp(pts, g) for pts in have), g) for g in gs)
    return out


def _interp(pts, g):
    pts = sorted(pts, key=lambda p: p[1])
    if len(pts) == 1:
        return pts[0][0]
    for (f0, g0), (f1, g1) in zip(pts, pts[1:]):
        if g <= g1:
            return f0 + (f1 - f0) * (g - g0) / (g1 - g0)
    (f0, g0), (f1, g1) = pts[-2:]
    return f1 + (f1 - f0) * (g - g1) / (g1 - g0)


def resolve(key, fw=None, env=None, tdp=None):
    """The contour for a die key: AMM_DIE_CONTOUR, else the cache, else None (the caller keeps the default)."""
    env = os.environ if env is None else env
    ov = env.get("AMM_DIE_CONTOUR")
    if ov:
        c = read_cache(ov)
        if c is None:
            raise ValueError(f"automatmul: AMM_DIE_CONTOUR={ov} is not a readable contour file")
        return c
    if key is None:
        return None
    return read_cache(cache_path(key), fw, tdp)


def apply(contours):
    """Install the default contour overlaid with the pointwise minimum of the given per-device contours."""
    tdp = dict(_cost2d.TDP_P03T08)
    m = merge_min([c for c in contours if c])
    tdp.update(m)
    _cost2d.TDP.clear()
    _cost2d.use_contour(tdp)  # also clears the 2D candidate cache
    from . import _mode1d

    _mode1d._BC.clear()  # its candidates carry clocked lower bounds


# ----------------------------------------------------------------------------------------------------- die identity
def device_ids(device):
    try:
        return list(device.get_device_ids())
    except Exception:  # noqa: BLE001
        return [device.id()]


def _cluster_descriptor():
    path = ttnn.cluster.serialize_cluster_descriptor()
    with open(path) as f:
        return f.read()


def _parse_map(text, name):
    """'name:\\n  0: 1234\\n  1: 0x..' (UMD cluster descriptor YAML) -> {int: str}."""
    out, on = {}, False
    for line in text.splitlines():
        if not on:
            on = line.strip().startswith(name + ":")
            continue
        m = re.match(r"^\s+(\d+)\s*:\s*(\S+)\s*$", line)
        if not m:
            if line.strip() and not line.startswith(" "):
                break
            continue
        out[int(m[1])] = m[2].strip("'\"")
    return out


def chip_ids(device):
    """The 64-bit ASIC unique id of each die of device (logical device id order), from the cluster descriptor; None if
    it cannot be read."""
    try:
        text = _cluster_descriptor()
        uid = _parse_map(text, "chip_unique_ids")
        ids = [int(uid[d], 0) for d in device_ids(device)]
        return ids if all(ids) else None
    except Exception:  # noqa: BLE001
        return None


def _pci_dirs(device):
    """sysfs PCI directories of the first die (by its bus id in the cluster descriptor)."""
    import glob

    text = _cluster_descriptor()
    bus = _parse_map(text, "chip_to_bus_id").get(device_ids(device)[0])
    if bus is None:
        return []
    b = int(bus, 0)
    return [d for d in glob.glob("/sys/bus/pci/devices/*") if int(os.path.basename(d).split(":")[1], 16) == b]


def firmware_version(device):
    """The firmware bundle version of the first die from tt-kmd's sysfs (a static attribute, read once), or None."""
    import glob

    try:
        for d in _pci_dirs(device):
            for f in glob.glob(os.path.join(d, "tenstorrent", "*", "tt_fw_bundle_ver")):
                with open(f) as fh:
                    return fh.read().strip() or None
    except Exception:  # noqa: BLE001
        return None
    return None


def tdp_limit_w(device):
    """The first die's chip (vcore) TDP limit in W from tt-kmd's hwmon power1_max (read once per device, before any
    kernel: not telemetry polling, K15), or None. GLX: Galaxy sites set it per rack (75 W on exabox bh_110a_sc16,
    130-190 W elsewhere; firmware table 130 W), QB2 p300c 125 W."""
    import glob

    try:
        for d in _pci_dirs(device):
            for f in glob.glob(os.path.join(d, "hwmon", "hwmon*", "power1_max")):
                with open(f) as fh:
                    v = float(fh.read().strip()) / 1e6
                    return v if v > 0 else None
    except Exception:  # noqa: BLE001
        return None
    return None


def is_galaxy(device):
    try:
        return "GALAXY" in str(ttnn.cluster.get_cluster_type()).upper()
    except Exception:  # noqa: BLE001
        return False


def default_contour(device, tdp):
    """The contour of a die with no cache entry: on a BH Galaxy chip under a cap with a measured Galaxy record
    (GLX_DEFAULT, by TDP limit), that record; else None (the caller keeps the p03t08 default, a 125 W p300c die)."""
    if not is_galaxy(device) or not tdp:
        return None
    for cap, rec in GLX_DEFAULT.items():
        if abs(cap - tdp) <= 0.5:
            return contour_from_record(rec) or None
    return None


def install(device):
    """Install the contour of device's die(s) (AMM_DIE_CONTOUR, the cache, or the default): once per device object.
    -> (key, True if a measured contour is in use)."""
    k = id(device)
    if k not in _SEEN:
        ov = os.environ.get("AMM_DIE_CONTOUR")
        ids = None if ov else chip_ids(device)
        key = _key_of(ids) if ids else None
        fw = firmware_version(device) if key else None
        tdp = None if ov else tdp_limit_w(device)
        c = resolve(key, fw, tdp=tdp)
        if c is None and not ov:
            c = default_contour(device, tdp)  # GLX: a Galaxy chip's site cap
        if is_galaxy(device) and os.environ.get("AMM_GLX_WLAT", "1") != "0":
            # GLX: the BANDS first fill's door wait at busy fraction 1 (DESIGN.md 2.21; AMM_GLX_WLAT=0: the A/B's off arm)
            from . import _cost_bands

            _cost_bands.C.WLAT_START = True
        _SEEN[k] = (key, c)
        apply([c for _, c in _SEEN.values()])
    key, c = _SEEN[k]
    return key, c is not None


# ----------------------------------------------------------------------------------------------------- the probe
def _crs(cores):
    rows = {}
    for x, y in cores:
        rows.setdefault(y, []).append(x)
    rs = []
    for y, xs in sorted(rows.items()):
        rs.append(ttnn.CoreRange(ttnn.CoreCoord(min(xs), y), ttnn.CoreCoord(max(xs), y)))
    return ttnn.CoreRangeSet(rs)


class _Probe:
    """automatmul's 2D compute kernel on resident operands, npass x (8 K blocks of 4 x 8 output tiles), wall clock per
    core (stream/probes/fp/cp_lab.py Lab.mm2d, kind 2d, no background streams)."""

    pcm, pcn, ibw, nb, sh, sw = 4, 8, 8, 8, 1, 4

    def __init__(self, device):
        import torch

        self.torch = torch
        self.dev = device
        self.nd = num_devices(device)
        self.res = None
        self.ops = {}

    def _to_dev(self, t, dtype, layout):
        kw = dict(dtype=dtype, layout=layout, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if self.nd > 1:
            kw["mesh_mapper"] = ttnn.ReplicateTensorToMesh(self.dev)
        return ttnn.from_torch(t, **kw)

    def _to_host(self, t):
        """the result rows of every die: [dies, 128, 512] (the result tensor's shape)"""
        if self.nd > 1:
            return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(self.dev, dim=0)).reshape(self.nd, 128, 512)
        return ttnn.to_torch(t).reshape(1, 128, 512)

    def _res_new(self):
        if self.res is not None:
            ttnn.deallocate(self.res)
        self.res = self._to_dev(self.torch.zeros(128, 512, dtype=self.torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    def operands(self, wdt, a_nt, w_nt, K):
        key = (wdt, a_nt, w_nt, K)
        if key not in self.ops:
            torch = self.torch
            g = torch.Generator().manual_seed(0)
            a = torch.randn(32, a_nt * 32, generator=g) * 0.5
            w = torch.randn(32, w_nt * 32, generator=g) / math.sqrt(K)
            dt = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[wdt]
            self.ops[key] = (self._to_dev(a, ttnn.bfloat16, ttnn.TILE_LAYOUT), self._to_dev(w, dt, ttnn.TILE_LAYOUT))
        return self.ops[key]

    def program(self, cores, wdt, fid, npass, stride):
        fid, d16 = fid.split("|")[0], fid.endswith("|d16")  # ISR-7: "fid|d16" = the bf16-Dst probe
        pcm, pcn, ibw, nb, sh, sw = self.pcm, self.pcn, self.ibw, self.nb, self.sh, self.sw
        Kt, ablk, wblk, nout, ns = ibw * nb, pcm * ibw, ibw * pcn, pcm * pcn, 2
        a, w = self.operands(wdt, ns * ablk, ns * wblk, Kt * 32)
        ct = [ibw, pcm // sh, pcm * ibw, sh * ibw, pcn // sw, pcn * ibw, pcn, nb, 1, 1, sh, sw, sh * sw, 1, pcm * pcn,
              0, 0, 0]
        defs = ([] if d16 else [("FP32_DEST_ACC_EN", "1")]) + [("AMM_FAST_MM", "1"), ("PACKER_L1_ACC", "1")]
        crs = _crs(cores)
        feed, drain, comp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, (x, y) in enumerate(cores):
            feed[x][y] = [1, npass, nb, ablk, wblk, ns, ns, a.buffer_address(), w.buffer_address(), 2048, _TB[wdt],
                          ns * ablk, ns * wblk]
            drain[x][y] = [1, npass, nout, self.res.buffer_address(), i, stride, 0]
            comp[x][y] = [1, npass]
        FP = ttnn.KernelDescriptor.SourceType.FILE_PATH
        R0, R1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
        cc = ttnn.ComputeConfigDescriptor()
        cc.math_fidelity = getattr(ttnn.MathFidelity, fid)
        cc.fp32_dest_acc_en, cc.dst_full_sync_en, cc.math_approx_mode = not d16, False, False
        modes = [ttnn.UnpackToDestMode.Default] * 64
        if not d16:
            modes[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes
        named = [("cb_in0", 0), ("cb_in1", 1), ("cb_bias", 3), ("cb_out", 4), ("cb_intermed0", 5),
                 ("cb_in0_transposed", 10), ("bias_ntiles", 1)]
        ks = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "clk_feed.cpp"), source_type=FP, core_ranges=crs,
                                  compile_time_args=[0, 1], runtime_args=feed,
                                  config=ttnn.DataMovementConfigDescriptor(processor=R0, noc=ttnn.NOC.NOC_0)),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "clk_drain.cpp"), source_type=FP, core_ranges=crs,
                                  compile_time_args=[4, 6, 0], runtime_args=drain,
                                  config=ttnn.DataMovementConfigDescriptor(processor=R1, noc=ttnn.NOC.NOC_1)),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "clk_mm2d.cpp"), source_type=FP, core_ranges=crs,
                                  compile_time_args=ct, defines=defs, named_compile_time_args=named,
                                  runtime_args=comp, config=cc),
        ]
        fmt = lambda i, df, ps: ttnn.CBFormatDescriptor(buffer_index=i, data_format=df, page_size=ps)
        wdf = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[wdt]
        cbs = [
            ttnn.CBDescriptor(total_size=ablk * ns * 2048, core_ranges=crs, format_descriptors=[fmt(0, ttnn.bfloat16, 2048)]),
            ttnn.CBDescriptor(total_size=wblk * ns * _TB[wdt], core_ranges=crs, format_descriptors=[fmt(1, wdf, _TB[wdt])]),
            ttnn.CBDescriptor(total_size=nout * 2048, core_ranges=crs, format_descriptors=[fmt(4, ttnn.bfloat16, 2048)]),
            ttnn.CBDescriptor(total_size=nout * (2048 if d16 else 4096), core_ranges=crs,
                              format_descriptors=[fmt(5, ttnn.bfloat16 if d16 else ttnn.float32, 2048 if d16 else 4096)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=crs, format_descriptors=[fmt(6, ttnn.uint32, 2048)]),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0)]
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=sems, cbs=cbs), (a, w)

    def run(self, cores, wdt, fid, npass, stride):
        self._res_new()
        prog, (a, w) = self.program(cores, wdt, fid, npass, stride)
        ttnn.synchronize_device(self.dev)
        t0 = time.perf_counter()
        ttnn.generic_op([a, w, self.res], prog)
        ttnn.synchronize_device(self.dev)
        host = time.perf_counter() - t0
        r = self._to_host(self.res).to(self.torch.int64) & 0xFFFFFFFF
        walls = [int(r[d, i, 3]) for d in range(r.shape[0]) for i in range(len(cores))]
        return host, walls

    def point(self, n, wdt, fid, secs=SECS, settle=False):
        """-> (f GHz, cycles per tile pair) of n cores (cp_lab.Lab.mm2d). settle: every timed run starts after the
        same idle (SETTLE_S), so the two runs share their start transient and the difference cancels it (GLX)."""
        gx, gy = _GRIDS[n]
        cores = [(x, y) for y in range(gy) for x in range(gx)]
        pairs = self.pcm * self.pcn * self.ibw * self.nb
        npw = max(4, int(0.02 * 1.35e9 / (pairs * 30)))
        _, walls = self.run(cores, wdt, fid, npw, max(1, npw // 100))
        cyc_pass = statistics.median(walls) / npw
        out = []
        for sec in secs:
            if settle:
                time.sleep(SETTLE_S)
            npass = max(8, int(sec * 0.9e9 / cyc_pass))
            host, walls = self.run(cores, wdt, fid, npass, max(1, npass // 400))
            out.append((npass, host, max(walls), sorted(walls)[len(walls) // 2]))
            if not settle:
                time.sleep(0.3)
        (_, hS, wS, _), (nL, hL, wL, wmedL) = out[0], out[-1]
        return (wL - wS) / (hL - hS) / 1e9, wmedL / nL / pairs

    def close(self):
        for a, w in self.ops.values():
            ttnn.deallocate(a)
            ttnn.deallocate(w)
        if self.res is not None:
            ttnn.deallocate(self.res)


def calibrate_clock(device):
    """Measure this device's TDP contour (opt-in; ~1 s per point plus one compile per precision), write it to the cache
    (needs the chip id) and install it. -> the cache record. Run it with the device otherwise idle."""
    return measure_contour(device)


def measure_contour(device, precisions=PRECISIONS, cores=CORES, write=True, merge=True, verbose=False, warm_s=2.0):
    """calibrate_clock with its internals exposed (probes): write=True writes the cache. merge=True keeps the cached
    points of precisions not measured now (same die and firmware), so the precisions can be calibrated in separate
    calls. warm_s: seconds of full-grid load before the first point, so the points are taken at the
    operating temperature (job 221889: from a cold start the short probe read 0.3-2.2 % above W8b's warm long probe,
    growing with the core count, i.e. with power; W8b's short runs right after a long one agreed within 0.3 %)."""
    g = device.compute_with_storage_grid_size()
    settle = is_galaxy(device)
    secs = SECS_GLX if settle else SECS
    ns = [n for n in cores if _GRIDS[n][0] <= g.x and _GRIDS[n][1] <= g.y and (n not in _WIDE_ONLY or g.x > 11)]
    pr = _Probe(device)
    pts = {}
    try:
        if warm_s > 0 and ns and precisions:
            pr.point(max(ns), *precisions[0], secs=(warm_s / 3, 2 * warm_s / 3))  # warm-up, discarded
        for dt, fid in precisions:
            for n in ns:
                f, cyc = pr.point(n, dt, fid, secs=secs, settle=settle)
                pts.setdefault(f"{dt}|{fid}", []).append([n, round(f, 5), round(cyc, 4)])
                if verbose:
                    print(f"automatmul calibrate_clock: {dt} {fid} {n} cores {f:.4f} GHz {cyc:.3f} cyc/pair", flush=True)
    finally:
        pr.close()
    ids = chip_ids(device)
    key = _key_of(ids) if ids else None
    fw = firmware_version(device) if key else None
    tdp = tdp_limit_w(device)
    if merge and key:
        try:
            with open(cache_path(key)) as f:
                old = json.load(f)
            if old.get("format") == FORMAT and (not fw or not old.get("fw") or old["fw"] == fw) and (
                    not tdp or not old.get("tdp_w") or abs(float(old["tdp_w"]) - tdp) <= 0.5):
                pts = {**{k: v for k, v in old.get("points", {}).items() if k not in pts}, **pts}
        except (OSError, ValueError, AttributeError):
            pass
    rec = dict(format=FORMAT, key=key, chip_ids=[f"{c:016x}" for c in ids] if ids else None,
               fw=fw, tdp_w=tdp, devices=num_devices(device),
               created=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               probe=dict(kernel="clk_mm2d.cpp", pcm=_Probe.pcm, pcn=_Probe.pcn, ibw=_Probe.ibw, nb=_Probe.nb,
                          sub=[_Probe.sh, _Probe.sw], secs=list(secs), settle=settle, init="randn"),
               points=pts)
    rec["contour"] = {f"{a}|{b}": [list(p) for p in v] for (a, b), v in contour_from_record(rec).items()}
    if write and key:
        write_cache(cache_path(key), rec)
        rec["path"] = cache_path(key)
    _SEEN[id(device)] = (key, contour_from_record(rec))
    apply([c for _, c in _SEEN.values()])
    return rec
