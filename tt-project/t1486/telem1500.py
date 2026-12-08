"""Task 1500: read-only chip telemetry sampler, inside the job's own process.

A host thread reads each chip's firmware telemetry table (AICLK, the max arbiter that holds it, power, current,
voltage, temperatures) while the forwards run. It calls only the built tree's own UMD telemetry API,
FirmwareTelemetryReader::read_entry and is_entry_available, on the reader objects this process already holds:
no new device handle, no second process, no ARC message, no write, no clock or power call.

The calls go through ctypes on the shared libraries the process has already loaded (RTLD_NOLOAD). Sources for
each symbol and layout are in tt-project/t1500/NOTES.md. Every guard that fails turns the sampler off and leaves
the render alone.
"""
import ctypes
import json
import os
import threading
import time

S_EXISTS = "_ZN2tt8tt_metal12MetalContext15instance_existsEN4ttsl10StrongTypeIiNS0_12ContextIdTagEEE"
S_INSTANCE = "_ZN2tt8tt_metal12MetalContext8instanceEN4ttsl10StrongTypeIiNS0_12ContextIdTagEEE"
S_CLUSTER = "_ZN2tt8tt_metal12MetalContext11get_clusterEv"
S_DRIVER = "_ZNK2tt7Cluster10get_driverEv"
S_AICLK = "_ZNK2tt7Cluster16get_device_aiclkERKi"
S_TTDEV = "_ZNK2tt3umd7Cluster13get_tt_deviceEi"
S_READER = "_ZNK2tt3umd8TTDevice29get_firmware_telemetry_readerEv"
S_READ = "_ZN2tt3umd18ArcTelemetryReader10read_entryEhNS0_5NocIdE"
S_AVAIL = "_ZN2tt3umd18ArcTelemetryReader18is_entry_availableEhNS0_5NocIdE"

# Tag numbers: tt-umd/api/tt-umd/types/telemetry.hpp.
DYNAMIC = [14, 66, 69, 65, 7, 8, 6, 54, 39, 11, 12, 13, 51, 70, 75, 76, 77, 60, 32]
STATIC = [63, 64, 55, 53, 56, 10, 9, 68, 67, 78, 79, 28, 29, 26, 52, 1, 2]
NOC0 = 0  # tt-umd/api/tt-umd/types/noc_id.hpp:13


def _loaded(prefix):
    """Full path of an already loaded shared library, from this process's own map."""
    with open("/proc/self/maps") as f:
        for line in f:
            path = line.rstrip("\n").rsplit(None, 1)[-1]
            if path.startswith("/") and os.path.basename(path).startswith(prefix):
                return path
    return None


def bind():
    """Resolve the nine symbols in the libraries already loaded. Opens no device and calls nothing."""
    out = {}
    for key, prefix in (("metal", "libtt_metal.so"), ("umd", "libtt-umd.so")):
        path = _loaded(prefix)
        if path is None:
            raise RuntimeError(f"{prefix} is not loaded in this process")
        out[key + "_path"] = path
        out[key] = ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    vp, i32, u8 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint8

    def fn(lib, sym, res, *args):
        f = getattr(out[lib], sym)
        f.restype, f.argtypes = res, list(args)
        return f

    out["exists"] = fn("metal", S_EXISTS, ctypes.c_bool, i32)
    out["instance"] = fn("metal", S_INSTANCE, vp, i32)
    out["cluster"] = fn("metal", S_CLUSTER, vp, vp)
    out["driver"] = fn("metal", S_DRIVER, vp, vp)
    out["aiclk"] = fn("metal", S_AICLK, i32, vp, ctypes.POINTER(i32))
    out["ttdev"] = fn("umd", S_TTDEV, vp, vp, i32)
    out["reader"] = fn("umd", S_READER, vp, vp)
    out["read"] = fn("umd", S_READ, ctypes.c_uint32, vp, u8, u8)
    out["avail"] = fn("umd", S_AVAIL, ctypes.c_bool, vp, u8, u8)
    out["read_addr"] = ctypes.cast(out["read"], vp).value
    out["avail_addr"] = ctypes.cast(out["avail"], vp).value
    return out


def _ptr_at(addr):
    return ctypes.c_void_p.from_address(addr).value


class Sampler(threading.Thread):
    def __init__(self, path, busy_s=1.0, idle_s=5.0):
        super().__init__(name="telem1500", daemon=True)
        self.path, self.busy_s, self.idle_s = path, busy_s, idle_s
        self.phase = "load"
        self._stop_ev = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self.api = None
        self.chips = []  # (chip id, reader pointer, [available dynamic tags], [available static tags])
        self.off = None

    def _log(self, row):
        row.setdefault("t", round(time.time(), 4))
        row.setdefault("pc", round(time.perf_counter(), 4))
        with self._lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")

    def attach(self, chip_ids):
        """Find the readers of the chips the open mesh device holds. Returns False, sampler off, on any doubt."""
        try:
            api = bind()
            if not api["exists"](0):
                raise RuntimeError("no MetalContext 0 in this process")
            cluster = api["cluster"](api["instance"](0))
            driver = _ptr_at(api["driver"](cluster))  # const std::unique_ptr<umd::Cluster>&
            if not cluster or not driver:
                raise RuntimeError("no cluster driver")
            check = {}
            for chip in sorted(int(c) for c in chip_ids):
                reader = api["reader"](api["ttdev"](driver, chip))
                vptr = _ptr_at(reader)
                if _ptr_at(vptr + 16) != api["read_addr"] or _ptr_at(vptr + 24) != api["avail_addr"]:
                    raise RuntimeError(f"chip {chip}: the reader is not an ArcTelemetryReader")
                dyn = [t for t in DYNAMIC if api["avail"](reader, t, NOC0)]
                sta = [t for t in STATIC if api["avail"](reader, t, NOC0)]
                if 14 not in dyn:
                    raise RuntimeError(f"chip {chip}: no AICLK entry")
                self.chips.append((chip, reader, dyn, sta))
                check[chip] = [api["aiclk"](cluster, ctypes.byref(ctypes.c_int(chip))), api["read"](reader, 14, NOC0)]
            self.api = api
            self._log({"ev": "attach", "chips": [c[0] for c in self.chips], "aiclk_api_vs_tag14": check,
                       "dynamic": {c[0]: c[2] for c in self.chips}, "static": {c[0]: c[3] for c in self.chips},
                       "libs": [api["metal_path"], api["umd_path"]]})
            return True
        except Exception as e:  # noqa: BLE001 - the render must go on without the sampler
            self.off = repr(e)
            self.chips = []
            self._log({"ev": "off", "why": self.off})
            return False

    def _sweep(self, with_static):
        read = self.api["read"]
        t, pc = time.time(), time.perf_counter()
        vals = {}
        for chip, reader, dyn, sta in self.chips:
            tags = dyn + sta if with_static else dyn
            vals[chip] = [read(reader, tag, NOC0) for tag in tags]
        ms = (time.perf_counter() - pc) * 1e3
        row = {"ev": "sweep", "phase": self.phase, "t": round(t, 4), "pc": round(pc, 4), "ms": round(ms, 2), "v": vals}
        if with_static:
            row["static"] = True
        self._log(row)

    def run(self):
        try:
            self._sweep(True)
            while not self._stop_ev.is_set():
                self._wake.wait(self.busy_s if self.phase.startswith("render") else self.idle_s)
                self._wake.clear()
                if self._stop_ev.is_set():
                    break
                self._sweep(False)
            self._sweep(True)
            self._log({"ev": "end"})
        except BaseException as e:  # noqa: BLE001
            self._log({"ev": "died", "why": repr(e)})

    def mark(self, ev, phase=None, **kw):
        """A row from the render's thread (start and end of a clip), on the sampler's clocks."""
        if phase is not None:
            self.phase = phase
            self._wake.set()
        self._log({"ev": ev, "phase": self.phase, **kw})

    def stop(self):
        """Last sweep, then the thread ends. Call it before the device closes."""
        self._stop_ev.set()
        self._wake.set()
        if self.is_alive():
            self.join(timeout=20)
        return not self.is_alive()


def start(path, chip_ids):
    s = Sampler(path)
    if s.attach(chip_ids):
        s.start()
    return s


if __name__ == "__main__":
    # CPU proof: with ttnn imported and no device open, the libraries are found among the loaded ones, the nine
    # symbols resolve, and instance_exists(0) answers False without touching a device.
    import ttnn  # noqa: F401

    api = bind()
    print("LIBS", api["metal_path"], api["umd_path"])
    print("SYMBOLS", sum(1 for k in ("exists", "instance", "cluster", "driver", "aiclk", "ttdev", "reader", "read", "avail") if api[k]))
    print("CONTEXT0_EXISTS", api["exists"](0))
    s = Sampler(os.environ.get("T1500_TELEM_OUT", "/dev/null"))
    print("ATTACH_WITHOUT_DEVICE", s.attach(range(32)), s.off)
