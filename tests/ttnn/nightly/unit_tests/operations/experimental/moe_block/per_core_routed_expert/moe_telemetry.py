# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""moe_telemetry.py <out.csv> [period_s=0.05]: read-only firmware telemetry of every chip (AICLK, power, current,
voltage, temperature) every period until SIGTERM / SIGINT. Backends tried in order: tt_umd (tt-smi's), pyluwen,
ttexalens. Columns: unix time, chip (PCI index order), then the fields (blank if the backend lacks one). Study tool,
not part of the op."""
import signal
import sys
import time

FIELDS = ["aiclk", "tdp", "tdc", "vcore", "asic_temp"]
stop = [False]
signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))


def umd_backend():
    import tt_umd

    print("tt_umd:", [a for a in dir(tt_umd) if not a.startswith("_")], flush=True)
    ids = tt_umd.PCIDevice.enumerate_devices()
    tags = tt_umd.TelemetryTag
    print("tags:", [a for a in dir(tags) if not a.startswith("_")], flush=True)
    names = {"aiclk": "AICLK", "tdp": "TDP", "tdc": "TDC", "vcore": "VCORE", "asic_temp": "ASIC_TEMPERATURE"}
    readers = []
    for i in ids:
        d = tt_umd.TTDevice.create(i)
        try:
            d.init_tt_device()
        except TypeError:
            d.init_tt_device(1000)
        readers.append((d, d.get_arc_telemetry_reader()))
    sel = {k: getattr(tags, v) for k, v in names.items() if hasattr(tags, v)}

    def read():
        out = []
        for _, r in readers:
            row = {}
            for k, tag in sel.items():
                try:
                    v = r.read_entry(tag)
                    row[k] = v / 65536.0 if k == "asic_temp" else v
                except Exception:  # noqa: BLE001
                    row[k] = ""
            out.append(row)
        return out

    return f"tt_umd ({len(readers)} chips)", read


def luwen_backend():
    from pyluwen import detect_chips

    chips = detect_chips()
    keys = {"aiclk": "aiclk", "tdp": "tdp", "tdc": "tdc", "vcore": "vcore", "asic_temp": "asic_temperature"}

    def read():
        out = []
        for c in chips:
            tm = c.get_telemetry()
            out.append({k: getattr(tm, a, "") for k, a in keys.items()})
        return out

    return f"pyluwen ({len(chips)} chips)", read


def exalens_backend():
    from ttexalens import tt_exalens_init
    from ttexalens.tt_exalens_lib import read_firmware_telemetry_entry

    ctx = tt_exalens_init.init_ttexalens()
    devs = sorted(ctx.devices)
    names = {"aiclk": "AICLK", "tdp": "TDP", "tdc": "TDC", "vcore": "VCORE", "asic_temp": "ASIC_TEMPERATURE"}

    def read():
        out = []
        for d in devs:
            row = {}
            for k, n in names.items():
                try:
                    v = read_firmware_telemetry_entry(d, n, context=ctx)
                    row[k] = v / 65536.0 if k == "asic_temp" else v
                except Exception:  # noqa: BLE001
                    row[k] = ""
            out.append(row)
        return out

    return f"ttexalens ({len(devs)} chips)", read


def main():
    out, period = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    read = None
    for b in (umd_backend, luwen_backend, exalens_backend):
        try:
            name, read = b()
            read()
            print("backend", name, flush=True)
            break
        except Exception as e:  # noqa: BLE001
            print(f"{b.__name__} failed: {type(e).__name__}: {e}", flush=True)
            read = None
    if read is None:
        print("no telemetry backend", flush=True)
        return
    with open(out, "w") as f:
        f.write("t,chip," + ",".join(FIELDS) + "\n")
        n = 0
        t_start = time.time()
        while not stop[0]:
            t = time.time()
            for i, row in enumerate(read()):
                f.write(f"{t:.3f},{i}," + ",".join(str(row.get(k, "")) for k in FIELDS) + "\n")
            n += 1
            if n % 100 == 0:
                f.flush()
            time.sleep(max(0.0, period - (time.time() - t)))
        print(f"{n} samples in {time.time() - t_start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
