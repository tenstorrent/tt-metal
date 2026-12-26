"""The driver's readings of every chip: AICLK (MHz), board power (W), current (A), core voltage (mV), temperature (C)."""
import glob, time
import numpy as np

READ = {"MHz": ("tt_aiclk", 1), "W": ("power1_input", 1e6), "A": ("curr1_input", 1e3), "mV": ("in0_input", 1), "C": ("temp1_input", 1e3)}
chips = sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk"))
root = [(c[: -len("tt_aiclk")], glob.glob(c.replace("tt_aiclk", "device/hwmon/hwmon*/"))[0]) for c in chips]


def read(what, chip):
    f, scale = what
    return float(open(root[chip][0 if f.startswith("tt_") else 1] + f).read()) / scale


def sample(seconds):
    """Means over `seconds`, [chip][reading]."""
    rows, end = [], time.time() + seconds
    while time.time() < end:
        rows.append([[read(w, c) for w in READ.values()] for c in range(len(root))])
        time.sleep(0.01)
    return np.asarray(rows).mean(0)
