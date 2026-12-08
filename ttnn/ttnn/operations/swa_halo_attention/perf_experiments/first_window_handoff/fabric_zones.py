"""usage: fabric_zones.py <report_dir> <run host ID>...: SWA-FABRIC / ring-core zone spans per chip (us from chip start)."""
import sys
import pandas as pd

FREQ = 1.35
dev = pd.read_csv(f"{sys.argv[1]}/profile_log_device.csv", skiprows=1, skipinitialspace=True)
dev.columns = [c.strip() for c in dev.columns]
for rid in map(int, sys.argv[2:]):
    d = dev[dev["run host ID"] == rid]
    t0 = d.groupby("PCIe slot")["time[cycles since reset]"].min()
    for name in sorted(set(d["zone name"]) & {"SWA-FABRIC", "SWA-RING_READER", "SWA-RING_WRITER", "SWA-RING_COMPUTE"}):
        z = d[d["zone name"] == name]
        e = z[z["type"] == "ZONE_END"]
        out = ((e.groupby("PCIe slot")["time[cycles since reset]"].max() - t0) / FREQ / 1e3).round(1)
        print(rid, name, out.to_dict())
