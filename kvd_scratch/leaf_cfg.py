import json, sys

# usage: leaf_cfg.py name:cfg:leafknobs:rep|rout ...
K3 = dict(
    P=24,
    K="K=3,PTRISC=1,PSTAGE=4,RTRISC=1,PLACE=optchip",
    abl="STAGE1=4,ROW_LANE,OR_MIX",
    kw={"rows_per_packet": 12},
    rows=[0, 3],
)
K2 = dict(P=16, K="K=2,PTRISC=1,PLACE=optchip", abl="ROW_LANE,OR_PRO_NC,OR_COPY_NC,OR_BUSY=8", kw=None, rows=[0, 1])
out = []
for a in sys.argv[1:]:
    name, cfg, leaf, mode = a.split(":")
    c = K3 if cfg == "k3" else K2
    k = c["K"] + ("," + leaf.replace("+", ",") if leaf != "off" else "")
    d = {
        "name": name,
        "planners": c["P"],
        "lanes": 1,
        "grid_rows": c["rows"],
        "check": True,
        "env": {"KVD3": k, "KVD_ABL": c["abl"]},
    }
    if c["kw"]:
        d["kw"] = c["kw"]
    if mode == "rep":
        d["replay"] = True
    out.append(d)
print(json.dumps(out))
