"""Prints the flat expert's core roles (GLM-5.3, 4x4 stage) as NoC coordinates, as JSON, for ramp_probe.py.
usage: python3 ramp_roles.py > roles.json   (from the repo root, needs the device)"""
import importlib.util, json, sys
import ttnn

D = "tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert"


def load(n, p):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


fc = load("fc", f"{D}/flat_cases.py")
w = load("w", "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/flat_routed_expert_weights.py")
dev = ttnn.open_device(device_id=0, l1_small_size=0)
try:
    md = fc.MODELS["glm53"]
    pc = fc.per_chip("glm53", "4x4", 10240)
    epc = pc["epc"]
    ws = fc.weight_sets(md["H"], md["I"])
    gids = [(md["E"] // epc) * e + 1 for e in range(epc)]
    op = w.FlatRoutedExpert(
        dev,
        [[ws[e % fc.N_W] for e in range(epc)]],
        m=10240,
        H=md["H"],
        I=md["I"],
        gids=[gids],
        n_global=md["E"],
        act=md["act"],
        pin=1,
    )
    d = op.plan.as_dict()
    out = {}
    for role in ("gate_up_cores", "down_cores", "relay_cores", "coordinator_cores"):
        out[role] = []
        for c in d[role]:
            p = dev.worker_core_from_logical_core(ttnn.CoreCoord(c[0], c[1]))
            out[role].append([p.x, p.y])
    print("JSON" + json.dumps(out))
    op.close()
finally:
    ttnn.close_device(dev)
