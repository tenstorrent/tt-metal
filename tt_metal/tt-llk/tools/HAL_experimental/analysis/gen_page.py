#!/usr/bin/env python3
"""Build the experiment page ($OUT_DIR/page/index.html) from status.py + each arm's log/final.json."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "monitor"))
import halx_env  # noqa: E402
import status  # noqa: E402

EXP, OUT_DIR = (Path(p) for p in halx_env.need("EXP", "OUT_DIR"))
RUNS = [("Fable 5.2", "Fable", EXP, ["tt", "hal"])]
if (
    halx_env.get("EXP_OPUS_HAL")
    and (Path(halx_env.get("EXP_OPUS_HAL")) / "hal" / "started_at").exists()
):
    RUNS.append(
        (
            "Opus 5.5 xhigh, HAL with docs from the start",
            "Opus 5.5",
            Path(halx_env.get("EXP_OPUS_HAL")),
            ["hal"],
        )
    )
if (
    halx_env.get("EXP_OPUS")
    and (Path(halx_env.get("EXP_OPUS")) / "tt" / "started_at").exists()
):
    RUNS.append(
        (
            "Opus 5.5 xhigh rerun",
            "Opus 5.5",
            Path(halx_env.get("EXP_OPUS")),
            ["tt", "hal"],
        )
    )


def load(exp, arm, model):
    status.EXP = exp
    s = status.arm_status(arm)
    A = exp / arm
    recs = []
    for line in (
        (A / "log.jsonl").read_text().splitlines() if (A / "log.jsonl").exists() else []
    ):
        try:
            recs.append(json.loads(line))
        except ValueError:
            pass
    final = None
    if (A / "final.json").exists():
        try:
            final = json.loads((A / "final.json").read_text())
        except ValueError:
            final = None
    sweep = None
    if (A / "sweep_race.json").exists():
        sw = json.loads((A / "sweep_race.json").read_text())
        sweep = {
            k: sw[k]
            for k in (
                "suite_avg_pct",
                "tests_faster",
                "tests_faster_2pct",
                "excluded_sfpu",
                "missing",
                "n_tests",
            )
        }
        sweep["ended_at"] = sw.get("ended_at")
        sweep["kind"] = sw.get("kind", "final")
        sweep["first"] = sw.get("first")
    pauses = (
        json.loads((A / "pauses.json").read_text())
        if (A / "pauses.json").exists()
        else []
    )
    return {
        "pauses": pauses,
        "sweep": sweep,
        "arm": arm,
        "model": model,
        "label": ("TT/TTI" if arm == "tt" else "HAL") + " · " + model,
        "chips": "0, 2" if arm == "tt" else "1, 3",
        "status": s,
        "records": recs,
        "final": final,
    }


n_perf = len(
    list((EXP / "tt/repo/tt_metal/tt-llk/tests/python_tests").glob("perf_*.py"))
)
data = {
    "generated": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
    "n_perf_tests": n_perf,
    "runs": [],
}
cmpf = OUT_DIR / "cmp_cycles.json"
data["cmp"] = json.loads(cmpf.read_text()) if cmpf.exists() else None
for name, model, exp, arms in RUNS:
    data["runs"].append({"name": name, "arms": [load(exp, a, model) for a in arms]})

tmpl = (HERE / "page_tmpl.html").read_text()
out = OUT_DIR / "page" / "index.html"
out.parent.mkdir(parents=True, exist_ok=True)
blob = json.dumps(data).replace("</", "<\\/")
out.write_text(tmpl.replace("/*DATA*/null", blob))
print(out)
