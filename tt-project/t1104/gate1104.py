"""t1104: does the port job's record allow the default-path job on the landing head without a code change? Exit 0: yes."""
import json
import sys

rows = [json.loads(x) for x in open("/home/smarton/fasth3/data/t1104/port/results.jsonl") if x.strip()]
probe = {(r["probe"], r.get("case")): r for r in rows if "probe" in r}
clip = {r["name"]: r for r in rows if "name" in r}
why = []
for case in ("c4-s42", "ca-s6"):
    r = probe.get(("whole net, before any request", case), {})
    if not (r.get("ok") and r.get("resize") == "device" and r["host_unchunked"]["pcc"] >= 0.99):
        why.append(f"whole net {case}: {json.dumps(r)[:300]}")
r = probe.get(("whole net, after the requests", "c4-s42"), {})
if not (r.get("ok") and r.get("vs_before_any_request_max_abs", 1) < 1e-3):
    why.append(f"after the requests: {json.dumps(r)[:300]}")
for name in ("2pl-fl-c4-s42", "2pl-fl-ca-s6"):
    if not clip.get(name, {}).get("kept"):
        why.append(f"no clip {name}")
for name in ("d4-fl-c4-s42", "2p-fl-ca-s6"):
    if not clip.get(name, {}).get("bytes_as_task_1102"):
        why.append(f"{name}: bytes not task 1102's ({clip.get(name, {}).get('crc32')})")
print("GATE " + ("pass" if not why else "fail: " + " | ".join(why)))
sys.exit(1 if why else 0)
