"""golden_handoff.py HOST OUT.pt [GOLDEN_DIR] (ssport, 12-02): send the golden trace's prompt (ids[:S]) to the remote prefill through
EngineClient (REG -> /v1/completions max_tokens 1 -> TAKE), save the blob, print its timing. compare_golden.py then checks it."""
import importlib.util
import json
import sys
import time

import torch

host, out = sys.argv[1], sys.argv[2]
gold = sys.argv[3] if len(sys.argv) > 3 else "/mnt/tt-data/sdawle/dsv41_golden/prefill_trace_n4096_1536_L40"
spec = importlib.util.spec_from_file_location("ec", "/mnt/tt-data/sdawle/ssport/engine_client.py")
ec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)
meta = json.load(open(f"{gold}/meta.json"))
S = int(meta["S"])
ids = [int(v) for v in open(meta["prompt_ids_file"]).read().replace("\n", ",").split(",") if v.strip()][:S]
c = ec.EngineClient(host)
c.ping()
t0 = time.time()
blob = c.prefill_rows(ids, 0, S)
print(
    f"[golden-handoff] {S} tokens -> rows [{blob['lo']}, {blob['hi']}) in {time.time() - t0:.2f} s; timing {blob['timing']}; meta {blob.get('meta')}"
)
print(f"[golden-handoff] checks {blob.get('checks')}")
torch.save(blob, out)
