"""Task 1981: print the read rows as a table. python3 tab1981.py <read.jsonl> [text]"""
import json, sys
rows = {}
for l in open(sys.argv[1]):
    r = json.loads(l); rows[r["label"]] = r
k = ["lufs", "peak_dbfs", "clipped", "over_0p9", "over_0p7", "crest_db", "above4k_db", "above8k_db", "above12k_db", "flat_03_8k", "flat_4_16k", "rolloff95_hz", "centroid_hz", "lr_corr", "side_mid_db", "mono_loss_db", "word_err", "word_prob", "min_word_prob", "seg_logprob"]
print("label|" + "|".join(k))
for r in rows.values():
    print(r["label"] + "|" + "|".join(str(r.get(x)) for x in k))
for r in rows.values():
    print(r["label"], "ltas", " ".join(f"{b}:{v}" for b, v in r["ltas_db"].items()))
for r in rows.values():
    if "side_mid_band_db" in r:
        print(r["label"], "side/mid", " ".join(f"{b}:{v}" for b, v in r["side_mid_band_db"].items()))
if len(sys.argv) > 2:
    for r in rows.values():
        print(r["label"], r["rate"], r["dur_s"], "|", (r.get("text") or "")[:170])
