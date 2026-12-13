#!/usr/bin/env python3
"""Task 1749: one line per clip from results.jsonl files of tasks 1735, 1744, 1707, 1709 (logs only, no device).
usage: rows1749.py <results.jsonl>..."""
import json, sys

def T(r, k):
    t = (r.get("timers") or {}).get(k)
    return t["s"] if t else None

for f in sys.argv[1:]:
    try:
        rows = [json.loads(l) for l in open(f) if l.strip()]
    except OSError as e:
        print("MISSING", f, e); continue
    ml = next((r for r in rows if r.get("event") == "model_load"), {})
    print("== %s job=%s tree=%s evictable=%s" % (f, ml.get("job"), str(ml.get("tree"))[:12], ml.get("audio_encoder_evictable")))
    for r in rows:
        if r.get("event") is not None or "total_s" not in r:
            continue
        s = r.get("sections") or {}
        st = r.get("steps_s") or []
        den = s.get("denoising")
        print("  %-10s warm=%d new=%-5s keep=%-5s kept=%-5s tot=%7.3f enc=%.3f vaeenc=%.3f den=%.3f aud=%.3f vae=%.3f untr=%.3f | aeload=%s miss=%s steps=%s load1=%.1f seq=%s refs=%s" % (
            r.get("name"), bool(r.get("warm_up")), r.get("voice_new"), r.get("keep_audio_encoder"), r.get("audio_encoder_kept"),
            r["total_s"], s.get("encoder", 0), s.get("vae_encode", 0), den or 0, s.get("audio", 0), s.get("vae", 0), r.get("untracked_s") or 0,
            T(r, "_load_resident:MiniMaxH3AudioEncoder"),
            (r.get("program_cache_misses") or "").replace("'", "").replace(" ", ""),
            "/".join("%.2f" % x for x in st), r.get("load1_start") or -1,
            (r.get("seq_len") or {}).get("padded"),
            "+".join((x.get("kind", "?")[0] + ("a" if x.get("has_audio") else "")) for x in (r.get("references") or []))))
