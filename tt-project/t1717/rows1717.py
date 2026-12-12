"""Task 1717: the rows of one job's out folder (results.jsonl of each arm) as a table, to rows.md in that folder."""
import json
import sys
from pathlib import Path

O = Path(sys.argv[1])
KEYS = (
    "_denoise",
    "_device_metadata",
    "tx.prepare_static_sources",
    "_row_indices",
    "_assembly_indices",
    "_output_indices",
    "_adaln_segment",
    "_capture_denoise",
    "_capture_traces",
    "_release_denoise_traces",
    "release_traces",
    "tx.release_traces",
    "_run_forced",
    "_before_denoise",
    "tx.prepare_modulation",
    "tx.forward",
    "_prepare_transformer",
    "_prepare_audio_encoder",
    "prepare_references",
    "_encode_request_prompt",
    "_decode_video",
    "_decode_audio",
)
out = []
for arm in sorted(p for p in O.iterdir() if (p / "results.jsonl").exists()):
    out.append(f"## arm {arm.name}")
    for line in (arm / "results.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "name" not in r or "steps_s" not in r:
            out.append(f"- event {str(r)[:300]}")
            continue
        seq = r.get("seq_len") or {}
        t = r.get("timers") or {}
        fw = r.get("forward_calls") or []
        steps = r.get("steps_s") or []
        out.append(
            f"- {r['name']}{' (warm-up)' if r.get('warm_up') else ''}: ref {r.get('ref_audio_s')} s, rows "
            f"{seq.get('logical')} -> {seq.get('padded')}, ref audio rows {r.get('ref_audio_rows')}, total {r.get('total_s')} s, "
            f"steps {steps}, tail {r.get('denoise_tail_s')}, load1 {r.get('load1_start')}/{r.get('load1_end')}"
        )
        out.append(
            f"  - forwards (host s, traced): {fw}; programs {r.get('prog_cache_before')} -> {r.get('prog_cache_after')}, "
            f"misses {r.get('program_cache_misses')}"
        )
        out.append("  - sections: " + json.dumps(r.get("sections")))
        out.append(
            "  - timers s/own/n: "
            + "; ".join(f"{k} {t[k]['s']:.3f}/{t[k]['own']:.3f}/{t[k]['n']}" for k in KEYS if k in t)
        )
        out.append(
            f"  - noise {str((r.get('noise_sha256') or {}).get('video'))[:12]}, frames {str(r.get('frames_sha256'))[:12]}, "
            f"audio {str(r.get('audio_sha256'))[:12]}, latent {str(r.get('latent_sha256'))[:12]}"
        )
text = "\n".join(out) + "\n"
(O / "rows.md").write_text(text)
print(text)
