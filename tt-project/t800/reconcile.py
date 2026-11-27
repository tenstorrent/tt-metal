"""t800: print each batch row with its parts: whole clip = text encode + denoise + tail; denoise = preamble +
first step + steady steps x ms/step + residue."""
import json, statistics, sys

try:
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
except OSError as e:
    sys.exit(f"no rows: {e}")
by = {}
for r in rows:
    g = lambda k: float(r.get(k) or 0)
    parts = g("encode_s") + g("denoise_s") + g("tail_s")
    den = g("preamble_s") + g("first_step_s") + g("steady_steps") * g("ms_per_step") / 1000
    print(
        f"{r.get('arm')} seed {r.get('seed')} rep {r.get('rep')} job {r.get('job')} {r.get('node')}: whole clip "
        f"{g('wall_s'):.3f} s = encode {g('encode_s'):.3f} + denoise {g('denoise_s'):.3f} + tail {g('tail_s'):.3f} "
        f"(rest {g('wall_s') - parts:+.3f}); denoise = preamble {g('preamble_s'):.1f} + first step "
        f"{g('first_step_s'):.1f} + {g('steady_steps'):.0f} x {g('ms_per_step'):.0f} ms = {den:.2f} s, residue "
        f"{g('denoise_s') - den:+.2f}; VAE {r.get('vae_s')} s; misses {r.get('cache_misses')}"
    )
    by.setdefault((r.get("arm"), r.get("node")), []).append(r)
for (arm, node), rs in by.items():
    ms = [float(x["ms_per_step"]) for x in rs if x.get("ms_per_step")]
    print(f"median {arm} on {node}: {statistics.median(ms) if ms else 0:.0f} ms/step, whole clip "
          f"{statistics.median([float(x['wall_s']) for x in rs]):.2f} s over {len(rs)} cells")
