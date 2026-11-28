"""t958: print the e2e's clips from results.jsonl (one line a clip, then its kept log lines)."""
import json
import sys

for line in open(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t958/out/e2e/results.jsonl"):
    r = json.loads(line)
    s = r["sections_s"]
    print(f"{r['block']:14} {r['kind']:5} job {r['job']} wall {r['wall_s']:.2f} denoise {s.get('denoising', 0):.2f} "
          f"forwards {sum(r['step_s']):.2f} steps {r['step_s']} load1 {r['load1']}")
    print("   sections:", {k: round(v, 2) for k, v in s.items()})
    for m in r["log"]:
        print("   ", m[:230])
