# prints uptime, memory, and per-core (both threads) busy share over 4 s; CPU read only
uptime; free -g | sed -n 2p
python3 - <<'PY'
import time, glob, re
def snap():
    d = {}
    for l in open('/proc/stat'):
        m = re.match(r'cpu(\d+) (.*)', l)
        if m:
            v = list(map(int, m.group(2).split()))
            d[int(m.group(1))] = (sum(v), v[3] + v[4])
    return d
a = snap(); time.sleep(4); b = snap()
busy = {c: 1 - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0]) for c in a}
cores = {}
for c in busy:
    try:
        sib = open(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read().strip()
    except OSError:
        sib = str(c)
    cores.setdefault(sib, []).append(busy[c])
free = [s for s, v in cores.items() if max(v) < 0.10]
half = [s for s, v in cores.items() if min(v) < 0.10 <= max(v)]
print(f"cpus {len(busy)} cores {len(cores)}; cores with both threads under 10% busy: {len(free)}: {' '.join(sorted(free, key=lambda s: int(re.split('[,-]', s)[0])))}")
print(f"cores with one thread busy: {len(half)}; mean busy {sum(busy.values())/len(busy):.2f}")
PY
ps -eo pid,user:12,ni,pcpu,psr,etimes,comm --sort=-pcpu | head -14
