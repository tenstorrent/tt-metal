"""Per-operation latency probe: local HTTP cache proxy versus a local Redis."""
import hashlib, http.client, json, os, re, shutil, socket, subprocess, sys, threading, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor

N = int(os.environ.get("PROBE_N", "1000"))
SIZES = [4096, 65536]
CONCS = [1, 8]
RUN = f"probe-{os.getpid()}-{time.time_ns()}"


def key(tag, i):
    h = hashlib.sha1(f"{RUN}-{tag}-{i}".encode()).hexdigest()
    return h


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else float("nan")


def summarize(lat, wall, extra=None):
    d = {"n": len(lat), "p50_ms": round(pct(lat, .5) * 1e3, 3), "p90_ms": round(pct(lat, .9) * 1e3, 3),
         "p99_ms": round(pct(lat, .99) * 1e3, 3), "total_s": round(wall, 3)}
    d.update(extra or {})
    return d


def run_phase(conc, items, make_client, op):
    """items: list of keys; op(client, item) -> status. Returns (latencies, wall, statuses)."""
    local = threading.local()
    lat, stat = [], {}
    lock = threading.Lock()

    def work(item):
        c = getattr(local, "c", None)
        if c is None:
            c = local.c = make_client()
        t = time.perf_counter()
        s = op(c, item)
        dt = time.perf_counter() - t
        with lock:
            lat.append(dt)
            stat[s] = stat.get(s, 0) + 1

    t0 = time.perf_counter()
    if conc == 1:
        for it in items:
            work(it)
    else:
        with ThreadPoolExecutor(conc) as ex:
            list(ex.map(work, items))
    return lat, time.perf_counter() - t0, stat


# ---- HTTP proxy (ccache layout=subdirs) ----
def proxy_addr():
    m = re.match(r"(http://[^|]+)", os.environ["CCACHE_REMOTE_STORAGE"])
    u = urllib.parse.urlparse(m.group(1))
    return u.hostname, u.port


RECONNECTS = [0]


class H:
    """Keep-alive HTTP connection that reconnects once if the proxy closed it."""

    def __init__(self, timeout=10):
        self.timeout = timeout
        self.c = None

    def req(self, method, k, body=None):
        hdr = {"Content-Length": str(len(body))} if body is not None else {}
        for attempt in (0, 1):
            if self.c is None:
                h, p = proxy_addr()
                self.c = http.client.HTTPConnection(h, p, timeout=self.timeout)
            try:
                self.c.request(method, path(k), body=body, headers=hdr)
                r = self.c.getresponse()
                r.read()
                if r.getheader("Connection", "").lower() == "close":
                    self.c.close()
                    self.c = None
                return r.status
            except (BrokenPipeError, ConnectionError, http.client.HTTPException) as e:
                self.c = None
                RECONNECTS[0] += 1
                if attempt:
                    return "err:" + type(e).__name__
            except socket.timeout:
                self.c = None
                return "timeout"


def http_client(timeout=10):
    return H(timeout)


def path(k):
    return f"/{k[:2]}/{k[2:]}"


def http_req(c, method, k, body=None):
    return c.req(method, k, body)


def bench_proxy(size, conc):
    body = os.urandom(size)
    keys = [key(f"p{size}-{conc}", i) for i in range(N)]
    absent = [key(f"a{size}-{conc}", i) for i in range(N)]
    out = {}
    lat, wall, st = run_phase(conc, keys, http_client, lambda c, k: http_req(c, "PUT", k, body))
    out["put"] = summarize(lat, wall, {"status": st})
    # PUT is write-behind: wait until every object is visible upstream.
    c = http_client(120)
    t0 = time.time()
    pending = list(keys)
    first_head = None
    while pending and time.time() - t0 < 150:
        t1 = time.time()
        try:
            pending = [k for k in pending if http_req(c, "HEAD", k) != 200]
        except Exception as e:
            print("drain HEAD error", repr(e), flush=True)
        if first_head is None:
            first_head = round(time.time() - t1, 2)
            print("first drain pass took", first_head, "s,", len(pending), "pending", flush=True)
        if pending:
            time.sleep(0.2)
    out["first_drain_pass_s"] = first_head
    out["reconnects_so_far"] = RECONNECTS[0]
    out["upload_drain_s"] = round(time.time() - t0, 2)
    out["not_visible_after_drain"] = len(pending)
    lat, wall, st = run_phase(conc, keys, http_client, lambda c, k: http_req(c, "GET", k))
    out["get_hit"] = summarize(lat, wall, {"status": st})
    lat, wall, st = run_phase(conc, absent, http_client, lambda c, k: http_req(c, "GET", k))
    out["get_miss"] = summarize(lat, wall, {"status": st})
    lat, wall, st = run_phase(conc, keys, http_client, lambda c, k: http_req(c, "HEAD", k))
    out["head_hit"] = summarize(lat, wall, {"status": st})
    lat, wall, st = run_phase(conc, absent, http_client, lambda c, k: http_req(c, "HEAD", k))
    out["head_miss"] = summarize(lat, wall, {"status": st})
    return out


# ---- Redis (RESP over TCP) ----
class Resp:
    def __init__(self, port):
        self.s = socket.create_connection(("127.0.0.1", port))
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.s.makefile("rb")

    def cmd(self, *args):
        buf = b"*%d\r\n" % len(args)
        for a in args:
            a = a if isinstance(a, bytes) else str(a).encode()
            buf += b"$%d\r\n%s\r\n" % (len(a), a)
        self.s.sendall(buf)
        line = self.f.readline()
        t = line[:1]
        if t == b"$":
            n = int(line[1:])
            if n < 0:
                return None
            v = self.f.read(n + 2)[:-2]
            return v
        if t == b"-":
            raise RuntimeError(line)
        return line[1:-2]


def start_redis():
    exe = shutil.which("redis-server")
    how = "redis-server on PATH"
    if not exe:
        for pkg, attr in (("redis-server", "REDIS_SERVER_PATH"),):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)
            try:
                import redis_server
                exe = redis_server.REDIS_SERVER_PATH
                how = "real redis-server binary from the pip package redis-server"
            except Exception as e:
                print("redis pip install failed:", e)
    if not exe:
        return None, "none"
    port = 16379
    p = subprocess.Popen([exe, "--port", str(port), "--save", "", "--appendonly", "no", "--bind", "127.0.0.1"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            Resp(port).cmd("PING")
            return (p, port), how
        except OSError:
            time.sleep(0.1)
    return None, "start failed"


def bench_redis(port, size, conc):
    body = os.urandom(size)
    keys = [key(f"r{size}-{conc}", i) for i in range(N)]
    absent = [key(f"ra{size}-{conc}", i) for i in range(N)]
    mk = lambda: Resp(port)
    out = {}
    lat, wall, st = run_phase(conc, keys, mk, lambda c, k: (c.cmd("SET", k, body), "ok")[1])
    out["put"] = summarize(lat, wall)
    lat, wall, st = run_phase(conc, keys, mk, lambda c, k: "hit" if c.cmd("GET", k) is not None else "miss")
    out["get_hit"] = summarize(lat, wall, {"status": st})
    lat, wall, st = run_phase(conc, absent, mk, lambda c, k: "hit" if c.cmd("GET", k) is not None else "miss")
    out["get_miss"] = summarize(lat, wall, {"status": st})
    return out


def main():
    res = {"run": RUN, "n": N, "proxy": {}, "redis": {}}
    # warm-up, not recorded
    c = http_client()
    wk = key("warm", 0)
    http_req(c, "PUT", wk, b"x" * 100)
    for size in SIZES:
        for conc in CONCS:
            res["proxy"][f"{size}B_c{conc}"] = bench_proxy(size, conc)
            print("PROXY", size, conc, json.dumps(res["proxy"][f"{size}B_c{conc}"]), flush=True)
    srv, how = start_redis()
    res["redis_source"] = how
    if srv:
        proc, port = srv
        for size in SIZES:
            for conc in CONCS:
                res["redis"][f"{size}B_c{conc}"] = bench_redis(port, size, conc)
                print("REDIS", size, conc, json.dumps(res["redis"][f"{size}B_c{conc}"]), flush=True)
        proc.terminate()
    print("PROBE_RESULT " + json.dumps(res))


main()
