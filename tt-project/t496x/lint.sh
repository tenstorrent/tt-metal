#!/bin/bash
# Pre-launch lint of a job command, run on the host that will run it. Exit 2 on an error.
# Usage: lint.sh [--device] [--workdir D] [--env F] [--timeout S] [--needs P,P] [--cold S] <task> <command...>
#   e.g. lint.sh --device --timeout 570 t252 bash /var/tmp/fasth3/t252/run252.sh
# Errors: a script in the command, or one a bash script calls, is missing; bash -n fails.
# Warning: a script name carries another task's number (#252 ran a copied driver that called
# run247.sh: every broker job exited 127 in 0 s).
# --device (a broker device job) also refuses:
#  (a) work that leaves the broker's process group: setsid in a job script (unless a
#      '# lint: allow-setsid <why>' comment documents it) and a plain timeout (no --foreground)
#      around python or pytest. The broker kills the job's group on timeout or reap; run376.sh's
#      setsid re-exec hung blx01 8 times (jobs 529-588);
#  (b) any /mnt/ path, and weight, model or cache paths on a network fs (job 086 hung in D state
#      reading /mnt/MLPerf weights after opening the mesh);
#  (c) large writes (caches, downloads, copies) without a df / check and a footprint check in the
#      scripts, and a box already over its cap now (blx01 /var/tmp/fasth3 reached 584 GB and filled /);
#  a --timeout over the 600 s reservation cap.
#  It warns when a pytest -k term matches more than one parametrize id of the selected tests
#  ('5s' also selects '15s').
# Preflight (optional): --needs paths must exist, be local and readable (an empty or missing cache
# path only marks the job cold); --cold S, the measured cold-JIT time, warns when a cold job's
# --timeout is below it, and when it cannot fit in 600 s at all.
set -u
DEVICE=0; WD=; ENVF=; TMO=; NEEDS=; COLD=
while [ $# -gt 0 ]; do case "$1" in
  --device) DEVICE=1; shift;;
  --workdir) WD=$2; shift 2;;
  --env) ENVF=$2; shift 2;;
  --timeout) TMO=$2; shift 2;;
  --needs) NEEDS=$2; shift 2;;
  --cold) COLD=$2; shift 2;;
  *) break;;
esac; done
task=$1; shift
[ -z "$WD" ] || cd "$WD" || { echo "lint: ERROR workdir $WD missing on $(hostname -s)" >&2; exit 2; }
n=$(echo "$task" | grep -oE '[0-9]+' | head -1)
err=0; seen=" "; closure=()
paths() {  # script paths (*.sh, *.py) named with an absolute, ~ or $HOME prefix; others cannot be resolved
  grep -v '^[[:space:]]*#' | grep -oE '(^|[^A-Za-z0-9_.-])(~|\$HOME|\$\{HOME\}|/)[A-Za-z0-9_./${}~-]*\.(sh|py)\b' \
    | sed -E 's#^[^~$/]##' | sed -e "s#^~#$HOME#" -e "s#^\\\$HOME#$HOME#" -e "s#^\\\${HOME}#$HOME#" | grep -v '\$' | sort -u
}
check() {  # $1 path, $2 where it was referenced
  case "$seen" in *" $1 "*) return;; esac; seen="$seen$1 "
  if [ ! -f "$1" ]; then echo "lint: ERROR $1 (from $2) does not exist on $(hostname -s)" >&2; err=1; return; fi
  closure+=("$1")
  b=$(basename "$1"); for m in $(echo "$b" | grep -oE '[0-9]+'); do
    [ -n "$n" ] && [ "$m" != "$n" ] && [ ${#m} -ge 2 ] && echo "lint: WARNING $1 (from $2) names $m, not task $task; copied from another task?" >&2
  done
  case "$1" in *.sh)
    bash -n "$1" 2> /tmp/lint.$$ || { echo "lint: ERROR bash -n $1: $(head -3 /tmp/lint.$$)" >&2; err=1; }
    rm -f /tmp/lint.$$
    for p in $(paths < "$1"); do check "$p" "$1"; done;;
  esac
}
for p in $(echo "$*" | paths); do check "$p" "command"; done
if [ $DEVICE = 1 ]; then
  JOB=; for a in "$@"; do case "$a" in *.sh) JOB=$(readlink -m "$a"); break;; esac; done
  [ -z "$JOB" ] || [ ! -f "$JOB" ] || check "$JOB" "command"
  JOB="$JOB" ENVF="$ENVF" TMO="$TMO" NEEDS="$NEEDS" COLD="$COLD" python3 - "${closure[@]}" <<'PY' || err=1
import os, re, subprocess, sys
out = []
def E(m): out.append("ERROR " + m)
def W(m): out.append("WARNING " + m)
CAP = 600
NETFS = {"nfs", "nfs4", "cifs", "smb3", "smbfs", "wekafs", "lustre", "ceph", "glusterfs", "9p", "beegfs",
         "gpfs", "afs", "panfs", "orangefs"}
WEIGHTY = re.compile(r"model|weight|ckpt|checkpoint|safetensors|huggingface|/hf(/|$)|lora|cache|gguf|\.(bin|pt|pth)$", re.I)
WRITES = re.compile(r"\b(TT_METAL_CACHE|TT_DIT_CACHE_DIR|HF_HOME|TORCH_HOME|XDG_CACHE_HOME)(=|:\s)|huggingface-cli download|"
                    r"\bhf download|snapshot_download|\brsync\b|\bcp\s+-\w*[rRa]|\btar\s+-?\w*x|\bdd\b|save_pretrained")
GUARD_TEST = re.compile(r"-le|-lt|-ge|-gt|\bexit\b|\breturn\b|NOT_READY|\|\|")
GUARD_SNIPPET = ("use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ \"$use\" -le 88 ] || exit 5; "
                 "gb=$(timeout 120 du -sxBG /var/tmp/fasth3 | cut -f1 | tr -dc 0-9); [ \"${gb:-0}\" -le 450 ] || exit 5")
closure = sys.argv[1:]
shs = [p for p in closure if p.endswith(".sh")]
envf = os.environ.get("ENVF") or ""
host = os.uname()[1].split(".")[0]
test_net = [p for p in os.environ.get("LINT_NETFS_PREFIXES", "").split(",") if p]

def code(path):
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError as e:
        E("cannot read %s: %s" % (path, e)); return []
    return [l for l in lines if not l.lstrip().startswith("#")]

def resolve(p):
    # Resolve symlinks one component at a time and stop at /mnt: a stat on a dead network mount blocks.
    parts, cur, hops = [c for c in p.split("/") if c], "", 0
    while parts:
        c = parts.pop(0)
        if c == ".": continue
        if c == "..": cur = os.path.dirname(cur); continue
        nxt = cur + "/" + c
        if nxt.startswith("/mnt/"): return nxt + ("/" + "/".join(parts) if parts else "")
        if os.path.islink(nxt) and hops < 40:
            hops += 1; t = os.readlink(nxt)
            parts = [x for x in t.split("/") if x] + parts
            cur = "" if t.startswith("/") else cur
            continue
        if not os.path.exists(nxt): return nxt + ("/" + "/".join(parts) if parts else "")
        cur = nxt
    return cur or "/"

def fstype(p):
    for t in test_net:
        if p == t or p.startswith(t.rstrip("/") + "/"): return "testnet"
    q = p
    while q != "/" and not os.path.exists(q): q = os.path.dirname(q)
    try:
        return subprocess.run(["timeout", "10", "findmnt", "-n", "-o", "FSTYPE", "-T", q], capture_output=True,
                              text=True).stdout.strip() or "?"
    except Exception:
        return "?"

def is_net(t): return t in NETFS or t == "testnet" or t.startswith("fuse.")

# Expand simple assignments in order (VAR=value, export A=x B=y, ${VAR:-default}); $(...) stays unexpanded.
ASSIGN = re.compile(r"(?:^|[\s;(])(?:export\s+|local\s+|readonly\s+|declare\s+(?:-\w+\s+)?)?([A-Za-z_]\w*)=(\"[^\"]*\"|'[^']*'|[^\s;)]*)")
def expand(s, env):
    for _ in range(6):
        s2 = re.sub(r"\$\{(\w+):?[-=]([^}]*)\}", lambda m: env.get(m.group(1)) or m.group(2), s)
        s2 = re.sub(r"\$\{(\w+)\}|\$(\w+)", lambda m: env.get(m.group(1) or m.group(2), m.group(0)), s2)
        if s2 == s: break
        s = s2
    return re.sub(r"(^|[\s='\":])~(?=/)", lambda m: m.group(1) + env.get("HOME", ""), s)

texts = {}
for p in shs:
    env = {"HOME": os.environ.get("HOME", "")}
    xs = []
    for l in code(p):
        for _ in range(2):  # twice, so `F=/x; M=$F/m` on one line expands
            x = expand(l, env)
            for m in ASSIGN.finditer(x):
                v = m.group(2).strip("\"'")
                if "$(" not in v and "`" not in v: env[m.group(1)] = v
        xs.append(x)
    texts[p] = xs
if envf:
    texts[envf] = code(envf)

# (a) stay in the broker's process group: the broker starts each job in its own session and kills that
# group on timeout or reap, so anything that moves to another group outlives the job and holds the device.
job = os.environ.get("JOB") or None
if job is None:
    E("device job command is not a bash script; put it in one (see README)")
ALLOW_SETSID = re.compile(r"#\s*lint:\s*allow-setsid\b\W*(\S.{9,})")
for p in shs:
    try:
        raw = open(p, errors="replace").read()
    except OSError:
        continue
    for l in code(p):
        if re.search(r"(^|[^\w.-])setsid\b", l) and not ALLOW_SETSID.search(raw):
            E("%s uses setsid: %s  (it leaves the broker's process group, so a timeout or reap does not reach "
              "the work; run376.sh's setsid re-exec hung blx01 8 times. Run the work directly in the job script, "
              "pytest under timeout --foreground -k 10 <s>. Only if setsid is needed, add a comment "
              "'# lint: allow-setsid <why it is safe>')" % (p, l.strip()[:120]))
            break
        if re.search(r"(^|[\s;&|(])timeout\s(?![^;&|]*--foreground)[^;&|]*\b(python3?|pytest|torchrun)\b", l):
            E("%s runs python under a plain timeout: %s  (timeout without --foreground calls setpgid, so its "
              "pytest escapes the broker's group kill; use timeout --foreground -k 10 <s>)" % (p, l.strip()[:120]))
            break

# pytest -k terms match substrings of test ids: '-k 5s' also selects the '15s' case
import ast
def consts(node, names, depth=0):
    """Values of a literal list, tuple, set or dict (keys), through module-level names and sorted();
    a pytest.param(..., id=X) element gives ('id', X)."""
    if node is None or depth > 4: return None
    if isinstance(node, ast.Name): return consts(names.get(node.id), names, depth + 1)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("sorted", "list", "tuple") \
            and node.args:
        v = consts(node.args[0], names, depth + 1)
        return sorted(v, key=str) if v is not None and node.func.id == "sorted" else v
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)): elts = node.elts
    elif isinstance(node, ast.Dict): elts = node.keys
    else: return None
    out = []
    for e in elts:
        if isinstance(e, ast.Constant): out.append(e.value)
        elif isinstance(e, ast.Tuple) and all(isinstance(x, ast.Constant) for x in e.elts):
            out.append("-".join(str(x.value) for x in e.elts))
        elif isinstance(e, ast.Call) and getattr(e.func, "attr", getattr(e.func, "id", "")) == "param":
            i = next((k.value for k in e.keywords if k.arg == "id"), None)
            out.append(("id", i.value) if isinstance(i, ast.Constant) else None)
        else: out.append(None)
    return out
def fstr(node, var, val):
    s = ""
    for v in node.values:
        if isinstance(v, ast.Constant): s += str(v.value)
        elif isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name) and v.value.id == var: s += str(val)
        else: return None
    return s
def ids_of(call, names):
    vals = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == "argvalues"), None)
    ids = next((k.value for k in call.keywords if k.arg == "ids"), None)
    if ids is not None:
        if isinstance(ids, ast.ListComp) and len(ids.generators) == 1 and isinstance(ids.elt, ast.JoinedStr) \
                and isinstance(ids.generators[0].target, ast.Name):
            it = consts(ids.generators[0].iter, names)
            out = [fstr(ids.elt, ids.generators[0].target.id, v) for v in (it or [])]
        else:
            out = [str(v) if isinstance(v, (str, int, float)) else None for v in (consts(ids, names) or [])]
    else:
        out = [v[1] if isinstance(v, tuple) else str(v) if isinstance(v, (str, int, float)) else None
               for v in (consts(vals, names) or [])]
    return [i for i in out if i]
def param_groups(path):  # {test function: [[ids of one parametrize], ...]}
    try:
        tree = ast.parse(open(path, errors="replace").read())
    except (OSError, SyntaxError, ValueError):
        return {}
    names = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            names[n.targets[0].id] = n.value
    groups = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"):
            gs = [ids_of(d, names) for d in n.decorator_list
                  if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "parametrize"]
            groups[n.name] = [g for g in gs if len(g) > 1]
    return groups
def kterms(expr):
    pos, neg, negate = [], [], False
    for t in re.findall(r"[()]|[^\s()]+", expr.lower()):
        if t == "not": negate = not negate
        elif t in ("and", "or", "(", ")"): negate = negate and t == "("
        else: (neg if negate else pos).append(t); negate = False
    return pos, neg
kwarned = set()
for p, xs in texts.items():
    joined = re.sub(r"\\\n\s*", " ", "\n".join(xs))
    bases = [os.getcwd()] + [m.group(1).strip("\"'") for m in re.finditer(r"(?:^|[\s;&(])cd\s+(\S+)", joined)]
    for l in joined.splitlines():
        pm = re.search(r"\bpytest\b", l)
        if not pm: continue
        l = l[pm.start():]  # timeout -k is not pytest's
        km = re.search(r"\s-k\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\"';]+))", l)
        if not km: continue
        expr = next(g for g in km.groups() if g is not None)
        if "$" in expr or "`" in expr: continue
        pos, neg = kterms(expr)
        for fm in re.finditer(r"(?<![\w./-])([\w./-]+\.py)(?:::(\w+))?", l):
            f = next((os.path.join(b, fm.group(1)) for b in bases if os.path.isfile(os.path.join(b, fm.group(1)))), None)
            if not f: continue
            funcs = {k: v for k, v in param_groups(f).items() if not fm.group(2) or k == fm.group(2)}
            funcs = {k: v for k, v in funcs.items() if any(t in k.lower() for t in pos)} or funcs
            for t in pos:
                for fn, gs in funcs.items():
                    if t in fn.lower(): continue
                    for g in gs:
                        hit = sorted({i for i in g if t in i.lower() and not any(n in i.lower() for n in neg)})
                        if len(hit) < 2: continue
                        mid = [i for i in hit if any(i.lower()[k - 1].isalnum()
                                                     for k in range(1, len(i)) if i.lower().startswith(t, k))]
                        if (t in [i.lower() for i in hit] or mid) and (t, tuple(hit)) not in kwarned:
                            kwarned.add((t, tuple(hit)))
                            W("%s: pytest -k \"%s\": '%s' matches ids %s of %s in %s; add 'and not %s' or use a "
                              "unique id" % (p, expr, t, ", ".join(hit), fn, f,
                                             (mid or [i for i in hit if i.lower() != t])[0]))

# (b) no /mnt, no weights or caches on a network fs
for p in closure:
    for l in code(p):
        if re.search(r"(^|[^\w.])/mnt/[\w.-]", l):
            E("%s reads /mnt: %s  (device jobs never read from /mnt or other network fs; copy weights to "
              "local /var/tmp/fasth3 and check them readable before submit)" % (p, l.strip()[:160]))
SKIP = ("/dev/", "/proc/", "/sys/", "/run/", "/usr/", "/bin/", "/lib", "/etc/", "/opt/")
cands = {os.getcwd()}
for p, xs in texts.items():
    for x in xs:
        for m in re.finditer(r"(?<![\w$/:.])(/[\w.+@%-][\w./+@%-]*)", x):
            q = m.group(1).rstrip(".")
            if not q.startswith(SKIP) and q != "/": cands.add(q)
flagged = set()
for q in sorted(cands):
    r = resolve(q)
    t = "mnt" if r.startswith("/mnt/") else fstype(r)
    if t == "mnt" or is_net(t):
        key = (r, t)
        if key in flagged: continue
        flagged.add(key)
        if t == "mnt" and not q.startswith("/mnt/"):
            E("%s resolves to %s (/mnt): copy it to local /var/tmp/fasth3 first" % (q, r))
        elif t != "mnt" and WEIGHTY.search(r):
            E("%s is on network fs %s (%s): weights, models and caches must be on local disk" % (q, t, r))
        elif t != "mnt":
            W("%s is on network fs %s; device jobs should read only local disk" % (q, t))

# (c) large writes need a df and a footprint guard; the box must be under its caps now
allsh = [(p, l) for p in shs + ([envf] if envf else []) for l in texts.get(p, [])]
w = next(((p, l) for p, l in allsh if WRITES.search(l)), None)
def guarded(tool):
    for p in shs:
        xs = texts.get(p, [])
        for i, l in enumerate(xs):
            if re.search(r"\b%s\b" % tool, l) and any(GUARD_TEST.search(y) for y in xs[i:i + 2]): return True
    return False
if w:
    miss = [d for d, tool in (("a df / check", "df"), ("a project footprint (du) check", "du")) if not guarded(tool)]
    if miss:
        E("%s writes large data (%s) without %s that stops the job. Add, before the writes (caps: blx01 / <=88%% "
          "and /var/tmp/fasth3 <=450G; /home needs >=150G free for new caches): %s"
          % (w[0], w[1].strip()[:100], " or ".join(miss), GUARD_SNIPPET))
root_max = int(os.environ.get("LINT_ROOT_MAX") or (88 if host == "g15blx01" else 85))
st = os.statvfs("/")
used = 100 - 100 * st.f_bavail // max(st.f_blocks, 1)
if used > root_max:
    E("/ on %s is %d%% used (cap %d%%): free space before any device job" % (host, used, root_max))
foot = os.environ.get("LINT_FOOT") or ("/var/tmp/fasth3:450" if host == "g15blx01" else "")
if foot:
    fp, cap = foot.rsplit(":", 1)
    try:
        r = subprocess.run(["timeout", "120", "du", "-sxBG", fp], capture_output=True, text=True)
        gb = int(re.match(r"(\d+)", r.stdout).group(1)) if r.returncode == 0 else None
    except Exception:
        gb = None
    if gb is None: W("could not size %s within 120 s; check its footprint by hand" % fp)
    elif gb > int(cap): E("%s on %s is %d GB, over its %s GB cap: delete our outputs and caches first" % (fp, host, gb, cap))
if w:
    for v in ("TT_METAL_CACHE", "TT_DIT_CACHE_DIR", "HF_HOME"):
        for p, l in allsh:
            m = re.search(r"\b%s(?:=|:\s+)(\S+)" % v, l)
            if m and m.group(1).strip("\"'").startswith("/home/"):
                s = os.statvfs("/home")
                free = s.f_bavail * s.f_frsize // 2**30
                if free < 150: E("%s writes %s under /home with %d GB free (needs >=150 GB)" % (p, v, free))
                break

# --timeout cap and the optional preflight
tmo = os.environ.get("TMO") or ""
if tmo and int(tmo) > CAP:
    E("--timeout %s is over the %d s reservation cap: split the job, never raise it" % (tmo, CAP))
needs = [p for p in (os.environ.get("NEEDS") or "").split(",") if p]
caches = []
for p, xs in texts.items():
    for x in xs:
        for m in re.finditer(r"\b(TT_METAL_CACHE|TT_DIT_CACHE_DIR)(?:=|:\s+)([^\s;]+)", x):
            v = m.group(2).strip("\"'")
            if v.startswith("/") and "$" not in v: caches.append(v)
cold = []
for q in needs + caches:
    iscache = q in caches or "cache" in q.lower()
    r = resolve(q)
    t = "mnt" if r.startswith("/mnt/") else fstype(r)
    if t == "mnt" or is_net(t):
        E("needed path %s is on %s: stage it on local disk" % (q, t)); continue
    if not os.path.exists(r):
        if iscache: cold.append(q)
        else: E("needed path %s does not exist on %s" % (q, host))
        continue
    if os.path.isdir(r):
        try: empty = not os.listdir(r)
        except OSError as e: E("cannot list %s: %s" % (q, e)); continue
        if empty:
            if iscache: cold.append(q)
            else: E("needed dir %s is empty" % q)
            continue
        files = []
        for d, _, fs in os.walk(r):
            files += [os.path.join(d, f) for f in fs]
            if len(files) >= 3: break
        files = files[:3]
    else:
        files = [r]
    if not iscache:
        for f in files:
            rc = subprocess.run(["timeout", "30", "head", "-c", "1048576", f], stdout=subprocess.DEVNULL).returncode
            if rc: E("needed file %s is not readable within 30 s (rc %d)" % (f, rc))
coldt = os.environ.get("COLD") or ""
if cold:
    msg = "cold JIT/weight cache: %s missing or empty" % ", ".join(sorted(set(cold)))
    if coldt:
        c = int(coldt)
        if c > CAP:
            W("%s; the measured cold time %d s is over the %d s cap: run cache-fill jobs (repeat until warm) "
              "before the timed job, never raise --timeout" % (msg, c, CAP))
        elif tmo and int(tmo) < c:
            W("%s; --timeout %s is below the measured cold time %d s, so this job will time out cold: "
              "use --timeout %d or run a cache-fill job first" % (msg, tmo, c, min(CAP, c * 3 // 2)))
    else:
        W("%s; give --cold <measured cold s> to check the timeout" % msg)

for m in out: print("lint: " + m, file=sys.stderr)
sys.exit(1 if any(m.startswith("ERROR") for m in out) else 0)
PY
fi
[ $err = 0 ] || { echo "lint: refused; fix the problems above before launching" >&2; exit 2; }
