# Prints one JSON snapshot of the SDPA watcher (~/.sdpa-watch) and autofix (~/.sdpa-fix)
# for the sdpa-watch Herdr panel. Read-only. Runs on the watcher's machine via exec.
import json, os, re, subprocess, sys, time

H = os.path.expanduser("~")
W, F = os.path.join(H, ".sdpa-watch"), os.path.join(H, ".sdpa-fix")


def load(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def tail(path, n):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 64 * 1024))
            lines = f.read().decode("utf-8", "replace").splitlines()
        return [l for l in lines if l.strip()][-n:]
    except Exception:
        return []


def status_of(summary):
    first = (summary or "").splitlines()[0] if summary else ""
    for mark, name in (("❌", "fail"), ("🟡", "error"), ("⚠️", "warn"), ("🚫", "skip"), ("✅", "ok")):
        if mark in first:
            m = re.search(re.escape(mark) + r"\s*([^_—]+?)\s*(?:_|—|$)", first)
            return name, (m.group(1).strip() if m else "")
    return "unknown", ""


# ---- digest card parsing (mirrors the Slack block watch.sh posts) ----
GH = "https://github.com/tenstorrent/tt-metal"
STOP = {"test", "tests", "infra", "kimi", "with", "from", "that", "this", "failed", "failure", "error",
        "sdpa", "device", "model", "owner", "runner", "none", "than", "band", "into", "only", "never"}


def toks(s):
    return set(re.findall(r"[a-z0-9_]{4,}", (s or "").lower())) - STOP


def note_of(v):
    """The autofix note watch.sh appends to a failing test's bullet (None: no note)."""
    st, pr, fpr = v.get("state"), v.get("pr") or {}, v.get("fix_pr") or {}
    m = re.search(r"#(\d{4,6})", v.get("reason") or "")
    fix_url = f"{GH}/pull/{m.group(1)}" if m else (f"{GH}/commit/{v['fix_sha']}" if v.get("fix_sha") else None)
    who = f" by @{v['fix_author']}" if v.get("fix_author") else ""
    n = lambda kind, text, url=None: {"kind": kind, "text": text, "url": url}
    if st == "pr_open": return n("pr", f"Autofix draft #{pr.get('number')}: needs your review (targeted CI running)", pr.get("url"))
    if st == "ci_passed": return n("pr", f"Autofix draft #{pr.get('number')}: CI ✅, needs your review", pr.get("url"))
    if st == "ci_failed": return n("bad", f"Autofix draft #{pr.get('number')}: CI ❌, needs a look", pr.get("url"))
    if st == "ready_to_merge": return n("ok", f"Autofix #{pr.get('number')} ready to merge", pr.get("url"))
    if st == "merged": return n("ok", f"Autofix #{pr.get('number')} merged, not in this run yet", pr.get("url"))
    if st == "fixed_upstream": return n("ok", f"Already fixed on main{(' by #' + m.group(1)) if m else ''}{who}, not in this run yet", fix_url)
    if st == "fix_pending": return n("pr", f"Fix in progress{who}: PR #{fpr.get('number')}", fpr.get("url"))
    if st == "proposed_dryrun": return n("pr", "Autofix proposal: " + re.sub(r"^\[autofix[^\]]*\] *", "", v.get("verdict_title") or "see proposals/"))
    if st == "awaiting_decision": return n("ask", "Autofix needs your decision (buttons in the Slack thread)")
    if st == "decided": return n("pr", "Decision taken, autofix draft on its way")
    if st == "no_fix": return n("dim", "No safe autofix")
    return None


def parse_card(summary, reported, url, wf, sigs):
    lines = (summary or "").splitlines()[1:]
    card = {"tests": [], "notes": [], "likely": "", "pending": None, "extras": [], "links": []}
    last, prev = None, ""
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("•"):
            body = s.lstrip("•").strip()
            m = re.match(r"`([^`]*)`\s*((?:\[[^\]]+\]\s*)*)\s*(?:—|–|-)?\s*(.*)$", body)
            label, skus, text = (m.group(1), re.findall(r"\[([^\]]+)\]", m.group(2)), m.group(3)) if m else (body, [], "")
            tags, name = [], label
            mm = re.match(r"^([A-Za-z0-9_ .]+?):(.+)$", label)
            if mm and len(mm.group(1)) <= 24:
                tags, name = mm.group(1).split(), mm.group(2).strip()
            last = {"label": label, "name": name, "tags": tags, "skus": skus, "text": text, "notes": [], "line": s}
            card["tests"].append(last)
        elif s.startswith("Likely cause:"):
            card["likely"] = s[len("Likely cause:"):].strip(); last = None
        elif s.startswith("_Note") or (s.startswith("_") and s.endswith("_")):
            card["notes"].append(s.strip("_").removeprefix("Note:").strip()); last = None
        elif s.startswith("↳ still pending"):
            m = re.search(r"run #(\d+)", s)
            card["pending"] = {"run": int(m.group(1)) if m else None, "jobs": re.findall(r"`([^`]+)`", s)}; last = None
        elif s.startswith("↳"):
            card["extras"].append(s.lstrip("↳ ").strip()); last = None
        elif re.match(r"https?://", s):
            m = re.search(r"_run #(\d+)_", prev)
            n = m.group(1) if (m and card["links"]) else (str(reported) if not card["links"] and reported else None)
            m2 = re.search(r"/runs/(\d+)", s)
            card["links"].append({"label": f"Run #{n}" if n else f"Run {m2.group(1) if m2 else ''}", "url": s.split()[0]})
            last = None
        elif last is not None:
            last["text"] += " " + s
        else:
            card["notes"].append(s)
        prev = s
    # Autofix notes, matched to bullets as watch.sh's autofix_annotate does.
    for v in sigs.values():
        if v.get("workflow") != wf:
            continue
        note = note_of(v)
        test = v.get("test") or ""
        f = test.split("::")[-1].split("[")[0]
        if not note or len(f) <= 3:
            continue
        exact = [t for t in card["tests"] if t["label"] and f in t["label"]]
        if not exact and reported and str((v.get("last_seen") or {}).get("number")) == str(reported) and card["tests"]:
            tk = toks(f"{test} {v.get('job')} {v.get('summary') or ''} {v.get('error_key') or ''}")
            best = max(card["tests"], key=lambda t: len(toks(t["line"]) & tk))
            if len(toks(best["line"]) & tk) >= 3:
                exact = [best]
            else:
                card["extras"].append(f"`{test.split('::')[-1]}`: {note['text']}")
        for t in exact:
            if note not in t["notes"]:
                t["notes"].append(note)
    for t in card["tests"]:
        t.pop("line", None)
    return card


# ---- latest result of every in-scope job (across the last runs) ----
CACHE = os.path.join(H, ".cache", "sdpa-panel")
RUNS_BACK, TTL = 8, 180
DEADLINE = [None]  # set by the jobs mode: Herdr's exec allows 30 s per call


class OutOfTime(Exception):
    pass
GHENV = dict(os.environ, PATH=os.path.join(H, ".local/bin") + ":" + os.environ.get("PATH", ""))


def gh_lines(path, jq, paginate=True):
    err = ""
    for attempt in range(3):  # GitHub's API 502s / stalls now and then
        left = 60 if DEADLINE[0] is None else DEADLINE[0] - time.time()
        if left < 3:
            raise OutOfTime()
        try:
            r = subprocess.run(["gh", "api", *(["--paginate"] if paginate else []), path, "--jq", jq], capture_output=True, text=True, timeout=min(60, left), env=GHENV)
        except subprocess.TimeoutExpired:
            if DEADLINE[0] is not None and time.time() >= DEADLINE[0] - 1:
                raise OutOfTime()
            err = "GitHub API timed out"; continue
        if r.returncode == 0:
            return [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
        err = (r.stderr or r.stdout).strip()[:200]
    raise RuntimeError(err)


def cached(name, ttl, fn):
    path = os.path.join(CACHE, name)
    try:
        if ttl is None or time.time() - os.path.getmtime(path) < ttl:
            with open(path) as f:
                return json.load(f)
    except Exception:
        pass
    val = fn()
    os.makedirs(CACHE, exist_ok=True)
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(val, f)
    os.replace(tmp, path)
    return val


def config_entries():
    """[(wf, name, job_pattern)] and {wf: event} from config.sh, as watch.sh reads them."""
    entries, events = [], {}
    try:
        text = open(os.path.join(W, "config.sh")).read()
    except Exception:
        return entries, events
    for m in re.finditer(r'^\s*"([^"\n]+\.ya?ml\|[^"\n]*)"\s*$', text, re.M):
        parts = m.group(1).split("|", 3)
        entries.append((parts[0], parts[1], parts[3] if len(parts) > 3 else ""))
    block = re.search(r"PIPELINE_EVENT=\((.*?)\n\)", text, re.S)
    for m in re.finditer(r'^\s*\["([^"]+)"\]="([^"]+)"', block.group(1) if block else "", re.M):
        events[m.group(1)] = m.group(2)
    return entries, events


def latest_jobs(wf, pattern, event):
    since = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 10 * 86400))
    q = f"repos/tenstorrent/tt-metal/actions/workflows/{wf}/runs?branch=main&created=>{since}&per_page={RUNS_BACK}" + (f"&event={event}" if event else "")
    runs = cached(f"runs-{wf}.json", TTL, lambda: gh_lines(q, ".workflow_runs[] | {id, run_number, status, conclusion, event, created_at, html_url}", paginate=False)[:RUNS_BACK])
    runs.sort(key=lambda r: r["created_at"], reverse=True)
    try:
        rx = re.compile(pattern, re.I) if pattern else None
    except re.error:
        rx = None
    jq = ".jobs[] | {name, status, conclusion, html_url, completed_at}"
    result, running = {}, {}
    for r in runs:
        done = r["status"] == "completed"
        jobs = cached(f"jobs-{r['id']}.json", None if done else TTL, lambda r=r, done=done: run_jobs(r["id"], done, jq))
        for j in jobs:
            n = j["name"]
            if rx and not rx.search(n):
                continue
            if j["status"] != "completed":
                if n not in result and n not in running:
                    running[n] = r["run_number"]
                continue
            if j["conclusion"] in ("skipped", None) or n in result:
                continue
            result[n] = {"name": n, "c": j["conclusion"], "run": r["run_number"], "url": j["html_url"], "at": j["completed_at"],
                         "running": running.get(n)}
    for n, rn in running.items():
        if n not in result:
            result[n] = {"name": n, "c": None, "run": None, "url": None, "at": None, "running": rn}
    newest = runs[0] if runs else {}
    return {"jobs": sorted(result.values(), key=lambda j: j["name"]), "newest": newest.get("run_number"),
            "newest_status": newest.get("status"), "run_ids": [r["id"] for r in runs]}


def run_jobs(run_id, done, jq, per=30):
    """All jobs of a run, a page per call; a finished run's pages are kept, so a big run
    (Sanity Debug: ~100 jobs, slow API) completes over several time-boxed calls."""
    out, page = [], 1
    while True:
        url = f"repos/tenstorrent/tt-metal/actions/runs/{run_id}/jobs?per_page={per}&page={page}"
        got = cached(f"jobs-{run_id}-p{page}.json", None if done else TTL, lambda url=url: gh_lines(url, jq, paginate=False))
        out += got
        if len(got) < per:
            break
        page += 1
    if done:  # the whole list is cached now (jobs-<id>.json); its pages are no longer needed
        for n in range(1, page + 1):
            try:
                os.remove(os.path.join(CACHE, f"jobs-{run_id}-p{n}.json"))
            except OSError:
                pass
    return out


def parse_why(text):
    """Why a job failed, from its log: the pytest FAILED lines (test + reason), else the first
    'E ' error line, else a timeout, else the last ##[error] line."""
    lines = [re.sub(r"^\d{4}-\d\d-\d\dT[\d:.]+Z ?", "", l) for l in text.splitlines()]
    fails, seen = [], set()
    for l in lines:
        m = re.search(r"\bFAILED\s+(\S+::\S+?)(?:\s+-\s+(.*))?\s*$", l)
        if m:
            name = m.group(1).split("::")[-1]
            if name not in seen:
                seen.add(name)
                fails.append({"test": name, "reason": (m.group(2) or "").strip()[:300]})
    err = next((m.group(1).strip() for l in lines for m in [re.match(r"^E\s{2,}(.*(?:Error|assert|PCC|Exception|mismatch|Timeout|TT_THROW|TT_FATAL).*)", l)] if m), "")
    if not err:
        err = next((l.strip() for l in lines if re.search(r"Failed: Timeout|timed out|TT_FATAL|TT_THROW|Segmentation fault|watcher.*(assert|hang)|Device.*hang", l, re.I)), "")
    gh = [l.split("##[error]", 1)[1].strip() for l in lines if "##[error]" in l]
    if not err and gh:
        err = gh[-1]
    # pytest -v: "path::test[id]" when a test starts, "[gwN] PASSED path::test[id]" when it ends.
    started, ended, counts = [], set(), {"passed": 0, "failed": 0, "skipped": 0}
    for l in lines:
        m = re.match(r"^(?:\[gw\d+\]\s+)?(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)\s+(\S+::\S+?)(?:\s|$)", l)
        if m:
            ended.add(m.group(2))
            k = m.group(1).lower()
            counts[k] = counts.get(k, 0) + 1
            continue
        m = re.match(r"^(\S+\.py::\S+)", l)
        if m and ended:  # only once results flow: the lines before are collection output
            started.append(m.group(1))
    running = [t.split("::")[-1] for t in dict.fromkeys(started) if t not in ended]
    timeout = any(re.search(r"has timed out|Failed: Timeout|exceeded the maximum execution time", l) for l in lines)
    return {"tests": fails[:6], "n": len(fails), "all": [f["test"] for f in fails][:200], "error": err[:300], "timeout": timeout,
            "running": running[-4:] if timeout else [], "counts": counts}


def job_why(job_url):
    m = re.search(r"/job/(\d+)", job_url or "")
    if not m:
        return None
    jid = m.group(1)
    def get():
        left = 60 if DEADLINE[0] is None else DEADLINE[0] - time.time()
        if left < 5:
            raise OutOfTime()
        try:
            r = subprocess.run(["gh", "api", f"repos/tenstorrent/tt-metal/actions/jobs/{jid}/logs"], capture_output=True, text=True, timeout=min(45, left), env=GHENV, errors="replace")
        except subprocess.TimeoutExpired:
            raise OutOfTime()
        if r.returncode != 0:
            return {"tests": [], "n": 0, "error": "", "unavailable": (r.stderr or "").strip()[:120]}
        return parse_why(r.stdout)
    return cached(f"why4-{jid}.json", None, get)


def explain_uncovered(snap):
    """Reads the log of every red job the digest doesn't cover (red in a run other than the one
    the watcher analyzed), so the panel can say exactly what failed there."""
    state = load(os.path.join(W, "state.json"), {})
    for wf, v in snap.items():
        analyzed = (state.get(wf) or {}).get("run_number")
        for j in v.get("jobs") or []:
            if j.get("c") in ("failure", "timed_out") and j.get("run") != analyzed and j.get("url"):
                job_why(j["url"])


def refresh_jobs(budget=24):
    """Looks up every pipeline's per-job results and saves each as soon as it is done, so a
    killed refresh still leaves progress. Runs in the foreground: the panel starts it as its own
    exec (a detached child would be killed with the exec's process tree)."""
    import fcntl
    from concurrent.futures import ThreadPoolExecutor, as_completed
    os.makedirs(CACHE, exist_ok=True)
    lock = open(os.path.join(CACHE, ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return "busy"
    path = os.path.join(CACHE, "latest.json")
    entries, events = config_entries()
    snap = load(path, {})
    DEADLINE[0] = time.time() + budget
    more = False
    with ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(latest_jobs, e[0], e[2], events.get(e[0])): e for e in entries}
        for f in as_completed(futs):
            wf = futs[f][0]
            try:
                v = dict(f.result(), at=time.time())
            except OutOfTime:
                more = True  # finished runs fetched so far are cached; the next call goes on
                continue
            except Exception as err:
                old = snap.get(wf) or {}
                v = dict(old, stale=str(err)[:200]) if "jobs" in old else {"error": str(err)[:200], "at": time.time()}
            snap[wf] = v
            tmp = f"{path}.{os.getpid()}"
            with open(tmp, "w") as fh:
                json.dump(snap, fh)
            os.replace(tmp, path)
    if not more:
        try:
            explain_uncovered(snap)
        except OutOfTime:
            more = True
    keep = {str(r) for v in snap.values() for r in v.get("run_ids", [])}
    for name in os.listdir(CACHE):
        if (name.startswith("why") and time.time() - os.path.getmtime(os.path.join(CACHE, name)) > 14 * 86400) or name.startswith(("why-", "why2-", "why3-")):
            os.remove(os.path.join(CACHE, name)); continue
        if name.startswith("jobs-") and re.split(r"[-.]", name)[1] not in keep and time.time() - os.path.getmtime(os.path.join(CACHE, name)) > 86400:
            os.remove(os.path.join(CACHE, name))
    return "more" if more else "ok"


def latest_snapshot():
    """Last saved per-job results and the age of the oldest pipeline in them (seconds)."""
    snap = load(os.path.join(CACHE, "latest.json"), {})
    ats = [v.get("at") for v in snap.values() if isinstance(v, dict)]
    age = None if not ats or None in ats else time.time() - min(ats)
    return snap, age


# Which failed job a digest bullet came from: the failed job sharing the most words with it.
JSTOP = {"test", "tests", "the", "and", "with", "py", "check", "only", "of", "in", "a", "to"}


def jtoks(s):
    return set(re.findall(r"[a-z0-9]+", re.sub(r"\[[^\]]*\]\s*$", "", (s or "").lower()).replace("_", " "))) - JSTOP


def job_of(test, failed, ledger_jobs):
    for lj in ledger_jobs:  # the autofix ledger names the job outright
        for f in failed:
            if lj and lj in f:
                return f
    tk = jtoks(f"{test['label']} {test['name']}")
    scored = sorted(((len(tk & jtoks(f.split(' / ')[-1])), f) for f in failed), reverse=True)
    if scored and scored[0][0] >= 2 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
        return scored[0][1]
    return None


# Tests other teams own that run inside jobs we watch (shared experimental / CCL jobs). A red
# job whose failures are all in here is not ours, so the panel files it as "outside" and never
# shows it as a failure or offers autofix. The digest's own "... are out of scope" sentences add
# more names at runtime (not_ours_from_digest).
NOT_OURS = [r"gdn_", r"test_moe_compute_expert_rows", r"quasar", r"minimal_matmul", r"mla_wo",
            r"scatter", r"sliding_ring_sdpa", r"gemma4_sliding", r"high_bw_all_gather",
            r"generalized_moe_gate", r"test_single_routed_expert\w*\[kimi_k2"]


def not_ours_from_digest(state):
    """Backticked test names from digest sentences that call them out of scope / not ours.
    'name[prefix…' keeps its bracket prefix, so e.g. only the K2 ids of a shared test drop."""
    out = set()
    for v in state.values():
        for sent in re.split(r"(?<=[.;])\s+|\n", (v or {}).get("summary") or "") if isinstance(v, dict) else []:
            if re.search(r"out[ -]of[ -]scope|not ours", sent, re.I):
                for t in re.findall(r"`([^`]+)`", sent):
                    t = re.sub(r"(…|\.\.\.)\]?$", "", t.strip())
                    if t.startswith("test_"):
                        out.add(t)
    return out


def is_ours(name, extra):
    if any(re.search(p, name) for p in NOT_OURS):
        return False
    base = name.split("[")[0]
    return not any(name.startswith(t) if "[" in t else base == t for t in extra)


def with_why(v, extra=()):
    for j in (v or {}).get("jobs") or []:
        m = re.search(r"/job/(\d+)", j.get("url") or "")
        if m and j.get("c") in ("failure", "timed_out"):
            w = load(os.path.join(CACHE, f"why4-{m.group(1)}.json"), None)
            if not w:
                continue
            names = w.get("all") or [t["test"] for t in w.get("tests") or []]
            theirs = [n for n in names if not is_ours(n, extra)]
            if theirs:
                ours = [n for n in names if is_ours(n, extra)]
                w = dict(w, tests=[t for t in w["tests"] if is_ours(t["test"], extra)], n=len(ours), theirs=theirs[:20])
                if ours and not w["tests"]:
                    w["tests"] = [{"test": ours[0], "reason": ""}]
                ran = [r for r in w.get("running") or [] if is_ours(r, extra)]
                if not ours and not (w.get("timeout") and ran):
                    j["outside"] = True  # every failure in it belongs to another team
            j["why"] = w
    return v


def pipelines(state, sigs):
    order = []
    try:
        for line in open(os.path.join(W, "config.sh")):
            m = re.match(r'\s*"([^"|]+\.ya?ml)\|([^|]+)\|', line)
            if m:
                order.append((m.group(1), m.group(2)))
    except Exception:
        pass
    out = []
    latest, _ = latest_snapshot()
    extra = not_ours_from_digest(state)
    led = {}
    for v in sigs.values():
        led.setdefault(v.get("workflow"), []).append(v)
    for wf, name in order:
        s = state.get(wf) or {}
        st, word = status_of(s.get("summary"))
        m = re.search(r"_run #(\d+)_", (s.get("summary") or "").splitlines()[0] if s.get("summary") else "")
        out.append({
            "wf": wf, "name": name, "status": st, "word": word,
            "reported": int(m.group(1)) if m else None,
            "run": s.get("run_number"), "url": s.get("url"),
            "partial": bool(s.get("partial")), "done": s.get("done"), "total": s.get("total"),
            "updated": s.get("updated"), "summary": s.get("summary") or "",
            "failed": s.get("failed_names") or [],
            "jobs": [{"name": j.get("name"), "c": j.get("conclusion")} for j in s.get("jobs") or []],
            "latest": with_why(latest.get(wf), extra),
            "card": parse_card(s.get("summary"), int(m.group(1)) if m else None, s.get("url"), wf, sigs) if st != "ok" else None,
        })
        card = out[-1]["card"]
        if card:
            failed = s.get("failed_names") or []
            for t in card["tests"]:
                fn = lambda v: (v.get("test") or "").split("::")[-1].split("[")[0].split(":")[-1].strip()
                lj = [v.get("job") for v in led.get(wf, []) if len(fn(v)) > 3 and fn(v) in t["label"]]
                t["job"] = job_of(t, failed, lj)
    return out


def fixes():
    led = load(os.path.join(F, "ledger.json"), {})
    sigs = led.get("sigs") or {}
    counts = {}
    for v in sigs.values():
        counts[v.get("state")] = counts.get(v.get("state"), 0) + 1
    active = []
    for k, v in sigs.items():
        if v.get("state") in ("resolved_on_main", "rejected"):
            continue
        last = v.get("last_seen") or {}
        dec = v.get("decision") if isinstance(v.get("decision"), dict) else {}
        active.append({
            "sig": k, "state": v.get("state"), "kind": v.get("kind"), "owner": v.get("owner"),
            "group": v.get("group"), "test": v.get("test"), "job": v.get("job"),
            "summary": v.get("summary"), "streak": v.get("streak"), "wf": v.get("workflow"),
            "fixable": v.get("fixable"), "updated": v.get("updated"), "first": (v.get("first_seen") or {}).get("number"),
            "last": last.get("number"), "url": last.get("url"),
            "pr": v.get("pr"), "fix_pr": v.get("fix_pr"), "fix_sha": (v.get("fix_sha") or "")[:10],
            "options": [o.get("label") for o in dec.get("options") or [] if isinstance(o, dict)][:4],
        })
    active.sort(key=lambda a: a.get("updated") or "", reverse=True)
    today = time.strftime("%Y-%m-%d", time.gmtime())
    return {"counts": counts, "active": active, "today": (led.get("daily") or {}).get(today, 0)}


def cron():
    try:
        r = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=5)
        return [l for l in r.stdout.splitlines() if (".sdpa-" in l) and not l.lstrip().startswith("#")]
    except Exception:
        return []


if sys.argv[1:] == ["jobs"]:
    print(refresh_jobs())
    sys.exit(0)

state = load(os.path.join(W, "state.json"), {})
sl = state.get("_slack") or {}
print(json.dumps({
    "host": os.uname().nodename.split("-special")[0],
    "now": time.time(),
    "tick_end": state.get("_last_tick_end"),
    "state_mtime": os.path.getmtime(os.path.join(W, "state.json")) if os.path.exists(os.path.join(W, "state.json")) else None,
    "slack": {k: sl.get(k) for k in ("last_tick", "last_ok", "fail_streak", "ticks")},
    "cron": cron(),
    "jobs_age": latest_snapshot()[1],
    "pipelines": pipelines(state, (load(os.path.join(F, "ledger.json"), {}).get("sigs") or {})),
    "fix": fixes(),
    "watch_log": tail(os.path.join(W, "logs", "today.log"), 40),
    "fix_log": tail(os.path.join(F, "logs", "today.log"), 40),
}))
