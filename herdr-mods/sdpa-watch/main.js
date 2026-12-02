// SDPA + Kimi K3 pipeline watcher and its autofix bot, read live from ~/.sdpa-watch and ~/.sdpa-fix
// on the watcher's machine (fetch.py, via exec). Read-only: decisions still happen in Slack.
//
// Status view, top to bottom: one line saying what's wrong; every failing test with WHAT failed
// (kind + one-line gist) and WHERE (pipeline, run, job, SKU); jobs that are red on GitHub but
// not in the digest; then every pipeline, each expandable to the latest result of each job.
import { View, div } from "gpui-kit";
import { v_flex, h_flex, TextView } from "gpui-base";
import { exec, theme, settings, appHome, readTextFile, machines, run, nextCommand, spaces, shared, setShared, openOverlay, focused } from "herdr";

// While this panel holds the keyboard, check every 300 ms whether it still does, and redraw once it doesn't
// (there's no blur event for a panel), so the focus border goes away when you move on.
function watchKb(self, h, cx) {
  if (!h?.is_focused() || self.kbWatch) return;
  self.kbWatch = true;
  const tick = (cx) => { if (h.is_focused()) cx.timer.after(300, tick); else { self.kbWatch = false; cx.notify(); } };
  cx.timer.after(300, tick);
}

// ⌘/Ctrl + scroll over this panel: its text gets bigger or smaller (shared "ui.text.sdpa"; the top bar
// saves it). Panels' widths and heights: drag their edges.
let zoomAcc = 0;
function zoomed(el) {
  return el.on_scroll_wheel((e, cx) => {
    const m = e.modifiers ?? {};
    if (!m.platform && !m.control) return;
    cx.stop_propagation();
    zoomAcc += e.delta?.y ?? 0;
    if (Math.abs(zoomAcc) < 24) return;
    const step = zoomAcc > 0 ? 0.1 : -0.1; zoomAcc = 0;
    setShared("ui.text.sdpa", Math.min(1.6, Math.max(0.8, Math.round(((Number(shared("ui.text.sdpa")) || 1) + step) * 10) / 10)));
    cx.notify();
  });
}

// Text size of this panel (⚙ Settings ▸ Text size, shared "ui.text.sdpa", 0.8–1.6).
const sz = (n) => Math.round(n * Math.min(1.6, Math.max(0.8, Number(shared("ui.text.sdpa")) || 1)) * 2) / 2;

// tt_bgd boxes share one NFS home, so any of these sees the same state; first reachable wins.
const HOSTS = ["bgd-lab-12", "bh-qb-10"];
const STALE_MIN = 75; // the watcher ticks at :00; older than this means it stopped
const JOBS_TTL = 180; // seconds before the per-job results are looked up again
const GH = "https://github.com/tenstorrent/tt-metal";
const RED = ["failure", "timed_out", "startup_failure"];
// Calm terminal look: status is a colored glyph or word (theme tokens), never a filled block.
// ALARM / WARN are resolved from the theme at render time (blocked / working).
let ALARM = "#00000000", WARN = "#00000000"; // set from theme() each render

const ago = (sec) => sec == null ? "?" : sec < 90 ? "just now" : sec < 5400 ? `${Math.round(sec / 60)}m ago` : sec < 172800 ? `${Math.round(sec / 3600)}h ago` : `${Math.round(sec / 86400)}d ago`;
const short = (wf) => (wf || "").replace(/\.ya?ml$/, "").replace(/-tests?$/, "").replace("tt-metal-", "");
const human = (s) => (s || "").replace(/_/g, " ");
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
// Terminal details: a braille spinner and the local clock (this Mac: Serbian time) for the status bar.
const SPIN = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const clock = () => { const d = new Date(); return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`; };
const clean = (s) => (s || "").replace(/`/g, "").replace(/\*/g, "").replace(/<(https?:[^|>]+)\|([^>]+)>/g, "$2");

// A GitHub job name → {what, sku, variant}: "Sanity tests nightly debug run (Ubuntu 22.04 with watcher) /
// ttnn-sanity-tests / ttnn sdpa group [sim_bh_p150]" → what "ttnn sdpa group", sku "sim_bh_p150",
// variant "Ubuntu 22.04 with watcher".
function jobParts(name) {
  const parts = (name || "").split(" / "), last = parts[parts.length - 1] || "";
  const sku = /\[([^\]]+)\]\s*$/.exec(last)?.[1] ?? null;
  const variant = parts.length > 1 ? /\(([^)]*(Ubuntu|Box)[^)]*)\)/.exec(parts[0])?.[1] ?? null : null;
  return { what: last.replace(/\s*\[[^\]]+\]\s*$/, ""), sku, variant };
}

// Slack mrkdwn → Markdown, with each line kept as its own line.
function md(text) {
  const out = [];
  let list = false;
  for (let line of (text || "").split("\n")) {
    line = line.replace(/<(https?:[^|>]+)\|([^>]+)>/g, "[$2]($1)").replace(/(^|[\s(▸])\*([^*\n]+)\*/g, "$1**$2**")
      .replace(/(^|[\s(])_([^_\n]+)_(?=[\s.,);]|$)/g, "$1*$2*").replace(/(^|\s)(https:\/\/github\.com\/\S+\/runs\/(\d+))/g, "$1[run $3]($2)");
    const item = /^\s*[•▪]\s*/.test(line);
    if (item !== list && out.length) out.push("");
    list = item;
    out.push(item ? "- " + line.replace(/^\s*[•▪]\s*/, "") : line + "  ");
  }
  return out.join("\n");
}

export default class SdpaWatch extends View {
  init(_props, cx) {
    this.view = "status"; this.open = new Set(); this.data = null; this.error = null; this.host = null;
    this.kb = cx.focus_handle(); this.nav = [];
    this.refresh(cx);
    cx.timer.every(60000, (cx) => this.refresh(cx));
    cx.timer.every(30000, (cx) => cx.notify()); // the status bar's clock
    // Test hook (herdr-app do sdpa-watch.<cmd>): status | fixes | log | refresh | open:<id> | close-all | fix:<card id>
    cx.spawn(async (cx) => {
      for (;;) {
        const c = await nextCommand();
        // Keyboard: "focus" (⌘⌥+arrows landed here), "kb:<key>" (tests: same as pressing the key)
        if (c === "focus") { this.kb.focus(); cx.notify(); }
        else if (c.startsWith("kb:")) { this.kbTest = Date.now(); this.key(c.slice(3), cx); }
        else if (["status", "fixes", "log"].includes(c)) this.view = c;
        else if (c === "digest" || c === "pipes") this.view = "status";
        else if (c === "refresh") this.refresh(cx);
        else if (c.startsWith("open:")) this.toggle(c.slice(5), cx);
        else if (c === "close-all") this.open.clear();
        else if (c.startsWith("fix:") && this.fixes?.[c.slice(4)]) this.autofix(this.fixes[c.slice(4)]);
        cx.notify();
      }
    });
  }

  async code() {
    this.src ??= await readTextFile(`${appHome()}/mods/sdpa-watch/fetch.py`);
    if (!this.src) throw new Error("fetch.py is missing from the mod folder");
    return this.src;
  }

  refresh(cx) {
    if (this.loading) return;
    this.loading = true;
    cx.spawn(async (cx) => {
      try {
        this.src = null; // pick up fetch.py edits
        const code = await this.code();
        const known = new Set(machines().map((m) => m.name));
        const order = [this.host, ...HOSTS].filter((h, i, a) => h && known.has(h) && a.indexOf(h) === i);
        if (!order.length) throw new Error(`None of ${HOSTS.join(", ")} is a Herdr machine (hc machine ls)`);
        let last = "";
        for (const on of order) {
          try {
            const r = await exec("python3", ["-c", code], { on });
            if (r.code !== 0) { last = `${on}: ${(r.stderr || r.stdout).trim().split("\n").pop()}`; continue; }
            this.data = JSON.parse(r.stdout); this.host = on; this.error = null; this.fetched = Date.now();
            if (this.data.jobs_age == null || this.data.jobs_age > JOBS_TTL) this.refreshJobs(cx);
            return;
          } catch (e) { last = `${on}: ${e.message ?? e}`; }
        }
        this.error = `Cannot read the watcher state (${last})`;
      } catch (e) { this.error = String(e.message ?? e); }
      finally { this.loading = false; cx.notify(); }
    });
  }

  // The latest result of every job comes from GitHub, slowly (minutes for a cold cache), and
  // exec allows 30 s per call: fetch.py works in 24 s steps and answers "more" until done.
  refreshJobs(cx) {
    if (this.jobsBusy || !this.host) return;
    this.jobsBusy = true; cx.notify();
    cx.spawn(async (cx) => {
      try {
        const code = await this.code();
        for (let i = 0; i < 20; i++) {
          const r = await exec("python3", ["-c", code, "jobs"], { on: this.host });
          const out = (r.stdout || "").trim().split("\n").pop();
          if (r.code !== 0 || out !== "more") { this.jobsError = r.code !== 0 ? (r.stderr || r.stdout).trim().split("\n").pop() : null; break; }
        }
      } catch (e) { this.jobsError = String(e.message ?? e); }
      finally { this.jobsBusy = false; this.refresh(cx); }
    });
  }

  // Failure lines (t-, u-, nt-) open one at a time; everything else toggles on its own.
  // Keyboard while the panel holds it: ↑↓ / j k pick a row (every clickable row, top to bottom), ↵ = its click
  // (unfold it, or open the job), ←→ the tabs (status / autofix / log), esc back to the session.
  key(k, cx) {
    const n = this.nav.length, views = ["status", "fixes", "log"];
    if (k === "down" || k === "j") this.ksel = n ? ((this.ksel ?? -1) + 1) % n : 0; // wraps around
    else if (k === "up" || k === "k") this.ksel = n ? ((this.ksel ?? 0) - 1 + n) % n : 0;
    else if (k === "enter") this.nav[Math.min(this.ksel ?? 0, n - 1)]?.(null, cx);
    else if (k === "left" || k === "right" || k === "h" || k === "l") {
      const i = views.indexOf(this.view), d = k === "left" || k === "h" ? -1 : 1;
      this.view = views[(i + d + views.length) % views.length]; this.ksel = 0;
    }
    else if (k === "escape") { const f = focused(); if (f?.pane) run("pane.focus", { pane: f.pane }); }
    else return false;
    cx.notify(); return true;
  }
  // A clickable row, in the order it draws: true when it's the keyboard's pick.
  navAt(fn) { this.nav.push(fn); return this.kbOn && this.nav.length - 1 === (this.ksel ?? 0); }

  toggle(id, cx) {
    const fail = (x) => /^(t|u|nt)-/.test(x);
    if (this.open.has(id)) this.open.delete(id);
    else { if (fail(id)) for (const x of [...this.open]) if (fail(x)) this.open.delete(x); this.open.add(id); }
    cx.notify();
  }
  browse(url) { if (url) exec("open", [url]).catch(() => {}); }
  mono() { return settings().font_family ?? "JetBrains Mono"; }

  color(status, t) {
    return { ok: t.done, fail: t.blocked, warn: t.working, error: t.working, skip: t.dim,
      awaiting_decision: t.working, tracking: t.blocked, fix_pending: t.accent, verified: t.done, fixed_upstream: t.done,
      proposed: t.accent, pr_open: t.accent, ci_failed: t.blocked }[status] ?? t.dim;
  }

  pill(text, c, t) {
    return h_flex().flex_none().gap(5).items_center().text_size(sz(11)).text_color(t.muted)
      .child(div().size(6).rounded(0).flex_none().bg(c)).child(text);
  }

  chip(text, t) {
    return div().flex_none().text_size(sz(10.5)).text_color(t.dim).child(text);
  }

  link(id, label, url, t) {
    return div().id(id).px(6).py(2).rounded(0).text_size(sz(11.5)).text_color(t.muted).cursor_pointer().flex_none()
      .hover((s) => s.bg(t.hover).text_color(t.foreground)).on_click(() => this.browse(url)).child(label);
  }

  mdView(id, text, t) {
    return div().w_full().text_size(sz(12.5)).text_color(t.foreground).child(TextView.markdown(id, md(text)).selectable(true)
      .on_link_click((url) => this.browse(url)));
  }

  // Terminal-style heading: "## name" in its color, "(n)" dim, a 1px rule filling the rest.
  section(label, t, extra, color, count) {
    return h_flex().px(4).pt(14).pb(4).gap(8).items_center()
      .child(div().flex_none().text_size(sz(12)).text_color(color ?? t.foreground).child(`## ${label.toLowerCase()}`))
      .when(count != null, (e) => e.child(div().flex_none().text_size(sz(12)).text_color(t.dim).child(`(${count})`)))
      .child(div().flex_1().h(1).bg(t.border))
      .when(Boolean(extra), (e) => e.child(div().flex_none().text_size(sz(11)).text_color(t.dim).child(extra)));
  }

  // ---- what a failure is ----
  kind(x, t) {
    const tags = x.tags.join(" ").toLowerCase(), s = `${x.label} ${tags} ${x.text}`.toLowerCase();
    if (/infra|setup|provision/.test(tags) || /never started|download|runner (was )?lost|no space left|codeload|lost communication|network drop/.test(s)) return ["INFRA", t.dim];
    if (/\bhang|watchdog|timed out|timeout|deadlock/.test(s)) return ["HANG", t.blocked];
    if (/\bpcc\b.*(fail|below|<)|accuracy|mismatch|allclose|nan/.test(s) && !/pcc passe/.test(s)) return ["ACCURACY", t.blocked];
    if (/perf|tps|ttft|duration|baseline|band|slower|latency|throughput|chunk time/.test(s)) return ["PERF", t.working];
    return ["ERROR", t.blocked];
  }

  // The first clause of the digest's explanation: "device time 9,943,366 ns below band [10,009,430, 10,628,570]".
  gist(text) {
    const s = clean(text);
    const head = s.split(/; | — | – |\. (?=[A-Z])/)[0].trim();
    return head.length > 170 ? head.slice(0, 168) + "…" : head;
  }

  // ---- the jobs: latest finished result of each, across recent runs (fetch.py) ----
  // A red GitHub job is not necessarily our failure (the watcher reads its log and ignores
  // out-of-scope tests), so each red job gets a verdict:
  //   ours     red in the run the digest covers, and the digest lists a test from it (or carries it)
  //   new      red in a run newer than the digest covers: not analyzed yet
  //   older    its last finished result is older than that run (a rotating nightly variant, a
  //            job that hasn't finished since): the digest doesn't cover it
  //   outside  red in the covered run, but the watcher found nothing of ours in it, or every
  //            failed test in its log is another team's (gdn, quasar, ...: fetch.py NOT_OURS)
  verdict(p, j) {
    if (!RED.includes(j.c)) return j.c === "success" ? "ok" : j.c ? "other" : "pending";
    if (j.outside) return "outside"; // every failed test in it is another team's (fetch.py NOT_OURS)
    if (p.run && j.run > p.run) return "new";
    const theirs = (p.card?.tests ?? []).some((x) => x.job === j.name);
    const carried = (p.card?.pending?.jobs ?? []).some((n) => n === j.name || j.name.endsWith(n) || n.endsWith(j.name.split(" / ").pop()));
    if (p.run && j.run < p.run) return p.status !== "ok" && carried ? "ours" : "older";
    if (p.status === "ok") return "outside";
    return theirs || carried || !(p.card?.tests ?? []).some((x) => x.job) ? "ours" : "outside";
  }

  jobStats(p) {
    const jobs = p.latest?.jobs ?? [], v = jobs.map((j) => this.verdict(p, j));
    const count = (k) => v.filter((x) => x === k).length;
    return { jobs, ok: count("ok"), ours: count("ours"), uncovered: count("new") + count("older"), outside: count("outside"),
      other: count("other"), running: jobs.filter((j) => j.running).length, n: jobs.length };
  }

  // ---- header: one summary card ----
  banner(d, t) {
    const bad = d.pipelines.filter((p) => p.status !== "ok");
    const tests = bad.reduce((a, p) => a + (p.card?.tests ?? []).filter((x) => this.kind(x, t)[0] !== "INFRA").length, 0);
    const uncovered = this.uncovered(d, t).filter((r) => !r.infra).length;
    const age = d.tick_end ? d.now - d.tick_end : null, stale = age == null || age > STALE_MIN * 60;
    const streak = d.slack?.fail_streak || 0;
    const [mark, c, line] = tests ? ["✗", t.blocked, `${tests} failing`]
      : uncovered ? ["!", t.working, `${uncovered} failing outside the digest`] : ["✓", t.done, "all green 🎉"];
    return v_flex().mx(10).mt(10).px(14).py(10).gap(4).rounded(0).border_1().border_color(t.border)
      .child(h_flex().gap(10).items_center()
        .child(div().flex_none().text_size(sz(16)).font_semibold().text_color(c).child(mark))
        .child(div().flex_1().min_w(0).truncate().text_size(sz(16)).font_semibold().text_color(c).child(line))
        .child(div().flex_none().text_size(sz(11.5)).text_color(t.dim).child(d.slack?.last_tick ? `checked ${d.slack.last_tick.slice(11, 16)}` : "")))
      .when(stale || streak > 0, (e) => e.child(div().pl(22).text_size(sz(12)).text_color(t.working)
        .child(stale ? `watcher stopped · last check ${ago(age)}` : `watcher can't reach Slack/GitHub (${streak} checks)`)))
      .when(Boolean(this.jobsError), (e) => e.child(div().pl(22).text_size(sz(11)).text_color(t.dim).truncate().child(`GitHub: ${this.jobsError}`)));
  }

  autofix(f) {
    return openOverlay({ mod: "sdpa-autofix", kind: "dialog", width: 660, height: 620, props: { f } });
  }

  // The kind tag's color: only failures that mean something get color.
  kindColor(kind, t) {
    const k = kind.replace(/^K3\s+/, "");
    if (k === "INFRA") return t.dim;
    if (k === "TIMEOUT" || k === "HANG" || k === "PERF") return t.working;
    return t.blocked;
  }

  // One failure: a single line, collapsed. Click opens reason, location and actions (one open at a time).
  failCard({ id, kc, kind, title, why, where, badge, open, onClick, details, fix, links }, t) {
    const quiet = /INFRA/.test(kind), tc = this.kindColor(kind, t);
    if (fix) (this.fixes ??= {})[id] = fix;
    const action = (aid, label, fn, c) => div().id(aid).flex_none().px(6).py(2).rounded(0).text_size(sz(11.5)).text_color(c ?? t.muted).cursor_pointer()
      .hover((s) => s.bg(t.hover)).on_mouse_down("left", (_e, cx) => cx.stop_propagation()).on_click(fn).child(label);
    return v_flex().flex_none().rounded(0).when(open, (e) => e.bg(t.raised))
      .child(h_flex().id(id).h(28).px(8).gap(8).items_center().rounded(0).cursor_pointer().hover((s) => s.bg(t.hover)).on_click(onClick).when(this.navAt(onClick), (e) => e.bg(t.hover))
        .child(div().w(12).flex_none().text_size(sz(12.5)).text_color(quiet ? t.dim : kc).child("✗"))
        .child(div().flex_1().min_w(0).truncate().text_size(sz(12.5)).text_color(quiet ? t.muted : t.foreground).child(title))
        .child(div().flex_none().text_size(sz(11)).text_color(tc).child(`${({ ACCURACY: "🎯 ", TIMEOUT: "⏱️ ", HANG: "⏱️ ", INFRA: "🔧 ", PERF: "🐢 ", ERROR: "💥 " })[kind.replace(/^K3\s+/, "").toUpperCase()] ?? "❌ "}${kind.toLowerCase()}`))
        .child(div().w(10).flex_none().text_size(sz(10)).text_color(t.dim).child(open ? "▾" : "▸")))
      .when(open, (e) => e.child(v_flex().pl(28).pr(10).pb(10).pt(2).gap(6)
        .child(div().text_size(sz(12)).text_color(t.muted).child(why))
        .child(div().text_size(sz(11)).text_color(t.dim).child(where))
        .when(Boolean(details), (e) => e.child(details))
        .child(h_flex().gap(4).flex_wrap().items_center().ml(-6)
          .when(Boolean(fix) && !quiet, (e) => e.child(action(`${id}-fix`, "autofix ›", () => this.autofix(fix), t.accent)))
          .when(Boolean(badge), (e) => e.child(badge))
          .children((links ?? []).filter((l) => l.url).map((l) => action(`${id}-${l.key}`, l.label, () => this.browse(l.url)))))));
  }

  badge(n, t) {
    if (!n) return null;
    const look = { ask: [t.working, "decide in slack"], pr: [t.muted, null], ok: [t.done, null], bad: [t.blocked, null], dim: [t.dim, null] }[n.kind] ?? [t.dim, null];
    const pr = /#(\d+)/.exec(n.text)?.[1];
    const label = look[1] ?? (pr ? `PR #${pr}` : n.text.slice(0, 40));
    return div().id(`b-${label}`).flex_none().px(6).py(2).rounded(0).text_size(sz(11.5)).text_color(look[0])
      .when(Boolean(n.url), (e) => e.cursor_pointer().hover((s) => s.bg(t.hover)).on_mouse_down("left", (_e, cx) => cx.stop_propagation()).on_click(() => this.browse(n.url)))
      .child(label + (n.url ? " ↗" : ""));
  }

  testCard(p, x, i, t) {
    const id = `t-${p.wf}-${i}`, open = this.open.has(id), [kind] = this.kind(x, t);
    const jp = x.job ? jobParts(x.job) : null, sku = jp?.sku ?? (x.skus.join(", ") || null);
    const job = x.job ? (p.latest?.jobs ?? []).find((j) => j.name === x.job && j.run === p.run) : null;
    const note = x.notes.find((n) => n.kind === "ask") ?? x.notes[0];
    return this.failCard({
      id, kc: t.blocked, kind: (/^K3\b/.test(x.label) || x.tags.some((g) => /^k3$/i.test(g)) ? "K3 " : "") + kind, open,
      title: x.name.replace(/^K3\s+/, ""),
      why: this.gist(x.text) || "(no reason in the digest)",
      where: [p.name, `#${p.reported ?? p.run}`, sku, jp?.what ?? "job not identified"].filter(Boolean).join(" · "),
      badge: this.badge(note, t),
      fix: { pipeline: p.name, wf: p.wf, run: p.run, runUrl: p.url, job: x.job, jobUrl: job?.url, sku,
        test: x.name.replace(/^K3\s+/, ""), why: this.gist(x.text), text: clean(x.text), likely: clean(p.card.likely),
        notes: x.notes.map((n) => n.text) },
      onClick: (_e, cx) => this.toggle(id, cx),
      links: [{ key: "job", label: "job log ↗", url: job?.url }, { key: "run", label: "open run ↗", url: p.url }],
      details: v_flex().gap(6)
        .child(this.mdView(`${id}-t`, x.text, t))
        .children(x.notes.map((n) => div().text_size(sz(11.5)).text_color(t.muted).child(`• ${n.text}`)))
        .when(Boolean(p.card.likely), (e) => e.child(div().text_size(sz(11.5)).text_color(t.muted).child(`Likely cause: ${clean(p.card.likely)}`))),
    }, t);
  }

  // Why a job the digest doesn't cover failed, from its log (fetch.py reads it).
  whyLine(j) {
    const w = j.why;
    if (!w) return this.jobsBusy ? "reading the job log…" : "no reason found yet";
    if (w.n) return `FAILED ${w.tests[0].test}${w.tests[0].reason ? ` — ${w.tests[0].reason}` : ""}${w.n > 1 ? `  (+${w.n - 1} more)` : ""}`;
    const c = w.counts || {};
    if (w.timeout) {
      const run = (w.running || []).map((x) => x.includes("[") && !x.endsWith("]") ? x + "…]" : x);
      return `TIMED OUT${run.length ? ` while running ${run.join(", ")}` : ""} · ${c.passed ?? 0} passed, ${c.failed ?? 0} failed before it`;
    }
    return w.error ? w.error.replace(/^##\[error\]/, "") : w.unavailable ? `log unavailable (${w.unavailable})` : "no reason found in the log";
  }

  uncovered(d, t) {
    const rows = [];
    for (const p of d.pipelines) for (const j of p.latest?.jobs ?? []) {
      const v = this.verdict(p, j);
      if (v !== "new" && v !== "older") continue;
      const why = this.whyLine(j);
      rows.push({ p, j, v, why, infra: /custom container|runner|lost communication|no space left/i.test(why) });
    }
    return rows;
  }

  // Jobs red on GitHub but not in the digest: one folded line until asked ("open:unc").
  uncoveredCards(d, t) {
    const rows = this.uncovered(d, t);
    if (!rows.length) return null;
    const open = this.open.has("unc"), real = rows.filter((r) => !r.infra).length;
    return v_flex().gap(2).pt(10)
      .child(h_flex().id("unc").h(28).px(8).gap(8).items_center().rounded(0).cursor_pointer().hover((s) => s.bg(t.hover))
        .on_click((_e, cx) => this.toggle("unc", cx)).when(this.navAt((_e, cx) => this.toggle("unc", cx)), (e) => e.bg(t.hover))
        .child(div().w(12).flex_none().text_size(sz(12.5)).text_color(real ? t.working : t.dim).child("!"))
        .child(div().flex_1().min_w(0).truncate().text_size(sz(12.5)).text_color(t.muted)
          .child(`${rows.length} more failing outside the digest`))
        .child(div().w(10).flex_none().text_size(sz(10)).text_color(t.dim).child(open ? "▾" : "▸")))
      .when(open, (e) => e.child(v_flex().pl(12).gap(2).children(rows.map(({ p, j, v, why, infra }, i) => {
        const jp = jobParts(j.name), id = `u-${i}`;
        const ukind = infra ? "INFRA" : j.c === "timed_out" || j.why?.timeout ? "TIMEOUT" : "FAILED";
        return this.failCard({
          id, kc: this.kindColor(ukind, t), kind: infra ? "INFRA" : j.c === "timed_out" || j.why?.timeout ? "TIMEOUT" : "FAILED",
          open: this.open.has(id), title: `${jp.what}${jp.sku ? `  [${jp.sku}]` : ""}`, why,
          where: `${p.name} #${j.run}${jp.variant ? ` · ${jp.variant}` : ""}${v === "new" ? " · not analyzed yet" : ""}${j.running ? ` · rerun #${j.running} running` : ""}`,
          badge: null, onClick: (_e, cx) => this.toggle(id, cx), details: null,
          links: [{ key: "log", label: "job log ↗", url: j.url }],
          fix: infra ? null : { pipeline: p.name, wf: p.wf, run: j.run, runUrl: null, job: j.name, jobUrl: j.url, sku: jp.sku,
            test: j.why?.tests?.[0]?.test ?? (j.why?.running?.[0] ? `${jp.what} (timed out in ${j.why.running[0]})` : jp.what), why,
            text: [why, j.why?.n > 1 ? `Also failed: ${j.why.tests.slice(1).map((x) => x.test).join(", ")}` : null,
              j.why?.timeout ? "The job hit its CI time limit; no test failed before that." : null,
              jp.variant ? `Run mode: ${jp.variant}` : null].filter(Boolean).join("\n"), likely: null, notes: [] },
        }, t);
      }))));
  }

  failGroup(p, t) {
    const k = p.card, L = p.latest;
    const order = k.tests.map((x, i) => [x, i]).sort((a, b) => (this.kind(a[0], t)[0] === "INFRA") - (this.kind(b[0], t)[0] === "INFRA"));
    const newer = L?.newest && p.reported && L.newest > p.reported && L.newest_status !== "completed" ? `#${L.newest} running` : null;
    const pend = k.pending?.jobs ?? [];
    const nt = `nt-${p.wf}`;
    return v_flex().gap(1).pt(8)
      .child(h_flex().px(8).pb(2).gap(8).items_center()
        .child(div().flex_none().text_size(sz(12)).font_semibold().text_color(t.foreground).child(p.name))
        .child(div().flex_none().text_size(sz(11)).text_color(t.dim).child(`(${k.tests.length || 1})`))
        .child(div().flex_1())
        .when(Boolean(newer), (e) => e.child(div().flex_none().text_size(sz(11)).text_color(t.dim).child(newer)))
        .child(div().id(`run-${p.wf}`).flex_none().text_size(sz(11)).text_color(t.dim).cursor_pointer().hover((s) => s.text_color(t.foreground))
          .on_click(() => this.browse(p.url)).child(`#${p.reported ?? p.run} ↗`)))
      .children(order.map(([x, i]) => this.testCard(p, x, i, t)))
      .when(!k.tests.length, (e) => e.child(this.failCard({ id: nt, kc: t.blocked, kind: p.word || "FAILED", open: this.open.has(nt),
        title: p.name, why: this.gist(k.likely || p.summary.split("\n")[1] || p.word), where: `${p.name} #${p.reported ?? p.run}`, badge: null,
        onClick: (_e, cx) => this.toggle(nt, cx), details: null, links: [{ key: "run", label: "open run ↗", url: p.url }] }, t)))
      .when(pend.length > 0, (e) => e.child(div().px(8).pl(28).text_size(sz(11)).text_color(t.dim).truncate()
        .child(`${plural(pend.length, "job")} from last time still running in #${k.pending.run}`)));
  }

  // ---- every pipeline, one line each ----
  pipeRow(p, t) {
    const st = this.jobStats(p), id = `j-${p.wf}`, open = this.open.has(id), c = this.color(p.status, t);
    const n = (p.card?.tests ?? []).filter((x) => this.kind(x, t)[0] !== "INFRA").length;
    const infra = (p.card?.tests.length ?? 0) - n;
    const state = p.status === "ok" ? (st.uncovered ? `✓ digest · ${st.uncovered} red` : "✓ passing") : n ? `✗ ${n} failing${infra ? ` + ${infra} infra` : ""}` : infra ? `✗ ${infra} infra` : `✗ ${p.word || p.status}`;
    const sc = p.status !== "ok" ? ALARM : st.uncovered ? WARN : t.done;
    return v_flex().flex_none().rounded(0)
      .child(h_flex().id(id).px(8).py(4).gap(8).items_center().rounded(0).cursor_pointer().hover((s) => s.bg(t.hover))
        .on_click((_e, cx) => this.toggle(id, cx)).when(this.navAt((_e, cx) => this.toggle(id, cx)), (e) => e.bg(t.hover))
        .child(div().size(7).rounded(0).flex_none().bg(sc))
        .child(div().flex_1().min_w(0).truncate().text_size(sz(12.5)).child(p.name))
        .when(st.running > 0, (e) => e.child(div().flex_none().text_size(sz(10.5)).text_color(t.dim).child(`${st.running} running`)))
        .child(div().flex_none().text_size(sz(11.5)).text_color(sc).child(state))
        .child(div().w(50).flex_none().text_right().text_size(sz(11)).text_color(t.dim).child(p.reported ? `#${p.reported}` : ""))
        .child(div().w(10).flex_none().text_color(t.dim).text_size(sz(10)).child(open ? "▾" : "▸")))
      .when(open, (e) => e.child(this.jobList(p, t)));
  }

  jobList(p, t) {
    const { jobs } = this.jobStats(p);
    if (p.latest?.error) return div().px(12).py(6).text_size(sz(11.5)).text_color(t.blocked).child(`Cannot read jobs: ${p.latest.error}`);
    if (!p.latest) return div().px(12).py(6).text_size(sz(11.5)).text_color(t.dim).child("Looking up the latest run of each job…");
    const look = { ok: ["✓", t.done, null], ours: ["✗", ALARM, "in the digest"], new: ["✗", WARN, "not analyzed yet"],
      outside: ["✗", t.dim, "outside our scope"], older: ["✗", WARN, "not in the digest"], other: ["–", t.dim, null], pending: ["…", t.working, "running"] };
    const rank = { ours: 0, new: 1, older: 2, outside: 3, pending: 4, other: 5, ok: 6 };
    const sorted = jobs.slice().sort((a, b) => rank[this.verdict(p, a)] - rank[this.verdict(p, b)] || a.name.localeCompare(b.name));
    return v_flex().ml(12).px(6).pb(8).pt(2).gap(1)
      .when(Boolean(p.latest?.stale), (e) => e.child(div().px(6).text_size(sz(11)).text_color(t.working).child(`GitHub lookup failed, showing the previous result (${p.latest.stale})`)))
      .children(sorted.map((j, i) => {
        const v = this.verdict(p, j), [mark, mc, note] = look[v], jp = jobParts(j.name);
        return v_flex().id(`job-${p.wf}-${i}`).px(6).py(3).gap(1).rounded(0)
          .when(Boolean(j.url), (e) => e.cursor_pointer().hover((s) => s.bg(t.hover)).on_click(() => this.browse(j.url)))
          .when(Boolean(j.url) && this.navAt(() => this.browse(j.url)), (e) => e.bg(t.hover))
          .child(h_flex().gap(7).items_center()
            .child(div().w(12).flex_none().text_color(mc).child(mark))
            .child(div().flex_1().min_w(0).truncate().text_size(sz(12)).text_color(v === "ok" ? t.muted : t.foreground).child(jp.what))
            .when(Boolean(jp.sku), (e) => e.child(this.chip(jp.sku, t)))
            .child(div().w(46).flex_none().text_right().text_size(sz(11)).text_color(t.dim).child(j.run ? `#${j.run}` : "")))
          .when(v !== "ok" && Boolean(note || jp.variant || j.running), (e) => e.child(div().pl(19).text_size(sz(10.5)).text_color(note ? mc : t.dim)
            .child([note, jp.variant, j.running && v !== "pending" ? `#${j.running} running` : null].filter(Boolean).join(" · "))))
          .when(RED.includes(j.c) && Boolean(j.why), (e) => e.child(div().pl(19).text_size(sz(11)).text_color(t.muted).child(this.whyLine(j))));
      }));
  }

  status(d, t) {
    const bad = d.pipelines.filter((p) => p.status !== "ok" && p.card);
    const unc = this.uncoveredCards(d, t);
    const failing = bad.reduce((a, p) => a + Math.max(1, p.card?.tests?.length ?? 0), 0);
    return v_flex().px(10).pb(14).gap(6)
      .when(bad.length > 0, (e) => e.child(this.section("Failing", t, null, t.blocked, failing)).children(bad.map((p) => this.failGroup(p, t))))
      .when(Boolean(unc), (e) => e.child(unc))
      .child(this.section("Pipelines", t, null, t.accent, d.pipelines.length))
      .children(d.pipelines.map((p) => this.pipeRow(p, t)));
  }

  // ---- autofix ----
  groups(d) {
    const by = new Map();
    for (const a of d.fix.active) {
      const k = `${a.state}|${a.group}`;
      if (!by.has(k)) by.set(k, { key: k, state: a.state, group: a.group, items: [] });
      by.get(k).items.push(a);
    }
    const rank = { awaiting_decision: 0, tracking: 1, fix_pending: 2, ci_failed: 2, pr_open: 3, proposed: 3, verified: 5, fixed_upstream: 6 };
    return [...by.values()].sort((a, b) => (rank[a.state] ?? 4) - (rank[b.state] ?? 4) || (b.items[0].updated || "").localeCompare(a.items[0].updated || ""));
  }

  fixRow(g, t) {
    const id = `f-${g.key}`, open = this.open.has(id), c = this.color(g.state, t), a = g.items[0];
    const pr = a.pr || a.fix_pr;
    return v_flex().flex_none().rounded(0)
      .child(v_flex().id(id).px(8).py(5).gap(2).rounded(0).cursor_pointer().hover((s) => s.bg(t.hover))
        .on_click((_e, cx) => this.toggle(id, cx)).when(this.navAt((_e, cx) => this.toggle(id, cx)), (e) => e.bg(t.hover))
        .child(h_flex().gap(8).items_center()
          .child(this.pill(g.state === "awaiting_decision" ? "needs your decision" : human(g.state), c, t))
          .child(div().flex_1().min_w(0).truncate().text_size(sz(12.5)).child(human(g.group) || a.test || a.sig))
          .when(g.items.length > 1, (e) => e.child(div().flex_none().text_size(sz(11)).text_color(t.dim).child(`×${g.items.length}`)))
          .child(div().w(10).flex_none().text_color(t.dim).text_size(sz(10)).child(open ? "▾" : "▸")))
        .child(div().text_size(sz(11.5)).text_color(t.dim).child(`${short(a.wf)} · #${a.last}${pr?.number ? ` · PR #${pr.number}` : ""} · ${(a.summary || "").slice(0, 120)}`)))
      .when(open, (e) => e.child(v_flex().ml(20).px(8).pb(10).pt(2).gap(6).text_size(sz(12))
        .child(div().text_color(t.foreground).child(a.summary || ""))
        .child(div().text_size(sz(11)).text_color(t.dim).child(`${human(a.kind)} · owner ${human(a.owner)} · ${a.fixable ? "fixable" : "not auto-fixable"} · streak ${a.streak} · runs #${a.first}${a.last !== a.first ? `–#${a.last}` : ""}`))
        .when(a.options.length > 0, (e) => e.child(v_flex().gap(2).text_size(sz(11.5)).child(div().text_color(t.muted).child("Options offered in Slack:"))
          .children(a.options.map((o) => div().pl(8).text_color(t.foreground).child(`• ${o}`)))))
        .child(v_flex().gap(2).text_size(sz(11)).children(g.items.map((x) =>
          div().text_color(t.muted).font_family(this.mono()).child(x.test || x.job))))
        .child(h_flex().gap(6).flex_wrap()
          .when(Boolean(pr?.url), (e) => e.child(this.link(`${id}-pr`, `${a.pr ? "Autofix PR" : "Fix PR"} #${pr.number} ↗`, pr.url, t)))
          .when(Boolean(a.url), (e) => e.child(this.link(`${id}-run`, `Run #${a.last} ↗`, a.url, t)))
          .when(Boolean(a.fix_sha), (e) => e.child(this.link(`${id}-sha`, `${a.fix_sha} ↗`, `${GH}/commit/${a.fix_sha}`, t))))));
  }

  logView(lines, t) {
    return v_flex().gap(1).p(10).font_family(this.mono()).text_size(sz(11))
      .children(lines.slice().reverse().map((l) => div().text_color(/WARN|error|FATAL|failed/i.test(l) ? t.blocked : t.muted).child(l)));
  }

  body(d, t) {
    if (this.view === "status") return v_flex().child(this.banner(d, t)).child(this.status(d, t));
    if (this.view === "fixes") {
      const counts = Object.entries(d.fix.counts).sort((a, b) => b[1] - a[1]);
      return v_flex().gap(2).p(8)
        .child(this.section("autofix", t, null, t.accent, d.fix.active.length))
        .child(div().px(6).pb(4).text_size(sz(11.5)).text_color(t.dim).child("Failures the autofix bot is tracking, newest first. Decisions are made with the buttons in Slack."))
        .child(h_flex().flex_wrap().gap_x(14).gap_y(4).px(6).pb(8).children(counts.map(([s, n]) => this.pill(`${human(s)} ${n}`, this.color(s, t), t))))
        .children(this.groups(d).map((g) => this.fixRow(g, t)))
        .when(!d.fix.active.length, (e) => e.child(div().p(8).text_color(t.dim).child("# nothing open")));
    }
    return v_flex().px(8)
      .child(this.section("watcher", t, "newest first", t.accent, d.watch_log.length))
      .child(this.logView(d.watch_log, t))
      .child(this.section("autofix", t, null, t.accent, d.fix_log.length))
      .child(this.logView(d.fix_log, t));
  }

  // vim/tmux-style status bar: [watch] 2 failing │ 6 pipelines │ last check 02:02 …… host │ watcher ok │ 19:04
  statusBar(d, t) {
    const left = [], right = [];
    if (d) {
      const bad = d.pipelines.filter((p) => p.status !== "ok");
      const tests = bad.reduce((a, p) => a + (p.card?.tests ?? []).filter((x) => this.kind(x, t)[0] !== "INFRA").length, 0);
      const age = d.tick_end ? d.now - d.tick_end : null;
      left.push(tests ? `${tests} failing` : bad.length ? `${plural(bad.length, "pipeline")} red` : "all green", plural(d.pipelines.length, "pipeline"));
      if (d.slack?.last_tick) left.push(`last check ${d.slack.last_tick.slice(11, 16)}`);
      if (this.host) right.push(this.host);
      if (age != null) right.push(age > STALE_MIN * 60 ? "watcher stopped" : "watcher ok");
    } else if (this.error) left.push("no data");
    right.push(clock());
    const segs = (xs, shrink) => xs.flatMap((s, i) => [...(i ? [div().flex_none().child(" │ ")] : []),
      shrink && i === xs.length - 1 ? div().min_w(0).truncate().child(s) : div().flex_none().child(s)]);
    return h_flex().id("sdpa-status-bar").flex_none().h(sz(22)).px(10).items_center().bg(t.raised).border_t(1).border_color(t.border)
      .text_size(sz(11)).text_color(t.dim)
      .child(div().flex_none().text_color(t.accent).child("[watch]")).child(div().flex_none().w(6))
      .child(h_flex().flex_1().min_w(0).items_center().overflow_hidden().children(segs(left, true)))
      .when(this.loading || this.jobsBusy, (e) => e.child(div().flex_none().pl(8).text_color(t.dim).frames(SPIN, 90)))
      .child(h_flex().flex_none().pl(10).items_center().children(segs(right, false)));
  }

  render(cx) { return zoomed(this.renderPanelZoom(cx)); }
  renderPanelZoom(cx) {
    // sdpa-notify bumps "sdpa.rev" when the watcher posts a changed digest.
    const rev = shared("sdpa.rev");
    if (rev !== this.rev) { if (this.rev !== undefined) this.refresh(cx); this.rev = rev; }
    const t = theme(), d = this.data;
    ALARM = t.blocked; WARN = t.working;
    this.kbOn = Boolean(this.kb?.is_focused());
    watchKb(this, this.kb, cx);
    if (this.nav.length && (this.ksel ?? 0) >= this.nav.length) this.ksel = this.nav.length - 1; // the list got shorter
    this.nav = []; // the clickable rows, filled as they draw
    const decide = d ? d.fix.active.filter((a) => a.state === "awaiting_decision").length : 0;
    // Terminal tabs: the active one in [brackets] and accent, the others plain.
    const tab = (id, label) => div().id(`tab-${id}`).px(3).py(2).rounded(0).text_size(sz(12)).cursor_pointer()
      .text_color(this.view === id ? t.accent : t.muted).when(this.view !== id, (e) => e.hover((s) => s.text_color(t.foreground)))
      .on_click((_e, cx) => { this.view = id; cx.notify(); }).child(this.view === id ? `[${label}]` : ` ${label} `);
    const btn = (id, label, tip, fn) => div().id(id).px(7).py(2).rounded(0).text_size(sz(11.5)).text_color(t.muted)
      .cursor_pointer().hover((s) => s.bg(t.hover).text_color(t.foreground)).tooltip(tip).on_click(fn).child(label);
    return v_flex().id("sdpa").size_full().min_h(0).rounded(0).overflow_hidden().bg(t.surface).border_l(1).border_color(t.border)
      .text_color(t.foreground).text_size(sz(13))
      .track_focus(this.kb).on_key_down((e, cx) => { if (this.kb.is_focused() && !e.modifiers?.platform && !e.modifiers?.alt && this.key(e.key, cx)) cx.stop_propagation(); })
      .when(this.kbOn, (e) => e.border_2().border_color(t.accent))
      .child(h_flex().h(46).flex_none().px(16).gap(4).items_center()
        .child(h_flex().gap(6).mr(8).child(div().text_size(sz(13)).text_color(t.accent).child("$")).child(div().text_size(sz(13)).text_color(t.foreground).child("sdpa watch")))
        .child(tab("status", "status"))
        .child(tab("fixes", decide ? `autofix·${decide}` : "autofix"))
        .child(tab("log", "log"))
        .child(div().flex_1())
        .child(btn("sdpa-log-term", "tail -f", "Follow the watcher log in a terminal", () => {
          // tab.new opens in the active space: on a tt_bgd box (shared home) tail there, else ssh to one.
          const tail = "tail -n 60 -F ~/.sdpa-watch/logs/today.log ~/.sdpa-fix/logs/today.log";
          const here = spaces().find((p) => p.active)?.machine;
          run("tab.new", { name: "sdpa log", argv: HOSTS.includes(here) ? ["sh", "-c", tail] : ["ssh", "-t", this.host || HOSTS[0], tail] });
        }))
        .child(btn("sdpa-refresh", this.loading || this.jobsBusy ? "⟳ …" : "⟳", "Re-read the watcher and the job results",
          (_e, cx) => { this.refresh(cx); if (this.data) this.data.jobs_age = null; this.refreshJobs(cx); cx.notify(); })))
      .when(this.kbOn, (e) => e.child(div().flex_none().px(16).pb(4).text_size(sz(11)).text_color(t.accent).child("↑↓ pick · ↵ open · ←→ tab · esc back")))
      .when(Boolean(this.error), (e) => e.child(div().px(14).py(6).text_size(sz(12)).text_color(t.blocked).border_b(1).border_color(t.border).child(this.error)))
      .child(div().id("sdpa-body").flex_1().min_h(0).overflow_y_scrollbar()
        .child(d ? this.body(d, t) : div().p(14).text_color(t.dim).child(this.loading
          ? h_flex().gap(6).items_center().child(div().text_color(t.accent).child("$")).child(`tail -f watcher.log`).child(div().text_color(t.accent).frames(SPIN, 90))
          : "# no data")))
      .child(this.statusBar(d, t));
  }
}
