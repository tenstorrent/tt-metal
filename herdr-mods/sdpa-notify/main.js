// Watches the SDPA watcher for a status change (watch.sh posts a NEW Slack message only when the
// digest changed; same-status ticks edit the old one) and tells the person: a toast that opens the
// SDPA panel, a pill floating bottom-right until they look, and a dot on the tab bar's SDPA button
// (shared "sdpa.unseen"). Lives as an invisible floating block so it runs from app start.
import { View, div } from "gpui-kit";
import { h_flex } from "gpui-base";
import { exec, theme, run, notify, layout, shared, setShared, nextCommand, machines, playSound } from "herdr";

const HOSTS = ["bgd-lab-12", "bh-qb-10"]; // shared NFS home: same files on both
const EVERY = 120000;
// Prints {ts, tick, pipes: {name: {s: status, t: [failing test labels]}}} from state.json.
const PY = `
import json, os, re
s = json.load(open(os.path.expanduser("~/.sdpa-watch/state.json")))
order = [m.groups() for m in (re.match(r'\\s*"([^"|]+\\.ya?ml)\\|([^|]+)\\|', l) for l in open(os.path.expanduser("~/.sdpa-watch/config.sh"))) if m]
out = {}
for wf, name in order:
    sm = (s.get(wf) or {}).get("summary") or ""
    first = sm.splitlines()[0] if sm else ""
    st = next((n for k, n in (("❌", "fail"), ("🟡", "error"), ("⚠️", "warn"), ("✅", "ok")) if k in first), "unknown")
    out[name] = {"s": st, "t": re.findall(r"^\\s*•\\s*\`([^\`]+)\`", sm, re.M)}
sl = s.get("_slack") or {}
print(json.dumps({"ts": sl.get("ts"), "tick": sl.get("last_tick"), "pipes": out}))
`;
const ICON = { ok: "✓", fail: "✗", warn: "!", error: "~", unknown: "·" };

function load(key) { try { return JSON.parse(localStorage.getItem(key) ?? "null"); } catch { return null; } }
function save(key, v) { try { localStorage.setItem(key, JSON.stringify(v)); } catch {} }

// What changed between two snapshots, as short lines, worst first.
function diff(a, b) {
  const worse = [], better = [];
  for (const [name, now] of Object.entries(b.pipes)) {
    const was = a?.pipes?.[name] ?? { s: "unknown", t: [] };
    if (was.s !== now.s) (now.s === "ok" ? better : worse).push(`${name}: ${ICON[was.s]} → ${ICON[now.s]}`);
    for (const t of now.t) if (!was.t.includes(t)) worse.push(`New failure in ${name}: ${t}`);
    for (const t of was.t) if (!now.t.includes(t) && now.s !== "ok") better.push(`No longer failing in ${name}: ${t}`);
  }
  return { worse, better, lines: [...worse, ...better] };
}

export function openPanel() {
  run("layout.select", { stack: "panel-body", child: "sdpa" });
  run("layout.show", { id: "panel" });
  run("sdpa-watch.digest");
  setShared("sdpa.unseen", null);
}

const find = (n, id) => !n ? null : n.id === id ? n : (n.children ?? []).map((c) => find(c, id)).find(Boolean) ?? null;

export default class SdpaNotify extends View {
  init(_props, cx) {
    this.snap = load("snap");
    cx.timer.every(EVERY, (cx) => this.check(cx));
    this.check(cx);
    // Commands (also the toast's action): open | dismiss | check | test (fake a change to try the flow).
    cx.spawn(async (cx) => {
      for (;;) {
        const c = await nextCommand();
        if (c === "open") openPanel();
        else if (c === "dismiss") setShared("sdpa.unseen", null);
        else if (c === "check") this.check(cx);
        else if (c === "test" && this.snap) {
          // Pretend the first red pipeline was green last tick.
          const fake = JSON.parse(JSON.stringify(this.snap));
          const red = Object.keys(fake.pipes).find((n) => fake.pipes[n].s !== "ok") ?? Object.keys(fake.pipes)[0];
          fake.pipes[red] = { s: "ok", t: [] }; fake.ts = "test";
          this.announce(fake, this.snap);
        }
        cx.notify();
      }
    });
  }

  check(cx) {
    if (this.busy) return;
    this.busy = true;
    cx.spawn(async (cx) => {
      try {
        const known = new Set(machines().map((m) => m.name));
        for (const on of HOSTS.filter((h) => known.has(h))) {
          let r;
          try { r = await exec("python3", ["-c", PY], { on }); } catch { continue; }
          if (r.code !== 0) continue;
          const now = JSON.parse(r.stdout);
          if (!now.ts) return;
          if (!this.snap) { this.snap = now; save("snap", now); return; } // first run: baseline, no alert
          if (now.ts !== this.snap.ts) this.announce(this.snap, now);
          else if (JSON.stringify(now.pipes) !== JSON.stringify(this.snap.pipes)) { this.snap = now; save("snap", now); }
          return;
        }
      } catch (e) { console.log(`sdpa-notify: ${e.message ?? e}`); }
      finally { this.busy = false; cx.notify(); }
    });
  }

  announce(was, now) {
    const d = diff(was, now);
    const lines = d.lines.length ? d.lines : ["Digest changed (see the panel)"];
    const bad = Object.values(now.pipes).filter((p) => p.s !== "ok").length;
    const body = lines.slice(0, 4).join("\n") + (lines.length > 4 ? `\n+${lines.length - 4} more` : "");
    notify({ title: `SDPA watch · ${now.tick ?? "new tick"}`, body, level: d.worse.length ? "warning" : "success",
      timeout: 60000, action: { name: "sdpa-notify.open" } });
    playSound(d.worse.length ? "blocked" : "done");
    setShared("sdpa.unseen", { ts: now.ts, tick: now.tick, bad, worse: d.worse.length, line: lines[0] });
    setShared("sdpa.rev", now.ts);
    if (now.ts !== "test") { this.snap = now; save("snap", now); }
  }

  render(cx) {
    const u = shared("sdpa.unseen"), t = theme();
    if (!u) return div();
    // Looking at the SDPA panel counts as seen.
    const root = layout(), panel = find(root, "panel"), body = find(root, "panel-body");
    if (panel && !panel.hidden && body?.active === "sdpa") { setShared("sdpa.unseen", null); return div(); }
    const c = u.worse ? t.blocked : t.done;
    return h_flex().id("sdpa-pill").gap(8).px(10).py(4).items_center().text_size(12).text_color(t.foreground)
      .child(div().size(6).rounded(3).flex_none().bg(c))
      .child(div().id("sdpa-pill-open").max_w(340).truncate().cursor_pointer().on_click(() => openPanel())
        .child(`SDPA ${u.tick ? u.tick.slice(11) : ""}: ${u.line}`))
      .child(div().id("sdpa-pill-view").px(6).py(1).rounded(4).text_color(t.muted).cursor_pointer().hover((s) => s.bg(t.hover).text_color(t.foreground))
        .on_mouse_down("left", (_e, cx) => cx.stop_propagation()).on_click(() => openPanel()).child("view ›"))
      .child(div().id("sdpa-pill-x").text_color(t.dim).cursor_pointer().hover((s) => s.text_color(t.foreground))
        .on_mouse_down("left", (_e, cx) => cx.stop_propagation()).on_click(() => setShared("sdpa.unseen", null)).child("×"));
  }
}
