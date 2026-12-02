// SDPA autofix dialog, opened from a failure card in the SDPA panel (props().f = the failure).
// Checks which of your machines can run the failing job (the hardware its SKU needs vs what you
// hold: IRD reservations, Exabox allocations, connected Herdr machines, and how busy each is),
// then starts a fix session there: a fresh worktree off main with its build, a Claude tab given a
// brief of the failure, and a Doing task linked to that space (~/.local/bin/sdpa-autofix).
import { View, div } from "gpui-kit";
import { v_flex, h_flex } from "gpui-base";
import { exec, theme, machines, spaces, agents, props, closeOverlay, openOverlay, run, appHome, writeTextFile, home, settings } from "herdr";

const ALARM = "#ff2d2d", OK = "#3ddc84", CLOSE = "#ffb020";

// What hardware a CI SKU needs.
const NEEDS = [
  [/^bh_sc4/, { kind: "galaxy", count: 4, label: "4 Blackhole Galaxies (SC4)" }],
  [/^bh_(sc\d|galaxy)/, { kind: "galaxy", count: 1, label: "a Blackhole Galaxy" }],
  [/^bh_quietbox/, { kind: "qb", label: "a 4-chip Blackhole box (QuietBox 2)" }],
  [/^bh_loudbox/, { kind: "lb", label: "a LoudBox (8× p150)" }],
  [/^bh_p1/, { kind: "bh1", label: "one Blackhole card" }],
  [/^sim_/, { kind: "sim", label: "any machine (simulator)" }],
  [/^wh_galaxy/, { kind: "whglx", label: "a Wormhole Galaxy" }],
  [/^wh_/, { kind: "wh", label: "a Wormhole card" }],
];
// A Blackhole test that uses one chip runs on any Blackhole box: one chip of a QuietBox is enough,
// whatever SKU CI ran it on. Judged from the SKU, the job and the test names.
const ONE_CHIP = /single[-_ ]?(chip|card|device)|\b1[-_ ]?(chip|card|dev)\b|\b1x1\b|unit[-_ ]?tests?|ops?-unit|op tests|\bsdpa group\b|single_card/i;
function oneChip(f) {
  if (!/^bh_/.test(f.sku || "")) return false;
  if (/^bh_p1/.test(f.sku)) return true;
  if (/\b(\d+)x(\d+)\b/.test(f.test || "") && !/\b1x1\b/.test(f.test || "")) return false;
  return ONE_CHIP.test(`${f.job ?? ""} ${f.test ?? ""}`);
}
const needOf = (sku) => NEEDS.find(([re]) => re.test(sku || ""))?.[1] ?? { kind: "any", label: sku ? `${sku} hardware` : "unknown hardware" };

// What a machine is, from its name.
function kindOf(name) {
  if (/glx|galaxy/.test(name)) return ["galaxy", "Blackhole Galaxy (32 chips)"];
  if (/^bh-qb-/.test(name)) return ["qb", "QuietBox (4× Blackhole p150b)"];
  if (/^bh-lb-/.test(name)) return ["lb", "LoudBox (8× Blackhole p150)"];
  if (/^(wh|t3k|n300|n150)/.test(name)) return ["wh", "Wormhole"];
  return ["cpu", "no Tenstorrent cards known"];
}

// How well a machine fits: [rank 0 best, verdict, note].
function fit(need, mk) {
  const yes = (note) => [0, "yes", note], close = (note) => [1, "close", note], no = (note) => [3, "no", note];
  if (need.one) {  // a 1-chip Blackhole test: a QuietBox chip is enough; keep the bigger boxes for what needs them
    if (mk === "qb") return yes("1-chip test: runs on one QB chip");
    if (mk === "lb") return yes("1-chip test: runs on one LoudBox chip");
    if (mk === "galaxy") return [1, "yes", "1-chip test: a QB would do; this uses 1 of 32 Galaxy chips"];
  }
  switch (need.kind) {
    case "galaxy": return mk !== "galaxy" ? no("needs a Galaxy") : need.count > 1 ? close("you hold 1 Galaxy, the job uses 4: only its single-Galaxy part can run") : yes("same hardware as CI");
    case "qb": return mk === "qb" ? close("4 Blackhole chips like QB2 (p150b cards instead of P300)") : mk === "lb" ? close("8 chips; QB2 tests expect 4") : no("needs 4 Blackhole chips");
    case "lb": return mk === "lb" ? yes("same hardware as CI") : mk === "qb" ? close("4 of the 8 chips") : no("needs a LoudBox");
    case "bh1": return mk === "qb" || mk === "lb" ? yes("has Blackhole p150 cards") : mk === "galaxy" ? close("Galaxy chips, not a p150 card") : no("needs a Blackhole card");
    case "sim": return mk === "cpu" ? yes("simulator runs anywhere") : yes("simulator runs anywhere (cards not needed)");
    case "wh": case "whglx": return mk === "wh" ? yes("Wormhole") : no("needs Wormhole");
    default: return mk === "cpu" ? no("unknown hardware") : close("check the SKU");
  }
}

const slug = (s) => (s || "fix").toLowerCase().replace(/\[.*$/, "").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 32) || "fix";
const left = (s) => !s ? null : s === "UNLIMITED" ? "no time limit" : s.replace(/^(\d+)-(\d+):.*/, "$1d $2h left").replace(/^(\d+):(\d+):\d+$/, "$1h $2m left");

export default class SdpaAutofix extends View {
  init(_props, cx) {
    this.f = props()?.f ?? {};
    this.need = needOf(this.f.sku);
    this.one = oneChip(this.f);
    if (this.one) this.need = { ...this.need, one: true, label: `1 Blackhole chip (CI ran it on ${this.need.label})` };
    this.res = {}; this.repo = {}; this.loaded = false; this.pick = null; this.error = null;
    cx.spawn(async (cx) => {
      // Reservations: IRD and Exabox (the same tools the Machines sidebar uses).
      for (const [bin, parse] of [["herdr-ird", (r) => r.map((x) => [x.MACHINE, { system: "IRD", left: left(x["TIME LEFT"]) }])],
        ["herdr-exabox", (r) => r.flatMap((x) => String(x.nodes).split(",").map((n) => [`exabox-${n}`, { system: "Exabox", left: left(x.left),
          idle: x.idle?.[n]?.min }]))]]) {
        try {
          const r = await exec(`${home()}/.local/bin/${bin}`, ["list"]);
          for (const [m, v] of parse(JSON.parse(r.stdout))) this.res[m] = v;
        } catch {}
      }
      // The tt-metal checkout on each machine: from its worktree spaces, else the usual places.
      for (const m of this.mine()) {
        const wt = spaces().filter((s) => s.machine === m.name).map((s) => /^(.*)-wt\/[^/]+$/.exec(s.folder || "")?.[1]).find(Boolean);
        if (wt) { this.repo[m.name] = wt; continue; }
        try {
          const r = await exec("sh", ["-c", 'for d in /localdev/$USER/metal1 /localdev/$USER/tt-metal $HOME/tt-metal; do [ -d "$d/.git" ] && echo "$d" && break; done'], { on: m.name });
          this.repo[m.name] = r.stdout.trim() || null;
        } catch { this.repo[m.name] = null; }
      }
      this.loaded = true;
      const best = this.rows().find((r) => this.can(r));
      this.pick = best?.name ?? null;
      cx.notify();
    });
  }

  can(r) { return r.fit[1] !== "no" && Boolean(r.repo) && Boolean(r.res); }

  mine() { return machines().filter((m) => m.name && !m.temporary && m.layout !== "unavailable"); }

  rows() {
    return this.mine().map((m) => {
      const [mk, desc] = kindOf(m.name), res = this.res[m.name];
      const spaceIds = new Set(spaces().filter((s) => s.machine === m.name).map((s) => s.id));
      const busy = agents().filter((a) => spaceIds.has(a.space) && a.status === "working").length;
      return { name: m.name, mk, desc, res, busy, repo: this.repo[m.name], fit: fit(this.need, mk) };
    }).sort((a, b) => a.fit[0] - b.fit[0] || (b.res ? 1 : 0) - (a.res ? 1 : 0) || a.busy - b.busy);
  }

  brief(m, name) {
    const f = this.f, row = this.rows().find((r) => r.name === m);
    return [
      `# SDPA watch autofix: ${f.test}`,
      "",
      "The SDPA watcher (Slack #sdpa-watch) found this CI failure on main. Find out why it fails and fix it if you can.",
      "",
      `- Pipeline: ${f.pipeline} (${f.wf}), run #${f.run}: ${f.runUrl ?? ""}`,
      `- Job: ${f.job ?? "not identified"}${f.sku ? ` [${f.sku}]` : ""}${f.jobUrl ? `\n  log: ${f.jobUrl}` : ""}`,
      `- Test: ${f.test}`,
      `- What failed: ${f.why}`,
      "",
      "## What is known",
      f.text ? f.text : "(the digest has no analysis for it)",
      f.likely ? `\nLikely cause (watcher): ${f.likely}` : "",
      f.notes?.length ? `\nAutofix bot notes: ${f.notes.join("; ")}` : "",
      "",
      "## This machine",
      `${m}: ${row?.desc ?? ""}. CI ran it on ${f.sku ?? "unknown"} (${this.need.label}): ${row?.fit[2] ?? ""}.`,
      this.one ? `\nThe watcher judged this a 1-chip test, so it is run on this machine even though CI used ${f.sku}. Check that first: if the test opens more than one device (a mesh, CCL, fabric), stop and say it needs the CI hardware. Otherwise run it on one chip (TT_VISIBLE_DEVICES=0), and if it passes here but fails in CI, say what differs (chip, harvesting, firmware, the SKU's settings).` : null,
      "",
      "## What to do",
      `1. This worktree (${name}) is fresh off origin/main. Its build runs in the first tab of this Herdr space and ends with "=== ${name} setup finished, exit N ===". Wait for it (python_env/ and build/ exist, the line is printed), then \`source python_env/bin/activate\`.`,
      "2. Find the CI command: the job is defined in tests/pipeline_reorg/*.yaml (search for the job name). Run the failing part on this machine, narrowed with -k to the failing test.",
      "3. If it reproduces, find the root cause and fix it, then rerun to verify. For a perf gate, report measured vs the band over 3 runs; if the code got faster and only the baseline is stale, propose the new baseline with the numbers.",
      "4. If it does not reproduce, say so with the numbers, and whether it looks like a flake, infra, or specific to the CI hardware.",
      "5. Do not push, open a PR, or post anywhere without asking me first. Keep the session board current (`board goal` now, `board now` at the end of every turn).",
      "",
      "Finish with a short summary: reproduced or not, root cause, the fix, and how you verified it.",
    ].filter((l) => l !== null).join("\n");
  }

  async start(cx) {
    const m = this.pick, row = this.rows().find((r) => r.name === m);
    if (!m || !row?.repo) return;
    this.starting = true; cx.notify();
    try {
      const name = `sdpa-fix-${slug(this.f.test)}`;
      const dir = `${appHome()}/data/sdpa-autofix`, file = `${dir}/${name}.md`;
      await exec("mkdir", ["-p", dir]);
      await exec("rm", ["-f", file]);
      await writeTextFile(file, this.brief(m, name), null);
      const title = `Autofix ${this.f.test} (${this.f.pipeline} #${this.f.run})`;
      const q = (s) => `'${String(s).replace(/'/g, "'\\''")}'`;
      const line = `${home()}/.local/bin/sdpa-autofix ${q(m)} ${q(row.repo)} ${q(name)} ${q(file)} ${q(title)}`;
      const local = spaces().find((s) => !s.machine && /sdpa/i.test(s.name)) ?? spaces().find((s) => !s.machine);
      run("tab.new", { name: "autofix setup", space: local?.id, argv: ["bash", "-lc", `${line}; echo; echo "(finished, exit $?) press Enter to close"; read`] });
      closeOverlay(props()?.overlay);
    } catch (e) { this.error = String(e.message ?? e); this.starting = false; cx.notify(); }
  }

  reserve(kind) {
    closeOverlay(props()?.overlay);
    if (kind === "galaxy") openOverlay({ mod: "exabox-board", kind: "dialog", width: 1040, height: 780 });
    else openOverlay({ mod: "ird-reserve", kind: "dialog", width: 640, height: 620 });
  }

  render(cx) {
    const t = theme(), f = this.f, rows = this.loaded ? this.rows() : [];
    const usable = rows.filter((r) => this.can(r));
    const pick = rows.find((r) => r.name === this.pick);
    const btn = (id, label, on, primary, enabled = true) => div().id(id).px(12).py(6).rounded(6).text_size(12.5).font_semibold()
      .bg(primary ? (enabled ? ALARM : t.raised) : t.raised).text_color(primary ? "#ffffff" : t.foreground)
      .border_1().border_color(primary ? (enabled ? ALARM : t.border) : t.border)
      .when(enabled, (e) => e.cursor_pointer().hover((s) => s.opacity(0.85)).on_click(on))
      .when(!enabled, (e) => e.opacity(0.5)).child(label);
    const mark = { yes: ["✓", OK], close: ["≈", CLOSE], no: ["✗", t.dim] };
    return v_flex().id("sdpa-autofix").size_full().bg(t.popover).text_color(t.foreground).text_size(13)
      // what is broken
      .child(v_flex().px(18).py(14).gap(5).bg("#4a0d10").border_b(2).border_color(ALARM)
        .child(h_flex().gap(8).items_center()
          .child(div().flex_none().px(6).py(1).rounded(4).bg(ALARM).text_color("#000000").text_size(10.5).font_semibold().child("AUTOFIX"))
          .child(div().flex_1().min_w(0).font_family(settings().font_family ?? "JetBrains Mono").font_semibold().text_size(14).text_color("#ffffff").child(f.test ?? "")))
        .child(div().text_size(13).font_semibold().text_color("#ffffff").child(f.why ?? ""))
        .child(div().text_size(11.5).text_color("#ffffffa0").child(`${f.pipeline} #${f.run}${f.job ? ` · ${f.job}` : ""}`)))
      .child(v_flex().flex_1().min_h(0).overflow_y_scrollbar().px(18).py(12).gap(10)
        .child(h_flex().gap(6).items_center().text_size(12.5)
          .child(div().text_color(t.dim).child("Needs"))
          .child(div().font_semibold().child(this.need.label))
          .when(Boolean(f.sku), (e) => e.child(div().px(5).rounded(4).bg(t.raised).border_1().border_color(t.border).text_size(11).text_color(t.muted).child(f.sku)))
          .when(this.one, (e) => e.child(div().px(6).rounded(4).bg(OK).text_color("#000000").text_size(10.5).font_semibold().child("1 CHIP · QB OK"))))
        .child(div().text_size(11).font_semibold().text_color(t.dim).child("YOUR MACHINES"))
        .when(!this.loaded, (e) => e.child(div().text_color(t.dim).text_size(12).child("Checking your reservations and machines…")))
        .children(rows.map((r) => {
          const can = this.can(r), [m, mc] = can ? mark[r.fit[1]] : mark.no, on = this.pick === r.name;
          const facts = [r.desc, r.res ? `yours (${r.res.system}${r.res.left ? `, ${r.res.left}` : ""})` : "not reserved by you"].join(" · ");
          const busy = [r.busy ? `${r.busy} agent${r.busy === 1 ? "" : "s"} working there` : null,
            r.res?.idle != null && r.res.idle < 10 ? "its devices are in use right now" : null].filter(Boolean).join(" · ");
          return v_flex().id(`m-${r.name}`).px(10).py(8).gap(3).rounded(7).border_1()
            .border_color(on ? mc : t.border).bg(on ? mc + "1a" : t.surface)
            .when(can, (e) => e.cursor_pointer().hover((s) => s.bg(mc + "22")).on_click((_e, cx) => { this.pick = r.name; cx.notify(); }))
            .when(!can, (e) => e.opacity(0.6))
            .child(h_flex().gap(8).items_center()
              .child(div().w(14).flex_none().font_semibold().text_size(14).text_color(mc).child(m))
              .child(div().flex_1().min_w(0).font_semibold().child(r.name))
              .child(div().flex_none().text_size(11.5).font_semibold().text_color(can ? mc : t.dim).child(r.res || r.fit[1] === "no" ? r.fit[2] : "not yours")))
            .child(div().pl(22).text_size(11.5).text_color(t.muted).child(facts))
            .when(Boolean(busy) && r.fit[1] !== "no", (e) => e.child(div().pl(22).text_size(11.5).font_semibold().text_color(CLOSE)
              .child(`⚠ Busy: ${busy}. A test there can collide with it.`)))
            .when(can, (e) => e.child(div().pl(22).text_size(11).text_color(r.repo ? t.dim : ALARM)
              .child(r.repo ? `worktree off main in ${r.repo}-wt/` : "no tt-metal checkout found there")));
        }))
        .when(this.loaded && !usable.length, (e) => e.child(v_flex().px(12).py(10).gap(8).rounded(7).bg("#4a0d10").border_1().border_color(ALARM)
          .child(div().font_semibold().text_color("#ffffff").child(`You don't hold ${this.need.label}. Reserve one, then open Autofix again.`))
          .child(h_flex().gap(8)
            .child(btn("res-glx", "Reserve a Galaxy (Exabox)…", () => this.reserve("galaxy"), false))
            .child(btn("res-ird", "Reserve an IRD machine…", () => this.reserve("ird"), false)))))
        .when(Boolean(this.error), (e) => e.child(div().text_color(ALARM).text_size(12).child(this.error))))
      .child(h_flex().px(18).py(12).gap(8).items_center().border_t(1).border_color(t.border)
        .child(div().flex_1().min_w(0).text_size(11.5).text_color(t.dim)
          .child(pick ? `New worktree + build on ${pick.name}, a Claude session with the failure brief, and a Doing task.` : this.loaded ? "Pick a machine that can run it." : ""))
        .child(btn("cancel", "Cancel", () => closeOverlay(props()?.overlay), false))
        .child(btn("start", this.starting ? "Starting…" : pick ? `Start on ${pick.name}` : "Start", (_e, cx) => this.start(cx), true, Boolean(pick?.repo) && !this.starting)));
  }
}
