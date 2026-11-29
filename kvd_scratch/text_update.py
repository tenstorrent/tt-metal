import json, re

S = "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad"
h = open(f"{S}/glm_kv_dispatch.html").read()


def sub(pat, new):
    global h
    h2, n = re.subn(pat, lambda _: new, h, flags=re.S)
    assert n == 1, pat
    h = h2


# state section definitions
sub(
    r'<dl class="kv">\s*<dt>layout</dt>.*?</dl>\s*<p class="note">ms, one run per case.*?</p>',
    """<dl class="kv">
      <dt>table</dt><dd>The PR build (#67644): 8 TX + 16 workers + 12 planner cores on the top 3 rows. Model-level numbers for the new layout below come with the lock-in A/B (in progress).</dd>
      <dt>new layout</dt><dd>8 port cores (one per Ethernet link) + 24 unified cores (3 per port), no planner cores. All decisions on TRISCs, BRISC/NCRISC only issue NoC transfers. Per-chip placement. Op alone, L62: <b>455 µs replayed / 512 µs routed</b> (PR layout: 496 / 563), on 32 cores instead of 36.</dd>
      <dt>in progress</dt><dd>Lock-in: make the new layout the default, remove dead experiment knobs, then exactness, determinism and a full A/B vs main on every sparse-MLA perf case (warm/long gate, real data L42-max and L58-median at 64K-512K, full and shared) on 8x4, the 4x4 carve and the 4x4 stage.</dd>
      <dt>next</dt><dd>Dispatch + SDPA co-run grid split; a faster plan op; the shared layer's pre-SDPA push.</dd>
    </dl>
    <p class="note">ms, traced, one run per case. 8x4 rows include the worker TRISC offload; carve rows are from just before it.</p>""",
)

# ops: dispatch steps
sub(
    r"<li><span><b>Planners</b>.*?</span></li>\s*<li><span><b>TX\(d, l\)</b>.*?</span></li>\s*<li><span><b>Workers W\(f, l, k\)</b>.*?</span></li>",
    """<li><span><b>Unified cores</b> (3 per port, 24 on 8x4) are the source of every row this chip owns: their TRISCs walk the chip's own rows and route (first call) or replay them; BRISC/NCRISC read each row from DRAM into class-0 staging, the packet carrying the list of chips still needing it.</span></li>
          <li><span><b>Port core P(d, l)</b>: one per direction and Ethernet link, the only fabric connection (1:1 link to core). NCRISC reads ready packets from the unified cores' staging (the slot choice runs on its TRISC); BRISC sends them into free landing slots on the neighbour and forwards credits.</span></li>
          <li><span><b>The same unified cores</b> land those packets in per-class pools. Their TRISCs decode each row (needed here? which onward ports?); BRISC/NCRISC write needed rows to the compact pages and copy the rest onward into the next port's staging as class c+1. Classes have separate pools and credits, so there is no deadlock.</span></li>""",
)

# op alone table + cost panel
sub(
    r'<div class="panel scroll">\s*<h3 style="margin-bottom:8px">Op alone \(8x4.*?</div>\s*<div class="panel" style="display:grid;gap:8px">\s*<h3>Where the cost goes</h3>.*?</dl>\s*</div>',
    """<div class="panel scroll">
      <h3 style="margin-bottom:8px">Op alone (8x4, GLM real top-k, L62, traced), µs per call</h3>
      <table>
        <tr><th class="l">layout</th><th>grid</th><th>cores used</th><th>replayed</th><th>routed</th></tr>
        <tr><td class="l">full grid (first design)</td><td>12 x 10</td><td>~80</td><td>–</td><td>619</td></tr>
        <tr><td class="l">PR: 8 TX + 16 workers + 12 planner cores</td><td>top 3 rows</td><td>36</td><td>496</td><td>563</td></tr>
        <tr><td class="l"><b>8 port + 24 unified, per-chip placement</b></td><td>top 3 rows</td><td><b>32</b></td><td><b>463</b></td><td><b>514</b></td></tr>
        <tr><td class="l"><b>8 port + 24 unified, per-chip placement</b></td><td>top 4 rows</td><td><b>32</b></td><td><b>455</b></td><td><b>512</b></td></tr>
        <tr><td class="l">8 port + 16 unified</td><td>top 2 rows</td><td>24</td><td>589</td><td>715</td></tr>
        <tr><td class="l">8 port + 16 unified</td><td>top 4 rows</td><td>24</td><td>560</td><td>675</td></tr>
        <tr><td class="l">8 port + 32 unified</td><td>top 4 rows</td><td>40</td><td>–</td><td>544</td></tr>
      </table>
      <p class="note" style="margin-top:8px">L62 tree roofline (busiest link pair at 25 GB/s per link): 274 µs, so the best is 1.66x. Replayed = a later call on the same plan (the model's usual case); routed = the first call, which also routes and records.</p>
    </div>
    <div class="panel" style="display:grid;gap:8px">
      <h3>Where the cost goes</h3>
      <dl class="kv">
        <dt>packets per port</dt><dd>Time tracks fabric packets per port, about 0.64 µs each (710 packets of ~11 rows per port per call at L62). Raising the count 65% with 4-row packets raised time 66%. Full 12-row packets are what keep a link busy.</dd>
        <dt>links</dt><dd>Busiest link ~56-60% used on the wire. Link load is balanced to 1.18x of the mean; a perfect split would put the roofline at 232 µs.</dd>
        <dt>RISCs</dt><dd>None saturated: port reader ~77% in steady state, port sender 40-45% on the fabric, unified BRISC ~57%, NCRISC ~45%.</dd>
        <dt>per row</dt><dd>~220 cycles of unified-core work per forwarded row, mostly NoC write issue (gather to DRAM + onward copy); stateful NoC APIs don't lower it.</dd>
        <dt>cores</dt><dd>2 to 3 unified cores per port: 589 to 455 µs; 4 per port is not faster. More grid room helps placement (4 rows beat 3 by 8 µs replayed).</dd>
        <dt>DRAM</dt><dd>Each needed row is written once to its compact page; landing in L1 keeps DRAM free for sparse SDPA running beside it.</dd>
      </dl>
    </div>""",
)

# layout section texts
sub(
    r'<div class="legend"><span><i class="lg g-tx"></i>TX: fabric sender.*?</div>\s*<!--LAYOUT-->',
    """<div class="legend"><span><i class="lg g-tx"></i>port core: the only fabric sender, one per Ethernet link</span>
      <span><i class="lg g-wk"></i>unified core: lands, writes needed rows, forwards, sources own rows (3 per port)</span>
      <span><i class="lg g-idle"></i>another chip's port or unified core (barrier only)</span>
      <span><i class="lg g-sdpa"></i>sparse SDPA</span><span><i class="lg g-free"></i>unused</span>
      <span><i style="border:1.5px dashed var(--ink);border-radius:50%;background:none"></i>nearest core to a port's Ethernet core</span></div>
    <!--LAYOUT-->""",
)
sub(
    r'<div class="panel" style="display:grid;gap:8px">\s*<p>Beside sparse SDPA the dispatch takes the top 3 rows.*?</dl>\s*</section>',
    """<div class="panel" style="display:grid;gap:8px">
      <p>Two core types. Each chip places its own cores (per-chip programs): its 8 port cores next to their own Ethernet
        cores (at most 6 NoC hops; a shared placement for all chips put some 14 hops away), then 3 unified cores per port
        as close to that port's Ethernet side as the grid allows. On 3 rows that uses 32 of 36 cores; beside SDPA, rows
        3-9 stay with SDPA. The best split with SDPA running is the next step.</p>
    </div>
    <dl class="kv">
      <dt>port core</dt><dd>One per direction x link. NCRISC reads ready packets out of unified cores' staging over NoC 0; its TRISC picks the next slot. BRISC sends each packet into a free landing slot on the neighbour (NoC 1 to the Ethernet core) and forwards landing credits.</dd>
      <dt>unified core</dt><dd>TRISCs: route or replay own rows, decode landed packets and build onward entries. BRISC/NCRISC: read own rows from DRAM into staging, write needed rows to compact pages, copy onward rows into the next port's staging, return credits. Every row move, even inside one core's L1, is a NoC write.</dd>
    </dl>
  </section>""",
)

# replace in-progress section
sub(
    r'<section id="progress">.*?</section>',
    """<section id="progress">
    <div class="eyebrow">Plan</div>
    <h2>Next steps, in order</h2>
    <div class="panel scroll"><table>
      <tr><th class="l">step</th><th class="l">what</th><th class="l">status</th></tr>
      <tr><td class="l">1</td><td class="l">Lock in 8 port + 24 unified as the default, remove dead knobs; exactness, determinism, A/B vs main on every case (8x4, carve, 4x4 stage)</td><td class="l"><span class="pill even">running</span></td></tr>
      <tr><td class="l">2</td><td class="l">Dispatch and sparse SDPA together: best grid split</td><td class="l">next</td></tr>
      <tr><td class="l">3</td><td class="l">Plan op faster than the existing one (main #67166: 117 µs; ours: 198 µs)</td><td class="l">queued</td></tr>
      <tr><td class="l">4</td><td class="l">Shared layer's push before SDPA: too expensive for what it moves</td><td class="l">queued</td></tr>
    </table></div>
    <dl class="kv">
      <dt>measured, no gain</dt><dd>Moving port CPU work to TRISCs beyond the slot choice; credits sent sooner or carried in data packets; posted DRAM writes; reshuffling L1 between pools and staging; deepest trees first; draining several slots per class per pass; stateful NoC writes; a dedicated pickup RISC; high_bw_all_gather-style greedy port placement; 4 unified cores per port; last-hop rows written straight to DRAM (fabric scatter carries at most 4 rows, so packets rose 65% and time 66%).</dd>
    </dl>
  </section>""",
)

# issues
d = {
    "issues": [
        [
            "high",
            "Lock-in A/B pending",
            "The new layout is measured op-alone (L62, 8x4) only; model-level A/B on every case and mesh is running.",
        ],
        [
            "high",
            "1.66x the link roofline",
            "Time follows packets per port (~0.64 µs each); no RISC or link is saturated. Fewer, fuller packets is the remaining lever.",
        ],
        ["high", "Plan op slower than main's", "198 vs 117 µs (main's five-RISC plan, #67166)."],
        ["med", "Pre-SDPA push on shared layers costs too much", "Queued after the plan op."],
        [
            "med",
            "Per-chip programs in the model",
            "The best placement is per chip; the model's single-program call needs to take it (part of lock-in).",
        ],
        [
            "low",
            "Full layer's own KV is still a whole-prefix gather",
            "Out of scope: the full layer doesn't know its indices until top-k finishes.",
        ],
    ]
}
sub(r"const DATA = /\*DATA\*/.*?/\*END\*/;", "const DATA = /*DATA*/" + json.dumps(d) + "/*END*/;")
h = h.replace(
    'Draft PR\n      <a href="https://github.com/tenstorrent/tt-metal/pull/67644">#67644</a>',
    'Draft PR\n      <a href="https://github.com/tenstorrent/tt-metal/pull/67644">#67644</a>',
)
open(f"{S}/glm_kv_dispatch.html", "w").write(h)
print("ok")
