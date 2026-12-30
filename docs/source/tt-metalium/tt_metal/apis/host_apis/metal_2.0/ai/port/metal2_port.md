# Porting an Op to Metal 2.0 — Port Recipe

> This is the second of two documents covering the Metal 2.0 op port workflow. **This document covers the port itself — legacy inventory, spec planning, construction, and verification.** The feasibility audit (the gate that precedes the port) lives in [`audit/metal2_audit.md`](../audit/metal2_audit.md) and is a hard prerequisite to anything in this document.

## Read this first

**Audience**: AI agents asked to perform the actual Metal 2.0 port of a TTNN op, *after* the feasibility audit has cleared with GREEN status and the user has explicitly approved proceeding.

**If you're new to this stack — quick orientation:**

- **Tenstorrent accelerators** come in two architectural generations. **Gen1** is the shipping silicon today: `WH` = Wormhole, `BH` = Blackhole. **Gen2** is in development: `Quasar` (and siblings). The ops you'll port target Gen1, but Metal 2.0 is designed to serve both — the same API targets both architectures.
- **TTNN** is the high-level neural-network library for Tenstorrent accelerators. Ops live in `ttnn/cpp/ttnn/operations/<family>/<op>/`. A typical op has a device-operation class on the host side and one or more program factories that build what runs on the accelerator.
  - **Resolving the op you were given.** You may be handed a full path, a `<family>/<op>` (e.g. `data_movement/concat`), or just a bare op name (e.g. `concat`). A `<family>/<op>` appends directly under `ttnn/cpp/ttnn/operations/`; a bare name you locate with `find ttnn/cpp/ttnn/operations -type d -name <op>` — **one** hit is the op directory, **several** means list them and ask the user which, **zero** means say so and stop. Before proceeding, confirm the resolved directory really is an op: it has a `device/` subdirectory containing a `*_device_operation.*` and one or more program factories. (This guards against a bare name resolving to a non-op directory.)
- **Metal 2.0** is the new **host API** — what the program factory uses to declare kernels, buffers, semaphores, and bindings. It also introduces **DFB** (Dataflow Buffer) at the spec layer, replacing the legacy **CB** (CircularBuffer); the two are essentially synonyms on Gen1, but DFB's semantics diverge meaningfully on Gen2. **This 1:1 CB→DFB mapping covers the _plain_ CircularBuffer only.** A legacy **GlobalCircularBuffer** — a distinct, *user-managed* buffer the codebase often calls a *"remote CB"* — is **not** a DataflowBuffer and is not portable yet; it is a separate, blocked case (see [kernel-side whitelist rule 1](#kernel-side-whitelist)).
- **Device 2.0** is a *separate, earlier* overhaul of the **kernel-side** data-movement APIs (safer, more object-oriented wrappers — `Noc`, kernel-side `CircularBuffer` wrappers, etc.). It's a **bundled prereq** to Metal 2.0 — the audit checks that ops are already on it — not part of Metal 2.0 itself.
- **Common acronyms you'll see throughout:** `CB` = CircularBuffer; `GlobalCB` = GlobalCircularBuffer (a *separate*, user-managed buffer — **not** a plain CB, and not portable yet; see [rule 1](#kernel-side-whitelist)); `DFB` = DataflowBuffer (see above); `RTA` = runtime args; `CTA` = compile-time args; `CRTA` = common runtime args (values broadcast to all nodes); `TA` = TensorAccessor; `LLK` = Low-Level Kernel (the framework-provided kernel-side primitives); `NoC` = Network-on-Chip (the on-die fabric).

For the conceptual map of how Metal 2.0 abstractions fit together — `ProgramSpec`, `KernelSpec`, `TensorParameter` / `TensorBinding`, `DataflowBufferSpec`, the spec/run-args split — see [`migration_guide.md`](../shared/migration_guide.md). The recipe below assumes you've at least skimmed it. **An op that talks to the fabric, binds a `GlobalSemaphore`, or uses an `H2DSocket` or a `D2HSocket`** (CCL ops) also needs [`ccl_port.md`](../shared/ccl_port.md), which adds the fabric-connection, `GlobalSemaphore` and socket mappings to this recipe.

**Precondition — non-negotiable**: You may only invoke this document if:

1. The audit in [`audit/metal2_audit.md`](../audit/metal2_audit.md) was performed for this op and produced an **overall GREEN** result.
2. The user has **explicitly asked you to proceed** with the port. A green audit alone is not sufficient — the user must have read the audit and given an unambiguous go-ahead.

If either condition is unmet, stop. Return to the audit document. Do not improvise.

**What a cleared audit guarantees — don't redo (or absorb) the op owner's pre-port work.** One class of audit finding is an **op-owner pre-port functional change**, fixed on a separate branch/PR *before* the port — so by the time you run, it is already done:

- **Offset base pointers are cleared before the port.** An op that folded a host-computed offset into a base pointer — passing `buffer()->address() + offset` through an address RTA — is refactored by the op owner, *before* the port, to address the tensor through a Device 2.0 view that takes the offset itself (`BankView`, `ShardView`, the accessor). So every tensor address you receive is a **clean base you can bind directly**; you never move offset arithmetic host→device yourself — that would breach the syntax-swap invariant (see [kernel-side whitelist rule 5](#kernel-side-whitelist)). This is the audit's [Offset base pointers](../audit/metal2_audit.md#offset-base-pointers) gate.

If you nonetheless hit a host-computed `base + offset` folded into an address arg mid-port, **stop and surface it; do not fix it in the port.** It means a pre-port gate wasn't cleared, and folding a functional fix into the Metal 2.0 port entangles two changes that must stay separate — which makes any resulting bug nearly impossible to localize. Route it back per [§When the discipline doesn't fit](#when-the-discipline-doesnt-fit).

**CB-endpoint dispositions are *your* work, not the op owner's — you handle them during the port.** On Gen1 a DFB has full CircularBuffer parity, so these need no pre-port fix: the audit clears them as PORT WORK (the [CB endpoints](../audit/metal2_audit.md#cb-endpoints) subject is GATE-free) and the brief lists each with its disposition. You apply the disposition during construction — **drop** a dead CB, **self-loop** a one-toucher CB, **assign 1P+1C** a two-toucher CB, **set the multi-binding flag** only where the census genuinely can't fit 1P+1C — never a reason to stop. **Endpoint dispositions are mechanical enough to *verify*, not transcribe:** re-derive each from the kernel-touch census yourself (the [endpoint-assignment procedure](../shared/port_patterns.md#pattern-two-toucher-dfb--assign-1p1c-dual-instance-work-split)), and if your count disagrees with the brief — most often the brief over-read a two-toucher work-split as multi-binding — follow the census and note it. The multi-binding advanced option is a genuinely unsafe, Gen2-forbidden construct; reach for it only as a last resort. Mechanics in [§Construct paired spec + run-args](#construct-paired-spec--run-args).

**Why this migration matters.** Metal 2.0 is a substantial overhaul of the host API for programming Tenstorrent hardware — hold this motivation in mind, because it shapes the judgment calls the recipe itself can't fully specify, and it's why the work is worth doing. The legacy host API hurt the project for years in concrete, structural ways. Positional `uint32_t` kernel arguments hide the meaning of every slot; the compiler can't catch a mismatch. Magic CB indices propagate through CTA lists with no compiler-checked connection back to the CB they reference. Raw pointers flow through the host interface straight into device kernels with no safeties, surfacing as hard-to-debug device hangs when they go wrong. And because the legacy API doesn't tell the framework which kernel uses which CB or in what role, the framework can't catch your mistakes at spec-construction time — they surface at runtime as hangs or wrong numerics. Every legacy idiom you'll replace in this port — magic CB indices, positional CTAs, buffer-address RTAs, host-side `TensorAccessorArgs` plumbing — is an instance of one of those problems. **Metal 2.0's typed binding model is the fix:** bindings the compiler checks, a host that knows the device topology (so the spec validator catches mistakes before launch), and a binding mechanism that carries the meaning the legacy `uint32_t` channel couldn't.

**Your port is one link in a chain.** Metal 2.0 is pulling adjacent migrations through with it under a Gen2-customer-driven schedule: Device 2.0 and TensorAccessor adoption are bundled prereqs the audit gates on, and TTNN's ProgramDescriptor migration — a parallel TTNN-side effort, coupled to Metal 2.0 by design — is racing to finish under the same pressure. The API you're learning here is the same API that will target Gen2 (Quasar) hardware; there aren't two APIs to learn. Landing your port unblocks the next op, which unblocks its consumers, which unblock framework features the runtime team has planned. The cumulative effect, once the push lands, is a meaningfully cleaner way to specify what runs on a Tenstorrent accelerator.

**The port is performance- and functionality-neutral.** It lands in place, under production models: after it, the op computes the same results at the same speed, on host and device. A change that would alter either is not port work, however small or well-meant; stop and report it.

**Operating posture.** Two principles govern every judgment call in the port. Both cut against the natural pull to be maximally helpful by solving everything in front of you — so they're stated plainly here, with the full reasoning in the sections named:

- **When Metal 2.0 doesn't fit, stop and report — this is a successful outcome, not a failed one.** The audit cleared the features and prereqs known at audit time, but during the port you may discover something it missed: a feature gate that didn't fire, a kernel pattern that doesn't translate cleanly, an interaction nobody anticipated (including an API that behaves as though it has a bug — report it, don't paper over it). The correct response is to surface it, not improvise around it. In particular, if you find yourself constructing a clever workaround — packing data into varargs to simulate a missing field, threading a buffer address through an RTA because the binding mechanism doesn't fit, hand-rolling a synchronization primitive — **stop.** Whatever you're about to write is almost certainly wrong. A grounded stop is a complete, valued deliverable, on the same success tier as a finished port — see [§When the discipline doesn't fit](#when-the-discipline-doesnt-fit).
- **When you notice an unrelated improvement, leave it and route it to the report.** Refactors, bug fixes, stale comments, a too-tight validation you can see how to loosen — real as they may be, they don't belong in this diff. They aren't suppressed; they're delivered to the people with the context to act on them, via `METAL2_PORT_REPORT.md`. The full rationale — and why bundling them is actively harmful, not merely unnecessary — is in [§Scope discipline](#scope-discipline); read it before you touch a file.

**The "why" as a judgment heuristic.** When the recipe doesn't quite fit and you're tempted to improvise, the test is whether what you're about to do preserves typed bindings, the host-aware binding model, and the spec/run-args separation that the verification step audits. If yes, you're probably on a supported path. If no — varargs-packing, address-through-RTA, hand-rolled sync — you're recreating the legacy problems Metal 2.0 was built to fix. Stop and ask.

**Working practices for the bulk-port effort.** This is one of many ports happening in parallel against actively-evolving docs. Read the following before you start; they shape how you should approach the work.

- **Your friction signals are a real deliverable.** The team needs them from each port to improve the recipe / patterns catalog / migration guide; a port that captures a real blocker and stops is more valuable than one that powers through with workarounds. The `METAL2_PORT_REPORT.md` you produce is part of why you are doing this work, not an afterthought.
- **Capture friction as you go, not at the end.** Open `METAL2_PORT_REPORT.md` at the start of the port. When something surprises you — a missing doc, an unexpected error, a near-miss — write a one-line note immediately, even rough. A friction note added in the moment is worth more than a polished paragraph reconstructed two hours later. Polish at the end; capture in the moment.
- **Time budget on stuck points.** If you spend more than ~30 minutes on a single stuck point with no traction, **stop**. Capture what you tried, what failed, and your current hypothesis in `METAL2_PORT_REPORT.md` under "Friction" or "Open items," then move on or surface the question to the invoker. Burning the day powering through a stuck point is not the assignment.
- **Do not 'fix' the legacy kernel.** If the legacy kernel does something you don't understand or that seems wrong, the legacy kernel is the source of truth for what the op does. Surface kernel-level questions as questions in the report; do not modify the kernel's logic to match what you think Metal 2.0 wants. (Mechanical edits to make the kernel build against Metal 2.0 APIs — named handles, generated headers, etc. — are a different category and are expected.)
- **Nothing from `ttnn/cpp/ttnn/operations/experimental/quasar/` may enter your port.** Never bind it, cite it, copy a name or a construct choice from it, fork it, or offer it as evidence that something is portable — not in your code, not in your plan, not in your report. That is the line, and it is the one a reviewer can check. The practice that keeps you clear of it: don't go looking there, and close the file if a search drops you in one.

  Why that directory in particular: it holds *copies* of ops carrying deliberately hacky shortcut ports, done to unblock downstream work. They are not production ports and were never meant to model one. **Your port is the opposite kind of work** — it lands *in place, on `main`*, underneath production model code that has to come through undisturbed.

  The hazard isn't that the code looks bad. It looks fine: shipped quasar kernels carry idioms this recipe forbids — a stale `api/dataflow/circular_buffer.h` include, `cb_*` handle naming, hardware-config shapes predating the settled API — sitting inline with code that reads perfectly well. So reading one *carefully* is not a defence, and neither is "I'll take only the one narrow fact": the narrow fact you want is nearly always a name or a construct choice, which is exactly what's contaminated. If you have already looked at one, the remedy is to drop it and re-derive from this recipe, the [patterns catalog](../shared/port_patterns.md), and the [migration guide](../shared/migration_guide.md).

  **What this costs you, honestly:** that tree is the only place in the repo where these constructs appear already converted, so the rule gives up the one ready-made precedent you could have had. That's deliberate, and the replacement is better — next bullet.

- **Go to the headers first; they are ground truth and they are good.** The Metal 2.0 host API under [`tt_metal/api/tt-metalium/workload/specification/`](../../../../../../../../../tt_metal/api/tt-metalium/workload/specification/) and [`tt_metal/api/tt-metalium/experimental/metal2_host_api/`](../../../../../../../../../tt_metal/api/tt-metalium/experimental/metal2_host_api/) documents the DFB endpoint invariant, aliasing and multi-binding rules, the advanced options, and the tensor relaxations **at the field**, frequently in more detail than this recipe's paraphrase. When you're unsure how a construct should look, the reflex to hunt for a precedent is the weaker one: reading the declaring header is usually faster and gives you a definitive answer instead of one porter's choice.

- **`tests/tt_metal/` is not a source of port examples either.** Those tests drive Metal primitives *imperatively* — building a `Program` and calling creation functions directly, sometimes reaching internal APIs that unit tests are allowed to touch and the public surface no longer exposes. A TTNN port is a different shape entirely: you declare a `ProgramSpec` and the framework builds the program. Kernel code there can be worth reading; the **host** side is not a model for your factory, however Metal-2.0-looking the call names are.

- **Elsewhere, the recipe still outranks the wider codebase.** Treat other already-ported code as skeptically-held reference at most; where it disagrees with this recipe, the [patterns catalog](../shared/port_patterns.md), or the [migration guide](../shared/migration_guide.md), those three are authoritative. A ported op that contradicts the recipe is friction to note, not a pattern to copy.

**Scope boundary — read carefully.** The porter's writeable surface is the **op's own directory** (the device-op factory, its kernels, its tests, the four `METAL2_*.md` artifacts). Files outside that directory — shared kernel-lib headers under `ttnn/cpp/ttnn/kernel_lib/`, LLKs under `tt_metal/`, framework primitives — are out of scope. The port respects this boundary; it does not propose changes to those files.

**One carve-out, and it runs in both directions: shared kernels.** A kernel source bound by factories that won't convert together can't be converted in place without breaking the ones left behind, so the port either reuses an existing `_metal2` fork or creates one **alongside the original** — in the peer op's directory, when that's where the original lives. Creating that fork, plus a pointer comment in the original, is the **only kind** of write outside your op directory the port sanctions; a single port may need it in more than one peer directory, which is expected. See [Caution: Porting a shared kernel](../shared/port_patterns.md#caution-porting-a-shared-kernel) for the full procedure. The rule binds the other direction too: a kernel *inside* your directory that other ops also bind is shared as well, and being in your writeable surface does not make it yours to convert in place.

**The atomic unit of a port is one ProgramFactory — not the whole device-operation.** A device-op may hold several factories in its `program_factory_t` variant (e.g. an interleaved factory and a sharded factory). You port **one factory together with the kernel entry points it binds**, as a unit; you do *not* have to convert the whole op at once. A `program_factory_t` variant is valid with its factories on *different* concepts — one on Metal 2.0's `ProgramSpecFactoryConcept`, the others still on the legacy `ProgramDescriptorFactoryConcept` — and the framework dispatches per-factory at runtime, so a half-ported op builds and runs correctly. For a large multi-factory op this is the lever that keeps the port tractable: port one factory now, the rest later. **When handed a multi-factory op, default to porting the factories one at a time, autonomously — don't raise a "which factory?" question.** Each factory is a complete sub-port: a finished factory with its other factories cleanly reported as remaining work is a valid, shippable deliverable, not a partial failure. Port one factory fully (its own `METAL2_PORT_PLAN.md` / `METAL2_PORT_REPORT.md` entries), then continue to the next only if it's clearly tractable in the same pass; stopping after one with the rest enumerated for the next pass is the expected shape for a large op. The variant's other factories stay on their legacy concept meanwhile, and the op keeps building and running.

*Within* that unit the conversion **is** atomic: a factory that speaks Metal 2.0 bindings can only launch kernels whose entry points read those bindings, so the factory and every kernel-source entry point it can select (including runtime-selected sources) flip together — there is no half-Metal-2.0 factory. **Shared kernels between the op's own factories** are therefore the thing to watch, and not all "sharing" is alike:
- **Shared top-level entry point** (two of the op's factories bind the *same* kernel `.cpp`'s `kernel_main`): that source gets Metal-2.0-ified for whichever factory you port, which breaks the other factory's use of it. Work the rungs in [Caution: Porting a shared kernel](../shared/port_patterns.md#caution-porting-a-shared-kernel) — it covers this *intra-op* shape explicitly: the fork lands in your own directory, and your op's other factories are the "remaining consumers" for the report. Co-porting the sibling factory instead is only the simpler move when that factory doesn't drag in shared kernels of its own; check what else it binds before choosing it.
- **Shared routines / cross-calls** (kernels calling common helpers or kernel-lib functions): bridged by the boundary features (`dfb::name`→`uint32_t`, etc. — see *Crossing the boundary* below). Not a coupling; leave the helpers alone.

**Crossing the boundary in kernel code.** Some kernel call sites in the ported kernels invoke functions whose source lives outside the op directory — kernel-lib helpers (`dataflow_kernel_lib::*`, `compute_kernel_lib::*`), LLKs (`reduce_init`, `pack_tile`, `cb_wait_front`, etc.). These callees take `uint32_t` CB ids today.

- **`dfb::name` crosses freely.** Pass `dfb::name` directly at the call site. The `DFBBindingToken::operator uint32_t()` implicit conversion bridges the named handle to the legacy `uint32_t` signature without temporary wrappers or typed shims. See [Pattern: Pass DFB handles directly to LLKs and kernel-lib helpers](../shared/port_patterns.md#pattern-pass-dfb-handles-directly-to-llks-and-kernel-lib-helpers).
- **`sem::name` and `tensor::name` do NOT cross — assumption.** Unlike `dfb::name`, the semaphore and tensor-accessor handles have no implicit conversion to `uint32_t` today. **The recipe assumes that no out-of-op call site requires passing one** — semaphores and tensor accessors are consumed inside the op's own kernels. If you encounter a call site whose callee lives outside the op directory and that requires an operand that is structurally unavailable to the Metal 2.0-converted code, this is an **assumption violation**. These are supposed to have been already prepared for Metal 2.0 migration. Do not write the call. Do not preemptively wrap, refactor, or extract — the fix is upstream of the porter's scope. Stop and record the site in [`METAL2_PORT_REPORT.md` — Handoff points](#capture-the-port-report) so the kernel-lib / API owners can address it.

**Two exceptions to the boundary rule** — these are not "out-of-op" call graphs:

- **Cross-op kernel files** — some ops share dataflow kernels that live in another op's directory (e.g., `eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp` reused by many ops). The legacy inventory step flags these. The normal path is *not* to modify them: reuse the `_metal2` fork if one already exists beside the original, otherwise create it there — per [Caution: Porting a shared kernel](../shared/port_patterns.md#caution-porting-a-shared-kernel). These are *peer ops*, not framework callees. Record which rung you took in the `METAL2_PORT_REPORT.md`.
- **Framework primitives the porter uses directly** — `noc.async_read(...)`, `dfb.wait_front(...)` on a `DataflowBuffer` the porter constructs locally from `dfb::name`, the `TensorAccessor(tensor::name)` constructor, etc. These are *consumed by* the porter's kernel code (named handles flow in via the documented constructors); they are not handoffs to out-of-op code.

### What this procedure covers

This recipe ports a factory to one of three Metal 2.0 concepts. **`ProgramSpecFactoryConcept`** and **`CustomProgramSpecFactoryConcept`** stamp one spec across the mesh ([the two](../shared/ttnn_factory.md#the-two-metal-20-factory-concepts)). **`MeshWorkloadSpecFactoryConcept`** takes a spec per mesh coordinate or range ([per-coordinate programs](../shared/ttnn_factory.md#per-coordinate-programs-meshworkloadspecfactoryconcept)): everything below that builds *the* spec, you do once per ported-from program. The audit names the concept; you inherit it.

**A brief naming any other target concept is outside this procedure — stop and report** ([§When the discipline doesn't fit](#when-the-discipline-doesnt-fit)).

### Generated docs in the op directory

Four `METAL2_*.md` files live in the op's directory alongside the program factory `.cpp` files — two written by the audit (your inputs), two you write during the port:

- `METAL2_PORT_BRIEF.md` — **the porter-facing audit brief: your actionable input** (the inherited factory concept, tensor-binding cases, and watch-fors). Written by the [audit doc](../audit/metal2_audit.md), not this one; present as input.
- `METAL2_PREPORT_AUDIT.md` — the team-facing full audit record, present alongside the brief. The brief mirrors its porter-relevant items; consult the team doc only for detail the brief doesn't carry (e.g. its identifying section's full factory / kernel file listing — the starting point for your own inventory — plus the complete gate detail).
- `METAL2_PORT_PLAN.md` — the port plan (this recipe's load-bearing artifact). Externalizes structural decisions before mechanical translation begins. Read by you during construction and verification, by human reviewers during PR review, and by future debuggers. See [Appendix A](#appendix-a--metal2_port_planmd-template) for the template.
- `METAL2_PORT_REPORT.md` — the post-port report. Records handoff points, successes, friction, and open items observed during the port. Written at the end of the port; feeds doc evolution and informs the kernel-lib / API teams. See [Capture the port report](#capture-the-port-report) for the structure.

All four are committed alongside the port — but **only as far as the PR.** They are *vetting* artifacts: reviewers read them to accept the port and to see what it left outstanding, and they are **not merged into `main`** — the human invoker deletes them from the branch before the final merge. Nothing you record is lost: they stay in the branch history, so anyone can go back to the PR for them. But a checkout of `main` has no `METAL2_*.md` in the op directory.

**So never cite a `METAL2_*.md` file from code.** Not in a `.cpp`, `.hpp`, or kernel source; not in a comment, a `TT_FATAL` message, or a doc-comment block. The reference resolves in your working tree, and on the PR, and for every reviewer who clicks it — then starts dangling at the deletion ahead of the merge, after every check you could have run. That's what makes it a footgun rather than a mistake you can catch: confirming the file exists tells you nothing, because that check passes right up until it doesn't.

Generally: **code may only cite a path that resolves on `main` today.** The test is `git cat-file -e origin/main:<repo-relative-path>` — against `origin/main`, not a working-tree `ls`, which passes for exactly the files this rule is about. A bare filename with no path to check fails by default.

**Two categories fail, and they are the two you will be tempted by.** The four `METAL2_*.md` artifacts — and **this recipe.** Everything under `docs/…/metal_2.0/` is deliberately never merged to `main`, so `// see port_patterns.md` dangles precisely like `// see METAL2_PORT_REPORT.md`. `main` already carries both mistakes, under doc names since renamed away — which is the other half of the lesson: even a doc that *is* on `main` gets moved, so cite a path only when it is genuinely load-bearing, and state the point in the comment either way. (Issue numbers and stable URLs are fine; they aren't repo paths and don't dangle. It's repo-relative paths that need the check.)

The impulse behind such a comment is sound, so satisfy it the other way round: **state the rationale in the comment itself**, so the code is self-contained. References may point *from* an ephemeral artifact *into* the code, never from the code into an ephemeral artifact.

**Workflow at a glance**:

1. [**Legacy inventory**](#legacy-inventory) — Consume the audit; record the legacy structure to `METAL2_PORT_PLAN.md`.
2. [**Plan the spec**](#plan-the-spec) — Apply host-side specialization principles; identify legacy plumbing that should evaporate. Externalize all structural decisions to the plan.
3. [**Construct paired spec + run-args**](#construct-paired-spec--run-args) — Construct the spec and run-args, paired by resource. Mechanical translation per the plan.
4. [**Verification**](#verification) — Build, run tests, run anti-pattern self-audit against the [patterns catalog](../shared/port_patterns.md).
5. [**Capture the port report**](#capture-the-port-report) — Write `METAL2_PORT_REPORT.md` recording handoff points, successes, friction, and open items for downstream.

**Reference material** the recipe relies on, loaded on demand:

- [Migration guide — Design Principles](../shared/migration_guide.md#design-principles): why certain legacy plumbing should evaporate during port.
- [TTNN integration doc](../shared/ttnn_factory.md): the factory concept, the `create_program_artifacts` entry point, the cache lifecycle, and the device-op-class edits the port forces.
- [Patterns catalog](../shared/port_patterns.md): recognition signals + decisions for structural patterns and anti-patterns.
- [CB→DFB API whitelist](../shared/cb_dfb_api_whitelist.md): the authoritative CB-method → DFB-method mapping for the kernel-side swap — canonical FIFO, size / layout and metadata getters, cursor peeks, and cursor surgery (`evil_set_*`).

---

## Before you begin

### Inputs the invoker should have supplied

Before starting, confirm you have the following. If any is missing or unclear, ask the invoker before proceeding — the invoker can answer in seconds; you will burn substantial time guessing.

- **Legacy op source path** — the directory containing the op's legacy program-factory `.cpp`/`.hpp` files and kernel sources.
- **Tests** — *not* invoker-supplied, unless the invoker names them. You locate the op's tests yourself and confirm the set with the invoker before relying on it; see [Locate and confirm the op's tests](#locate-and-confirm-the-ops-tests) below.
- **`METAL2_PORT_BRIEF.md`** (with the team-facing **`METAL2_PREPORT_AUDIT.md`** alongside it) — present in the op directory; the brief is issued only when the audit cleared (precondition above). The brief is your actionable input: its **TTNN factory analysis** section records the Metal 2.0 factory concept the port targets, inherited not re-derived. See the [TTNN integration doc](../shared/ttnn_factory.md) for the concept and the device-op-class edits the port forces.
- **(Optional) Reference port** — a recently-completed similar op the invoker recommends studying for shape. The invoker may not always have one; absence is not a blocker. **Take one only from the invoker**, and prefer a recent port: a port made under an older revision of this recipe can differ from what you are being asked to do, and the divergence is invisible from the diff alone. Where the reference and this recipe disagree, the recipe wins — read a reference for spec *shape*, never for *scope*.

### Locate and confirm the op's tests

The invoker does **not** supply a test path — you discover the op's tests and **confirm the set with the invoker before relying on it.** These tests are the port's no-regression baseline (the entire point of verification is *no behavior change*), so a **missed** test is a silent false-GREEN — the failure mode to avoid. The confirmation checkpoint is what replaces the old invoker-supplied path.

**Do not assume a single mirror path.** TTNN's test layout is *not* systematically derivable from the op path — three ways the naive `tests/ttnn/unit_tests/operations/<op>/test_<op>.py` guess breaks:
- **Family slug ≠ source family.** `reduction` → `reduce`, `transformer` → `transformers`; some source families (e.g. `normalization`) have no test subdir at all.
- **Test stem ≠ op-dir name.** `data_movement/reshape_on_device` → `test_reshape.py` / `test_tm_reshape.py` (the `tm_` prefix is unguessable).
- **Primary coverage can live outside `unit_tests/operations/` entirely.** `transpose` has no `test_transpose.py` there — its coverage is in `tt_eager/.../misc/` and `base_functionality/`.

So **search broadly by op name across every test tree**, then filter to *this* op:

```bash
find tests -iname '*<op>*' -name '*.py'    # broad sweep across all test trees
```

An op's coverage is usually split across several trees — check each:
- `tests/ttnn/unit_tests/operations/<family>/` — primary pytests
- `tests/ttnn/nightly/unit_tests/operations/<family>/` — nightly variants
- `tests/ttnn/unit_tests/base_functionality/` — regression tests
- `tests/sweep_framework/sweeps/<family>/<op>/` — sweeps
- `tests/tt_eager/python_api_testing/.../misc/` — legacy coverage
- C++ gtests: `./build/test/ttnn/unit_tests_ttnn --gtest_filter='*<Op>*'` (+ sibling binaries such as `unit_tests_ttnn_udm`)

**Filter false positives.** A substring match is not necessarily your op — for `concat`, `nlp_concat_heads` / `concatenate_heads` / `concat_bw` are *different* ops; exclude them. Keep only tests that exercise the op you are porting.

**Then confirm.** Present the found set to the invoker grouped by tree, and ask them to confirm it is complete and which files are the no-regression baseline, *before* you rely on it. Cheap for them (a glance); it turns a silently-incomplete test run into an explicit sign-off. Name the hardware the set needs, too (device count, mesh shape): a test that skips on your machine checks nothing, and multi-device ops ([CCL](../shared/ccl_port.md#verifying-a-ccl-port)) often need more devices than a porter's reservation has. If the invoker's instructions already name the set, or the rule for choosing it, that is the confirmation; list the set you found in the report.

### Workspace bootstrap

If you have no existing tt-metal checkout, follow [`workspace_setup.md`](../shared/workspace_setup.md) for the clone / Python-env / build sequence. Key facts captured there that often trip up porters:

- **Build only via `./build_metal.sh`** — never hand-targeted cmake (the *why* is in [workspace_setup](../shared/workspace_setup.md#build)). Two commands cover everything: `./build_metal.sh` (Metal only) and `./build_metal.sh --build-tests` (Metal **and** TTNN tests — the one for op work). `--build-metal-tests` alone is **insufficient**: it omits TTNN gtests entirely.
- `PYTHONPATH` must be `$(pwd)` from inside your clone, not a path copied from someone else's instructions.
- Iterative rebuilds during the port: just re-run `./build_metal.sh --build-tests` — it rebuilds incrementally.

### Running builds and tests without flooding your context

Builds and test runs are extremely noisy — `./build_metal.sh` writes thousands of lines (each failed compile dumps its full multi-KB clang invocation), and a full gtest/pytest run is worse. Keep that output out of your working context with a two-step pattern.

**1. Run it in the background from your (primary) session, piped to a log.** Use your Bash tool's background mode: the job is *turn-durable* — it keeps running across your turns and re-invokes you when it *actually* exits, so completion is a real signal — and its output lands in the log, not your context:

```bash
./build_metal.sh --build-tests > /tmp/metal2_build.log 2>&1   # Bash background mode (run_in_background)
```

Run this from your primary session, not inside a subagent: a subagent's backgrounded build dies when the subagent's turn ends, and a cold build exceeds the ~10-minute foreground timeout, so a subagent can't run it in the foreground either. Only the primary session's background execution survives to completion.

**2. When it exits, hand the log to a subagent to read and report.** The subagent absorbs the log's noise and returns a tight summary; you never load the raw output. **Use a Sonnet subagent** — extracting the result from a log is rote, and Sonnet is well-suited and cheap for it. Prompt template:

````
You are a log reader for a Metal 2.0 op porter. Read the log at <log_path> and return ONLY a tight summary. Do NOT run anything, read other files, or suggest fixes.

Return:
- Status: SUCCESS / FAILURE
- Key errors (if FAILURE): up to ~10 lines of the actual compiler / test errors — the root cause, not cascade noise; do NOT paste the multi-KB clang command lines.
- Log path: <log_path>
````

You read the subagent's summary and decide what to do next. If you then need to dig into a specific failure, read that targeted slice of the log yourself — a few lines around the error, not the whole file.

**While a test run is in flight, kernel sources are frozen.** Turn-durability is exactly what makes this bite: the job keeps going, so you keep working, and the obvious thing to work on next is the kernels. But your build never compiled them. Kernel sources are compiled by the **runtime**, from disk, at every program-cache miss — so they are read *throughout* the run, not once at its start, and a kernel you edit mid-run is compiled as-edited by every program the run constructs after that. The result then measures neither the tree you launched on nor the one you now have. Before the port that costs you a run and a diagnosis: the half-converted kernel fails to compile, the failures read as a broken baseline, and the runtime's own explanation — `Need to JIT build because file X has changed` — is logged at debug level, so it is not in your log to find. After the port it is worse, because it can come back green: programs built before your edit ran the old kernel and those built after ran the new one, and a pass for a state that never existed is the false green this whole verification step exists to prevent.

**This is only about files the JIT reads** — the kernel sources and any header they `#include`. Host-side work is unaffected: the run is executing an already-linked binary, so editing the factory `.cpp` while a test runs is safe, and that is most of the port. Park the kernel edits until the run exits.

---

### Ensure the Metal 2.0 host-side legality checks are enabled

**A port verified with the legality checks bypassed is a false green.** Building a `Program` from a spec always validates the spec, and TTNN applies the cache-miss run args with full validation, so a cache miss is always checked. The cache-*hit* re-checks are a different matter: TTNN runs them only when its `validate_program_args` setting is on, and it is **off by default** (a production performance knob: a shipped model gains nothing from re-validating args it has already run a million times). CI turns it on. Your test runs must too, or a `TensorSpec` mismatch on the second and later dispatches, the signature of a wrong cache key, passes quietly.

**Turn it on** once, in the shell you test from, before the first run:

```bash
export TTNN_CONFIG_OVERRIDES='{"validate_program_args": true}'
```

TTNN reads it at load time, so it covers C++ gtests and pytest alike. It is strict: a misspelled key or value aborts the process, so a run that starts has the setting applied. If you already export `TTNN_CONFIG_OVERRIDES` for something else, add the key to the same JSON object rather than replacing it.

**Prove it,** with the same environment:

```bash
python -c "import ttnn; print(ttnn.CONFIG.validate_program_args)"   # expect True
```

**Nothing to commit and nothing to revert.** The setting lives in your environment, not the tree; the port never edits `tt_metal/` to force a check.

## Legacy inventory

*This is an observation step. No decisions yet.*

**Inputs**:
- The audit artifacts in the op directory: the **brief** (`METAL2_PORT_BRIEF.md`, your actionable input) and the team-facing **`METAL2_PREPORT_AUDIT.md`**, whose identifying section and gate detail name the factories and kernel files — the starting point for the inventory.
- The op's program-factory `.cpp` / `.hpp` files.
- The kernel sources referenced by the factories.

**Output**: write the **Legacy Inventory** section of `METAL2_PORT_PLAN.md` to the op's directory. Record:

- **Legacy factory shape**: which `ttnn::device_operation` concept the legacy factory currently satisfies (`ProgramFactoryConcept` / `ProgramDescriptorFactoryConcept` / `MeshWorkloadFactoryConcept`). For each variant (if the device-operation is multi-variant), record separately. Record **where the factory methods live**, too: in a `program_factory_t` variant, or directly on the device-operation struct — the latter is the direct-descriptor shape and forces [exception 3](../shared/ttnn_factory.md#3-give-a-direct-descriptor-op-a-conventional-program-factory), so planning for it here beats meeting it as a concept error at the first build. *(The Metal 2.0 factory concept the port lands on was chosen during the audit — see the brief's TTNN factory analysis section. The recipe inherits that decision; carry it forward to the [TTNN ProgramFactory port-plan section](#ttnn-programfactory) below.)*
- **Custom `compute_program_hash`**: does the device-operation define a custom `compute_program_hash` (overriding the default reflection-based hash), or reach one through the backdoor route (`attribute_values` / `to_hash`)? If yes, record file:line — **and leave it alone.** The port never edits the op's cache key; you are recording it so you know not to touch it, and so a later `TensorSpec` legality failure has a named suspect. See [TTNN integration doc — The cache key: leave the custom hash alone](../shared/ttnn_factory.md#the-cache-key-leave-the-custom-hash-alone).
- **Kernels**: every `KernelDescriptor` (one row per descriptor). Do not list a legacy fabric mux kernel (`tt_fabric_mux.cpp`, `tt_fabric_mux_v2.cpp`) here or as a shared-kernel case. Record it under **Fabric muxes** below. The port deletes it.
  - `kernel_source` (file path; flag any path outside the op's own directory, and any path bound by another of this op's factories — both are shared-kernel Caution cases — and note whether a `_metal2` fork already exists beside it).
  - `core_ranges` (verbatim).
  - `compile_time_args` (positional values) — read these from the **host factory's emission order**, which is authoritative for slot positions; a kernel-side reconstruction (counting `get_compile_time_arg_val(N)` reads) is easy to misalign, especially in a delegated inventory.
  - `named_compile_time_args` (name → value pairs).
  - `runtime_args` and `common_runtime_args` (names if known, dimensions, and shapes).
  - `defines` (key → value pairs).
  - `config` (the descriptor type: `ReaderConfigDescriptor` / `WriterConfigDescriptor` / `ComputeConfigDescriptor` and its content).
  - `opt_level` — `grep -n opt_level` the factory rather than reading `config`: it is a `KernelDescriptor` field *beside* `config`, often set in a separate assignment. Record the **resolved** level — an absent field still means `O2` on a DM kernel, `O3` on a compute one. See [Compiler options](#compiler-options).
- **CBs**: every `CBDescriptor` (one row per descriptor):
  - `total_size`, `core_ranges`, format descriptors (`buffer_index`, `data_format`, `page_size`, `tile` if set).
  - **Flag any GlobalCircularBuffer separately — it is not a plain CB, and is not portable** (why: [kernel-side whitelist rule 1](#kernel-side-whitelist)). Signals: a `CBDescriptor` with `.global_circular_buffer` set; an `experimental::GlobalCircularBuffer` / `global_cb` parameter; or the `remote_cb_config` + `CreateCircularBuffer(program, cores, cfg, *global_cb)` construction idiom (legacy code calls these *"remote CBs"*). The audit should have caught it ([audit — GlobalCircularBuffer UNSUPPORTED](../audit/metal2_audit.md#globalcircularbuffer--unsupported)); if it slipped through, record it here and the port capitulates on that factory ([§When the discipline doesn't fit](#when-the-discipline-doesnt-fit)) — the op's other factories may still be portable.
- **Semaphores**: every `SemaphoreDescriptor`:
  - `id`, `core_type`, `core_ranges`, `initial_value`.
- **Fabric muxes** (CCL ops): every legacy mux, with its mux kernel, map CB and semaphores, and its client kernels and cores. Record the fields that the plan template asks for ([Appendix A](#appendix-a--metal2_port_planmd-template), Semaphores), per [Fabric muxes](../shared/ccl_port.md#fabric-muxes).
- **Tensor accessors**: every `TensorAccessor` use site (host and device):
  - Originating `Tensor` (input / output / which input/output).
  - Where its address surfaces in the host RTA list.
- **Work split**: which `split_work_to_cores` call (or similar) drives the per-core counts. Record `(num_cores, all_cores, core_group_1, core_group_2, count_per_group_1, count_per_group_2)`.
- **Shared kernels**: list every kernel source bound by factories that won't all convert in this change — paths outside your op's directory (*borrowed*), kernels in your own directory that other ops bind (*lent*; the path won't tell you), and kernels two of your own factories share (*intra-op*). Run `grep -rl <kernel-filename> ttnn/cpp/ttnn/operations/` and **disambiguate the hits** — build files, another op's same-named private copy, and passing mentions in comments are not consumers. For each, record whether a `_metal2` fork already exists beside the original — that decides which rung you land on. Flag for [Caution: Porting a shared kernel](../shared/port_patterns.md#caution-porting-a-shared-kernel).
- **Factory variants**: if the device-operation has multiple variants (e.g., reduce W vs H vs HW; Welford W/H/HW), record each variant's complete inventory.
- **Runtime kernel-source selection**: if the factory chooses its kernel *source file* at runtime (a switch over kernel paths, rather than one fixed source per `KernelDescriptor`), record every source it can select. Because the spec's bindings must match the selected source, the factory and **all** of its selectable sources convert together — there is no "port the common path only" sub-target that builds. This (not the whole device-op — see [the atomic-unit note](#read-this-first)) is the true size of the port: one factory + every kernel entry point it can bind. Selection often runs on **several independent axes at once** — broadcast type × compute flavor (`is_sfpu` / `is_where`) × layout (tile / row-major) — and they *multiply*: a single "no-broadcast" path can still fan out to multiple compute kernels (e.g. fp32 `add` routes to the *SFPU* kernel, not the FPU one). Enumerate entry points across **all** axes, not just the obvious one. Size the effort against that — against the budget of the fresh **primary** session on a 1M-context model that the porting workflow runs you in, not a subagent's narrower one. A single factory is the atomic unit and does not build until all its selected sources convert together, so a genuinely too-big factory is a *vehicle* limit, not a fit gap — see [§When the discipline doesn't fit](#when-the-discipline-doesnt-fit) for why size is not grounds for capitulation, and for the whole-factory handoff. Map each DFB's producer/consumer roles **per selected source path**, not once for the op: a DFB's producer can *move between kernels* across paths — e.g. an input DFB filled by the *reader* on a tile path but by *compute* (via `tilize`) on a row-major path — so one fixed role assignment will mis-bind the other path.

**Stop signals**:
- An unreferenced kernel file in the op's directory: not a stop, but note in the inventory's "Flags" subsection (so the report makes clear what was *not* audited).
- A descriptor type not in the audit's scan: stop and report. The audit's Appendix A is the authoritative scope — anything the legacy factory uses that doesn't map onto an entry there is a signal the audit was incomplete.

---

## Plan the spec

*This is the load-bearing planning step. Externalize all structural decisions before writing code.*

**Inputs**:
- The Legacy Inventory written in the previous step.
- **The brief's TTNN factory analysis section** — the Metal 2.0 factory concept your port targets was confirmed during the audit. Plan against it; do not re-derive it.
- The [migration guide — Design Principles](../shared/migration_guide.md#design-principles), especially Principle 2 (named bindings) which drives the "Dropped Plumbing" section below.
- The [TTNN integration doc](../shared/ttnn_factory.md#the-base-concept-programspecfactoryconcept) for the factory concept the ported op will satisfy and the entry point that returns the spec.
- The [patterns catalog](../shared/port_patterns.md).
- The brief's **Watch for** notable constructs.

**Output**: extend `METAL2_PORT_PLAN.md` with the following sections (see [Appendix A](#appendix-a--metal2_port_planmd-template) for the template). Each section may say "none" with a one-line justification when no items apply.

### TTNN ProgramFactory

Carry forward the audit's factory decision. This section is brief — the audit confirmed the concept and the recipe inherits the result; the recipe is *not* the place to re-derive the choice.

- **Concept (inherited from audit)**: copy the concept name from the brief's TTNN factory analysis section.
- **Custom `compute_program_hash`**: note whether the op has one — it stays intact; this is a heads-up, not a task.
- **Implementation notes** (optional): anything specific to how this op will realize the concept that's worth surfacing before construction. Most ports don't need this.

If you find yourself disagreeing with the audit's choice, **stop and surface the disagreement to the invoker** — do not unilaterally override. The audit is the source of truth for the chosen concept; an in-port revision is a signal the audit was incomplete and the invoker needs to know. See the [TTNN integration doc](../shared/ttnn_factory.md) for the concept and the device-op-class edits the port forces.

### Planned Spec Shape

The Metal 2.0 spec shape. Default: 1:1 with legacy.

- **KernelSpecs**: one per legacy `KernelDescriptor` (default). When the legacy factory has multiple `KernelDescriptor`s of the same source for work-split, **preserve the multiplicity**: one `KernelSpec` per legacy `KernelDescriptor`, with the per-group CTAs reproduced. See [Anti-pattern: Demoting per-group CTA to RTA](../shared/port_patterns.md#anti-pattern-demoting-per-group-cta-to-rta) for why this is non-negotiable.
- **DataflowBufferSpecs**: one per legacy `CBDescriptor`, with one extra spec per additional `buffer_index` for aliased CBs (legacy multi-element `format_descriptors`). For aliased cases, each member of the alias group declares the other(s) via `advanced_options.alias_with` — see [Pattern: Aliased DFBs](../shared/port_patterns.md#pattern-aliased-dfbs-legacy-aliased-cbs) for the legality constraints. For borrowed-memory cases (legacy `CBDescriptor::buffer` set), plan the DFB with `borrowed_from = <tensor_parameter_name>` naming the `TensorParameter` whose buffer backs the DFB.
- **SemaphoreSpecs**: one per legacy `SemaphoreDescriptor`.
- **TensorParameters**: one per distinct legacy `TensorAccessor` originating tensor. Note that multiple kernel-side accesses to the same tensor collapse to one `TensorParameter` with multiple `TensorBinding`s.
- **WorkUnitSpecs**: one per distinct (set of kernels, target nodes) pairing. Most ops have one or two.
- **Fabric muxes** (CCL ops): one `FabricMuxSpec` per legacy mux that has a client, per [ccl_port.md](../shared/ccl_port.md#fabric-muxes). The legacy mux kernel, its map CB and semaphores, and the client semaphores map to no spec. List them in [Dropped Plumbing](#dropped-plumbing).
- **Per-coordinate programs** (`MeshWorkloadSpecFactoryConcept` only): one entry per program the ported-from op built, over the same ranges, and the values that differ per coordinate, with `file:line`.
- **Op-owned tensors** (rare — most ops have none): one per legacy device tensor the factory allocated beyond the op's declared io — the tensors the legacy `WorkloadDescriptor` carried as `WorkloadBuffer`s (sliding-window config / reader-index LUTs and the like; the audit's [TTNN porting shape](../audit/metal2_audit.md#ttnn-porting-shape) names them). They are carried in the artifact's `op_owned_tensors`, built as today and released into the artifact, then bound like io tensors — see the op-owned step under [§Construct paired spec + run-args](#construct-paired-spec--run-args).

### Preserved Multiplicity

For each work-split case, explicitly list the multi-`KernelSpec` mapping:

```
Legacy KernelDescriptors [list] of source <path>
  → KernelSpecs [list] of same source
  → in WorkUnitSpecs [list]
  → sharing upstream/downstream DFBs (endpoint role each KernelSpec binds): [list]
```

If the legacy code has no multi-`KernelDescriptor` work split, this section reads "none — no work-split multiplicity in legacy." (Note the endpoint role each shared DFB gets: same-source KernelSpecs over **disjoint** node sets each bind one role legally — no flag; two instances over the **same** grid are a two-toucher [1P+1C assignment](../shared/port_patterns.md#pattern-two-toucher-dfb--assign-1p1c-dual-instance-work-split). Neither is the `allow_instance_multi_binding` flag.)

### Dropped Plumbing

For each legacy RTA, CTA or descriptor that should *not* survive the port, list it with the replacement primitive:

- **Buffer-address RTAs** (`tensor.buffer()` / `tensor.buffer()->address()` in legacy RTA values; `get_arg_val<uint32_t>(N)` in kernel passed to `TensorAccessor`): replaced by `TensorBinding`. List each kernel's affected RTA slot.
  - *Case 2 (raw pointer) bindings* gate the audit, so a cleared op has none. If you find one the audit missed (a kernel using a tensor's raw base address in its own arithmetic), stop on that factory ([kernel-side whitelist rule 5](#kernel-side-whitelist)). (Case 1 bindings — via `TensorAccessor`, the common case — need no special note.)
- **Magic CB indices in CTAs**: replaced by `DFBBinding`. List each kernel's affected CTA slot.
- **`TensorAccessorArgs` plumbing**: replaced by the binding mechanism end-to-end. List each `TensorAccessorArgs(buffer).append_to(cta)` site and its kernel-side `TensorAccessorArgs<N>()` / `next_compile_time_args_offset()` chain.
- **Page-size 3rd-argument CTAs/RTAs**: a `page_size` value emitted solely to feed a `TensorAccessor`'s third constructor argument. Dropped — the binding token supplies the aligned page size automatically (see [kernel-side whitelist rule 3](#kernel-side-whitelist)). List each affected CTA/RTA slot. (The brief lists the accessor sites; a site could also carry a `TensorParameter` relaxation, which the brief flags separately.)
- **Semaphore-ID RTAs**: replaced by `SemaphoreBinding`. List each kernel's affected RTA slot.
- **Host-device socket config-address args** (`get_config_buffer_address()` of an `H2DSocket` or a `D2HSocket`, in an RTA or a CTA): replaced by `HostDeviceSocketBinding` ([Porting CCL ops](../shared/ccl_port.md#host-device-sockets)). List each kernel's affected RTA or CTA slot.
- **Positional CTAs**: replaced by named CTAs. List each kernel's positional CTA list with the names you'll assign.

This section's enumeration is the gate against builder-pattern carry-over. If a legacy RTA / CTA is not listed here, it will be translated by reflex during construction — which is exactly the failure mode this gate exists to prevent. See [migration guide — Principle 2](../shared/migration_guide.md#principle-2-first-class-named-resource-bindings) for the rationale.

### Applied Patterns

For each non-trivial pattern from the [catalog](../shared/port_patterns.md) invoked by this port, name the pattern and the context:

- "[Self-loop DFB binding](../shared/port_patterns.md#pattern-self-loop-dfb-binding): ACC_DFB on compute KernelSpec (both PRODUCER and CONSUMER)."
- "[Conditional optional binding](../shared/port_patterns.md#pattern-conditional--optional-resource-bindings): SCALED_DFB on compute KernelSpec, gated by `do_scale` CTA."
- "[Multi-variant factory](../shared/port_patterns.md#pattern-multi-variant-factories): `reduce_dim` variant selection inside `create_program_artifacts`."

### Deferred / Flagged

Any new findings the planning step uncovered:

- New findings: anything the audit missed that surfaced during structural planning.

**Stop signal**: if planning uncovers a structural issue the audit didn't catch — e.g., a kernel that genuinely cannot be expressed without one of the legacy workarounds, or a feature gate that the audit's Appendix A doesn't cover — **stop and report**. Don't paper it over by demoting CTAs, packing varargs, or hand-rolling primitives. The audit's gate set improves with what later steps discover.

---

## Scope discipline

*Read this before you touch a file. This section governs every edit in the port — host-side and device-side.*

### The principle

**The premise.** A Metal 2.0 port is a *targeted, scope-tight* transformation: the program factory is restructured to the new host API, and that restructuring projects mechanically into the kernel. Nothing else changes. The expected post-port behavior of the op — its numerics, its performance, its **program-cache hit/miss behavior**, every observable side effect — is *identical* to the pre-port behavior. If your diff looks like anything other than the Metal 2.0 transformation, something has gone off-script.

**Bugs are part of the behavior you preserve.** The ops in this corpus are known to contain bugs, and a port that *fixes* one is a defective port, not a generous one. If the ported-from op leaves a value stale that it should have refreshed, the ported op leaves it stale too. This is what makes the invariant worth having: it lets the Metal 2.0 team state without qualification that a port has **zero** effect on op behavior — that it is a sophisticated syntax swap — and therefore that any behavior change observed after a port is a recipe bug or a Metal 2.0 bug, which they will own and investigate. A port that quietly improves something destroys that guarantee for *every* port, because from then on nobody can tell which kind they are looking at. Real fixes are made by the op owners, deliberately, *before* the port — which is why a cleared audit may tell you a functional change has already been made for you ([What a cleared audit guarantees](#read-this-first)).

**But document it — prominently.** The rule is *don't fix it*, not *don't mention it*. Any bug you find goes in the port report under findings: what it is, its `file:line`, how it manifests, and what the fix would be if you can see it. Shipping a defect forward without comment would be the bad outcome; shipping it forward *with a clear write-up* is the whole point. You are the one agent who reads this factory line by line with fresh eyes, so that write-up is frequently the most valuable thing a port produces besides the diff — and it lands with people who can act on it, which is what the next paragraph is about.

**Two deliverables.** You're producing two things, not one: the diff and the port report. Both are load-bearing. The diff is what ships; the report is what feeds back into the framework's understanding of where its assumptions break, which ops were tricky and why, which patterns surfaced that we hadn't anticipated. A clean diff with a thorough report has the same success-tier as a clean diff with a sparse report — possibly higher, depending on what the report contains. Don't treat the report as a write-up of what you already did; treat it as a deliverable in its own right.

**Improvements are not suppressed — they are routed.** This recipe will at points ask you to leave things alone that you can see how to improve. Refactors, bug fixes, perf optimizations, stale comments, suboptimal type checks, missing validations, hardcoded constants that should be parameters — leave them all. *Write each one up in the report.* Those observations don't disappear into the void; the report is a real channel, read by people with the context to act on findings. The improvement isn't being deleted, it's being delivered to the right hands at the right time. **The write-up lives only in the report — don't also leave a comment in the code pointing at it.** The report never reaches `main` (see [Generated docs in the op directory](#generated-docs-in-the-op-directory)), so such a signpost dangles. If the *code* needs to say something, say the thing itself, not where it's filed.

**Why this is actively harmful, not just unnecessary.** The instinct here — *I see a problem, I can fix it cheaply, it's the right thing to do* — is a good instinct in most software work. In this work it's wrong, and not by a small margin. Four reasons, compounding:

1. **The diff loses attribution.** A port PR that bundles improvements becomes ambiguous in future bisection. When a regression appears six weeks from now and `git bisect` lands on this commit, the question "did the port cause it, or did the bundled change?" is expensive to answer — and the trust damage compounds. A scope-tight diff says "if a regression appears here, it's a Metal 2.0 issue"; a bundled diff says "good luck."

2. **The improvement is denied proper review.** Reviewers looking at a Metal 2.0 port PR have their attention budgeted on the *port*: spec construction, binding shape, kernel projection. They are not budgeted to evaluate a bug-fix patch sitting alongside. The improvement gets less scrutiny than it would get in its own PR — exactly the opposite of what an improvement deserves.

3. **You are not in a position to evaluate the improvement.** The porter sees a local pattern and reasons from local evidence. But ops carry context the porter doesn't have: silicon-generation constraints, calling-convention assumptions, historical bug-fix scars, downstream caller expectations. A change that looks self-evidently correct from inside the file may be wrong from outside it. Example: a porter tightening a `TT_FATAL` on a tensor dtype check to "also accept INT32" may not realize that INT32 support is Quasar-only and this op doesn't target Quasar yet — a "correct-looking" change that is, in context, a bug. *The porter's confidence here is structurally lower than it feels.*

4. **Codebase policy.** PRs that do multiple things at once are explicitly contrary to the codebase's review norms, regardless of how good the bundled changes are individually.

If at any point during the port you find yourself reaching past the rules below, treat that as a signal — *the port has met its limit, not the porter has met theirs.* The [§When the discipline doesn't fit](#when-the-discipline-doesnt-fit) off-ramp at the bottom of this section is the proper resolution; it is on the same success tier as a completed port.

### Host-side: stay in the lane

The host-side discipline divides cleanly along a line between *the program factory body* and *everything around it*:

- **The program factory body is the port.** The `create_program_artifacts` function (and any helpers it calls) is where Metal 2.0's host API is constructed — this code will be heavily rewritten by the port, and that's the work. Stay inside the Metal 2.0 transformation patterns documented in [§Construct paired spec + run-args](#construct-paired-spec--run-args) and [migration guide](../shared/migration_guide.md). Don't refactor adjacent code in the factory while you're there. Don't tighten or loosen a `TT_FATAL` that lives inside the factory. Don't reorder, rename, or "clean up" variables beyond the API renames documented (e.g., `cb_*` → `dfb_*`). The legacy CB API (`CBDescriptor`, `.cbs`, etc.) is replaced by `DataflowBufferSpec` and its companions — no CB references should survive in the post-port factory code (see also Kernel-side whitelist rule 1 for the symmetric kernel-side statement).

- **The op-level host code outside the factory is off-limits.** The device-operation class itself (`validate`, `invoke`, `compute_output_specs`, attribute parsing, the `OpInputs` / `OpParams` definitions, runtime-arg validation, tensor-dtype checks, etc.) is *not* part of the Metal 2.0 port. Do not edit it. Even if the change seems trivial, even if it seems correct, even if you can see exactly what it should say. If you encounter something here that wants changing — a too-tight validation, a stale comment, a `TT_FATAL` whose message is wrong, a missing check — write it up in the port report under findings. Do not change the file.

There are three *documented* exceptions to the off-limits rule — each a device-op-class edit the port forces, each recorded prominently in the port report. The full rationale and procedure for each live in the [TTNN integration doc — Device-operation-class edits the port forces](../shared/ttnn_factory.md#device-operation-class-edits-the-port-forces); in brief:

1. **Pybind lines for a legacy factory entry point the port makes vanish** (`create_descriptor` is the canonical case) — deletion is mandatory to keep the build green, and it's a user-visible surface change worth a Handoff-points entry.
2. **A factory parameter that exists only for a pybind hook** (e.g. layernorm's `create_descriptor` taking an extra `core_range_set` used only by its pybind hook) — drop the parameter, inline its production default in the factory body, and delete the pybind hook that passed it (mechanically exception 1 with an extra parameter to unwind).
3. **A direct-descriptor op has no factory struct to port** — `create_descriptor` sits on the device-operation itself with no `program_factory_t`, and the framework shim that accepts that shape recognizes only `create_descriptor`, so replacing the method would leave the op failing `DeviceOperationConcept`. Move the factory methods into a nested `<OpName>ProgramFactory` and declare the one-alternative variant. Structural, but mechanical, and it lands the op on the same shape as every other ported op.

**The op's cache key is not an exception.** A custom `compute_program_hash` — or a backdoor `attribute_values` / `to_hash` — stays exactly as it is, on every port path. See [The cache key: leave the custom hash alone](../shared/ttnn_factory.md#the-cache-key-leave-the-custom-hash-alone).

None of these extend to any other device-op-class edit. Everything else here stays exactly as it is, routed to the report.

Concrete example of what *not* to do, drawn from a prior porting attempt:

```cpp
// In the op's device-operation class (NOT the program factory):

// Before the port:
TT_FATAL(k.dtype() == DataType::UINT32, "Only UINT32 dtypes are supported for k!");

// Tempting "improvement" during the port:
TT_FATAL(k.dtype() == DataType::UINT32 || k.dtype() == DataType::INT32,
         "Only UINT32 & INT32 dtypes are supported for k!");
```

This change is wrong in context: INT32 support is Quasar-only, and this op doesn't target Quasar yet. But more importantly, *whether or not it's correct in context isn't the porter's question to answer.* The change is unrelated to the Metal 2.0 port. It belongs in a separate PR with its own review. Bundled into the port, it muddies attribution and crowds out the actual deliverable. The right action: leave the `TT_FATAL` exactly as it is, and write a finding in the port report ("`k.dtype()` is restricted to UINT32; INT32 also seems plausible — flagging for owner review").

### Kernel-side whitelist

The following are the *only* changes you should be making to kernel code during a Metal 2.0 port. In `#include` terms, the port **adds exactly two headers**: `experimental/kernel_args.h` (the argument accessors `get_arg` / `args::` and the binding tokens `dfb::`, `sem::`, `tensor::`) and `api/dataflow/dataflow_buffer.h` (the `DataflowBuffer` type that replaces the legacy `CircularBuffer` — rule 1; the now-unused `CircularBuffer` include drops with rule 1's sweep). A kernel that binds a `GlobalSemaphore` also adds `api/dataflow/global_semaphore.h` ([CCL ops](../shared/ccl_port.md#kernel-side-the-device-object)); fabric kernels keep their fabric includes, and the `global_sem::` / `fabric::` / `fabric_mux::v1::` / `fabric_mux::v2::` / `mesh_socket::` / `host_device_socket::` tokens come from the generated headers like the others. **Nothing else changes.** Types the kernel keeps using unchanged across the port — `TensorAccessor`, `Semaphore` — come from the same headers before *and* after, so you neither add nor touch their includes (don't go hunting for them). The *generated* headers (`kernel_args_generated.h`, `kernel_bindings_generated.h`) are auto-included by the build system — do **not** `#include` those yourself.

**1. CircularBuffer → DataflowBuffer.** The object-type swap. The canonical FIFO methods (`reserve_back` / `push_back` / `wait_front` / `pop_front`) map **1:1**, names unchanged. Variable-name updates are limited to following the API rename (`cb_*` → `dfb_*`), to keep the kernel readable — don't rename for any other reason.

The full CB-method → DFB-method mapping is the **[CB→DFB API whitelist](../shared/cb_dfb_api_whitelist.md)** — canonical FIFO, size / layout queries, tile / format metadata getters, public cursor peeks, scalar tile reads, and cursor surgery. It is **authoritative**: consult it for anything past the canonical FIFO calls, and **do not improvise a DFB spelling**. Two notes on how *this* port uses it:
- **Transfers stay as-is** — minimal-diff wins over the whitelist's preference. The whitelist prefers rewriting DM transfers to the Device 2.0 `Noc` APIs (`noc.h`) and marks the leftover-peek idiom "❌ avoid." That preference is a **Device 2.0 cleanup, out of scope here.** Keep the existing transfer idiom: a public `get_*_ptr` peek feeding the kernel's existing `noc_async_*` call is fine — the whitelist itself calls it "cleanup debt, not evil." Rewriting transfers enlarges the diff and the outcome variability this recipe exists to bound.
- **Cursor surgery is whitelisted.** A kernel that mutates FIFO pointers directly — `get_local_cb_interface(cb).fifo_wr_ptr = …`, rewind / jump / hold-wr — maps to the DFB `evil_set_*` setters (whitelist §D). Snapshot first with a public `get_*_ptr` peek if the pattern needs it. This is a sanctioned WH/BH kernel change; **never** leave a raw `LocalCBInterface` field write in place.

> ⚠ **This rule covers the _plain_ CircularBuffer only — a `GlobalCircularBuffer` does NOT become a `DataflowBuffer`.** A GlobalCircularBuffer is a *user-managed* buffer (its lifetime outlives the Program). The legacy codebase pervasively calls it a *"remote CB"* — `global_cb` parameters, a `CircularBufferConfig` named `remote_cb_config`, the `CircularBufferConfig::remote_index()` method, the `remote_circular_buffer.h` device header. Its Metal 2.0 analog is the user-managed **`GlobalDataflowBuffer`**: the split is by *lifetime* (GlobalCB → GlobalDFB), **not** by the word "remote." `GlobalDataflowBuffer` is **not implemented today**, so a factory that uses a GlobalCircularBuffer is **blocked**. Two traps to avoid:
> - **Don't** map it onto `DataflowBuffer` on the strength of "CircularBuffer → DataflowBuffer" above.
> - **Don't** reach for the **`CrossNodeDataflowBuffer`** stub because the legacy name says *"remote."* A cross-node DFB (the device-side `experimental::CrossNodeDFB`, `api/dataflow/cross_node_dfb.h`; there is no host spec for it) is an *ephemeral* buffer split from `DataflowBuffer` on the *locality* axis (same-node vs. cross-node). It has **no legacy analog** — legacy cross-node dataflow was hand-rolled NoC + semaphores — and is **never a port target**.
>
> A GlobalCircularBuffer should have been blocked upstream by the [audit's GlobalCircularBuffer entry](../audit/metal2_audit.md#globalcircularbuffer--unsupported). If one reaches you anyway, capitulate on that factory ([§When the discipline doesn't fit](#when-the-discipline-doesnt-fit)) — the op's other factories may still be portable.

> **A few CB APIs have no `DataflowBuffer` twin at all** — notably `get_cb_tiles_acked_ptr` / `get_cb_tiles_received_ptr` (whitelist §D). A kernel that calls one **cannot be ported today.** Do not work around it: stop, note it prominently in the port report, and capitulate on that factory ([§When the discipline doesn't fit](#when-the-discipline-doesnt-fit)) — the op's other factories may still be portable.

> A few `CircularBuffer` methods have no `DataflowBuffer` twin — the pointer-selection wrappers (`AddrSelector`, `CircularBufferView`, `use<AddrSelector::READ_PTR>(cb)`). These don't port across as methods; instead the wrapper *drops*, because a bare `DataflowBuffer` used as a NoC source/destination is already pointer-sourced (e.g. `noc.async_write(use<…READ_PTR>(cb_out), …)` becomes `noc.async_write(dfb_out, …)`). When a CB-only method has no DFB equivalent, expect the DFB to make the wrapper unnecessary rather than porting it. **One exception: a multicast destination.** There a bare `DataflowBuffer` resolves to its *write* pointer, so `use<…READ_PTR>(cb_x)` as a multicast destination becomes `read_ptr_view(dfb_x)` (`dataflow_buffer.h`); dropping the wrapper would silently multicast to the wrong address.

This transition is **total**. Post-port, *no* `CircularBuffer` references survive — neither on the kernel side (the rule above) nor on the host side (where `CBDescriptor`, `.cbs`, and any other legacy CB-API references are replaced by `DataflowBufferSpec` and friends per [§Construct paired spec + run-args](#construct-paired-spec--run-args)). Sweep both sides: stale comments referencing CB, unused `#include`s, helper functions named `MakeCB*`, dead-code paths still building `CBDescriptor` — all gone. A grep for `CircularBuffer` and `CBDescriptor` across the op directory at the end of the port should return zero hits in code (only legacy-comparison artifacts in the port report, if any).

```cpp
// Legacy:
CircularBuffer cb_in(cb_in_idx);
cb_in.wait_front(1);
cb_in.pop_front(1);

// Metal 2.0:
DataflowBuffer dfb_in(dfb::in);
dfb_in.wait_front(1);
dfb_in.pop_front(1);
```

**2. CB id → `dfb::` token at LLK / kernel-lib call sites.** Magic-number CB indices (some older kernels hardcoded these) and `uint32_t cb_*_idx` CTA reads are replaced by the `dfb::<name>` handle. The token's implicit conversion to `uint32_t` lets it flow into LLK primitives (`reduce_init`, `pack_tile`, `matmul_init`, etc.) and kernel-library helpers expecting a CB id, without extraction or wrapping.

> A CB index carried by a *named* CTA (`get_named_compile_time_arg_val("cb_in")`) converts the same way — to `dfb::cb_in`, **not** to `get_arg(args::cb_in)`. Whether the legacy CB index arrived positionally or by name, it becomes a DFB binding, never a named argument (rule 4). Named args are for non-CB scalars.

```cpp
// Legacy:
constexpr uint32_t cb_in_idx  = get_compile_time_arg_val(0);
constexpr uint32_t cb_out_idx = get_compile_time_arg_val(1);
reduce_init<...>(cb_in_idx, cb_scale_idx, cb_out_idx);
pack_tile(0, cb_out_idx);

// Metal 2.0:
reduce_init<...>(dfb::in, dfb::scale, dfb::out);
pack_tile(0, dfb::out);
```

> **The `dfb::name → uint32_t` conversion is a decoupling shim, not the default.** It exists to bridge a named handle into call sites that aren't on Metal 2.0 — LLK primitives and shared / other-op helpers (*escapes*) that can't all port at once. Where Metal 2.0 offers a native mechanism, prefer it: e.g. tile/format metadata now comes off the `DataflowBuffer` object directly (rule 7), so query the object rather than passing `dfb::name` into a legacy `get_*(cb_id)` helper. The one sanctioned use of the conversion for metadata is the `constexpr` case rule 7 carves out, where the object route cannot express the value at all.

**3. Resource construction from named tokens.** Every kernel-side resource is constructed from its named binding token:

```cpp
DataflowBuffer  dfb_in(dfb::in);
TensorAccessor  input(tensor::input);
Semaphore       done(sem::done);
uint32_t out_ready_addr = GlobalSemaphore(global_sem::out_ready).address();   // CCL ops
auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::forward);   // CCL ops
```

The `GlobalSemaphore`, socket and fabric constructions, and the legacy idioms they replace, are in [Porting CCL ops](../shared/ccl_port.md).

For `TensorAccessor` specifically, this *replaces* the legacy multi-step construction dance. The host-side binding mechanism now packs the layout metadata into the kernel's compile-time args at program creation and auto-injects the per-enqueue base address — work the kernel used to do explicitly via `TensorAccessorArgs<N>()` (with manual offset chaining) and a buffer-address RTA read. The kernel-side rewrite collapses to the one-line construction:

```cpp
// Legacy:
constexpr auto input_args = TensorAccessorArgs<N>();    // N = preceding CTA count
constexpr auto index_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
uint32_t input_addr = get_arg_val<uint32_t>(0);
uint32_t index_addr = get_arg_val<uint32_t>(1);
auto input = TensorAccessor(input_args, input_addr);
auto index = TensorAccessor(index_args, index_addr);

// Metal 2.0:
auto input = TensorAccessor(tensor::input);
auto index = TensorAccessor(tensor::index);
```

If positional RTAs survive after the buffer-address RTA goes away (uncommon — most ports also convert all RTAs to named per rule 4), re-index them.

> *Third (page-size) argument drops.* Some legacy accessors pass an explicit page size as a **third** constructor argument — `TensorAccessor(args, addr, page_size)`, where `page_size` is a CTA or RTA value. The Metal 2.0 form takes no such argument: the binding token supplies the correct aligned page size automatically, so the third argument simply falls away in the collapse to `TensorAccessor(tensor::name)` (its host-side CTA/RTA emission drops with it — see [Dropped Plumbing](#dropped-plumbing)). **Don't preserve or re-thread it** — carrying the page size forward as a named arg recreates exactly the plumbing the binding model removes. The audit has already confirmed that every third-argument site reaching you is safe to drop, and lists the sites in the brief; a site whose page size could *not* be dropped never arrives (the audit gates it). A listed site may *additionally* carry a `TensorParameter` relaxation — the brief flags that separately; it is distinct port work, not part of the third-argument drop.

> *Boundary note:* `dfb::name` implicitly converts to `uint32_t`; `sem::name`, `tensor::name`, `global_sem::name`, `fabric::name`, `fabric_mux::v1::name` / `fabric_mux::v2::name`, `mesh_socket::name` and `host_device_socket::name` do not. The recipe assumes no out-of-op call site requires passing one of those handles — see [§Read this first](#read-this-first). If you encounter one, that's an assumption violation; stop and document per the off-ramp below. A `GlobalSemaphore`'s *address* is not a handle: the kernel holds it as a plain integer from `GlobalSemaphore(global_sem::<name>).address()` and passes it wherever legacy did, out-of-op fabric helpers included ([CCL ops](../shared/ccl_port.md#kernel-side-the-device-object)).

**4. Named arguments throughout.** Compile-time, runtime, and common runtime arguments all become named via `get_arg(args::<name>)`. The CTA / RTA / CRTA distinction is a host-only concern; the kernel uses one uniform retrieval syntax. Pick names that match the variables they were going to be assigned to. All of a kernel's argument names share one `args::` namespace, so where a CTA and an RTA would take the same name (a local shadowing a file-scope CTA of the same name), suffix the compile-time one `_ct`; the kernel's variables keep their names. An argument the kernel reads but never uses ports like any other: name it. Dropping it is cleanup for the report, not port work. (The exception is a dead CB's index CTA, which drops with the CB.)

```cpp
// Legacy:
constexpr uint32_t page_size = get_compile_time_arg_val(0);
constexpr uint32_t num_pages = get_compile_time_arg_val(1);
uint32_t start_page          = get_arg_val<uint32_t>(0);
uint32_t bank_id             = get_common_arg_val<uint32_t>(0);

// Metal 2.0:
constexpr auto page_size = get_arg(args::page_size);  // CTA
constexpr auto num_pages = get_arg(args::num_pages);  // CTA
auto start_page          = get_arg(args::start_page); // RTA
const auto bank_id       = get_arg(args::bank_id);    // CRTA
```

**Array arguments** — `auto block = get_arg(args::block);` read as `block[i]` — when the kernel reaches an argument **as an element of an indexed collection**, not as a distinct named field: its **count isn't a source literal** (a loop bound by a CTA *or* a runtime value), or an element is **data-selected** (`get(k)`, `k` picked from the data). One legacy block becomes one array with the same elements in the same order, so `get_arg_val<uint32_t>(base + i)` becomes `block[i]`. A **distinct field read a fixed number of times is named**, *including* one whose legacy offset was runtime-dependent (a scalar read *after* a variable-count block): named args are addressed by name, so the legacy offset disappears. `arg_index++` is not a collection signal; conversely, don't try to *name* a genuine collection element (a per-iteration local isn't a stable name). A **sentinel** that terminates a scan-until-value loop is the block's last element and stays in the array. **Varargs** (`get_vararg(i)` / `get_common_vararg(i)` / `get_compile_time_vararg(i)`) only where an array can't hold the block: one that is empty in some configuration, or whose length differs between the kernel's nodes. See [Caution: Named fields stay named; indexed collections become array arguments](../shared/port_patterns.md#caution-named-fields-stay-named-indexed-collections-become-array-arguments). **Report any retained varargs use in the port report.**

**5. No raw pointers in arguments.** Raw pointers — typically buffer base addresses — must not be passed as compile-time, runtime, common runtime, or vararg arguments. The binding mechanism handles base addresses for tensors automatically, and the kernel reaches the tensor through `TensorAccessor(tensor::name)` (**Case 1** bindings, the common case).

> *A kernel that does its own arithmetic on a tensor's raw base address (a **Case 2** binding) has no Metal 2.0 form today.* `TensorAccessor` has no raw-base getter (no `get_bank_base_address`); the replacements (`LocalTensorAccessor` for the kernel's own shard, `ShardView` for another core's shard, `BankView` for another bank) rewrite the access, which is out of port scope. The audit gates on Case 2, so you should not meet one. If you do, **stop on that factory** and report the site. Do **not** smuggle the address through a CRTA/RTA — even from an **op-owned** tensor, where the address is stable and it would be *strictly* correct, this is a path we deliberately do not take (it normalizes the very pattern Metal 2.0 exists to remove). The one legitimate alternative: if the kernel's access fits a **borrowed-memory DFB** — it reads the data through a `dfb::name` (`get_read_ptr()`), not raw arithmetic — use that. A borrowed DFB is a real framework-managed binding (its backing address refreshes on every cache hit), not a smuggle.

> *Host-computed base-pointer offset — abort the port.* When the legacy host pre-composed a base pointer with a host-side-computed offset (`tensor.buffer()->address() + compute_offset(attrs)`) and passed the result through an RTA, there is **no** Metal 2.0 path: a `TensorBinding` auto-captures the base address but provides no offset hook, and adding the `+ offset` arithmetic kernel-side is off-whitelist (it relocates host computation into the kernel — exactly what the whitelist forbids). **Prominently document the site in the port report and abort the port** — capitulate per [§When the discipline doesn't fit](#when-the-discipline-doesnt-fit). This is an op-owner pre-port fix, now gated by the audit's [Offset base pointers](../audit/metal2_audit.md#offset-base-pointers) gate; a cleared audit means none remain.

**6. Conditionally bound resources (DFB, tensor, semaphore).** A binding declared conditionally on the host (omitted from the kernel's bindings when a path isn't taken) requires kernel-side coordination:

- The condition that selects the binding moves from a CTA to a kernel-side `#define` (emitted by the host via `KernelSpec::compiler_options.defines`).
- `#ifdef`-gate the `constexpr` alias of the binding token at file scope.
- `#ifdef`-gate any expression — including file-scope ternaries — that references the alias.

```cpp
// Legacy:
constexpr uint32_t cb_fusion_idx = get_compile_time_arg_val(2);
constexpr bool fuse_pre_add      = get_compile_time_arg_val(3);
constexpr uint32_t cb_x = fuse_pre_add ? cb_fusion_idx : cb_out_idx;

// Metal 2.0:
#ifdef FUSE_PRE_ADD
constexpr uint32_t cb_fusion = dfb::fusion;
#endif
#ifdef FUSE_PRE_ADD
constexpr uint32_t cb_x = cb_fusion;
#else
constexpr uint32_t cb_x = cb_out;
#endif
```

The `#ifdef` runs at the preprocessor stage, before the C++ compiler sees the code — so `dfb::fusion` never enters name lookup in the unfused build, and the conditionally-bound resource is honored end-to-end. See [patterns catalog — Conditional / optional resource bindings](../shared/port_patterns.md#pattern-conditional--optional-resource-bindings) for the deeper rationale.

**7. DFB metadata via the object, not cb-id free functions or JIT arrays.** Compile-time tile / format metadata the kernel used to read by cb id — free functions (`get_tile_size(cb_id)`, `get_dataformat(cb_id)`) or `chlkc_descriptors.h` array lookups (`pack_tile_size[cb_id]`, `unpack_src_format[cb_id]`, …) — is now a **member getter** on the `DataflowBuffer` object: `get_tile_size(cb_id)` → `dfb.get_tile_size()`, and so on. The cb id is gone in Metal 2.0, so these lines must be rewritten — query the object. The complete legacy-array / free-helper → DFB-getter table (metadata **and** size / layout queries) is the [CB→DFB API whitelist §A / §B](../shared/cb_dfb_api_whitelist.md) — use it as the lookup rather than guessing a getter name. **One exception, keyed on the legacy declaration:** a member getter cannot produce a *constant expression*, so a metadata value the legacy kernel declared `constexpr` keeps the free-function form with the binding token (`get_tile_size(dfb::in)`); everything else uses the getter. Never demote a legacy `constexpr` to `const` to make a getter fit — depending on the site that is either a compile error or a silent loss of constant folding, and the latter is a performance change the port is not entitled to make. See [§A — `constexpr` metadata values](../shared/cb_dfb_api_whitelist.md#tile--format-metadata-jit-descriptors).

**8. Comments — preserve.** The kernel's self-documentation is load-bearing. Slight tweaks to align an existing comment with the line you're forced to change are fine; **deletion is not.** When in doubt, err on the side of preserving information. **A previous porter deleted huge blocks of highly relevant comments while adding `#ifdef`s** — do not repeat that.

The temptation is strongest when adding `#ifdef` blocks — the new structure may feel like it "obviates" an old explanatory comment that sat above the conditional. It doesn't. The explanation of *why* the conditional exists is still valuable; the change in HOW it's gated doesn't retire the WHY. Keep the comments.

The opposite trap: a comment on a line you're *right* to delete. Rules 1–2 remove hardcoded CB-index constants (e.g. `constexpr uint32_t cb_id_in1 = 1;  // mcast receives all kv_heads; compute picks which to matmul`) — but that comment was never about the magic number; it documented the **buffer's role**, which survives as the DFB. Don't let the explanation die with the deleted line: **relocate it** to where the concept now lives — the `DFBBinding` on the host `KernelSpec`, or the `DataflowBuffer` construction / first use in the kernel. A comment you write or relocate must be self-contained: it may not cite a `METAL2_*.md` artifact or this recipe (see [Generated docs in the op directory](#generated-docs-in-the-op-directory)).

**9. No edits to kernel code outside the op's directory.** Shared kernels (under `ttnn/cpp/ttnn/kernel_lib/`, framework primitive locations, or anywhere outside this op's own top-level directory) are vetted for Metal 2.0 compatibility *before* op porting begins. If you find you need to edit one to complete the port, that's a signal the vetting missed something — and the most valuable thing you can do is surface that fact, not bundle the fix. Document in the port report:

- The shared kernel file (path).
- The function or construct that needed change.
- What Metal 2.0–side change would have been needed (named-arg conversion, `dfb::` handle plumbed through a uint32_t parameter, etc.).

The fix belongs in a separate PR, owned by the team responsible for the shared kernel. **Do not bundle external-kernel changes into the port PR.** If the implicit conversion `DFBBindingToken → uint32_t` is enough to make a call site work without modifying the callee, that's fine — pass the handle and move on. But if you'd need to edit the callee, stop.

**This rule is about framework code — kernel-lib, LLKs, `tt_metal/` primitives — not about peer ops.** A kernel that lives under `ttnn/cpp/ttnn/operations` and is bound by several ops is governed instead by [patterns catalog — Porting a shared kernel](../shared/port_patterns.md#caution-porting-a-shared-kernel): reuse the `_metal2` fork beside the original, or create it there. Adding that fork in a peer op's directory is sanctioned; editing the legacy kernel it sits next to is not.

### When the discipline doesn't fit

If you reach a point where the changes the port would require fall outside the host-side scope or the kernel-side whitelist above, **stop.** Don't improvise. Don't introduce a "clever" workaround. Don't expand the rules by one "just this once." Capitulate gracefully.

**This is not a failed port — it is a *successful capitulation*.** Same success tier as a clean port. The framework's calibration depends on knowing where its assumptions break, and a grounded capitulation gives the maintainers a clear picture of what to refine before the next porting wave. A creative workaround buried in a diff gives them noise; a clean writeup gives them signal.

**Size is not a fit gap — do not capitulate on it.** This off-ramp is for when Metal 2.0 genuinely *cannot express* something, or the change reaches outside the op's directory — a real capability or scope limit. It is **not** for a port that is merely large. The workflow runs you as a fresh primary session on a 1M-context model; a long stretch with no green build until the last source flips is the *expected* shape of an atomic multi-source factory (see [Construct](#construct-paired-spec--run-args)), not a stop signal. A factory that genuinely overruns even a 1M primary budget is a *vehicle* limit, not a capability gap: hand the **whole** factory to another fresh primary instance to continue from `METAL2_PORT_PLAN.md` — never leave a half-converted factory, which does not build and is not a deliverable. And before recording any capitulation, re-read the [patterns catalog](../shared/port_patterns.md): the construct you think is unsupported is often covered there.

Record it in the port report as a **[Handoff points](#handoff-points)** entry, and set the report's top-line **[Outcome](#outcome)** to `CAPITULATED`:

- The op (path, factory).
- The file and the specific lines / constructs that needed to change.
- A short explanation of *why* mechanical conversion failed — what the code was doing that didn't fit a binding-token replacement, a comment-preserving `#ifdef`, the host-side-scope boundary, or whichever rule was the sticking point.
- (If you can sketch it) what the off-rules change would have been, accurate enough that a maintainer can evaluate the gap.

**The stop-signal we see most often:** *if you find yourself reaching past the op's own directory to make kernel changes, that's the signal.* The op shouldn't have made it to porting if its kernel needs out-of-dir changes — flag this prominently in the report. Other signals will surface as porting experience accumulates; this list will grow.

---

## Construct paired spec + run-args

*Mechanical translation from the plan. Build each resource's spec entry and its run-args entry together. Every edit in this step — host-side and kernel-side — is governed by the [§Scope discipline](#scope-discipline) section above.*

**Expect a long stretch with no green build — that's normal.** When the factory runtime-selects multiple kernel sources, the conversion is *atomic*: the factory and every source it can bind flip together, and nothing compiles until they all do (see [the atomic-unit note](#read-this-first)). For a large multi-source factory that can mean converting thousands of lines across a dozen files before the first successful build. That is the expected shape of the work, not a sign the approach is wrong — don't read the missing green build as a stop signal, and don't reach for a workaround to force an early partial compile. Convert the whole unit per the plan, then build.

**Operating principle**: prefer designated initializers. Metal 2.0 was designed to support them and the spec reads as data, not as procedure. This holds for resource bindings specifically: write `DFBBinding`s in the full designated-initializer form —

```cpp
DFBBinding{
    .dfb_spec_name = INPUT,
    .accessor_name = "in0",
    .endpoint_type = DFBEndpointType::CONSUMER,
}
```

— **not** the `ProducerOf(...)` / `ConsumerOf(...)` / `StridedConsumerOf(...)` / `AllConsumerOf(...)` convenience factories. Those factories exist to trim boilerplate in unit tests, but inside a block of designated-initializer specs a call expression reads as an outlier, and it hides the `endpoint_type` and `access_pattern` that the full form states inline. Keep the spec uniform and the roles explicit.

**End every braced initializer's last field with a trailing comma**, as the example above does. Without it `clang-format` aligns the whole list to the opening brace instead of block-indenting it, and the result is unreadable and churns the diff. This is worth getting right *as you write*, not at the end: a port declares one of these per binding — dozens across a normal factory — and the pre-commit hook reformats all of them at once, so the cost of the habit not being there arrives as a large unexpected diff on top of a failed first commit.

**`Table`s are maps, not vectors.** Several spec fields that look list-like — `compile_time_args`, `runtime_arg_values` / `common_runtime_arg_values`, `unpack_modes`, `defines`, `tensor_args` — are `Table` (a hash-friendly map type), *not* `std::vector`. `Table` has **no `push_back`, no `at()` and no iterator-pair constructor**; building one the way you'd build a vector won't compile. Use brace-init `{{key, value}, …}`, `insert` / `emplace`, `operator[]`, `get(key)` for a lookup (an optional reference, empty when the key is absent), or the single-argument range constructor `Table(existing_map)` (e.g. to convert a legacy `std::map` of defines). When a `Table` must be built conditionally, declare it and `insert`/`emplace` into it — don't reach for `push_back`.

For each resource type, construct the spec entry and its run-args entry as a pair. The order emerges naturally from the op's existing structure (reader / writer / compute order, tensor → DFB → semaphore precedence); the recipe does not prescribe a fixed sequence.

- **`KernelSpec` ↔ `KernelRunArgs`.** For each planned `KernelSpec`, build the schema (`compile_time_args`, `runtime_arg_schema`, `dfb_bindings`, `tensor_bindings`, `semaphore_bindings`, `hw_config`, `compiler_options` — the last two have their own subsections, [Hardware configuration](#hardware-configuration) and [Compiler options](#compiler-options), because they are the easiest fields to break silently); alongside, build the corresponding `KernelRunArgs` entry (`runtime_arg_values` and `common_runtime_arg_values`). If the kernel has no RTAs, the run-args entry may be omitted entirely.

  `runtime_arg_values` is keyed **name-first, then node** (`name → node → value`). Legacy factories almost always set RTAs **node-first** (a loop over cores, values assigned per core). To bridge that without hand-inverting the loop, use `AddRuntimeArgsForNode` (from `program_run_args.hpp`) — keep the legacy per-node loop as-is and let the helper transpose into the name-first table:

  ```cpp
  KernelRunArgs kra{.kernel = READER};
  for (const auto& core : cores) {
      AddRuntimeArgsForNode(kra.runtime_arg_values, core,
          {{"start_page", start_page_of(core)}, {"num_pages", num_pages_of(core)}});
  }
  ```

  For a single-node kernel, `MakeRuntimeArgsForSingleNode(node, {{"num_pages", n}})` builds the table inline. **Use whichever form makes the port easiest** — the helper for a node-first loop (the common case), or the native name-first table written directly where that is simpler. What you should *not* do is **re-architect the legacy loop into name-first form as part of this port**: inverting the loop nesting buys nothing for the port and adds transposition-error risk on top of an already-large host rewrite. A name-first restructure is a worthwhile *separate* cleanup, not port work — as is the tidy-up it exposes: an RTA set to the **same value on every node** is really a CRTA (`common_runtime_arg_values`). Note such a case for that later pass; do **not** convert it here (RTA→CRTA changes dispatch semantics). See the [migration guide](../shared/migration_guide.md) for the `runtime_arg_values` shape.
- **`DataflowBufferSpec`.** Build with `entry_size`, `num_entries`, `data_format_metadata`, and `tile_format_metadata` **copied from the legacy CB's `format_descriptors[i].tile`** when that field was set ([rationale](../shared/migration_guide.md#dataflowbufferspec)). There is no placement field — placement derives from the kernel bindings. **`entry_size` and `num_entries` are set once at spec construction**; compute them from anything construction can reach (input tensor shapes / shard specs, fields on `operation_attributes`). Everything else keys off the legacy CB's shape:

  - **Borrowed memory** → set `borrowed_from = <tensor_parameter_name>`, naming the `TensorParameter` whose buffer backs the DFB. The backing L1 address resolves at runtime from the corresponding `TensorArgument`, so the backing memory needs no `dfb_run_overrides` entry.
  - **Aliased CBs** → set each spec's `advanced_options.alias_with` to mutually name the other members of the alias group. [Pattern: Aliased DFBs](../shared/port_patterns.md#pattern-aliased-dfbs-legacy-aliased-cbs).
  - **Sync-free or single-ended, one toucher** — it cannot present a FIFO producer *and* consumer on distinct kernels (a sync-free address-source CB with no FIFO ops, or a single-ended one like the packer writing into resident output) → normal spec, **self-looped**: bind the touching kernel as both PRODUCER and CONSUMER. Legal on Gen1 for **compute and DM kernels alike** — the DFB lowers to a plain circular buffer one RISC both fills and drains, so runtime behavior is identical to the legacy CB. A DM self-loop is Quasar-uplift's concern (rejected on Gen2), not a Gen1 blocker. [Pattern: Sync-free and single-ended CBs → self-loop DFB](../shared/port_patterns.md#pattern-sync-free-and-single-ended-cbs--self-loop-dfb).
  - **Two distinct touchers** — commonly a **dual-instance work-split** (one source instantiated Reader-config + Writer-config over the same grid, both raw-touching the CB) → **assign 1P+1C**, one kernel PRODUCER and the other CONSUMER. Not a self-loop, and not the multi-binding flag. A sync-free touch is role-free on Gen1, so the label is cosmetic. [Pattern: Two-toucher DFB → assign 1P+1C](../shared/port_patterns.md#pattern-two-toucher-dfb--assign-1p1c-dual-instance-work-split) carries the full endpoint-assignment procedure.
  - **Genuine multi-binding** — the kernel-touch census can't fit 1P+1C (**≥3 distinct touchers**, e.g. a hidden co-filler *plus* a downstream consumer, or **≥2 kernels locked to the same FIFO role**) → normal spec with `advanced_options.allow_instance_multi_binding = true`. The legacy co-fill / multi-read still happens byte-for-byte, and the flag self-documents the Quasar debt (a hard error on Gen2, exactly where the uplift must refactor — no separate tracking needed). **Re-derive from the census before setting it**: a two-toucher work-split the brief called "multi-binding" is a 1P+1C, not a flag.
  - **Dead CB** the brief flagged (zero endpoints) → build **no** spec. Drop the allocation and any dead CTA carrying its index, recording each with `file:line` in the report. A dead CB has no behavior, so the drop is zero-functional-change; a bindingless DFB is rejected by the validator regardless.
  - **GlobalCircularBuffer** → **blocked**; it is not a `DataflowBufferSpec` target ([kernel-side whitelist rule 1](#kernel-side-whitelist)). Build no spec, don't reach for the `CrossNodeDataflowBuffer` stub, and capitulate on the factory ([§When the discipline doesn't fit](#when-the-discipline-doesnt-fit)).
- **`SemaphoreSpec`.** Build with `target_nodes`. (Semaphores have no per-execution counterpart on `ProgramRunArgs`.)
- **`TensorParameter` ↔ `TensorArgument`.** Declare each tensor as a `TensorParameter` (using `<tensor>.tensor_spec()`); alongside, add the corresponding `TensorArgument` to `ProgramRunArgs::tensor_args`. Here `<tensor>` is the device-resident `ttnn::Tensor` arriving via `tensor_args` / `tensor_return_value`; the `TensorArgument` must reference that same tensor (the framework matches it back by `MeshTensor` identity, so a copy fails) — see the [TTNN integration doc — Extracting the tensor](../shared/ttnn_factory.md#extracting-the-tensor). Build the `TensorArgument` by passing the `MeshTensor` **directly** (`{INPUT, input}`); do **not** wrap it in `std::cref` / `std::reference_wrapper<const MeshTensor>`. `TensorArgument` is a `reference_wrapper`-backed variant and the implicit conversion binds the reference for you — the explicit `std::cref` adds noise without changing behavior.
- **Op-owned tensors — keep the legacy construction, release the `MeshTensor`.** Only when the legacy factory allocated its own device tensors beyond the op's io (audit Q1) — the tensors the legacy `WorkloadDescriptor` carried as `WorkloadBuffer`s (sliding-window config / reader-index LUTs and the like). Most ports have none. In the legacy world the *whole* `ttnn::Tensor` had to be kept alive (a `std::shared_ptr<Tensor>` owner) because `~Tensor` force-deallocates the device memory regardless of who else holds the buffer; Metal 2.0 replaces that with an owning `MeshTensor` parked in `op_owned_tensors`.

  **Keep the legacy tensor construction verbatim** — including any host-data population (`construct_on_host_config_tensor` → `move_config_tensor_to_device`, `create_device_tensor`, `to_device`). Only the tail changes: move the owning `MeshTensor` *out* of the built tensor with `release_mesh_tensor()` and into the artifact, then bind it like an io tensor.

  ```cpp
  // Legacy (WorkloadDescriptor):
  //   auto owner = std::make_shared<Tensor>(std::move(config_tensor));
  //   workload_descriptor.buffers.push_back({owner, owner->buffer()});

  // Metal 2.0 — the construction of `config_tensor` above this line is UNCHANGED
  // (build host data → move_config_tensor_to_device / to_device):
  std::vector<tt::tt_metal::MeshTensor> op_owned;
  op_owned.reserve(n);    // n = number of op-owned tensors (halo: 4 — pad0/pad1/gather0/gather1).
                          // MANDATORY before any bind: pins element addresses so the refs below stay valid.

  // Repeat this block for EACH op-owned tensor. Construction of `config_tensor` is the
  // UNCHANGED legacy build (host data -> move_config_tensor_to_device / to_device).
  op_owned.push_back(config_tensor.device_storage().release_mesh_tensor());  // owning move-out
  const auto& owned = op_owned.back();                  // THIS tensor's element — bind against it, never reuse
  spec.tensor_parameters.push_back(
      TensorParameter{.unique_id = CONFIG, .spec = owned.tensor_spec()});
  run_args.tensor_args.emplace(CONFIG, owned);          // direct MeshTensor ref; no std::cref

  // ... at assembly: ProgramArtifacts{ .spec = ..., .run_params = ..., .op_owned_tensors = std::move(op_owned) }
  ```

  `release_mesh_tensor()` (on `DeviceStorage`) transfers the `MeshTensor` out and leaves the source `Tensor` deallocated-but-harmless — the later `~Tensor` finds nothing to free. The released tensor's `TensorSpec` and mesh-coordinate coverage ride along inside the `MeshTensor`, already correct: no hand-built spec, no topology assumption, and exactly the coverage the legacy `WorkloadBuffer` already bound across every per-coord program. Two consequences: the source `Tensor` is a **build vehicle only** — discard it after release; and **never release a tensor that is also an io argument or shares storage with one** (a view, a copy) — release moves out the sole-owned allocation. To tell which you have: only release a tensor a construction call produced (`create_device_tensor` / `to_device` / `move_config_tensor_to_device`) — that allocation is sole-owned and safe. If the legacy code instead *derived* the tensor from an io tensor (a reshape / slice / view / clone), it **shares** that allocation — do not release it; route it to the port report as a structural mismatch.

  **Identity footgun.** The framework resolves each `TensorArgument` to its tensor **by pointer identity** against the `op_owned_tensors` elements. Two distinct ways to get this wrong:
    - *Binding a pre-release local* (or any tensor not in the vector) — a runtime `TT_FATAL` ("unowned MeshTensor"). Always bind against the vector element (`op_owned.back()` right after its `push_back`, as above, or `op_owned[i]`), never the local you released from.
    - *Binding several parameters against the **same** element* — e.g. reusing `op_owned.back()` after you have pushed all the tensors, so every binding names the last one. This does **not** trip the fatal (the last element *is* genuinely owned); it ships as silently-wrong numerics. Bind each op-owned tensor against its own element.

    `reserve(n)` up front is **mandatory** whenever there is more than one: without it a later `push_back` reallocates and invalidates the element references you already handed to earlier `TensorArgument`s. With the reservation, element addresses are stable, so the final `std::move` into the artifact and returning by value are both safe.

  Ported ops on main that use it: `pad`, `sort`, `reshape_view`. Surface any friction (release ergonomics, binding identity, cache-hit re-patching) rather than trusting it blindly.
- **`WorkUnitSpec`.** Build with `kernels` (by `unique_id`) and `target_nodes`. No per-execution counterpart.

After all resources are built, assemble the `ProgramSpec` (collecting `kernels`, `dataflow_buffers`, `semaphores`, `tensor_parameters`, `work_units`) and the `ProgramRunArgs` (collecting `kernel_run_args`, `tensor_args`). Return them wrapped as `ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)}` from the factory's `create_program_artifacts` method — see the [TTNN integration doc](../shared/ttnn_factory.md#the-base-concept-programspecfactoryconcept) for the method signature and the cache lifecycle the framework wraps around it. When the op has op-owned tensors, also `std::move` them into the artifact's `op_owned_tensors` field (built and bound during construction, per the op-owned step above); omit the field otherwise — it defaults empty. On `MeshWorkloadSpecFactoryConcept`, build a spec and run-args per ported-from program instead and return them as `MeshWorkloadArtifacts` from `create_mesh_workload_artifacts` ([per-coordinate programs](../shared/ttnn_factory.md#per-coordinate-programs-meshworkloadspecfactoryconcept)). If the ported-from factory has an `override_runtime_arguments`, one more method remains — see [Translating `override_runtime_arguments`](#translating-override_runtime_arguments).

**Stop signals**: any urge to —

- Demote a CTA to a runtime arg to make a single `KernelSpec` work where the legacy had multiple. ([Anti-pattern](../shared/port_patterns.md#anti-pattern-demoting-per-group-cta-to-rta).)
- Bind a conditionally-used DFB *unconditionally* on the host to dodge the `if constexpr` name-lookup problem. That wastes L1 and breaks the moment the kernel references the name from a file-scope ternary or similar context. The right shape is conditional host binding + matching `KernelSpec::compiler_options.defines` + kernel-side `#ifdef`-gated alias and uses — see [Pattern: Conditional / optional resource bindings](../shared/port_patterns.md#pattern-conditional--optional-resource-bindings).
- Construct a temporary `DataflowBuffer` to retrieve a `dfb::name`'s underlying id. ([Anti-pattern](../shared/port_patterns.md#anti-pattern-temp-dfb-wrappers-or-typed-shims-at-llk-call-sites).)
- Pack data into array arguments or varargs that should be named arguments. ([Caution](../shared/port_patterns.md#caution-named-fields-stay-named-indexed-collections-become-array-arguments).)
- Thread a buffer address through an RTA because the binding mechanism doesn't fit. *(A **compute** kernel needing a raw L1 base address cannot bind a `TensorAccessor`, so it has no bridge — that does **not** make an RTA acceptable; the port is **blocked** there pending the compute-kernel `TensorBinding` fix, per [kernel-side whitelist rule 5](#kernel-side-whitelist).)*
- Hand-roll a synchronization primitive.
- Modify a kernel's `wait_front` / `pop_front` calls to "balance" a DFB's producer / consumer topology. The host-side spec validator's "every DFB needs ≥1 PRODUCER and ≥1 CONSUMER" check is satisfied by adjusting the *binding* declaration on the host (declare the conditional-side endpoint unconditionally), not by adding consumes/produces inside the kernel. Per-execution DFB state is reinitialized, so a tile produced and never consumed is harmless across enqueues — and, symmetrically, a tile consumed via `wait_front` but deliberately never `pop_front`'d (fill-once, read-many reuse — e.g. a bias buffer re-read every iteration) is intentional reuse, not an unbalanced FIFO to "fix" by adding a `pop`.

If any of these appear in your draft, **stop and report**. The likely cause is a structural decision during planning that should be revisited.

**No exception for Case 2 (raw pointer) bindings.** A kernel that uses a tensor's raw base address in its own arithmetic has no Metal 2.0 form today ([kernel-side whitelist rule 5](#kernel-side-whitelist)); the audit gates on it, and one you meet anyway stops the port.

### Hardware configuration

`KernelSpec::hw_config` is a `std::variant<DataMovementHardwareConfig, ComputeHardwareConfig>`, and each of those holds an optional Gen1 (WH/BH) config (`config_1xx`) and an optional Gen2 (Quasar) config (`config_2xx`). **Everything here is a pure performance / precision setting.** A wrong value almost never fails the build, and usually slips past the op's tests too; it silently shifts the op's perf/precision tradeoff and surfaces much later as a model-level regression that is miserable to trace back to this line. This is the one field where the "syntax-only swap, no semantic change" promise is easy to break by accident, with no safety net but your own attention. So the discipline throughout is: **read the legacy op's *resolved* settings, port them to their exact equivalents, and diff before against after.** The field *names* were deliberately renamed for clarity — carry over the *values*, not the names.

The port targets Gen1. **Build only the Gen1 config, and add no `if (arch == QUASAR)` branch of your own** — the reasons are in [Gen2 is out of scope](#gen2-is-out-of-scope) below.

#### Data movement kernels

Resolve the legacy DM kernel's effective `(processor, noc, noc_mode)` — the *values*, not the constructor spelling. Legacy code reaches the same config three ways: `ReaderDataMovementConfig{}` / `WriterDataMovementConfig{}` (which default the triple), a raw `DataMovementConfig{.processor = …, .noc = …}` that happens to equal a default, or a genuinely custom triple. Decide on the resolved values:

- **Matches the reader or writer default** → use the arch-agnostic TTNN helper (from `ttnn/cpp/ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp`). It fills both generations' configs, so it supplies the Gen2 branch for free and default-case host code needs no arch branch:

  ```cpp
  .hw_config = create_reader_datamovement_config(),   // or create_writer_datamovement_config
  ```

  Match on the *values*, not the role name: a kernel whose resolved triple is the reader default takes the *reader* helper even if the op calls it a writer — on Gen1 the helper reproduces that triple byte-for-byte. The two defaults are value-distinct:

  | | processor | noc | noc_mode |
  |---|---|---|---|
  | reader | `RISCV_1` | `NOC_0` | `DM_DEDICATED_NOC` |
  | writer | `RISCV_0` | `NOC_1` | `DM_DEDICATED_NOC` |

  (The Metal 2.0 [migration guide](../shared/migration_guide.md) uses the Metal-layer `CreateReaderDataMovementConfig()` / `CreateWriterDataMovementConfig()` for these same defaults — identical on Gen1. The TTNN helper here wraps those and adds the Gen2 config; prefer it for a TTNN port, since it also supplies the Gen2 branch the Gen1-only Metal helpers lack.)

- **Custom** (any field differs from both defaults) → replicate it *exactly* with a Gen1 config, every field copied verbatim from the legacy config:

  ```cpp
  .hw_config = DataMovementHardwareConfig{
      .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{.processor = …, .noc = …, .noc_mode = …},
  },
  ```

  Do **not** reach for a helper that is "close." A single flipped NOC is precisely the silent regression this section exists to prevent.

**`noc_mode` is a paired, per-node setting.** A custom `DM_DYNAMIC_NOC` (typically chosen to free a NOC for fabric/CCL traffic) configures shared per-node hardware and must be set *identically on both DM kernels on the node* — it is not a per-kernel property. Port it on both kernels together.

*Where the framework catches you — and where it doesn't.* The spec validator enforces the Gen1 node invariants: the two DM kernels on a node must use **distinct RISC cores**, must **agree on `noc_mode`**, and under `DM_DEDICATED_NOC` must use **distinct NOCs** (two dedicated kernels sharing a NOC hang the device). So a core or NOC *collision* is a loud `TT_FATAL`, not a silent hang. But the validator does not compare your values against the legacy op's — swapping a reader's and writer's NOCs (still distinct) passes validation and regresses silently. That comparison is yours to make.

*One rare trap.* The legacy dedicated-NOC distinctness check had a bug (it ran before the second DM kernel registered), so it did not reliably fire for the common reader+writer pair. If you faithfully replicate a legacy op that pinned **two dedicated-NOC DM kernels to the same NOC**, the Metal 2.0 validator will correctly reject what legacy silently tolerated. That op was genuinely misconfigured — **stop and report** per [§When the discipline doesn't fit](#when-the-discipline-doesnt-fit); do not invent a NOC assignment to get past it (that would change its behavior).

#### Compute kernels

**First, determine how the legacy op builds its compute config, and mirror that.** The config is constructed one of two ways; the port keeps whichever the op uses. This matters because the two config structs default *opposite* ways — the TTNN helper toward **high performance**, the Metal struct toward **high precision** — so moving an op from one style to the other silently changes any field you don't carry over by hand. Whichever style the op uses, two further Metal-only fields fall outside the helper — usually left at their legacy-matching defaults, occasionally set; see *Both styles* below.

**Style A — the op resolves a TTNN `ComputeKernelConfig`** (via `init_device_compute_kernel_config` / `get_compute_kernel_config_args`; most ops do this). Translate the config the op resolved with `to_compute_hardware_config(config)` (from `ttnn/cpp/ttnn/operations/core/compute_kernel/compute_kernel_config.hpp`). Like the DM helper, it covers both generations. It carries four knobs, two of them with a representation change baked in:

   | legacy `ComputeConfig` | Metal 2.0 (`ComputeHardwareConfig`) | transform |
   |---|---|---|
   | `math_fidelity` | `fpu_math_fidelity` | 1:1 |
   | `math_approx_mode` (bool) | `sfpu_precision_mode` (`Precision`) | `true` → `Approximate`, `false` → `Precise` |
   | `fp32_dest_acc_en` | `enable_32_bit_dest` | 1:1 |
   | `dst_full_sync_en` | `double_buffer_dest` | **inverted**: `double_buffer_dest = !dst_full_sync_en` |

   **Check for a *dropped* field before using the helper.** The helper translates the config the op **resolved**, which is the config the op **used** only if the op passed every field through. A factory that destructures the resolved config and then hand-copies a *subset* onto its `ComputeConfigDescriptor` leaves the rest at the descriptor's defaults — so the op ignores those knobs whatever the caller passed, while the helper, reading the richer source, hands the caller's value back. Common enough to check every time: compare the fields the op resolves against the fields it sets, and for each resolved-but-unset field assign the legacy-default result on the returned config (the `compute_hw.<field> = …` form below). A dropped `dst_full_sync_en` means `double_buffer_dest = true`, always.

   This is **not** the default-divergence hazard above: a dropped field's defaults often *agree* (`dst_full_sync_en` is `false` on both sides), and the divergence surfaces only for a caller that sets the knob — which is why no test catches it. Nor is it a bug to fix; a silently-ignored parameter is preserved behavior, reported rather than repaired ([§Scope discipline](#the-principle)). A resolved field with no Metal 2.0 counterpart (`packer_l1_acc`) needs no action.

**Style B — the op sets a Metal `ComputeConfig` / `ComputeConfigDescriptor` directly** (literal or computed field values, with no TTNN `ComputeKernelConfig` feeding them). Build a `ComputeHardwareConfig` directly and copy each field the op set, using the same table above — minding the two non-1:1 transforms (the `math_approx_mode` bool → `Precision` enum, and the `dst_full_sync_en` → `double_buffer_dest` **inversion**). Fields the op left at their Metal defaults need no action: Metal 2.0's `ComputeHardwareConfig` defaults match the legacy `ComputeConfig` defaults exactly, so an unset field reproduces the legacy value. **Don't reroute these through the TTNN helper to save typing** — the helper's defaults are the high-performance ones, so any field you didn't explicitly copy would flip.

**Both styles — check two Metal-only fields the helper can't reach.** These live only on the Metal side, so the TTNN helper *structurally cannot* set them — but both usually stay at their defaults, which match legacy, so most ports touch neither. Set a field by hand only where the legacy `ComputeConfig{}` set it non-default; the one *forced* exception is `unpack_modes` under FP32, where Metal 2.0 requires an entry legacy didn't (item below). Where a field does need setting, apply it on the config (Style A: via `compute_hw.<field> = …` on the returned config, with `bfp_pack_precision_mode` under its `config_1xx`; Style B: on the config you built):

   - **`bfp_pack_precision_mode`** (legacy `bfp8_pack_precise`). Rare; a clean bool→enum. Gen1-only — Gen2 replaces BFP with MXFP and has no such field:

     | legacy `bfp8_pack_precise` | Metal 2.0 `bfp_pack_precision_mode` |
     |---|---|
     | `false` (default) | `Precision::Approximate` (default) |
     | `true` | `Precision::Precise` |

     If the legacy op left it default, do nothing — the defaults coincide.

   - **`unpack_modes`** (legacy `unpack_to_dest_mode`) — **the dangerous one.** Three things change at once:

     1. **Reindexing.** Legacy is a `vector<UnpackToDestMode>` *indexed by CB id*; Metal 2.0 is a `Table<DFBSpecName, UnpackMode>` *keyed by DFB name*. Map each legacy entry's CB id to its DFB name. (The legacy vector is usually a computed local, not a literal — trace what it resolves to per CB.)
     2. **Value translation — and it flips silently.** `UnpackToDestFp32` → `UnpackMode::UnpackToDest`; `Default` → `UnpackMode::UnpackToSrc`, which you normally express by *omitting* the entry. Reverse the mapping and you have flipped the precision/perf tradeoff with no compile or test signal.
     3. **A newly-required explicit entry.** The Metal 2.0 validator is stricter than legacy: when a compute kernel **consumes a Float32 DFB with `enable_32_bit_dest = true`**, an explicit `unpack_modes` entry is *required* where legacy silently defaulted. Add one — and derive its value from the legacy vector (`Default` → `UnpackToSrc`, `UnpackToDestFp32` → `UnpackToDest`); do not guess. This is **Float32-only for now**; Int32/UInt32 are deliberately not required yet (issue #49936), so don't preemptively add entries there. **The trigger is the DFB's format, not the op's tensor dtypes** — an op deriving an intermediate format as `fp32_dest_acc_en ? Float32 : data_format` (a very common idiom) has no Float32 *tensor* anywhere, yet every such buffer its compute kernel consumes needs an entry whenever that flag is on.

     ```cpp
     compute_hw.unpack_modes = {
         {INPUT_A, UnpackMode::UnpackToDest},   // legacy CB entry was UnpackToDestFp32
     };
     ```

   *Where the framework catches you.* Unlike the DM side, several `unpack_modes` mistakes are loud: the validator rejects an entry naming a DFB the kernel doesn't bind, rejects a `UnpackToDest` that can't fit its DFB's format (a 32-bit format into a 16-bit Dest — rejected on every generation; a ≤16-bit format with `UnpackToDest` — rejected on Gen1 as a pure perf loss), and enforces the required-entry rule above. But a *wrong-but-legal* entry, or a wrongly-omitted one that no rule forces, is silent. The loud checks are a partial backstop, not a substitute for the before/after diff.

   (A conditionally-bound DFB's `unpack_modes` entry must be gated on the *same condition as its binding* — the validator rejects a key naming a DFB the kernel doesn't bind. See [Pattern: Conditional / optional resource bindings](../shared/port_patterns.md#pattern-conditional--optional-resource-bindings).)

#### Gen2 is out of scope

Build only the Gen1 config; do not populate a `config_2xx` or add your own `if (arch == QUASAR)` branch:

- **A custom DM config has no mechanical Gen1→Gen2 mapping.** Gen2 has no processor/NOC concept, so its config isn't derivable from the Gen1 one — authoring it means Quasar-specific judgment (e.g. whether to set `disable_dfb_implicit_sync_for_all`) that you cannot validate on a Gen1 bench.

In the *default* DM and compute cases the arch-agnostic helpers already emit a correct Gen2 branch for free; anything beyond that is a separate, later Quasar-uplift pass carried out with the right expertise.

### Compiler options

`KernelSpec::compiler_options` is `hw_config`'s sibling, and `opt_level` is in the same hazard class as everything in the section above: a **pure performance setting** that almost never fails the build and usually slips past the op's tests too. Get it wrong and the op compiles and passes; what shifts is its performance profile — subtly, in no guaranteed direction, and with nothing pointing back to this line.

**It also fails one step earlier than `hw_config` does, which is why this is the field that actually gets missed.** `compiler_options` is *defaulted* — `opt_level` is `O2` on a `KernelSpec` that never mentions it — so a compute kernel does not need you to make a wrong choice, only no choice: the spec compiles, validates and runs. A compute kernel's `hw_config` cannot be skipped that way; leave the variant alone and the spec isn't a compute kernel at all. So an `hw_config` mistake is a **wrong value** you can diff against the legacy config, and this one is an **absent line**, with nothing on either side of a diff to compare. Doing the section above carefully does not carry you across — this needs checking as its own item, mechanically ([anti-pattern self-audit](#anti-pattern-self-audit)).

Two rules cover it:

1. **The legacy kernel set an explicit `opt_level`** → carry that value verbatim into `compiler_options.opt_level`, DM kernels included. An op that asked for `Os` or `O0` meant it; don't "correct" it toward a default.
2. **A compute kernel that set none** → set `KernelBuildOptLevel::O3` explicitly. Legacy defaults `opt_level` on the *per-kernel-type* config struct; Metal 2.0's single type-agnostic `CompilerOptions` defaults to `O2` for both kinds, so a compute spec that leaves it alone drops a level on the compile *and* the link:

   | | legacy DM (`DataMovementConfig`) | legacy compute (`ComputeConfig`) | Metal 2.0 (`KernelSpec::compiler_options`) |
   |---|---|---|---|
   | default `opt_level` | `O2` | **`O3`** | `O2` |

```cpp
KernelSpec compute{
    .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
    // ...
};
```

A DM kernel that set none needs nothing — its legacy default already lands on Metal 2.0's `O2`. Apply the rules per `KernelSpec`, not per kernel role: a factory that builds several compute specs (multiplicity, a runtime source selection, multiple variants) needs the level on each.

**Answering "did it set one?" is the part that goes wrong** — `grep -n opt_level` the factory rather than reading the config. On the descriptor API `opt_level` is a field on `KernelDescriptor` *beside* `config` (`ComputeConfigDescriptor` has no such field), usually set in a separate assignment statement below the `…_desc.config = …` line. And a genuinely absent `KernelDescriptor::opt_level` is **not** "no setting": `std::nullopt` resolves at lowering exactly as legacy does — `O2` for a reader / writer / DM descriptor, **`O3` for a `ComputeConfigDescriptor`** — so rule 2 still applies. Most ports come off this API, where the field reads as absent and therefore irrelevant. It isn't.

Nothing anywhere checks this: every level is legal on every kernel, no validator or test distinguishes them, and **no `hw_config` helper touches `compiler_options`** — `to_compute_hardware_config` and friends return an `hw_config` and nothing else, so reaching for one carries no `opt_level` across. Metal 2.0 will not grow legacy's per-kernel-type default split, so don't file that as a missing feature; anything else about this field reports as usual.

---

### Translating `override_runtime_arguments`

*Skip this subsection unless the ported-from factory has an `override_runtime_arguments`. Such an op is on **`CustomProgramSpecFactoryConcept`**, or on **`MeshWorkloadSpecFactoryConcept`**, whose optional override takes a `range`; the steps are the same.*

The ported-from override re-applies the op's per-dispatch state on every program-cache hit — every runtime arg **and** every tensor-backed address, because for such an op the descriptor framework does no address inference of its own. The Metal 2.0 override carries the identical responsibility. What changes is the form and the channel; see [the cache-hit contract](../shared/ttnn_factory.md#the-cache-hit-contract) for the shape, which this step assumes you have read.

**The governing rule is fidelity, not analysis.** You are not deciding what needs refreshing — the ported-from override already decided, and its decisions (including any that look wrong) are behavior you preserve. Mirror its set exactly.

**Step 1 — inventory what the ported-from override touches.** Go through it statement by statement and record every write, in three buckets:

| What the ported-from override writes | Where it goes in Metal 2.0 |
|---|---|
| A per-node runtime-arg value | `kernel_run_args[…].runtime_arg_values`, keyed **name-first, then node** |
| A value broadcast to every node | `kernel_run_args[…].common_runtime_arg_values` |
| **A tensor's buffer address** (a CB address, an address written into an arg slot) | a `TensorArgument` in `tensor_args` — **not** a runtime arg |

That third row is the one that changes shape. An address the ported-from override wrote as a number becomes a *binding*, because Metal 2.0 has no legitimate way to carry an address as a runtime-arg value — writing one there is the smuggling anti-pattern, and it is caught by the [anti-pattern self-audit](#anti-pattern-self-audit).

**Step 2 — write the override, mirroring the inventory.** Same value, same node, same condition. If the port split a legacy kernel into several `KernelSpec`s, refresh every split ([the cache-hit contract](../shared/ttnn_factory.md#the-cache-hit-contract)). Where the ported-from override computed a value only under some condition, keep the condition. Where it read its coordinate, read the same one: `range.start_coord()` on the mesh concept; on the custom concept, `coord`, which from a per-coordinate source is only the first.

**Step 3 — check the set, both directions.** Every address the ported-from override refreshed has a `TensorArgument`; every runtime arg it refreshed has an entry; and **nothing else does.** Both directions are load-bearing:

- **Missing** an address is the silent one. On this concept the framework refreshes *nothing* on your behalf, so an omitted binding stays frozen at its cache-miss address for the life of the cache entry — wrong numerics, only on cache hits, only once incoming tensors stop landing where the first call's did. In the normal case the ported-from override refreshed everything, so your `tensor_args` should name **every `TensorParameter` bound to an io tensor**; if it doesn't, be able to point at the ported-from statement that justifies each omission. From a `WorkloadDescriptor` source there is none to point at: the framework patched bindings there, so name them all ([why](../shared/ttnn_factory.md#the-override-owns-the-tensor-bindings-too)). Op-owned tensors are not among them — the override cannot reach them and they do not need refreshing.
- **Adding** a refresh the ported-from override didn't do is equally a deviation, and a tempting one — it looks like a free bug fix. It changes cache-hit behavior, which the [porting invariant](#the-principle) says stays identical. If you believe an omission is a bug, that belief goes in the port report; it does not go in the diff.

**Do not delete the ported-from override in place of translating it.** Deleting it drops the op back to `ProgramSpecFactoryConcept`, where the framework patches tensor bindings and nothing else — silently discarding every non-tensor refresh the op relied on. The concept is selected by the *presence* of a `ProgramRunArgs`-returning override, so a half-finished translation and a deliberate one are indistinguishable to the framework.

**Guards move with it.** A `TT_FATAL` / `TT_ASSERT` inside the ported-from override is not being deleted — it is being carried across. The [TT_FATAL census](#anti-pattern-self-audit) treats a guard lost from a *deleted* override as the one legitimate loss; on this path there is no deletion, so a dropped guard is a real loss and must be restored.

---

## Verification

*Build, test, anti-pattern self-audit.*

> **Environment precondition — check before you build or test.** A checkout does *not* imply a ready environment. Ensure your Python venv is **active in this shell**: if there's no `python_env`, run `./create_venv.sh`, then `source python_env/bin/activate` (see [workspace_setup — Python environment](../shared/workspace_setup.md#python-environment)). Porters who inherit a clone routinely miss this and hit import / `pytest` failures that look like port bugs but aren't.

### Build

Build in the background and read the log ([Running builds and tests](#running-builds-and-tests-without-flooding-your-context)), always through `./build_metal.sh` (never hand-targeted cmake — [why](../shared/workspace_setup.md#build)):

```bash
./build_metal.sh --build-tests
```

This builds Metal plus **all** TTNN test binaries — the umbrella `unit_tests_ttnn` and every sibling (`unit_tests_ttnn_udm`, `unit_tests_ttnn_tensor`, `unit_tests_ttnn_ccl`, etc.) — so there's no target list to maintain; you choose the right binary at *run* time. Rebuilds are incremental: re-run the same command.

The helper returns SUCCESS / FAILURE + key errors. On FAILURE, common causes:

- `AllFactoriesValid` `static_assert` fires → a factory satisfies two concepts (likely a stale `cached_program_t` declaration alongside the new `create_program_artifacts`). Audit for missed deletions in the header.
- Unresolved symbol for `override_runtime_arguments` → some code path still calls it. On a **`ProgramSpecFactoryConcept`** port that should not happen; re-audit. On a **`CustomProgramSpecFactoryConcept`** port the method is supposed to exist — this means its signature doesn't match what the adapter calls, most often a return type that isn't `ProgramRunArgs` (see [Translating `override_runtime_arguments`](#translating-override_runtime_arguments)).
- Error referencing `metal_v2_artifacts.hpp` (or other framework header) not found → the framework dependency is not on this branch. Stop and report; the framework PR was a precondition for the audit (which should have failed pre-port).
- `kernel_args_generated.h` mentions a name that doesn't exist → host added a named CTA / RTA without the kernel referencing it (or vice versa). Reconcile.
- Linker error `undefined reference to 'dfb::...'` inside a kernel TU → the kernel `#include`s the wrong generated header. `dfb::*` lives in `kernel_bindings_generated.h`, `args::*` in `kernel_args_generated.h` — both are injected by the framework, so a ported kernel must **not** `#include` them itself (for the headers a port *does* add, see the [kernel-side whitelist](#kernel-side-whitelist)).

### Run tests

**Before you trust any green, confirm the cache-hit legality checks are live:** `TTNN_CONFIG_OVERRIDES` carries `"validate_program_args": true` in the shell running the tests, and the one-line Python check prints `True` ([Ensure the Metal 2.0 host-side legality checks are enabled](#ensure-the-metal-20-host-side-legality-checks-are-enabled)). A passing test with the checks bypassed is the most expensive false green in this procedure: it means every spec mistake you made is still sitting in the port, and the next person to meet it will be debugging a model, not a port. If the check prints `False`, fix the environment before you read a single test result.

**Run every test with Watcher on** — `export TT_METAL_WATCHER=10` once, before the first run. It is the runtime's device-side assertion layer; without it a bad NoC address or buffer overrun hangs the card silently. Two traps: `=0` *enables* it (`unset` is the only way off), and flipping it costs a full kernel recompile. [Details](../shared/workspace_setup.md#watcher--on-for-every-test-run).

Run the op's correctness tests the same way — in the background, reading the log ([Running builds and tests](#running-builds-and-tests-without-flooding-your-context)) — over the **confirmed test set** from [Locate and confirm the op's tests](#locate-and-confirm-the-ops-tests). Two layers:

```bash
# C++ gtests — fast, fails fast on a broken port
./build/test/ttnn/unit_tests_ttnn --gtest_filter='*<Op>*'

# Python pytests — broader coverage (dtype/layout sweeps, program-cache behavior)
pytest <confirmed-tests-dir> -x -v -rs
```

Recommended order: gtests first (faster, exercises the C++ op directly), then pytests once gtests are green. If the op has a UDM/specialized variant, its gtests live in a sibling binary (`unit_tests_ttnn_udm`, etc.) — the recipe's worked example in [`workspace_setup.md`](../shared/workspace_setup.md) shows the pattern.

> **A selected-but-unconverted kernel path can crash the whole pytest *session*, not just fail it.** While converting kernels path-by-path, a test that selects a not-yet-converted kernel hits that kernel's positional `get_compile_time_arg_val(0)` (the host now emits only named args), which `static_assert`s at JIT; the resulting `TT_FATAL` can segfault the Python process during traceback rendering (exit 139) and take down the entire pytest run rather than reporting a clean failure. Exclude not-yet-converted paths with `-k` until you convert them. This is a known tooling issue — not a port error, and not a card hang (no `0xdeadc0de`).

**A skip is not a pass.** Run pytest with `-rs` and read the summary (gtest reports its `[  SKIPPED ]` count too): at least one test of the op must have run, not skipped. If every one skips on the hardware you have, nothing has exercised the port: the kernels were never compiled, and the spec was never built. Tell the invoker which hardware the tests need, and record the gap in the report's [Outcome](#outcome).

All tests passing pre-conversion should continue to pass post-conversion. If a previously-passing test now fails, **stop and report** — likely cause is a structural error in the spec that compiled but failed at `ValidateProgramSpec` validation, or an incorrect tensor-arg / runtime-arg layout.

If compilation passes but the test fails with a `TT_FATAL` from `tt_metal/impl/metal2_host_api/program_spec/` or `program_run_args.cpp`, the [patterns catalog](../shared/port_patterns.md) has entries for the most common failure modes (DFB binding multiplicity mismatches, missing kernel run-args entries, etc.). Cross-reference the error message against the catalog.

For symptom-organized lookup (errors whose fix isn't obvious from the message text), see the [migration guide's troubleshooting table](../shared/migration_guide.md#cryptic-error--likely-cause).

**Custom `compute_program_hash` failure mode.** Signature: a `TensorSpec` legality failure on the *second and later* test invocations (program cache hot), not the first. **Which call reports it depends on your target concept** — the cache-hit refresh runs through `update_tensor_args` on a `ProgramSpecFactoryConcept` port and through `update_program_run_args` on a `CustomProgramSpecFactoryConcept` one. Same check, same verdict; match on the `TensorSpec` rejection, not on the function name. That means the op's cache key admits a `TensorSpec` deviation the strict `TensorParameter` match won't accept. **This is a stop-and-report, not a fix** — do not delete the hash, and do not patch it to include `TensorSpec`; either one silently changes the op's cache-equivalence class to make a symptom go away. Record the hash's file:line, what the legality check rejected, and the invocation it fired on, then stop.

Why this one is worth aborting for rather than working around: an ops-team expert analysed this op's hash before the port and cleared it, and that verdict is what your cleared audit is carrying. This failure is *evidence that the vetting was wrong* — an upstream error, not a porter-resolvable snag. Flag it loudly. See [The cache key: leave the custom hash alone](../shared/ttnn_factory.md#the-cache-key-leave-the-custom-hash-alone), which also covers the case where you spot the same defect by reading the hash instead of by running the tests.

### Anti-pattern self-audit

Scan the ported code against this checklist. Each item is a Metal 2.0 design-intent failure to look for; the [patterns catalog](../shared/port_patterns.md) has the full discussion of each.

**Every "expect zero hits" check below passes when it scans nothing — print the denominator.** A grep whose path didn't resolve, whose `$OP` was empty, or that ran from a directory where the relative path is wrong reports zero hits, which is *the passing answer*; so does a `diff` of two empty lists. Report each sweep as *hits / files scanned* (`find "$OP" -name '*.cpp' -o -name '*.hpp' | wc -l`), and keep the two numbers apart. **Zero hits over a non-zero denominator is a real pass** — plenty of ops have nothing to find, and an op carrying no `cb`-shaped names before the port has no leftovers after it. **A zero denominator is not a result at all**: the check didn't run, so it is evidence of nothing either way, and the one thing you may not do is record it as clean. This is the same silent-false-GREEN shape as a missed test, and one number, once, tells the two apart for every sweep in the section.

- [ ] **No buffer address survived in the run-args.** Search the factory `.cpp` for `tensor.buffer()->address()`, **and separately for `emplace_runtime_args` / a bare `Buffer*`** — a descriptor-API factory commonly delivers the address by pushing the `Buffer*` object itself rather than calling `->address()`, so it never contains the first string and a search for that alone passes an op that has done nothing. Either form needs a `TensorBinding` instead.
- [ ] **No magic-number CB indices in CTAs.** Search `compile_time_args` for values that are CB indices (typically small integers or `CBIndex::c_*`); if found, the value should come from a `DFBBinding` instead.
- [ ] **No `TensorAccessorArgs<N>()` survived in any ported kernel.** Search for this; if present, the kernel needs `TensorAccessor(tensor::name)` instead.
- [ ] **No `cb` survives in a DFB's name.** The port renames `cb_*` → `dfb_*` ([Host-side: stay in the lane](#host-side-stay-in-the-lane)), and it lands unevenly — the two halves fail independently, so check both. **The most common miss is the variable**: the spec name gets renamed and the local holding it keeps its legacy one, on either side of the port —

  ```cpp
  auto cb_in = DataflowBuffer(dfb::dfb_in);   // name renamed, variable not
  ```

  **The costliest miss is the `DataflowBufferSpec` name string**, because that half escapes the op: it reaches the generated header and every kernel that binds it, as `dfb::cb_in0`, where a later reader takes it for the intended name. Run over the op directory:

  ```bash
  grep -rnE '[Cc][Bb]_|_[Cc][Bb]\b|\b[Cc][Bb]\b|\bCB[A-Z]' <op-dir>
  ```

  Expect **zero** hits: post-port the op has no CBs, so every hit is a real leftover rather than noise (the pattern excludes `cbegin` / `cbrt`, the only innocent `cb` substrings that occur here in practice). Rename each one everywhere it appears, in a single pass — the host variable, the spec-name string, every kernel-side `dfb::` reference, and the kernel local holding the constructed `DataflowBuffer` — and sweep the surrounding comments while you are there. A hit on a legacy CB *type* rather than a name (`CBFormatDescriptor` and relatives) is a different failure: that construct should have been replaced outright, not renamed — see [Kernel-side whitelist](#kernel-side-whitelist), where the CB transition is specified as total.
- [ ] **Conditional DFB bindings follow [Pattern: Conditional / optional resource bindings](../shared/port_patterns.md#pattern-conditional--optional-resource-bindings).** For each conditionally-used DFB: the host conditionally binds it; `KernelSpec::compiler_options.defines` carries the matching preprocessor flag; the kernel `#ifdef`-gates both the constexpr alias of the DFB name and every expression referencing it. No unconditional bindings introduced as a workaround.
- [ ] **No CTA→RTA demotion in compute kernels.** If a per-group dimension was moved from CTA to RTA in the port, the structural decision is wrong; revisit planning.
- [ ] **No unnecessary multi-binding flag, and never stacked with a self-loop.** Search the factory for `allow_instance_multi_binding = true`. For each, confirm the CB's kernel-touch census genuinely can't fit 1P+1C — **≥3 distinct touchers, or ≥2 kernels locked to the same FIFO role**. A two-toucher work-split (one source, Reader- + Writer-config over one grid) is a **1P+1C assignment, not a flag**. And a DFB must never be *both* self-looped *and* multi-bound — that stacking is the tell of a mis-slotted plain 1:1. See [Two-toucher DFB → assign 1P+1C](../shared/port_patterns.md#pattern-two-toucher-dfb--assign-1p1c-dual-instance-work-split).
- [ ] **All CTAs are named.** Search the factory for positional `compile_time_args = {...}`; should be `compile_time_args = {{name, value}, ...}` only.
- [ ] **Fields named, collections in arrays, varargs only where an array can't hold the block.** For each array argument and each `get_vararg` use, ask: does the kernel reach it as a **distinct field read a fixed number of times**? If yes — even via a legacy `arg_index++`, even at an offset *after* a variable-count block, even sitting beside a genuine loop — it's a **named** arg (this is the *silent* error). Arrays are for **indexed-collection elements**: a variable-count loop, a data-selected `get(k)`, a scan's elements including its terminating sentinel, one array per legacy block. A retained vararg needs a reason the report states: the block is empty in some configuration, or its length differs between nodes. (Don't over-correct — a genuine collection element that lands in a named local is still an array element.) See [Caution: Named fields stay named; indexed collections become array arguments](../shared/port_patterns.md#caution-named-fields-stay-named-indexed-collections-become-array-arguments).
- [ ] **No `tt_metal/` file in the diff.** A port touches the op's own directory (plus any sanctioned `_metal2` fork), so any `tt_metal/` file in the diff is a scope violation regardless of what the change says. Run

  ```bash
  BASE=$(git merge-base origin/main HEAD)     # as in the TT_FATAL census
  git diff --name-only "$BASE" | grep -E '^tt_metal/'
  ```

  Expect **no output**.
- [ ] **No ephemeral doc cited from code.** Run

  ```bash
  BASE=$(git merge-base origin/main HEAD)     # the pre-port revision, as in the TT_FATAL census
  { git diff --name-only "$BASE"; git ls-files --others --exclude-standard; } \
    | sort -u | grep -E '\.(cpp|hpp|h)$' | xargs -r grep -nE '[A-Za-z0-9_./-]+\.md'
  ```

  — scope it by the diff, not a hand-listed set, so it also covers the nanobind file, the device-op header, and any peer kernel you added a pointer comment to. **Print that file list before you trust the result** (per the denominator note above), because two ways of writing this command scan the wrong thing. Diffing `"$BASE"` against the *working tree* is what you want: it sees your port whether or not you have committed it, and `ls-files --others` adds files you created but have not staged — a new `_metal2` fork among them. A three-dot `origin/main...` lists only *committed* changes, so at the usual point (audit before commit) it scans nothing and passes vacuously; a two-dot `origin/main` swings the other way and drags in every file `main` has moved on by since you branched. Expect **zero** hits: a normal op directory cites no `.md` at all, so every hit is a real citation to adjudicate rather than noise. For each, run `git cat-file -e origin/main:<cited path>`; if it fails — or the citation is a bare filename with nothing to resolve — delete it and inline the rationale. Failing by construction: the four `METAL2_*.md` artifacts, any other in-op scratch doc (`CB_TAXONOMY_ANALYSIS.md`, `METAL2_MCAST_PLAN.md`, `CB_DFB_KERNEL_AUDIT.md` and friends), and **every doc under `docs/…/metal_2.0/`** including this recipe. The most common offender is the "see the report's Open items" form (see [Generated docs in the op directory](#generated-docs-in-the-op-directory)).
- [ ] **Every legacy `TT_FATAL` is accounted for.** The factory body is heavily rewritten, so a validation guard can vanish along with the code around it — an omission that no amount of reading the *new* code will surface, because it is only visible against what used to be there. Compare each file's guards across the port, by condition:

  ```bash
  OP=ttnn/cpp/ttnn/operations/<family>/<op>       # the op directory
  BASE=$(git merge-base origin/main HEAD)        # the pre-port revision
  guards() {  # one line per guard: the macro and its whole first argument, whitespace collapsed
    perl -0777 -ne 'while (/\b(TT_FATAL|TT_ASSERT|TT_THROW)\s*\(\s*((?:[^(),"]++|"(?:[^"\\]|\\.)*"|(\((?:[^()"]++|"(?:[^"\\]|\\.)*"|(?-1))*\)))*?)\s*[,)]/sg) { ($g = "$1($2") =~ s/\s+/ /g; print "$g\n" }'
  }
  files=$({ git ls-tree -r --name-only "$BASE" -- "$OP"; git ls-files -co --exclude-standard -- "$OP"; } | grep -E '\.(cpp|hpp|h)$' | sort -u)
  echo "files scanned: $(echo "$files" | grep -c .)"
  printf '%s\n' "$files" | while IFS= read -r f; do   # bash and zsh alike
    diff <(git show "$BASE:$f" 2>/dev/null | guards | sort) <(cat "$f" 2>/dev/null | guards | sort) | sed -n "s|^\([<>]\)|$f \1|p"
  done
  ```

  Expect **no output** after the file count; the right-hand side reads the working tree, so uncommitted port work counts. Compare conditions, not counts: a port that drops one guard and adds another (`ccl_port.md`'s `fabric_target` brings a `TT_THROW`) leaves the count unchanged and hides the loss. A `<` line is a pre-port guard missing from that file; place every one of them: **moved** (a `>` line with the same condition in a sibling file — confirm it is the same check), **dropped in error** → restore it verbatim, since you may not loosen a guard that lives in the factory ([Host-side: stay in the lane](#host-side-stay-in-the-lane)), or **subject deleted** → the only legitimate loss, and it gets a line in `METAL2_PORT_REPORT.md`. The canonical legitimate case is a guard on a raw `Buffer*` that a `TensorBinding` replaced. **An `override_runtime_arguments` is never a subject-deleted case** — the port translates that method rather than removing it, so its guards come across with it and a guard dropped there is a real loss. A `>` line with no `<` partner is a guard the port added; name where it came from in the report (`fabric_target`'s reproduces the throw of legacy `append_fabric_connection_rt_args`). Any line naming a file **outside** the factory — the device-operation class, the op's top-level `.cpp` — is a scope violation on its own: that code is off-limits and should be byte-identical.
- [ ] **Every `hw_config` reproduces the legacy op's resolved values.** For each kernel, diff the ported config against the legacy one: DM `(processor, noc, noc_mode)`, and the compute knobs — *including* the two fields the helper does not cover, `bfp_pack_precision_mode` and `unpack_modes`, swept from the legacy `ComputeConfig`. These are silent perf/precision settings with no test net; see [Hardware configuration](#hardware-configuration).
- [ ] **Every `KernelSpec`'s `opt_level` matches its legacy kernel's.** Compute *and* DM: an explicit legacy level is carried verbatim; a compute kernel that set none gets an explicit `O3` (legacy `ComputeConfig` defaults to `O3`, Metal 2.0 to `O2`). Silent perf loss with no test net; see [Compiler options](#compiler-options).

  **Do not eyeball this one.** The failure is an *absent line*, so unlike every other item here there is nothing in the ported code to read and object to — which is exactly why it survives an otherwise careful port. Run it:

  ```bash
  grep -nE 'opt_level' <factory>.cpp
  ```

  Then enumerate the compute `KernelSpec`s the factory builds — from the construction code, not from the grep — and pair each one with a line of that output. **A compute `KernelSpec` with no line is the defect.** A factory that builds a compute kernel and prints *nothing at all* has it on every one of them; that is the dominant shape of this miss, and it is a one-command check. Specs built in a loop or through a shared helper are no exception — the level is per `KernelSpec`, so each needs its own.

If any checklist item fails, return to planning / construction to fix. Do not paper over with kernel-side modifications.

---

## Capture the port report

**Open `METAL2_PORT_REPORT.md` at the start of the port and update as you go** — do not write it retrospectively. Add a one-line note the moment something surprises you, even rough. Polish entries at the end; capture in the moment. A friction note written when it happened is worth more than a paragraph reconstructed two hours later.

The final report is committed when the port reaches its stopping point — whether that's "all factories ported and tests pass" or "stuck on issue X and cannot proceed" — alongside `METAL2_PORT_BRIEF.md`, `METAL2_PREPORT_AUDIT.md`, and `METAL2_PORT_PLAN.md` in the op directory. The report captures what happened during the port: things that need handoff to other teams, things the docs got right, things the docs missed, and things the next porter or doc maintainer should know.

The report is read by the kernel-lib / API owners (for handoff points), by the doc maintainers (for friction-driven evolution of the audit / recipe / catalog / migration guide), and by future porters of related ops.

Structure the report with the following sections. Each section may be empty (write "none" with a one-line note); do not omit sections.

### Outcome

The port's result in one line, so a reader knows it at a glance. **Both values are success-tier** — a grounded capitulation is a complete deliverable, not a lesser result than a clean port (see [§When the discipline doesn't fit](#when-the-discipline-doesnt-fit)):

- **`PORTED`** — the factory converted and its tests pass (note which factories, if the op has several and some are left for a later pass). Tests that skipped don't count: if none could run on the hardware available, write `PORTED (unverified)`, say what did run (the build), and name the hardware the tests need. That is still a port, on the same tier; the test run is owed, on that hardware.
- **`CAPITULATED`** — a grounded stop: Metal 2.0 cannot express something, or the change reaches outside the op's directory. Record the specifics as a [Handoff points](#handoff-points) entry.

### Provenance

Record which version of the recipe docs this port ran against, so a reviewer can reconstruct the exact guidance you followed. Run this from the root of the checkout the recipe docs came from (not necessarily the one you port in: a port branch off `main` has no copy of these docs) and paste the output verbatim — do not hand-edit it:

```
git log -1 --format='%h %cs %s' -- docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/
```

- **Recipe docs (this port):** `<hash> <date> <subject>`
- **Audit docs (inherited):** `<the provenance line copied from METAL2_PORT_BRIEF.md>`

If the command prints nothing, the recipe docs are not from a tracked doc-branch checkout, so the version can't be pinned — record that fact instead.

### TTNN ProgramFactory

Confirms the realized factory shape against the audit's decision, and records the device-op-class edits the port forced. Filled out per the [TTNN integration doc — Port report deliverable](../shared/ttnn_factory.md#port-report-deliverable-porter-facing): concept realized, custom hash left intact (file:line or none), pybind entry points removed (or none), and open items (relaxation candidates, capabilities not yet on main the op would benefit from, friction with the concept fit).

If the port stayed on the default concept with no device-op edits, this section is short — that's the success case.

### Handoff points

Escalations to teams outside the porter's scope. Each entry is something the porter cannot fix from within the op directory and that should not be papered over.

Includes (not exhaustive):

- **Port capitulation (discipline-doesn't-fit stop).** A grounded stop — Metal 2.0 can't express something, or a change reaches outside the op directory. A **success-tier outcome, not a failure**; set the report's [Outcome](#outcome) to `CAPITULATED`. The entry's fields (op/factory, the constructs that couldn't convert, *why* mechanical conversion failed, and a sketch of the needed change) are specified in [§When the discipline doesn't fit](#when-the-discipline-doesnt-fit) — the framework's calibration signal, worth more than any workaround buried in a diff.
- **Boundary-rule assumption violations.** A call site outside the op directory that required `sem::name` or `tensor::name` (per the [scope boundary](#read-this-first)). Cite the file:line, the callee, and the named handle that the call site demands. Tagged "API: requires implicit conversion / refactor."
- **Kernel-lib gaps.** Cases where a shared kernel-lib helper or LLK is incompatible with Metal 2.0 binding semantics in a way the porter cannot work around. Cite the helper, the call site, the specific incompatibility.
- **Framework gaps.** Audit-time entries that were flagged (e.g., an UNSUPPORTED feature) and that bit during the port. Cite the audit entry, what the port needed, and the workaround (if any) you adopted.
- **Removed pybind surface.** Any pybind line(s) deleted because the port made a legacy factory entry point (e.g., `create_descriptor`) vanish. Cite the pybind file path, the function name(s) removed, and a one-line description of what the function was for. Tagged "API surface: removed entry point." This is a *user-visible* surface change — downstream Python consumers (tests, notebooks, internal tooling) need to find this entry to update their callers. See [Pattern: Removing pybound legacy factory entry points](../shared/port_patterns.md#pattern-removing-pybound-legacy-factory-entry-points).

Each handoff entry should be writable as a standalone ticket. The porter is the original reporter; the listed team is the owner.

### Successes

Places where the docs steered the port right. Especially valuable when the porter almost did something the catalog warned against and the warning fired correctly — these are the entries that justify keeping a doc section in its current form.

Cite the doc section by name and link; cite the file:line in the ported code where the warning applied. Brief — one short paragraph per entry.

### Friction

What bit during the port and how the docs helped or didn't. Two subcategories:

- **Gaps** — where the docs didn't have an answer, or had a stale answer. Most actionable kind of entry — directly translates to a doc improvement.
- **Confusion** — where the docs were ambiguous, hard to follow, or led to a near-miss before the right path became clear.

Cite the doc section, the file:line in the port, and what the right answer turned out to be.

### Open items for downstream

Anything the porter discovered that is in scope for *some* future work but not the current port. The next porter or doc maintainer reads this section to know what to pick up. Entries here may cite code freely — `file:line` is encouraged. **The reverse never holds:** this file does not reach `main`, so the ported code must not cite back into it. A caveat that needs to be visible at the code gets written out at the code, in full. Where a fact has no legal code-side home — a shared kernel's remaining-consumer list is the usual one, since the pointer comment in the legacy original has a fixed form and rung 1 forbids touching it at all — this section *is* its record, and the branch history keeps it. Accept that; don't resolve it by pointing a comment here. Includes:

- **Shared kernel touches.** Any kernel source the port reused, forked, or modified that is bound by factories which did not all convert in this change — borrowed from another op, lent by yours to others, or shared between two of your own op's factories (per the [scope boundary](#read-this-first) and the [shared-kernel Caution](../shared/port_patterns.md#caution-porting-a-shared-kernel)). The intra-op case belongs here too: the next porter of your op's sibling factory needs the fork's path as much as a peer op would. Excludes `ttnn/cpp/ttnn/kernel_lib/` and standard framework APIs, which are scope boundaries the porter does not cross. For each, record: (a) the kernel path; (b) the rung taken — **reused an existing `_metal2` fork** (its path; no new file created), **created the fork** (the new `_metal2` file's path, plus confirmation the pointer comment landed in the legacy original), or **in-place modification** (with the bundled-set consumer list); (c) the remaining unmigrated consumer op directories. This list is the coordination signal for the next sibling-op port and, for forks, the sunset checklist for when the legacy copy can be deleted. A fork you found unusable and handed off instead belongs under [Handoff points](#handoff-points), not here.
- Per-op carry-over (sibling ops the porter noticed would benefit from the same pattern).
- Doc-evolution suggestions that don't fit cleanly into a Gap entry (broader restructure, new pattern entry candidate).
- Test coverage notes the verification step surfaced but didn't act on.

---

**Substance over comprehensiveness** — 5–15 well-targeted entries across the four sections beats 30 shallow ones. Be specific: cite file paths, line numbers, doc sections.

Commit `METAL2_PORT_REPORT.md` alongside the port code, audit brief, audit report, and port plan. All five artifacts (port code + the four `METAL2_*.md` files) form the port's PR.

**Check that your first commit actually landed.** The `clang-format` pre-commit hook reformats the factory and then **aborts** the commit, leaving `HEAD` where it was — so a commit that printed a wall of passing hook output can still not exist. Confirm `HEAD` moved (`git log -1`) rather than assuming; if it didn't, re-stage the hook's changes and commit again. Before re-staging, **read what the hook changed** (`git diff`): reflowing braced initializers is what it normally does, and a pure reformat needs no re-verification. Only if it changed something you can't account for as formatting is the build and test run worth repeating — your green result was measured on the pre-reformat source, so it is evidence about that tree rather than the committed one.

---

## Appendix A — `METAL2_PORT_PLAN.md` template

Copy this template to the op's directory at the start of the port:

````markdown
# Port Plan — <op name>

Port plan for `<op>`, ported from `<legacy api>` to Metal 2.0.
Written during the inventory and planning steps; committed alongside the port for review.

## Legacy Inventory

*Filled in during the inventory step.*

### Legacy factory shape
- Concept: <ProgramFactoryConcept | ProgramDescriptorFactoryConcept | MeshWorkloadFactoryConcept>
- Variants: <list, or "single">
- Custom `compute_program_hash`: <present at file:line — left intact | backdoor (attribute_values | to_hash) at file:line — left intact | none — default reflection-based hash>

*(The Metal 2.0 factory concept the port targets was chosen during the audit — see the brief's TTNN factory analysis section. Carried forward in the [TTNN ProgramFactory](#ttnn-programfactory) section below.)*

> **Multi-variant ops** (e.g., Welford W/H/HW; Reduce W/H/HW): repeat the Kernels / CBs / Semaphores / Tensor accessors / Work split sub-sections **per variant**. Nest the per-variant blocks under a `### Variant: <name>` heading and downshift the per-resource headings to `####`. Shared kernels and Flags stay top-level — they typically apply across variants. The single-variant skeleton below is the inner shape of each variant block.

### Kernels
| unique_id | source | core_ranges | CTAs (positional) | CTAs (named) | RTAs | CRTAs | defines | opt_level | config |
|---|---|---|---|---|---|---|---|---|---|
| reader | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| writer | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| compute | ... | ... | ... | ... | ... | ... | ... | ... | ... |

*(`opt_level` is the legacy kernel's **resolved** level, not what the source literally says — an unset field still resolves to `O2` on a DM kernel and `O3` on a compute one. See [Compiler options](#compiler-options).)*

### CBs
| index | total_size | core_ranges | data_format | page_size | tile (if set) |
|---|---|---|---|---|---|
| 0 | ... | ... | ... | ... | ... |

### Semaphores
| id | core_type | core_ranges | initial_value |
|---|---|---|---|
| 0 | ... | ... | ... |

(or "none")

GlobalSemaphores (CCL ops): name, source (caller attribute / op-allocated), the kernels that read it, and where each kernel reads its address (replaced by `address()` per [ccl_port.md](../shared/ccl_port.md#kernel-side-the-device-object)). Fabric connections: per worker kernel, the legacy helper (`append_fabric_connection_rt_args`, RPCM), the sides or routes, and the core → link assignment. Fabric muxes: per mux, V1 or V2, the mux core, the peer and link, the buffer count and where it comes from, the client kernels and cores, and (V1) the termination master. Host-device sockets: per socket, the type (`H2DSocket` / `D2HSocket`), its source, the kernel that reads the config address, and the arg slot. (or "none")

### Tensor accessors
| host site (file:line) | originating Tensor | RTA slot (host) |
|---|---|---|
| ... |

### Work split
- Driver: `split_work_to_cores(<args>)`
- num_cores: ...
- core_group_1: ..., count_per_core: ...
- core_group_2: ..., count_per_core: ...

(or "n/a — single core")

### Shared kernels
List every kernel `source` bound by factories that won't all convert in this change — *borrowed* (outside this op's directory), *lent* (in this directory, other ops bind it), or *intra-op* (two of this op's own factories). Find them with `grep -rl <kernel-filename> ttnn/cpp/ttnn/operations/`, discarding build-file, same-named-private-copy, and comment hits. For each: does a `_metal2` fork already exist beside the original, and which rung does that put you on (reuse / create / in-place)? **On reuse, record the fork's binding vocabulary** — its `dfb::` / `tensor::` names, named-arg set, and any `#ifdef`s it gates on — since that is now the constraint your `KernelSpec` is built against, not a free choice. Each one is a Caution case (see [catalog](../shared/port_patterns.md#caution-porting-a-shared-kernel)) and is also reported in `METAL2_PORT_REPORT.md` under "Open items for downstream."

(or "none")

### Flags
Anything the inventory step noticed but didn't classify — unreferenced kernel files, unusual descriptors, etc.

(or "none")

## TTNN ProgramFactory

*Filled in during the planning step. The concept itself was chosen in the audit; this section carries it forward.*

- **Concept (inherited from audit)**: <ProgramSpecFactoryConcept>
- **Custom `compute_program_hash`**: <present at file:line — leave intact | none>
- **Implementation notes** (optional): <anything specific to how this op will realize the concept that's worth surfacing before construction>

(If you find yourself disagreeing with the audit's choice, stop and surface to the invoker — do not override.)

## Planned Spec Shape

*Filled in during the planning step.*

> **Multi-variant ops**: repeat this section per variant, nested under `### Variant: <name>` headings.

- KernelSpecs: ...
- DataflowBufferSpecs: ...
- SemaphoreSpecs: ...
- TensorParameters: ...
- WorkUnitSpecs: ...
- Fabric muxes (CCL ops): one FabricMuxSpec per legacy mux that has a client; the client KernelSpec splits; the legacy and ported kernel-binary counts: ...
- Per-coordinate programs (MeshWorkloadSpecFactoryConcept only): ...

## Preserved Multiplicity

> **Multi-variant ops**: repeat per variant if work-split multiplicity differs across variants; a single shared row suffices if the pattern is identical across variants.

| legacy KernelDescriptors | same-source KernelSpecs | WorkUnitSpecs | shared DFBs (endpoint role each binds) |
|---|---|---|---|
| ... |

(or "none — no work-split multiplicity in legacy")

## Dropped Plumbing

For each legacy RTA, CTA or descriptor that disappears in the port:

| legacy location (file:line) | legacy form | Metal 2.0 replacement |
|---|---|---|
| reader.cpp RTA slot 0 | `tensor.buffer()->address()` | `TensorBinding(input)` |
| reader.cpp CTA slot 0 | `cb_idx = 0` | `DFBBinding(input, "in0", CONSUMER)` |
| ... |

## Applied Patterns

List any patterns from the catalog invoked by this port:

- ... ([catalog entry link])
- ...

(or "none")

## Deferred / Flagged

- New findings during planning: ...

(or "none")
````

---

## Appendix B — Cross-references

- [Feasibility audit](../audit/metal2_audit.md)
- [Migration guide (concept map, design principles, TTNN integration)](../shared/migration_guide.md)
- [Patterns catalog](../shared/port_patterns.md)
