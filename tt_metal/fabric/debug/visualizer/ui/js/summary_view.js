// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The summary strip above the panels: what was captured, on what, how much of it was read, and what decode concluded.

import { element, formatCount, formatDuration, formatUtcTime } from "./format.js";

export function renderSummary(container, model) {
    const facts = element("dl", { className: "facts" }, describeFacts(model).map(([label, value, detail]) =>
        element("div", {},
            element("dt", {}, label),
            element("dd", {}, value),
            detail ? element("dd", { className: "fact-detail" }, detail) : null)));
    const notes = renderNotes(model);
    container.replaceChildren(...(notes ? [facts, notes] : [facts]));
}

function describeFacts(model) {
    const { capture, fabric } = model;
    const startedAt = new Date(capture.startedAt);
    const finishedAt = new Date(capture.finishedAt);
    const routers = [...model.routersByPath.values()];
    return [
        ["Capture", capture.id, capture.clusterId],
        ["Captured", formatUtcTime(startedAt),
            `took ${formatDuration(finishedAt - startedAt)}` +
            (capture.numRounds !== null ? `, ${formatCount(capture.numRounds, "round")} ${capture.roundIntervalMs} ms apart` : "")],
        ["Ranks", `${model.ranks.length} of ${model.worldSize} loaded`, describeHosts(model)],
        ["Build", describeBuildCommit(model), describeBuild(model)],
        ["Fabric", fabric.config ?? "unknown", `topology ${fabric.topology}`],
        ["Packet header", fabric.packetHeader,
            `${formatCount(fabric.headerBytes, "byte")} header in ` +
            `${formatCount(fabric.slotBytes, "byte")} slots`],
        ["Hardware", describeMeshes(model),
            `${formatCount(model.chipsByPath.size, "chip")}, ${formatCount(routers.length, "router")}, ` +
            formatCount(model.links.length, "link")],
        ["Coverage", describeRouterCoverage(model.coverage), describeRegionCoverage(model.coverage)],
        ["Router activity", describeActivity(model, routers), null],
        ["Findings", describeFindings(model), null],
    ];
}

function describeHosts(model) {
    return model.hostNames.join(", ");
}

function describeBuildCommit(model) {
    const { build } = model;
    return `${build.gitShaShort ?? "unknown commit"}${build.gitDirty ? ", dirty" : ""}`;
}

function describeBuild(model) {
    const { build } = model;
    const parts = [build.version, build.buildType];
    if (model.decodeGitSha && build.gitSha && model.decodeGitSha !== build.gitSha) {
        parts.push(`decoded by ${model.decodeGitSha.slice(0, 10)}`);
    }
    return parts.filter(Boolean).join(" · ");
}

function describeMeshes(model) {
    return [...model.meshes.values()].map((mesh) => {
        const wrappedAxes = Object.entries(mesh.torus ?? {}).filter(([, wraps]) => wraps).map(([axis]) => axis).sort();
        return `${mesh.id} ${mesh.rows}×${mesh.columns}` + (wrappedAxes.length ? `, wraps ${wrappedAxes.join(" and ")}` : "");
    }).join("; ");
}

function describeRouterCoverage(coverage) {
    return `${coverage.routersComplete} of ${formatCount(coverage.routers, "router")} complete`;
}

function describeRegionCoverage(coverage) {
    const parts = [];
    if (coverage.routersPartial) parts.push(`${coverage.routersPartial} partial`);
    if (coverage.routersNotRead) parts.push(`${coverage.routersNotRead} not read`);
    parts.push(`${coverage.regionsUnread} of ${formatCount(coverage.regions, "region")} unread`);
    return parts.join(", ");
}

// Counts each verdict, in the order decode's vocabulary lists them.
function describeActivity(model, routers) {
    const counts = countBy(routers, (router) => router.verdict);
    const order = model.verdictOrder ?? [...counts.keys()];
    return order.filter((verdict) => counts.has(verdict)).map((verdict) => `${counts.get(verdict)} ${verdict}`).join(", ") || "none";
}

function describeFindings(model) {
    if (model.findings.length === 0) return "none";
    const counts = countBy(model.findings, (finding) => finding.severity);
    const order = model.severityOrder ?? [...counts.keys()];
    return order.filter((severity) => counts.has(severity)).map((severity) => `${counts.get(severity)} ${severity}`).join(", ");
}

function countBy(items, keyOf) {
    const counts = new Map();
    for (const item of items) counts.set(keyOf(item), (counts.get(keyOf(item)) ?? 0) + 1);
    return counts;
}

// Warnings from loading and from building the model, and cores the capture skipped. Nothing shows when all is well.
function renderNotes(model) {
    const notes = [...model.loadWarnings, ...model.problems];
    const linksByCheck = countBy(model.links, (link) => link.check);
    if (linksByCheck.get("ends_disagree")) {
        notes.push(`${formatCount(linksByCheck.get("ends_disagree"), "link")} where the two routers don't name each other as peers.`);
    }
    if (linksByCheck.get("peer_not_loaded")) {
        notes.push(`${formatCount(linksByCheck.get("peer_not_loaded"), "link")} to routers on ranks that aren't loaded.`);
    }
    for (const skipped of model.discoverySkippedCores) {
        const core = `ASIC ${skipped.asicId} core (${skipped.core.x}, ${skipped.core.y})`;
        const where = skipped.router
            ? `${skipped.router.path} (${core}) was still read: ${skipped.router.captureStatus}, ` +
              `verdict ${skipped.router.verdict}`
            : `${core} isn't a router in the capture`;
        notes.push(`UMD's discovery skipped a core whose Ethernet heartbeat didn't advance. ${where}. UMD said: ${skipped.reason}`);
    }
    if (notes.length === 0) return null;
    return element("ul", { className: "notes" }, notes.map((note) => element("li", {}, note)));
}
