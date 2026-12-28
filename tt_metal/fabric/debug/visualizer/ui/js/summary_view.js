// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// The summary strip above the panels: what was captured, on what, how much of it was read, and what decode concluded.

import { VERDICT_ORDER } from "./capture_model.js";
import { element, formatCount, formatDuration, formatUtcTime } from "./format.js";

/**
 * @typedef {import("./decoded_types.js").FindingSeverity} FindingSeverity
 * @typedef {import("./model_types.js").CaptureModel} CaptureModel
 * @typedef {import("./model_types.js").ModelCoverage} ModelCoverage
 * @typedef {import("./model_types.js").RouterModel} RouterModel
 */

// Worst first: exhaustive over FindingSeverity.
/** @type {Record<FindingSeverity, string>} */
const SEVERITY_LABELS = {
    error: "error",
    warning: "warning",
    info: "info",
};
/** @type {FindingSeverity[]} */
const SEVERITY_ORDER = /** @type {FindingSeverity[]} */ (Object.keys(SEVERITY_LABELS));

/**
 * @param {HTMLElement} container
 * @param {CaptureModel} model
 */
export function renderSummary(container, model) {
    const facts = element("dl", { className: "facts" }, describeFacts(model).map(([label, value, detail]) =>
        element("div", {},
            element("dt", {}, label),
            element("dd", {}, value),
            detail ? element("dd", { className: "fact-detail" }, detail) : null)));
    const notes = renderNotes(model);
    container.replaceChildren(...(notes ? [facts, notes] : [facts]));
}

/**
 * @param {CaptureModel} model
 * @returns {[string, string, string | null][]}
 */
function describeFacts(model) {
    const { capture, fabric } = model;
    const startedAt = new Date(capture.startedAt);
    const finishedAt = new Date(capture.finishedAt);
    const routers = [...model.routersByPath.values()];
    return [
        ["Capture", capture.id, capture.clusterId],
        ["Captured", formatUtcTime(startedAt),
            `took ${formatDuration(finishedAt.getTime() - startedAt.getTime())}` +
            `, ${formatCount(capture.numRounds, "round")} ${capture.roundIntervalMs} ms apart`],
        ["Ranks", `${model.ranks.length} of ${model.worldSize} loaded`, describeHosts(model)],
        ["Build", describeBuildCommit(model), describeBuild(model)],
        ["Fabric", fabric.config, `topology ${fabric.topology}`],
        ["Packet header", fabric.packetHeader,
            `${formatCount(fabric.headerBytes, "byte")} header in ` +
            `${formatCount(fabric.slotBytes, "byte")} slots`],
        ["Hardware", describeMeshes(model),
            `${formatCount(model.chipsByPath.size, "chip")}, ${formatCount(routers.length, "router")}, ` +
            formatCount(model.links.length, "link")],
        ["Coverage", describeRouterCoverage(model.coverage), describeRegionCoverage(model.coverage)],
        ["Router activity", describeActivity(routers), null],
        ["Findings", describeFindings(model), null],
    ];
}

/** @param {CaptureModel} model @returns {string} */
function describeHosts(model) {
    return model.hostNames.join(", ");
}

/** @param {CaptureModel} model @returns {string} */
function describeBuildCommit(model) {
    const { build } = model;
    return `${build.gitShaShort || "unknown commit"}${build.gitDirty ? ", dirty" : ""}`;
}

/** @param {CaptureModel} model @returns {string} */
function describeBuild(model) {
    const { build } = model;
    const parts = [build.version, build.buildType];
    if (model.decodeGitSha && build.gitSha && model.decodeGitSha !== build.gitSha) {
        parts.push(`decoded by ${model.decodeGitSha.slice(0, 10)}`);
    }
    return parts.filter(Boolean).join(" · ");
}

/** @param {CaptureModel} model @returns {string} */
function describeMeshes(model) {
    return [...model.meshes.values()].map((mesh) => {
        const wrappedAxes = Object.entries(mesh.torus).filter(([, wraps]) => wraps).map(([axis]) => axis).sort();
        return `${mesh.id} ${mesh.rows}×${mesh.columns}` + (wrappedAxes.length ? `, wraps ${wrappedAxes.join(" and ")}` : "");
    }).join("; ");
}

/** @param {ModelCoverage} coverage @returns {string} */
function describeRouterCoverage(coverage) {
    return `${coverage.routersComplete} of ${formatCount(coverage.routers, "router")} complete`;
}

/** @param {ModelCoverage} coverage @returns {string} */
function describeRegionCoverage(coverage) {
    const parts = [];
    if (coverage.routersPartial) parts.push(`${coverage.routersPartial} partial`);
    if (coverage.routersNotRead) parts.push(`${coverage.routersNotRead} not read`);
    parts.push(`${coverage.regionsUnread} of ${formatCount(coverage.regions, "region")} unread`);
    return parts.join(", ");
}

// Counts each verdict, worst first.
/** @param {RouterModel[]} routers @returns {string} */
function describeActivity(routers) {
    const counts = countBy(routers, (router) => router.verdict);
    return VERDICT_ORDER.filter((verdict) => counts.has(verdict)).map((verdict) => `${counts.get(verdict)} ${verdict}`).join(", ") || "none";
}

/** @param {CaptureModel} model @returns {string} */
function describeFindings(model) {
    if (model.findings.length === 0) return "none";
    const counts = countBy(model.findings, (finding) => finding.severity);
    return SEVERITY_ORDER.filter((severity) => counts.has(severity))
        .map((severity) => `${counts.get(severity)} ${SEVERITY_LABELS[severity]}`).join(", ");
}

/**
 * @template T, K
 * @param {T[]} items
 * @param {(item: T) => K} keyOf
 * @returns {Map<K, number>}
 */
function countBy(items, keyOf) {
    /** @type {Map<K, number>} */
    const counts = new Map();
    for (const item of items) counts.set(keyOf(item), (counts.get(keyOf(item)) ?? 0) + 1);
    return counts;
}

// Warnings from loading and from building the model, and cores the capture skipped. Nothing shows when all is well.
/** @param {CaptureModel} model @returns {HTMLUListElement | null} */
function renderNotes(model) {
    const notes = [...model.loadWarnings, ...model.problems];
    const linksByCheck = countBy(model.links, (link) => link.check);
    const disagreeCount = linksByCheck.get("ends_disagree") ?? 0;
    if (disagreeCount > 0) {
        notes.push(`${formatCount(disagreeCount, "link")} where the two routers don't name each other as peers.`);
    }
    const peerNotLoadedCount = linksByCheck.get("peer_not_loaded") ?? 0;
    if (peerNotLoadedCount > 0) {
        notes.push(`${formatCount(peerNotLoadedCount, "link")} to routers on ranks that aren't loaded.`);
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
