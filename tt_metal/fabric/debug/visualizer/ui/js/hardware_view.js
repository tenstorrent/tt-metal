// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// The hardware view: every mesh of the capture on one zoomable canvas, chips placed by mesh_coord and coloured by
// decode's router verdicts, with one line per pair of linked chips. Wrap links go around the outside of their mesh.
// A slot's packet path can be drawn over it, hop by hop.

import { DIRECTION_NAMES } from "./capture_model.js";
import { element, escapeXml, formatCount } from "./format.js";
import { attachZoomPan } from "./zoom_pan.js";

/**
 * @typedef {import("./decoded_types.js").EthChanDirections} EthChanDirections
 * @typedef {import("./decoded_types.js").PathEnd} PathEnd
 * @typedef {import("./decoded_types.js").RouterActivity} RouterActivity
 * @typedef {import("./model_types.js").CaptureModel} CaptureModel
 * @typedef {import("./model_types.js").ChipModel} ChipModel
 * @typedef {import("./model_types.js").DirectionCode} DirectionCode
 * @typedef {import("./model_types.js").LinkModel} LinkModel
 * @typedef {import("./model_types.js").MeshModel} MeshModel
 * @typedef {import("./model_types.js").RouterModel} RouterModel
 * @typedef {import("./model_types.js").ShownPacketPath} ShownPacketPath
 */

/**
 * @typedef {"cardinal" | "wrap" | "express" | "intermesh" | "z"} ChipLinkKind
 * @typedef {"row" | "column"} WrapAxis
 * @typedef {"both" | "rows" | "columns" | "none"} WrapsShown
 *
 * @typedef {object} ChipLink
 * @property {ChipLinkKind} kind
 * @property {ChipModel} fromChip
 * @property {ChipModel | null} toChip
 * @property {DirectionCode | null} direction
 * @property {WrapAxis | null} wrapAxis
 * @property {LinkModel[]} routerLinks
 * @property {Set<number>} planes
 * @property {boolean} crossRank
 * @property {boolean} confirmed
 *
 * @typedef {object} MeshLayout
 * @property {number} originX
 * @property {number} originY
 * @property {number} gridWidth
 * @property {number} gridHeight
 * @property {Map<number, number>} rowLanes
 * @property {Map<number, { top: number; outer: number }>} columnLanes
 * @property {number} labelX
 * @property {number} labelY
 *
 * @typedef {object} TopologyLayout
 * @property {Map<MeshModel, MeshLayout>} meshLayouts
 * @property {{ x: number; y: number; width: number; height: number }} bounds
 *
 * @typedef {object} ChipBox
 * @property {number} x
 * @property {number} y
 * @property {number} centerX
 * @property {number} centerY
 *
 * @typedef {object} HardwareViewState
 * @property {number | null} plane
 * @property {WrapsShown} wrapsShown
 * @property {string | null} selectedChipPath
 * @property {string | null} hoveredChipPath
 * @property {ShownPacketPath | null} shownPath
 */

// Worst first: a chip takes the colour of the worst verdict among its routers.
/** @type {Record<RouterActivity, string>} */
export const VERDICT_DESCRIPTIONS = {
    stuck: "the loop runs, but a side can't make progress",
    not_looping: "the loop heartbeat didn't move",
    unknown: "too few reads to tell",
    looping: "the loop runs; no telemetry to tell running from stuck",
    running: "the loop and every telemetry heartbeat moved",
};
/** @type {RouterActivity[]} */
export const VERDICT_ORDER = /** @type {RouterActivity[]} */ (Object.keys(VERDICT_DESCRIPTIONS));

const CHIP_SIZE = 64;
const CHIP_PITCH = 112;
const LANE_START = 16;
const LANE_GAP = 9;
const MESH_GAP = 120;
const MESH_LABEL_SPACE = 30;
const STUB_LENGTH = 30;

// Builds the view in `panel` for `model`. onSelectChip(chipPath | null) is called when a click or key changes the
// selection.
/**
 * @param {HTMLElement} panel
 * @param {CaptureModel} model
 * @param {{ onSelectChip?: (chipPath: string | null) => void }} callbacks
 * @returns {{ showSelectedChip: (chipPath: string | null) => void; showPath: (shown: ShownPacketPath | null) => void; detach: () => void }}
 */
export function createHardwareView(panel, model, { onSelectChip }) {
    const allChipLinks = buildChipLinks(model, null);
    const layout = layoutTopology(model, allChipLinks);
    const planes = [...new Set([...model.routersByPath.values()].map((router) => router.plane))]
        .sort((first, second) => first - second);
    const hasRowWraps = allChipLinks.some((link) => link.wrapAxis === "row");
    const hasColumnWraps = allChipLinks.some((link) => link.wrapAxis === "column");
    /** @type {HardwareViewState} */
    const viewState = { plane: null, wrapsShown: "both", selectedChipPath: null, hoveredChipPath: null, shownPath: null };

    const planeControl = element("div", { className: "segmented", role: "group", ariaLabel: "Routing plane" });
    const wrapControl = element("div", { className: "segmented", role: "group", ariaLabel: "Wrap links" });
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "topology");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", `${formatCount(model.chipsByPath.size, "chip")} in ${formatCount(model.meshes.size, "mesh", "meshes")}`);
    const readout = element("div", { className: "readout" });
    const legend = element("div", { className: "legend" });
    const pathBanner = element("div", { className: "path-banner", hidden: true });

    panel.replaceChildren(
        element("h2", { className: "panel-title" }, "Hardware"),
        element("p", { className: "blurb" }, describeTopology(model, planes)),
        element("div", { className: "toolbar" },
            planes.length > 1 ? element("div", { className: "options" }, "Routing plane", planeControl) : null,
            hasRowWraps || hasColumnWraps ? element("div", { className: "options" }, "Wrap links", wrapControl) : null),
        pathBanner,
        // The readout sits beside the stage: below it, its height changed with every hover, which moved the page under
        // the pointer when it was scrolled to the bottom.
        element("div", { className: "stage-row" },
            element("div", { className: "stage" },
                svg,
                element("div", { className: "zoom-controls" },
                    zoomButton("+", "Zoom in", () => zoomPan.zoomBy(1 / 1.4)),
                    zoomButton("−", "Zoom out", () => zoomPan.zoomBy(1.4)),
                    zoomButton("Fit", "Fit the whole topology", () => zoomPan.fit()))),
            readout),
        legend,
    );
    const zoomPan = attachZoomPan(svg, layout.bounds);

    function render() {
        const chipLinks = viewState.plane === null ? allChipLinks : buildChipLinks(model, viewState.plane);
        svg.innerHTML = drawTopology(model, layout, chipLinks, viewState);
        svg.classList.toggle("hide-row-wraps", viewState.wrapsShown === "columns" || viewState.wrapsShown === "none");
        svg.classList.toggle("hide-column-wraps", viewState.wrapsShown === "rows" || viewState.wrapsShown === "none");
        /** @type {[string, string][]} */
        const planeOptions = [["all", "All"], ...planes.map((plane) => /** @type {[string, string]} */ ([String(plane), String(plane)]))];
        renderSegmented(planeControl, planeOptions,
            viewState.plane === null ? "all" : String(viewState.plane),
            (value) => { viewState.plane = value === "all" ? null : Number(value); render(); });
        /** @type {[WrapsShown, string][]} */
        const wrapOptions = [
            ["both", "Both"],
            ["rows", "Rows"],
            ["columns", "Columns"],
            ["none", "None"],
        ];
        renderSegmented(wrapControl,
            wrapOptions.filter(([value]) => (value !== "rows" || hasRowWraps) && (value !== "columns" || hasColumnWraps)),
            viewState.wrapsShown,
            (value) => { viewState.wrapsShown = value; render(); });
        renderLegend(legend, model, chipLinks, viewState);
        highlightChip(viewState.hoveredChipPath ?? viewState.selectedChipPath);
        drawShownPath();
    }

    function drawShownPath() {
        const shown = viewState.shownPath;
        svg.classList.toggle("showing-path", Boolean(shown));
        const { markup, chipPaths } = shown ? drawPacketPath(model, layout, shown) : { markup: "", chipPaths: new Set() };
        const overlays = svg.querySelector(".overlays");
        if (overlays) overlays.innerHTML = markup;
        for (const chipElement of svg.querySelectorAll(".chip")) {
            if (chipElement instanceof SVGElement) {
                chipElement.classList.toggle("on-path", chipPaths.has(chipElement.dataset.path ?? ""));
            }
        }
        pathBanner.hidden = !shown;
        if (shown) renderPathBanner(pathBanner, shown, () => showPath(null));
    }

    // Draws `shown` ({ label, routerPath, kind, path, onBack }) over the topology, or clears it with null.
    /** @param {ShownPacketPath | null} shown */
    function showPath(shown) {
        viewState.shownPath = shown;
        drawShownPath();
    }

    /** @param {string | null} chipPath */
    function highlightChip(chipPath) {
        svg.classList.toggle("focusing", chipPath !== null);
        for (const linkElement of svg.querySelectorAll(".link")) {
            if (linkElement instanceof SVGElement) {
                const chips = linkElement.dataset.chips?.split(" ") ?? [];
                linkElement.classList.toggle("on", chipPath !== null && chips.includes(chipPath));
            }
        }
        for (const chipElement of svg.querySelectorAll(".chip")) {
            if (chipElement instanceof SVGElement) {
                chipElement.classList.toggle("selected", chipElement.dataset.path === viewState.selectedChipPath);
                chipElement.classList.toggle("hovered", chipElement.dataset.path === viewState.hoveredChipPath);
            }
        }
        const chip = chipPath ? model.chipsByPath.get(chipPath) ?? null : null;
        if (chip) renderChipReadout(readout, model, chip, viewState.plane, chipPath === viewState.selectedChipPath);
        else readout.replaceChildren(element("p", { className: "hint" },
            "Hover a chip for its details, and click it to open it below. Scroll or pinch to zoom, and drag to pan."));
    }

    // Shows `chipPath` as selected without calling onSelectChip, for a selection made elsewhere.
    /** @param {string | null} chipPath */
    function showSelectedChip(chipPath) {
        viewState.selectedChipPath = chipPath;
        highlightChip(viewState.hoveredChipPath ?? chipPath);
    }

    /** @param {string | null} chipPath */
    function selectChip(chipPath) {
        showSelectedChip(chipPath);
        onSelectChip?.(chipPath);
    }

    /** @param {EventTarget | null} target @returns {string | null} */
    const chipPathAt = (target) => {
        if (!(target instanceof Element)) return null;
        const chipEl = target.closest(".chip");
        return chipEl instanceof SVGElement ? chipEl.dataset.path ?? null : null;
    };
    svg.addEventListener("pointerover", (event) => {
        const chipPath = chipPathAt(event.target);
        if (chipPath === viewState.hoveredChipPath) return;
        viewState.hoveredChipPath = chipPath;
        highlightChip(chipPath ?? viewState.selectedChipPath);
    });
    svg.addEventListener("pointerleave", () => {
        viewState.hoveredChipPath = null;
        highlightChip(viewState.selectedChipPath);
    });
    svg.addEventListener("click", (event) => {
        const chipPath = chipPathAt(event.target);
        selectChip(chipPath === viewState.selectedChipPath ? null : chipPath);
    });
    svg.addEventListener("keydown", (event) => {
        const chipPath = chipPathAt(event.target);
        if (chipPath && (event.key === "Enter" || event.key === " ")) {
            event.preventDefault();
            selectChip(chipPath === viewState.selectedChipPath ? null : chipPath);
        } else if (event.key === "Escape") {
            selectChip(null);
        }
    });
    svg.addEventListener("focusin", (event) => highlightChip(chipPathAt(event.target) ?? viewState.selectedChipPath));

    render();
    return { showSelectedChip, showPath, detach: () => zoomPan.detach() };
}

/**
 * @param {string} text
 * @param {string} label
 * @param {() => void} onClick
 * @returns {HTMLButtonElement}
 */
function zoomButton(text, label, onClick) {
    const button = element("button", { type: "button", className: "ghost", title: label, ariaLabel: label }, text);
    button.addEventListener("click", onClick);
    return button;
}

/**
 * @template {string} T
 * @param {HTMLElement} container
 * @param {[T, string][]} options
 * @param {T} selectedValue
 * @param {(value: T) => void} onChange
 */
function renderSegmented(container, options, selectedValue, onChange) {
    container.replaceChildren(...options.map(([value, text]) => {
        const button = element("button", { type: "button" }, text);
        button.setAttribute("aria-pressed", String(value === selectedValue));
        button.addEventListener("click", () => onChange(value));
        return button;
    }));
}

/**
 * @param {CaptureModel} model
 * @param {number[]} planes
 * @returns {string}
 */
function describeTopology(model, planes) {
    const meshes = [...model.meshes.values()].map((mesh) => {
        const wrappedAxes = Object.entries(mesh.torus).filter(([, wraps]) => wraps).map(([axis]) => axis).sort();
        return `${mesh.id} is ${mesh.rows} × ${mesh.columns} chips (rows × columns)` +
            (wrappedAxes.length ? ` and wraps on ${wrappedAxes.join(" and ")}` : " and doesn't wrap");
    });
    const hostRanks = new Set([...model.chipsByPath.values()].map((chip) => chip.hostRank));
    return `${model.fabric.config}, topology ${model.fabric.topology}. ` +
        `${meshes.join("; ")}. ${formatCount(planes.length, "routing plane")}, ` +
        `with chips on ${formatCount(hostRanks.size, "host rank")}.`;
}

// ---------- Links between chips ----------

// One entry per pair of linked chips and kind of link, from the router links on `plane` (every plane when null).
// kind is cardinal, wrap, express, intermesh or z. A link whose peer chip isn't in the capture at all is a stub.
/**
 * @param {CaptureModel} model
 * @param {number | null} plane
 * @returns {ChipLink[]}
 */
function buildChipLinks(model, plane) {
    /** @type {Map<string, ChipLink>} */
    const chipLinks = new Map();
    for (const link of model.links) {
        const [router, peer] = link.ends;
        if (plane !== null && router.plane !== plane) continue;
        const fromChip = router.chip;
        const toChip = peer?.chip ?? model.chipsByPath.get(link.endPaths[1].split("/").slice(0, 2).join("/")) ?? null;
        const kind = classifyLink(router, fromChip, toChip, link);
        const key = toChip ? `${[fromChip.path, toChip.path].sort().join(" ")} ${kind}` : `${router.path} stub`;
        let chipLink = chipLinks.get(key);
        if (!chipLink) {
            chipLink = {
                kind,
                fromChip,
                toChip,
                direction: router.direction,
                wrapAxis: kind === "wrap" ? findWrapAxis(fromChip, toChip) : null,
                routerLinks: [],
                planes: new Set(),
                crossRank: false,
                confirmed: true,
            };
            chipLinks.set(key, chipLink);
        }
        chipLink.routerLinks.push(link);
        chipLink.planes.add(router.plane);
        chipLink.crossRank ||= link.crossRank;
        chipLink.confirmed &&= link.check === "both_ends";
    }
    return [...chipLinks.values()];
}

/**
 * @param {RouterModel} router
 * @param {ChipModel} fromChip
 * @param {ChipModel | null} toChip
 * @param {LinkModel} link
 * @returns {ChipLinkKind}
 */
function classifyLink(router, fromChip, toChip, link) {
    const edgeCapability = router.link?.edgeCapability;
    if (edgeCapability === "intermesh" || (toChip && toChip.mesh !== fromChip.mesh)) return "intermesh";
    if (router.direction === "Z") return "z";
    if (edgeCapability === "intramesh_express") return "express";
    return link.wrap ? "wrap" : "cardinal";
}

// A wrap joins the two ends of a row or of a column.
/**
 * @param {ChipModel} fromChip
 * @param {ChipModel | null} toChip
 * @returns {WrapAxis | null}
 */
function findWrapAxis(fromChip, toChip) {
    if (!toChip) return null;
    if (fromChip.row === toChip.row) return "row";
    if (fromChip.column === toChip.column) return "column";
    return null;
}

// ---------- Layout ----------

// Places the meshes side by side. Each row and column that has a wrap link gets its own lane around its mesh, so
// wraps don't run on top of each other. Rows nearer the top and columns nearer the left go further out.
/**
 * @param {CaptureModel} model
 * @param {ChipLink[]} chipLinks
 * @returns {TopologyLayout}
 */
function layoutTopology(model, chipLinks) {
    const meshes = [...model.meshes.values()].sort((first, second) => first.meshId - second.meshId);
    /** @type {Map<MeshModel, MeshLayout>} */
    const meshLayouts = new Map();
    let nextX = 0;
    let height = 0;
    for (const mesh of meshes) {
        const meshLinks = chipLinks.filter((link) => link.fromChip.mesh === mesh && link.kind === "wrap");
        const wrapRows = [...new Set(meshLinks.filter((link) => link.wrapAxis === "row").map((link) => link.fromChip.row))].sort((a, b) => a - b);
        const wrapColumns = [...new Set(meshLinks.filter((link) => link.wrapAxis === "column").map((link) => link.fromChip.column))].sort((a, b) => a - b);

        const rowLaneDepth = wrapRows.length ? LANE_START + (wrapRows.length - 1) * LANE_GAP : 0;
        const columnTopDepth = wrapColumns.length ? LANE_START + (wrapColumns.length - 1) * LANE_GAP : 0;
        const columnOuterStart = rowLaneDepth + LANE_START;
        const columnOuterDepth = wrapColumns.length ? columnOuterStart + (wrapColumns.length - 1) * LANE_GAP : 0;
        const rowLanes = new Map(wrapRows.map((row, index) => [row, LANE_START + (wrapRows.length - 1 - index) * LANE_GAP]));
        const columnLanes = new Map(wrapColumns.map((column, index) => [column, {
            top: LANE_START + (wrapColumns.length - 1 - index) * LANE_GAP,
            outer: columnOuterStart + (wrapColumns.length - 1 - index) * LANE_GAP,
        }]));

        const outside = Math.max(rowLaneDepth, columnOuterDepth) + STUB_LENGTH;
        const padding = { left: rowLaneDepth + STUB_LENGTH, top: MESH_LABEL_SPACE + columnTopDepth + STUB_LENGTH, right: outside, bottom: outside };
        const gridWidth = (mesh.columns - 1) * CHIP_PITCH + CHIP_SIZE;
        const gridHeight = (mesh.rows - 1) * CHIP_PITCH + CHIP_SIZE;
        meshLayouts.set(mesh, {
            originX: nextX + padding.left,
            originY: padding.top,
            gridWidth,
            gridHeight,
            rowLanes,
            columnLanes,
            labelX: nextX + padding.left,
            labelY: MESH_LABEL_SPACE - 10,
        });
        nextX += padding.left + gridWidth + padding.right + MESH_GAP;
        height = Math.max(height, padding.top + gridHeight + padding.bottom);
    }
    return { meshLayouts, bounds: { x: 0, y: 0, width: Math.max(nextX - MESH_GAP, 1), height: Math.max(height, 1) } };
}

/**
 * @param {TopologyLayout} layout
 * @param {ChipModel} chip
 * @returns {ChipBox}
 */
function chipBox(layout, chip) {
    const meshLayout = layout.meshLayouts.get(chip.mesh);
    if (!meshLayout) return { x: 0, y: 0, centerX: CHIP_SIZE / 2, centerY: CHIP_SIZE / 2 };
    const x = meshLayout.originX + chip.column * CHIP_PITCH;
    const y = meshLayout.originY + chip.row * CHIP_PITCH;
    return { x, y, centerX: x + CHIP_SIZE / 2, centerY: y + CHIP_SIZE / 2 };
}

// ---------- Drawing ----------

/**
 * @param {CaptureModel} model
 * @param {TopologyLayout} layout
 * @param {ChipLink[]} chipLinks
 * @param {HardwareViewState} viewState
 * @returns {string}
 */
function drawTopology(model, layout, chipLinks, viewState) {
    const planeCounts = chipLinks.filter((link) => link.toChip).map((link) => link.planes.size);
    const usualPlaneCount = mostCommon(planeCounts);
    let linksSvg = "";
    let labelsSvg = "";
    for (const link of chipLinks) {
        const classes = ["link", link.kind];
        if (link.wrapAxis) classes.push(`${link.wrapAxis}-wrap`);
        if (link.crossRank) classes.push("cross-rank");
        if (!link.confirmed) classes.push("unconfirmed");
        if (!link.toChip) classes.push("stub");
        const chips = [link.fromChip.path, link.toChip?.path].filter(Boolean).join(" ");
        const { path, labelAt } = drawLinkPath(layout, link);
        linksSvg += `<path class="${classes.join(" ")}" data-chips="${escapeXml(chips)}" d="${path}"/>`;
        // Planes are labelled only where a pair of chips has a different number of them than most pairs.
        if (labelAt && link.toChip && link.planes.size !== usualPlaneCount) {
            labelsSvg += `<text class="link-label" x="${labelAt.x}" y="${labelAt.y}">${link.planes.size}</text>`;
        }
    }

    let meshLabelsSvg = "";
    for (const [mesh, meshLayout] of layout.meshLayouts) {
        meshLabelsSvg += `<text class="mesh-label" x="${meshLayout.labelX}" y="${meshLayout.labelY}">${escapeXml(mesh.id)} · ${mesh.rows} × ${mesh.columns}</text>`;
    }

    const findingsByChipPath = countFindingsByChip(model, viewState.plane);
    let chipsSvg = "";
    for (const chip of model.chipsByPath.values()) chipsSvg += drawChip(layout, chip, viewState.plane, findingsByChipPath.get(chip.path) ?? 0);

    return `<g class="links">${linksSvg}</g><g class="link-labels">${labelsSvg}</g><g class="mesh-labels">${meshLabelsSvg}</g>` +
        `<g class="chips">${chipsSvg}</g><g class="overlays"></g>`;
}

/** @type {Partial<Record<DirectionCode, [number, number]>>} */
const STUB_VECTORS = { N: [0, -1], S: [0, 1], E: [1, 0], W: [-1, 0] };

/**
 * @param {TopologyLayout} layout
 * @param {ChipLink} link
 * @returns {{ path: string; labelAt: { x: number; y: number } | null }}
 */
function drawLinkPath(layout, link) {
    const from = chipBox(layout, link.fromChip);
    if (!link.toChip) {
        // A stub out of the chip's side in the router's direction: its peer isn't in the capture.
        const [dx, dy] = (link.direction ? STUB_VECTORS[link.direction] : null) ?? [1, -1];
        const startX = from.centerX + (dx * CHIP_SIZE) / 2;
        const startY = from.centerY + (dy * CHIP_SIZE) / 2;
        return { path: `M${startX},${startY} L${startX + dx * STUB_LENGTH},${startY + dy * STUB_LENGTH}`, labelAt: null };
    }
    const to = chipBox(layout, link.toChip);
    if (link.kind === "wrap" && link.wrapAxis) return { path: drawWrapPath(layout, link, link.wrapAxis, from, to), labelAt: null };
    if (link.kind === "cardinal") {
        return {
            path: `M${from.centerX},${from.centerY} L${to.centerX},${to.centerY}`,
            labelAt: { x: (from.centerX + to.centerX) / 2 + 6, y: (from.centerY + to.centerY) / 2 - 6 },
        };
    }
    // Express, Z and intermesh links curve, so they stand apart from the grid's straight lines.
    const middleX = (from.centerX + to.centerX) / 2;
    const middleY = (from.centerY + to.centerY) / 2;
    const length = Math.hypot(to.centerX - from.centerX, to.centerY - from.centerY) || 1;
    const bend = Math.min(60, length / 4);
    const controlX = middleX - ((to.centerY - from.centerY) / length) * bend;
    const controlY = middleY + ((to.centerX - from.centerX) / length) * bend;
    return {
        path: `M${from.centerX},${from.centerY} Q${controlX},${controlY} ${to.centerX},${to.centerY}`,
        labelAt: { x: (middleX + controlX) / 2, y: (middleY + controlY) / 2 },
    };
}

// A row's wrap leaves its last chip to the right, runs down below the mesh and back up the left side into its first
// chip. A column's wrap leaves its top chip upward, runs right, down the right side, under the mesh and up into its
// bottom chip.
/**
 * @param {TopologyLayout} layout
 * @param {ChipLink} link
 * @param {WrapAxis} axis
 * @param {ChipBox} from
 * @param {ChipBox} to
 * @returns {string}
 */
function drawWrapPath(layout, link, axis, from, to) {
    const meshLayout = layout.meshLayouts.get(link.fromChip.mesh);
    if (!meshLayout) return "";
    return roundedPath(wrapPoints(meshLayout, axis, link.fromChip, from, to), 10);
}

// The corners of a wrap between two chip boxes of a row or column, in the order a packet takes them: a row's from its
// last chip eastward round to its first, a column's from its top chip northward round to its bottom.
/**
 * @param {MeshLayout} meshLayout
 * @param {WrapAxis} axis
 * @param {ChipModel} chip
 * @param {ChipBox} from
 * @param {ChipBox} to
 * @returns {[number, number][]}
 */
function wrapPoints(meshLayout, axis, chip, from, to) {
    const left = meshLayout.originX;
    const top = meshLayout.originY;
    const right = left + meshLayout.gridWidth;
    const bottom = top + meshLayout.gridHeight;
    if (axis === "row") {
        const [first, last] = from.x < to.x ? [from, to] : [to, from];
        const depth = meshLayout.rowLanes.get(chip.row) ?? LANE_START;
        const y = first.centerY;
        return [[last.x + CHIP_SIZE, y], [right + depth, y], [right + depth, bottom + depth],
            [left - depth, bottom + depth], [left - depth, y], [first.x, y]];
    }
    const [upper, lower] = from.y < to.y ? [from, to] : [to, from];
    const lane = meshLayout.columnLanes.get(chip.column) ?? { top: LANE_START, outer: LANE_START };
    const x = upper.centerX;
    return [[x, upper.y], [x, top - lane.top], [right + lane.outer, top - lane.top],
        [right + lane.outer, bottom + lane.outer], [x, bottom + lane.outer], [x, lower.y + CHIP_SIZE]];
}

/**
 * @param {[number, number][]} points
 * @param {number} radius
 * @returns {string}
 */
function roundedPath(points, radius) {
    let path = `M${points[0][0]},${points[0][1]}`;
    for (let index = 1; index < points.length - 1; index++) {
        const [previousX, previousY] = points[index - 1];
        const [x, y] = points[index];
        const [nextX, nextY] = points[index + 1];
        const inLength = Math.hypot(x - previousX, y - previousY) || 1;
        const outLength = Math.hypot(nextX - x, nextY - y) || 1;
        const cornerRadius = Math.min(radius, inLength / 2, outLength / 2);
        const startX = x - ((x - previousX) / inLength) * cornerRadius;
        const startY = y - ((y - previousY) / inLength) * cornerRadius;
        const endX = x + ((nextX - x) / outLength) * cornerRadius;
        const endY = y + ((nextY - y) / outLength) * cornerRadius;
        path += ` L${startX},${startY} Q${x},${y} ${endX},${endY}`;
    }
    const [lastX, lastY] = points[points.length - 1];
    return `${path} L${lastX},${lastY}`;
}

// ---------- A packet's path ----------

/** @type {Partial<Record<EthChanDirections, [number, number]>>} */
const DIRECTION_VECTORS = { east: [1, 0], west: [-1, 0], north: [0, -1], south: [0, 1] };
/** @type {Record<DirectionCode, Exclude<EthChanDirections, "count">>} */
const DIRECTION_WORDS = { N: "north", E: "east", S: "south", W: "west", Z: "z" };
/** @type {Record<Exclude<PathEnd, "delivered">, string>} */
const PATH_END_LABELS = {
    no_action: "no action",
    off_mesh: "off mesh",
    unknown_chip: "unknown chip",
    loops: "loops",
    leaves_mesh: "leaves mesh",
};

// The path's hops as arrows from each node's parent chip to its own, its chips marked: the slot's chip outlined, a
// chip the packet is delivered to dotted, and a branch that ends without delivering flagged with why. A sender's slot
// hasn't crossed its link yet, so a dashed arrow joins the slot's chip to the receiver that reads it next.
/**
 * @param {CaptureModel} model
 * @param {TopologyLayout} layout
 * @param {ShownPacketPath} shown
 * @returns {{ markup: string; chipPaths: Set<string> }}
 */
function drawPacketPath(model, layout, shown) {
    const path = shown.path ?? [];
    /** @param {string | null | undefined} chipPath @returns {ChipModel | null} */
    const chipOf = (chipPath) => (chipPath ? model.chipsByPath.get(chipPath) ?? null : null);
    const startRouter = model.routersByPath.get(shown.routerPath) ?? null;
    /** @type {Set<string>} */
    const chipPaths = new Set();
    let arrows = "";
    let marks = "";
    if (startRouter) {
        chipPaths.add(startRouter.chip.path);
        const box = chipBox(layout, startRouter.chip);
        marks += `<rect class="path-start" x="${box.x - 6}" y="${box.y - 6}" width="${CHIP_SIZE + 12}" height="${CHIP_SIZE + 12}" rx="10"/>`;
        const firstChip = chipOf(path[0]?.chip);
        if (shown.kind === "sender" && firstChip && firstChip !== startRouter.chip) {
            const via = startRouter.direction ? DIRECTION_WORDS[startRouter.direction] : null;
            arrows += drawHopArrow(layout, startRouter.chip, firstChip, via, "path-hop pending");
        }
    }
    path.forEach((node, index) => {
        const chip = chipOf(node.chip);
        const parentChip = node.from ? chipOf(path[node.from.parent]?.chip) : null;
        if (parentChip && chip && node.from) {
            arrows += drawHopArrow(layout, parentChip, chip, node.from.via, "path-hop");
        } else if (parentChip && node.from) {
            // A stop with no chip: an arrow out of the parent's side, ending in the reason.
            const box = chipBox(layout, parentChip);
            const [dx, dy] = DIRECTION_VECTORS[node.from.via] ?? [1, -1];
            const startX = box.centerX + (dx * CHIP_SIZE) / 2;
            const startY = box.centerY + (dy * CHIP_SIZE) / 2;
            const endX = startX + dx * (STUB_LENGTH + 6);
            const endY = startY + dy * (STUB_LENGTH + 6);
            const stopEnd = node.end && node.end !== "delivered" ? node.end : null;
            arrows += `<path class="path-hop problem" d="M${startX},${startY} L${endX},${endY}"><title>#${index} ${escapeXml(node.end ?? "stop")}</title></path>`;
            marks += drawPathEnd(endX + dx * 10, endY + dy * 10, stopEnd, index);
        }
        if (!chip) return;
        chipPaths.add(chip.path);
        const box = chipBox(layout, chip);
        if (node.end && node.end !== "delivered") {
            marks += drawPathEnd(box.x, box.y, node.end, index);
        } else if (node.kind === "hop" && node.delivers) {
            marks += `<circle class="path-delivers" cx="${box.x}" cy="${box.y}" r="6"><title>#${index} delivers to ${escapeXml(chip.path)}</title></circle>`;
        }
    });
    const defs = `<defs><marker id="path-arrowhead" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">` +
        `<path class="path-arrowhead" d="M0,0 L10,5 L0,10 z"/></marker></defs>`;
    return { markup: `${defs}<g class="path-arrows">${arrows}</g><g class="path-marks">${marks}</g>`, chipPaths };
}

/**
 * @param {number} x
 * @param {number} y
 * @param {Exclude<PathEnd, "delivered"> | null} end
 * @param {number} index
 * @returns {string}
 */
function drawPathEnd(x, y, end, index) {
    const label = end ? PATH_END_LABELS[end] : "stop";
    return `<g class="path-end"><circle cx="${x}" cy="${y}" r="8"/><text x="${x}" y="${y + 3.5}">!</text>` +
        `<text class="path-end-label" x="${x}" y="${y - 13}">${escapeXml(label)}</text><title>#${index}: ${escapeXml(label)}</title></g>`;
}

// One hop, from a chip box's edge to the next one's. A hop to a neighbouring chip is straight; a hop the long way
// along a row or column, as a wrap takes, follows that wrap's lane round the mesh; anything else curves.
/**
 * @param {TopologyLayout} layout
 * @param {ChipModel} fromChip
 * @param {ChipModel} toChip
 * @param {EthChanDirections | null} via
 * @param {string} className
 * @returns {string}
 */
function drawHopArrow(layout, fromChip, toChip, via, className) {
    if (fromChip === toChip) return "";
    const from = chipBox(layout, fromChip);
    const to = chipBox(layout, toChip);
    const marker = `marker-end="url(#path-arrowhead)"`;
    const rowStep = toChip.row - fromChip.row;
    const columnStep = toChip.column - fromChip.column;
    const sameMesh = fromChip.mesh === toChip.mesh;
    const half = CHIP_SIZE / 2;
    if (sameMesh && Math.abs(rowStep) + Math.abs(columnStep) === 1) {
        const startX = from.centerX + columnStep * half;
        const startY = from.centerY + rowStep * half;
        const endX = to.centerX - columnStep * (half + 2);
        const endY = to.centerY - rowStep * (half + 2);
        return `<path class="${className}" d="M${startX},${startY} L${endX},${endY}" ${marker}/>`;
    }
    const [dx, dy] = (via ? DIRECTION_VECTORS[via] : null) ?? [0, 0];
    const meshLayout = layout.meshLayouts.get(fromChip.mesh);
    if (sameMesh && meshLayout && rowStep === 0 && dx !== 0 && Math.sign(columnStep) !== dx) {
        const points = wrapPoints(meshLayout, "row", fromChip, from, to);
        return `<path class="${className}" d="${roundedPath(dx > 0 ? points : points.reverse(), 10)}" ${marker}/>`;
    }
    if (sameMesh && meshLayout && columnStep === 0 && dy !== 0 && Math.sign(rowStep) !== dy) {
        const points = wrapPoints(meshLayout, "column", fromChip, from, to);
        return `<path class="${className}" d="${roundedPath(dy < 0 ? points : points.reverse(), 10)}" ${marker}/>`;
    }
    const length = Math.hypot(to.centerX - from.centerX, to.centerY - from.centerY) || 1;
    const bend = Math.min(60, length / 4);
    const controlX = (from.centerX + to.centerX) / 2 - ((to.centerY - from.centerY) / length) * bend;
    const controlY = (from.centerY + to.centerY) / 2 + ((to.centerX - from.centerX) / length) * bend;
    const towardEnd = Math.hypot(to.centerX - controlX, to.centerY - controlY) || 1;
    const endX = to.centerX - ((to.centerX - controlX) / towardEnd) * (half + 2);
    const endY = to.centerY - ((to.centerY - controlY) / towardEnd) * (half + 2);
    return `<path class="${className}" d="M${from.centerX},${from.centerY} Q${controlX},${controlY} ${endX},${endY}" ${marker}/>`;
}

/**
 * @param {HTMLElement} banner
 * @param {ShownPacketPath} shown
 * @param {() => void} onClear
 */
function renderPathBanner(banner, shown, onClear) {
    const clearButton = element("button", { type: "button", className: "ghost" }, "Clear");
    clearButton.addEventListener("click", onClear);
    const backButton = shown.onBack ? element("button", { type: "button", className: "ghost" }, "Back to the slot") : null;
    if (backButton && shown.onBack) backButton.addEventListener("click", shown.onBack);
    /** @param {string} className */
    const swatch = (className) => {
        const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        icon.innerHTML = className === "path-start"
            ? `<rect class="path-start" x="4" y="0" width="22" height="12" rx="3"/>`
            : className === "path-delivers" ? `<circle class="path-delivers" cx="15" cy="6" r="5"/>`
                : `<path class="${className}" d="M2,6 L28,6"/>`;
        return icon;
    };
    /** @type {Set<Exclude<PathEnd, "delivered">>} */
    const ends = new Set();
    for (const node of shown.path ?? []) {
        if (node.end && node.end !== "delivered") ends.add(node.end);
    }
    banner.replaceChildren(
        element("div", { className: "path-banner-head" },
            element("span", {}, "Path of ", element("b", {}, shown.label)),
            element("span", { className: "path-banner-buttons" }, backButton, clearButton)),
        element("div", { className: "legend" },
            element("span", {}, swatch("path-start"), "the slot's chip"),
            element("span", {}, swatch("path-hop"), "a hop the route takes"),
            shown.kind === "sender" ? element("span", {}, swatch("path-hop pending"), "not sent yet: across the link to the next receiver") : null,
            element("span", {}, swatch("path-delivers"), "delivers to the chip"),
            ends.size ? element("span", { className: "path-problem-note" }, `! ends without delivering: ${[...ends].map((end) => PATH_END_LABELS[end]).join(", ")}`) : null));
}

/**
 * @param {TopologyLayout} layout
 * @param {ChipModel} chip
 * @param {number | null} plane
 * @param {number} findingCount
 * @returns {string}
 */
function drawChip(layout, chip, plane, findingCount) {
    const box = chipBox(layout, chip);
    const routers = routersOnPlane(chip, plane);
    const loaded = chip.ownerRankNumber !== null;
    const counts = countVerdicts(routers);
    const worst = VERDICT_ORDER.find((verdict) => counts.has(verdict)) ?? null;
    const allRead = routers.every((router) => router.captureStatus === "complete");
    const classes = ["chip", loaded ? `verdict-${worst ?? "none"}` : "not-loaded"];
    if (!allRead) classes.push("partly-read");
    const status = !loaded ? "not loaded" : worst ? `${counts.get(worst)} ${worst.replace("_", " ")}` : "no routers";
    const label = `${chip.path}, row ${chip.row}, column ${chip.column}: ${status}`;
    let badge = "";
    if (findingCount > 0) {
        badge = `<circle class="finding-badge" cx="${box.x + CHIP_SIZE}" cy="${box.y}" r="9"/>` +
            `<text class="finding-count" x="${box.x + CHIP_SIZE}" y="${box.y + 3.5}">${findingCount}</text>`;
    }
    return `<g class="${classes.join(" ")}" data-path="${escapeXml(chip.path)}" tabindex="0" role="button" aria-label="${escapeXml(label)}">` +
        `<rect x="${box.x}" y="${box.y}" width="${CHIP_SIZE}" height="${CHIP_SIZE}" rx="7"/>` +
        `<text class="chip-id" x="${box.centerX}" y="${box.y + 24}">${escapeXml(chip.id)}</text>` +
        `<text class="chip-coord" x="${box.centerX}" y="${box.y + 38}">${chip.row}, ${chip.column}</text>` +
        `<text class="chip-status" x="${box.centerX}" y="${box.y + 54}">${escapeXml(status)}</text>${badge}</g>`;
}

/**
 * @param {ChipModel} chip
 * @param {number | null} plane
 * @returns {RouterModel[]}
 */
function routersOnPlane(chip, plane) {
    return plane === null ? chip.routers : chip.routers.filter((router) => router.plane === plane);
}

/**
 * @param {RouterModel[]} routers
 * @returns {Map<RouterActivity, number>}
 */
function countVerdicts(routers) {
    /** @type {Map<RouterActivity, number>} */
    const counts = new Map();
    for (const router of routers) {
        counts.set(router.verdict, (counts.get(router.verdict) ?? 0) + 1);
    }
    return counts;
}

// Each finding counts once on every chip one of its paths is on, when one of those paths is on `plane`.
/**
 * @param {CaptureModel} model
 * @param {number | null} plane
 * @returns {Map<string, number>}
 */
function countFindingsByChip(model, plane) {
    /** @type {Map<string, number>} */
    const counts = new Map();
    for (const finding of model.findings) {
        /** @type {Set<string>} */
        const chipPaths = new Set();
        for (const path of finding.paths ?? []) {
            const router = model.routersByPath.get(path);
            if (plane !== null && router && router.plane !== plane) continue;
            chipPaths.add(path.split("/").slice(0, 2).join("/"));
        }
        for (const chipPath of chipPaths) counts.set(chipPath, (counts.get(chipPath) ?? 0) + 1);
    }
    return counts;
}

/**
 * @template T
 * @param {T[]} values
 * @returns {T | null}
 */
function mostCommon(values) {
    /** @type {Map<T, number>} */
    const counts = new Map();
    for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
    return [...counts].sort((first, second) => second[1] - first[1])[0]?.[0] ?? null;
}

// ---------- Legend and readout ----------

/**
 * @param {HTMLElement} legend
 * @param {CaptureModel} model
 * @param {ChipLink[]} chipLinks
 * @param {HardwareViewState} viewState
 */
function renderLegend(legend, model, chipLinks, viewState) {
    const routers = viewState.plane === null
        ? [...model.routersByPath.values()]
        : [...model.routersByPath.values()].filter((router) => router.plane === viewState.plane);
    const counts = countVerdicts(routers);
    /** @param {string} className */
    const swatch = (className) => {
        const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        svg.setAttribute("viewBox", "0 0 30 12");
        svg.innerHTML = className.startsWith("chip")
            ? `<g class="${className}"><rect x="8" y="0.5" width="14" height="11" rx="2"/></g>`
            : `<path class="link ${className}" d="M2,6 L28,6"/>`;
        return svg;
    };
    const items = VERDICT_ORDER.filter((verdict) => counts.has(verdict)).map((verdict) =>
        element("span", { title: VERDICT_DESCRIPTIONS[verdict] }, swatch(`chip verdict-${verdict}`),
            `${verdict.replace("_", " ")} (${counts.get(verdict)} routers)`));
    const kinds = new Set(chipLinks.map((link) => link.kind));
    /** @type {[string, string, boolean][]} */
    const linkSpecs = [
        ["cardinal", "Link", kinds.has("cardinal")],
        ["wrap", "Wrap link", kinds.has("wrap")],
        ["express", "Express link", kinds.has("express")],
        ["z", "Z link", kinds.has("z")],
        ["intermesh", "Intermesh link", kinds.has("intermesh")],
        ["cardinal cross-rank", "Crosses MPI ranks", chipLinks.some((link) => link.crossRank)],
        ["cardinal unconfirmed", "Not confirmed from both ends", chipLinks.some((link) => !link.confirmed)],
    ];
    const linkItems = linkSpecs.filter(([, , present]) => present)
        .map(([className, text]) => element("span", {}, swatch(className), text));
    const extras = [];
    if (model.findings.length) extras.push(element("span", {}, element("span", { className: "badge-sample" }, "n"), "Findings on the chip"));
    if ([...model.routersByPath.values()].some((router) => router.captureStatus !== "complete")) {
        extras.push(element("span", {}, swatch("chip partly-read verdict-none"), "Not every router read"));
    }
    if ([...model.chipsByPath.values()].some((chip) => chip.ownerRankNumber === null)) {
        extras.push(element("span", {}, swatch("chip not-loaded"), "Rank not loaded"));
    }
    legend.replaceChildren(...items, ...linkItems, ...extras);
}

/**
 * @param {HTMLElement} readout
 * @param {CaptureModel} model
 * @param {ChipModel} chip
 * @param {number | null} plane
 * @param {boolean} pinned
 */
function renderChipReadout(readout, model, chip, plane, pinned) {
    const title = element("div", { className: "readout-title" },
        element("b", {}, chip.path), ` · row ${chip.row}, column ${chip.column}`,
        pinned ? element("span", { className: "pill" }, "selected") : null);
    if (chip.ownerRankNumber === null) {
        readout.replaceChildren(title, element("p", { className: "hint" },
            `Host rank ${chip.hostRank} owns this chip, and its decoded file isn't loaded, so its routers aren't known.`));
        return;
    }
    const routers = routersOnPlane(chip, plane);
    const counts = countVerdicts(routers);
    /** @type {[string, Node | string][]} */
    const facts = [
        ["Physical chip", String(chip.physicalChipId ?? "unknown")],
        ["ASIC", chip.asicId ?? "unknown"],
        ["Host", `rank ${chip.hostRank} on ${chip.hostName ?? "unknown host"}`],
        ["Verdicts", VERDICT_ORDER.filter((verdict) => counts.has(verdict))
            .map((verdict) => `${counts.get(verdict)} ${verdict.replace("_", " ")}`).join(", ") || "no routers"],
    ];
    const notRunning = routers.filter((router) => router.verdict === "stuck" || router.verdict === "not_looping" || router.verdict === "unknown");
    if (notRunning.length) {
        facts.push(["Not running", notRunning.map((router) => {
            const stopped = (router.activity?.stopped ?? []).map((side) => `erisc${side.erisc} ${side.side}`).join(", ");
            return `${router.name} ${router.verdict.replace("_", " ")}${stopped ? ` (${stopped} stopped)` : ""}`;
        }).join("; ")]);
    }
    const notRead = routers.filter((router) => router.captureStatus !== "complete");
    if (notRead.length) {
        facts.push(["Not fully read", notRead.map((router) => `${router.name} ${router.captureStatus}`).join(", ")]);
    }
    facts.push(["Links", describeChipLinks(model, routers)]);
    readout.replaceChildren(title, element("dl", {}, facts.map(([label, value]) =>
        element("div", {}, element("dt", {}, label), element("dd", {}, value)))));
}

// "N → M0/C28 (planes 0–3, wrap, crosses ranks)", one line per direction and peer chip.
/**
 * @param {CaptureModel} model
 * @param {RouterModel[]} routers
 * @returns {Node | string}
 */
function describeChipLinks(model, routers) {
    /** @type {Map<string, { direction: DirectionCode | null; peerChipPath: string; planes: number[]; wrap: boolean; crossRank: boolean; confirmed: boolean }>} */
    const byDirectionAndPeer = new Map();
    for (const router of routers) {
        const link = model.linkByRouterPath.get(router.path);
        const peerPath = router.link?.peerPath;
        if (!peerPath || !router.link) continue;
        const peerChipPath = peerPath.split("/").slice(0, 2).join("/");
        const key = `${router.direction} ${peerChipPath}`;
        let entry = byDirectionAndPeer.get(key);
        if (!entry) {
            entry = { direction: router.direction, peerChipPath, planes: [], wrap: false, crossRank: false, confirmed: true };
            byDirectionAndPeer.set(key, entry);
        }
        entry.planes.push(router.plane);
        entry.wrap ||= router.link.wrap;
        entry.crossRank ||= router.link.crossRank;
        entry.confirmed &&= link?.check === "both_ends";
    }
    if (byDirectionAndPeer.size === 0) return "none";
    return element("span", { className: "link-lines" }, [...byDirectionAndPeer.values()].map((entry) => {
        const notes = [`plane${entry.planes.length === 1 ? "" : "s"} ${entry.planes.sort((a, b) => a - b).join(", ")}`];
        if (entry.wrap) notes.push("wrap");
        if (entry.crossRank) notes.push("crosses ranks");
        if (!entry.confirmed) notes.push("not confirmed from both ends");
        const directionName = (entry.direction ? DIRECTION_NAMES[entry.direction] : null) ?? entry.direction ?? "?";
        return element("span", {}, `${directionName} → ${entry.peerChipPath} (${notes.join(", ")})`);
    }));
}
