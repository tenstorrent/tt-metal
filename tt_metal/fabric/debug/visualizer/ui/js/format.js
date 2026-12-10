// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// Formatting for numbers, sizes and times, and a helper that builds DOM elements without innerHTML.

/** @param {number} sizeBytes @returns {string} */
export function formatBytes(sizeBytes) {
    if (sizeBytes >= 1e6) return `${(sizeBytes / 1e6).toFixed(1)} MB`;
    if (sizeBytes >= 1e3) return `${(sizeBytes / 1e3).toFixed(1)} KB`;
    return `${sizeBytes} B`;
}

/** @param {unknown} value @returns {string} */
export function formatHex(value) {
    return typeof value === "number" ? `0x${value.toString(16)}` : String(value);
}

/**
 * @param {number} count
 * @param {string} singular
 * @param {string} [plural]
 * @returns {string}
 */
export function formatCount(count, singular, plural = `${singular}s`) {
    return `${count.toLocaleString("en-US")} ${count === 1 ? singular : plural}`;
}

// Capture ids and run ids start with a UTC time written as 20261113T230100Z.
/** @param {string | null | undefined} text @returns {Date | null} */
export function parseCompactUtcTime(text) {
    const match = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z/.exec(text ?? "");
    if (!match) return null;
    const [, year, month, day, hour, minute, second] = match.map(Number);
    return new Date(Date.UTC(year, month - 1, day, hour, minute, second));
}

/** @param {Date | null | undefined} date @returns {string} */
export function formatUtcTime(date) {
    if (!date || Number.isNaN(date.getTime())) return "unknown time";
    return `${date.toISOString().slice(0, 19).replace("T", " ")} UTC`;
}

/** @param {number} milliseconds @returns {string} */
export function formatDuration(milliseconds) {
    if (milliseconds < 1000) return `${Math.round(milliseconds)} ms`;
    const seconds = milliseconds / 1000;
    if (seconds < 120) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} s`;
    return `${Math.round(seconds / 60)} min`;
}

// Escapes text for SVG or HTML markup built as a string.
/** @param {unknown} text @returns {string} */
export function escapeXml(text) {
    /** @type {Record<string, string>} */
    const escapes = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
    return String(text).replace(/[&<>"']/g, (character) => escapes[character] ?? character);
}

/**
 * @typedef {Node | string | null | undefined | false} ElementChild
 * @typedef {ElementChild | ElementChild[]} ElementChildInput
 */

/**
 * element("div", { className: "fact" }, "text", childElement): properties are assigned to the element, except
 * `dataset` and `style`, which are merged into it. Strings become text nodes, so file contents are never parsed as HTML.
 *
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tagName
 * @param {Record<string, unknown>} [properties]
 * @param {...ElementChildInput} children
 * @returns {HTMLElementTagNameMap[K]}
 */
export function element(tagName, properties = {}, ...children) {
    const created = document.createElement(tagName);
    for (const [name, value] of Object.entries(properties)) {
        if (name === "dataset" && value && typeof value === "object") {
            Object.assign(created.dataset, value);
        } else if (name === "style" && value && typeof value === "object") {
            Object.assign(created.style, value);
        } else {
            /** @type {Record<string, unknown>} */ (/** @type {unknown} */ (created))[name] = value;
        }
    }
    /** @type {(Node | string)[]} */
    const flatChildren = [];
    for (const child of children) {
        if (Array.isArray(child)) {
            for (const item of child) {
                if (item !== null && item !== undefined && item !== false) flatChildren.push(item);
            }
        } else if (child !== null && child !== undefined && child !== false) {
            flatChildren.push(child);
        }
    }
    created.append(...flatChildren);
    return created;
}
