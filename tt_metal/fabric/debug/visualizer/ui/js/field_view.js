// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// One display for every field a router, channel or edge has, whatever its kind (flag, number, name, l1, stream_reg),
// as the capture model describes it. DecodedRegion and ReadValue variants are handled exhaustively against
// decoded_types.d.ts. A field is null when the builder didn't allocate what it describes.

import { element, formatHex } from "./format.js";

/**
 * @typedef {import("./decoded_types.js").FieldCategory} FieldCategory
 * @typedef {import("./model_types.js").DecodedRegion} DecodedRegion
 * @typedef {import("./model_types.js").FieldModel} FieldModel
 * @typedef {import("./model_types.js").FieldsByErisc} FieldsByErisc
 * @typedef {import("./model_types.js").L1RegionModel} L1RegionModel
 * @typedef {import("./model_types.js").ReadValue} ReadValue
 * @typedef {import("./model_types.js").StreamCount} StreamCount
 * @typedef {import("./model_types.js").StreamRegRegionModel} StreamRegRegionModel
 */

// In display order: Object.keys gives FIELD_CATEGORY_ORDER, and Record<FieldCategory, string> makes tsc enforce
// exhaustiveness whenever C++ adds or renames a FieldCategory.
/** @type {Record<FieldCategory, string>} */
const FIELD_CATEGORY_NAMES = {
    lifecycle: "Lifecycle",
    kernel_params: "Kernel parameters",
    flow_control: "Flow control",
    control_info: "Control info",
    diagnostics: "Diagnostics",
};

/** @type {FieldCategory[]} */
export const FIELD_CATEGORY_ORDER = /** @type {FieldCategory[]} */ (Object.keys(FIELD_CATEGORY_NAMES));

/** @type {Record<FieldCategory | "not_allocated", string>} */
const CATEGORY_NAMES = {
    ...FIELD_CATEGORY_NAMES,
    not_allocated: "Not allocated",
};

// A table of `fieldsByErisc` ({ erisc0: { name: field }, ... }, as the capture model gives them): one row per field
// name, one column per ERISC.
/**
 * @param {FieldsByErisc | null | undefined} fieldsByErisc
 * @param {string[] | null} [fieldNames]
 * @returns {HTMLTableElement}
 */
export function renderFieldTable(fieldsByErisc, fieldNames = null) {
    const eriscs = Object.keys(fieldsByErisc ?? {});
    const names = fieldNames ?? [...new Set(eriscs.flatMap((erisc) => Object.keys(fieldsByErisc?.[erisc] ?? {})))];
    return element("table", { className: "field-table" },
        eriscs.length > 1 ? element("thead", {}, element("tr", {}, element("th", { scope: "col" }, "Field"),
            eriscs.map((erisc) => element("th", { scope: "col" }, erisc)))) : null,
        element("tbody", {}, names.map((name) => element("tr", {},
            element("th", { scope: "row" }, breakAfterUnderscores(name)),
            eriscs.map((erisc) => {
                const fields = fieldsByErisc?.[erisc] ?? {};
                return element("td", {}, name in fields ? renderFieldValue(fields[name]) : element("span", { className: "faint" }, "—"));
            })))));
}

// A field name that may wrap only after an underscore: "producer_credit_" then "return_noc", never mid-word.
/** @param {string} name @returns {(Node | string)[]} */
function breakAfterUnderscores(name) {
    return name.split(/(?<=_)/).flatMap((part, index) => (index ? [document.createElement("wbr"), part] : [part]));
}

// The router's fields, one collapsed section per category in FIELD_CATEGORY_ORDER, each a renderFieldTable.
/**
 * @param {FieldsByErisc | null | undefined} fieldsByErisc
 * @returns {HTMLDetailsElement[]}
 */
export function renderFieldsByCategory(fieldsByErisc) {
    /** @type {Map<string, Set<string>>} */
    const namesByCategory = new Map();
    for (const fields of Object.values(fieldsByErisc ?? {})) {
        for (const [name, field] of Object.entries(fields ?? {})) {
            // A null field has no category: the builder didn't allocate what it describes.
            const category = field === null ? "not_allocated" : field.category ?? "other";
            let bucket = namesByCategory.get(category);
            if (!bucket) {
                bucket = new Set();
                namesByCategory.set(category, bucket);
            }
            bucket.add(name);
        }
    }
    /** @type {string[]} */
    const orderedCategories = [...FIELD_CATEGORY_ORDER, "not_allocated"];
    const categories = [
        ...orderedCategories,
        ...[...namesByCategory.keys()].filter((name) => !orderedCategories.includes(name)),
    ].filter((category) => namesByCategory.has(category));
    return categories.map((category) => {
        const names = [.../** @type {Set<string>} */ (namesByCategory.get(category))];
        const label = category in CATEGORY_NAMES
            ? CATEGORY_NAMES[/** @type {keyof typeof CATEGORY_NAMES} */ (category)]
            : category;
        return element("details", { className: "field-group" },
            element("summary", {}, label, element("span", { className: "faint" }, ` · ${names.length}`)),
            renderFieldTable(fieldsByErisc, names));
    });
}

// What one field holds, as a node.
/**
 * @param {FieldModel | null | undefined} field
 * @returns {HTMLSpanElement}
 */
export function renderFieldValue(field) {
    if (field === null || field === undefined) {
        return element("span", { className: "faint", title: "The builder didn't allocate it" }, "not allocated");
    }
    switch (field.kind) {
        case "flag":
            return element("span", {}, field.value ? "yes" : "no");
        case "number":
        case "name":
            return element("span", {}, String(field.value));
        case "stream_reg":
            return element("span", {}, renderDecodedRegion(field.region.decoded), describeWhere(field));
        case "l1":
            return element(
                "span",
                { className: "l1-value" },
                renderDecodedRegion(field.region.decoded),
                describeRegionAnalysis(field.region),
                describeWhere(field),
            );
        default: {
            /** @type {never} */
            const exhaustive = field;
            return element("span", {}, renderPlainValue(exhaustive));
        }
    }
}

// What decode concluded about a region's value (its `analysis`, such as a handshake's complete), as "name value" pairs.
/**
 * @param {L1RegionModel} region
 * @returns {HTMLSpanElement | null}
 */
function describeRegionAnalysis(region) {
    const entries = Object.entries(region.analysis ?? {});
    if (!entries.length) return null;
    /** @type {(Node | string)[]} */
    const children = [];
    for (const [name, value] of entries) {
        children.push(` · ${name.replaceAll("_", " ")} `);
        children.push(value === true ? "yes" : value === false ? "no" : renderPlainValue(value));
    }
    return element("span", { className: "region-analysis" }, ...children);
}

// Where a region field is: its stream or address, and whether it's inactive.
/**
 * @param {Extract<FieldModel, { kind: "l1" | "stream_reg" }>} field
 * @returns {HTMLSpanElement | null}
 */
function describeWhere(field) {
    const parts = [];
    if (field.kind === "stream_reg") {
        parts.push(`stream ${field.region.def.stream_id}`);
    } else {
        parts.push(`at ${formatHex(field.region.def.address)}`);
    }
    const decoded = field.region.decoded;
    if (
        !field.region.def.active ||
        decoded?.kind === "decoded_inactive_l1" ||
        decoded?.kind === "decoded_inactive_reg"
    ) {
        parts.push("inactive");
    }
    return parts.length ? element("span", { className: "faint where" }, ` · ${parts.join(" · ")}`) : null;
}

/**
 * Renders any DecodedRegion variant exhaustively.
 * @param {DecodedRegion | null | undefined} decoded
 * @returns {Node | string}
 */
export function renderDecodedRegion(decoded) {
    if (!decoded) return "not read";
    switch (decoded.kind) {
        case "decoded_active":
            if (decoded.full !== null) return renderReadValue(decoded.full.value);
            if (decoded.rounds !== null) return `${decoded.rounds.length} rounds`;
            return "not read";
        case "decoded_inactive_l1":
            return `${decoded.bytes.size_bytes} bytes, ${decoded.bytes.nonzero_bytes} not zero`;
        case "decoded_inactive_reg":
            return `raw ${decoded.raw}`;
        case "decoded_unread":
            return `unread (${decoded.reason.replaceAll("_", " ")})`;
        default: {
            /** @type {never} */
            const exhaustive = decoded;
            return renderPlainValue(exhaustive);
        }
    }
}

/**
 * Renders any ReadValue variant exhaustively.
 * @param {ReadValue} value
 * @returns {Node | string}
 */
function renderReadValue(value) {
    switch (value.kind) {
        case "l1_elements":
            return value.elements.length === 1
                ? renderPlainValue(value.elements[0])
                : renderPlainValue(value.elements);
        case "byte_counts":
            return `${value.size_bytes} bytes, ${value.nonzero_bytes} not zero`;
        case "stream_count":
            return formatStreamCount(value);
        case "erisc_sync":
            return `phase ${value.phase ?? "none"}, step ${value.step ?? "none"}`;
        case "stream_value":
            return renderPlainValue(value.value);
        default: {
            /** @type {never} */
            const exhaustive = value;
            return renderPlainValue(exhaustive);
        }
    }
}

/**
 * @param {StreamCount} count
 * @returns {string}
 */
function formatStreamCount(count) {
    const parts = [`${count.count}${count.depth !== null ? ` of ${count.depth}` : ""}`];
    const detail = count.detail;
    if (typeof detail !== "string") {
        switch (detail.kind) {
            case "sender_free_slots_detail":
                if (detail.unsent !== null) parts.push(`unsent ${detail.unsent}`);
                break;
            case "downstream_free_slots_detail":
                if (detail.uncredited !== null) parts.push(`uncredited ${detail.uncredited}`);
                break;
            case "receiver_pkts_sent_detail":
                if (detail.credit_mode !== null) parts.push(`credit mode ${detail.credit_mode}`);
                break;
            default: {
                /** @type {never} */
                const exhaustive = detail;
                void exhaustive;
            }
        }
    }
    if (count.signed_count !== null) parts.push(`signed ${count.signed_count}`);
    return parts.join(" · ");
}

// A value from the decoded file: a NoC coordinate as (x, y), a struct as a nested list, a short list inline; an
// enumerator is its name already. A value whose key names an address shows in hex. Variant `kind` tags are omitted.
/**
 * @param {unknown} value
 * @param {string} [key]
 * @returns {Node | string}
 */
export function renderPlainValue(value, key = "") {
    if (value === null || value === undefined) return element("span", { className: "faint" }, "null");
    if (typeof value === "number" && /address|addr$/.test(key)) return formatHex(value);
    if (typeof value !== "object") return String(value);
    if (Array.isArray(value)) {
        if (value.every((item) => item === null || typeof item !== "object") && value.length <= 16) return `[${value.join(", ")}]`;
        return element("details", { className: "nested" }, element("summary", {}, `${value.length} elements`),
            element("ol", { start: 0 }, value.map((item) => element("li", {}, renderPlainValue(item)))));
    }
    const entries = Object.entries(value).filter(([name]) => name !== "kind");
    if (entries.length === 2 && "x" in value && "y" in value) {
        const xy = /** @type {{ x: unknown, y: unknown }} */ (value);
        return `(${xy.x}, ${xy.y})`;
    }
    return element("dl", { className: "nested-struct" }, entries.map(([name, item]) =>
        element("div", {}, element("dt", {}, name), element("dd", {}, renderPlainValue(item, name)))));
}
