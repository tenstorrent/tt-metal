// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES at stride 2: the runtime arguments of a holder's gather hart (conv2d_lanes_s2_gather.cpp). They
// are counts and coordinates of a few bits each and come a few to a word. This file is the one definition of the words
// for the host's factory (conv2d_codegen_lanes_s2.cpp), which packs them, and for the kernel, which takes them apart.

#pragma once

#include <cstdint>

namespace lanes_s2_gather {

// The sources a holder's positions lie in, at most: two to a word of coordinates.
constexpr uint32_t kMostSources = 4;

// `shape`: the core's tile-rows of the output, the sources its positions lie in, and the column of its first
// position.
struct Shape {
    uint32_t rows, sources, ow;
};
constexpr uint32_t kRowsMask = 0xFF;
constexpr uint32_t kSourcesShift = 8, kSourcesMask = 0xF;
constexpr uint32_t kColumnShift = 16, kColumnMask = 0xFFFF;
constexpr bool fits(const Shape& shape) {
    return shape.rows <= kRowsMask && shape.sources >= 1 && shape.sources <= kMostSources &&
           shape.sources <= kSourcesMask && shape.ow <= kColumnMask;
}
constexpr uint32_t pack(const Shape& shape) {
    return shape.rows | (shape.sources << kSourcesShift) | (shape.ow << kColumnShift);
}
constexpr Shape shape_of(uint32_t word) {
    return Shape{word & kRowsMask, (word >> kSourcesShift) & kSourcesMask, (word >> kColumnShift) & kColumnMask};
}

// `place`: the core's positions, and the stick of the first of them, counted from the first stick of the shard of
// its first source.
struct Place {
    uint32_t positions, stick;
};
constexpr uint32_t kPositionsMask = 0xFFFF;
constexpr uint32_t kStickShift = 16, kStickMask = 0xFFFF;
constexpr bool fits(const Place& place) { return place.positions <= kPositionsMask && place.stick <= kStickMask; }
constexpr uint32_t pack(const Place& place) { return place.positions | (place.stick << kStickShift); }
constexpr Place place_of(uint32_t word) { return Place{word & kPositionsMask, (word >> kStickShift) & kStickMask}; }

// `sources01`, `sources23`: the NoC coordinates of two sources each, in the order of their shards (a word's second
// source in its upper half; a source the core does not have is left zero).
struct Source {
    uint32_t x, y;
};
constexpr uint32_t kCoordinateMask = 0xFF;
constexpr uint32_t kYShift = 8, kSecondShift = 16;
constexpr bool fits(const Source& source) { return source.x <= kCoordinateMask && source.y <= kCoordinateMask; }
constexpr uint32_t pack(const Source& first, const Source& second) {
    return first.x | (first.y << kYShift) | ((second.x | (second.y << kYShift)) << kSecondShift);
}
// Source t of the core (t in the order of the shards): `word` is the word of the pair it is in.
constexpr Source source_of(uint32_t word, uint32_t t) {
    const uint32_t half = word >> (t % 2 * kSecondShift);
    return Source{half & kCoordinateMask, (half >> kYShift) & kCoordinateMask};
}

static_assert(
    shape_of(pack(Shape{13, 3, 27})).rows == 13 && shape_of(pack(Shape{13, 3, 27})).sources == 3 &&
        shape_of(pack(Shape{13, 3, 27})).ow == 27 && place_of(pack(Place{416, 1566})).positions == 416 &&
        place_of(pack(Place{416, 1566})).stick == 1566 && source_of(pack(Source{9, 3}, Source{2, 4}), 0).x == 9 &&
        source_of(pack(Source{9, 3}, Source{2, 4}), 0).y == 3 &&
        source_of(pack(Source{9, 3}, Source{2, 4}), 3).x == 2 && source_of(pack(Source{9, 3}, Source{2, 4}), 3).y == 4,
    "a word gives back what was packed into it");

}  // namespace lanes_s2_gather
