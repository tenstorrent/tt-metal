// The verify pass (tt/spec): consecutive positions of one user as rows of the 16-row program (u.hpp). What differs from it is
// here and in the kernels s_*: a row of a block also attends to the rows of the same slot before it in the same pass.
#pragma once
#include "u.hpp"
namespace d16 {
// K cores: the tokens of rows 0 to own row (1280 B each: 640 bf16), behind the 16-row program's K map. S_KTOK counts them all
constexpr uint32_t KTOKS = KEND + 0x800;
static_assert(KTOKS + U * KTOKEN <= EVB);
}  // namespace d16
