// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "complex.hpp"

namespace ttnn::operations::complex {

ComplexTensor::ComplexTensor(const std::tuple<const Tensor&, const Tensor&>& real_imag) :
    m_real_imag{std::get<0>(real_imag), std::get<1>(real_imag)} {}

const Tensor& ComplexTensor::operator[](uint32_t index) const { return m_real_imag[index]; }

const Tensor& ComplexTensor::real() const { return m_real_imag[0]; }

const Tensor& ComplexTensor::imag() const { return m_real_imag[1]; }

void ComplexTensor::deallocate() {
    m_real_imag[0].deallocate();
    m_real_imag[1].deallocate();
}

template <>
const Tensor& get<0>(const ComplexTensor& complex) {
    return complex.real();
}

template <>
const Tensor& get<1>(const ComplexTensor& complex) {
    return complex.imag();
}

ComplexTensor complex_tensor(const Tensor& real, const Tensor& imag) {
    TT_FATAL(
        real.logical_shape() == imag.logical_shape(),
        "complex_tensor requires identical real/imag shapes, got {} and {}",
        real.logical_shape(),
        imag.logical_shape());
    return ComplexTensor({real, imag});
}

}  // namespace ttnn::operations::complex
