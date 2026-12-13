///////////////////////////////////////////////////////////////////////
// File:        intsimdmatrixwasm.cpp
// Description: matrix-vector product for 8-bit data with the relaxed SIMD
//              instructions of WebAssembly.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
///////////////////////////////////////////////////////////////////////

#if !defined(__wasm_relaxed_simd__)
#  error Implementation only for WebAssembly with relaxed SIMD (-mrelaxed-simd)
#else

#  include "intsimdmatrix.h"

#  include <wasm_simd128.h>
#  include <cstdint>

namespace tesseract {

// Number of rows of the weight matrix which are computed together.
constexpr int kNumRows = 4;
// Number of 8 bit inputs in a register.
constexpr int kNumInputsPerRegister = 16;
// The weights of a row are padded to a multiple of this number, so that
// neither the weights nor the inputs need code for a remainder.
constexpr int kNumInputsPerGroup = 16;

// Computes the sum of the four 32 bit values in a register.
static inline int32_t HorizontalSum(v128_t sum) {
  sum = wasm_i32x4_add(sum, wasm_i32x4_shuffle(sum, sum, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(sum, 0) + wasm_i32x4_extract_lane(sum, 1);
}

// Computes part of matrix.vector v = Wu for kRows rows of the weight matrix.
//
// The relaxed dot product multiplies 16 pairs of 8 bit values and adds the
// products in pairs. A JavaScript engine can map it to a single instruction
// of the CPU (pmaddubsw on x86, sdot on ARM), but only for a second operand
// in the range 0..127: the result for other values depends on the CPU.
// Inputs and weights are both signed, so the second operand is the absolute
// value of the inputs, and the weights get the signs of the inputs.
//
// The inputs are in the range -127..127 (see NetworkIO), and so are the
// weights of a model which was made by Tesseract. The sum of two products
// is at most 2 * 127 * 127 and fits in 16 bits. A weight of -128, which is
// only possible in a crafted model, counts as -127 if its sign is changed.
template <int kRows>
static inline void PartialMatrixDotVector(const int8_t *wi, const TFloat *scales, const int8_t *u,
                                          int rounded_num_in, TFloat *v) {
  // Each row has rounded_num_in weights and one bias.
  const int stride = rounded_num_in + 1;
  const v128_t zero = wasm_i8x16_const_splat(0);
  v128_t sums[kRows];
  for (int r = 0; r < kRows; ++r) {
    sums[r] = zero;
  }
  for (int offset = 0; offset < rounded_num_in; offset += kNumInputsPerRegister) {
    const v128_t inputs = wasm_v128_load(u + offset);
    // All bits set for a negative input.
    const v128_t negative = wasm_i8x16_lt(inputs, zero);
    const v128_t magnitudes = wasm_i8x16_abs(inputs);
    for (int r = 0; r < kRows; ++r) {
      v128_t weights = wasm_v128_load(wi + r * stride + offset);
      // Negate the weights of the negative inputs: -w = (w ^ -1) - (-1).
      weights = wasm_i8x16_sub_sat(wasm_v128_xor(weights, negative), negative);
      const v128_t products = wasm_i16x8_relaxed_dot_i8x16_i7x16(weights, magnitudes);
      sums[r] = wasm_i32x4_add(sums[r], wasm_i32x4_extadd_pairwise_i16x8(products));
    }
  }
  for (int r = 0; r < kRows; ++r) {
    // Add in the bias and correct for integer values.
    const int32_t bias = wi[r * stride + rounded_num_in] * INT8_MAX;
    v[r] = (HorizontalSum(sums[r]) + bias) * scales[r];
  }
}

// Computes matrix.vector v = Wu.
// u is of size W.dim2() - 1 and the output v is of size W.dim1().
// u is padded to a multiple of kNumInputsPerRegister with zeros (see
// RoundInputs), and the weights of each row are padded to a multiple of
// kNumInputsPerGroup (see IntSimdMatrix::Init).
static void matrixDotVector(int dim1, int dim2, const int8_t *wi, const TFloat *scales,
                            const int8_t *u, TFloat *v) {
  const int num_out = dim1;
  const int num_in = dim2 - 1;
  const int rounded_num_in = IntSimdMatrix::Roundup(num_in, kNumInputsPerGroup);
  const int stride = rounded_num_in + 1;
  int output = 0;
  for (; output + kNumRows <= num_out; output += kNumRows) {
    PartialMatrixDotVector<kNumRows>(wi, scales, u, rounded_num_in, v);
    wi += kNumRows * stride;
    scales += kNumRows;
    v += kNumRows;
  }
  for (; output < num_out; output++) {
    PartialMatrixDotVector<1>(wi, scales, u, rounded_num_in, v);
    wi += stride;
    scales++;
    v++;
  }
}

const IntSimdMatrix IntSimdMatrix::intSimdMatrixWASMRelaxed = {
    matrixDotVector,
    // Number of 32 bit outputs held in each register.
    1,
    // Maximum number of registers that we will use to hold outputs.
    1,
    // Number of 8 bit inputs in the inputs register.
    kNumInputsPerRegister,
    // Number of inputs in each weight group.
    kNumInputsPerGroup
};

} // namespace tesseract.

#endif
