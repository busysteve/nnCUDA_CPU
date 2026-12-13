#pragma once

#include "nn/context.hpp"

#include <cstdint>

namespace nn {

// Row-major Float32 GEMM: C = alpha * op(A) * op(B) + beta * C.
// op(A) is (M, K), op(B) is (K, N), C is (M, N).
void gemm_f32(Context& ctx, bool trans_a, bool trans_b, int M, int N, int K, float alpha,
              const float* A, int lda, const float* B, int ldb, float beta, float* C, int ldc);

// Row-major strided batched Float32 GEMM.
void gemm_strided_batched_f32(Context& ctx, bool trans_a, bool trans_b, int M, int N, int K,
                              int batches, float alpha, const float* A, int lda, int64_t stride_a,
                              const float* B, int ldb, int64_t stride_b, float beta, float* C,
                              int ldc, int64_t stride_c);

// Row-major strided batched BFloat16-input GEMM with Float32 accumulation.
// C is BFloat16 when c_bf16 is true, otherwise Float32.
void gemm_strided_batched_bf16(Context& ctx, bool trans_a, bool trans_b, int M, int N, int K,
                               int batches, float alpha, const uint16_t* A, int lda,
                               int64_t stride_a, const uint16_t* B, int ldb, int64_t stride_b,
                               float beta, void* C, bool c_bf16, int ldc, int64_t stride_c);

}  // namespace nn
