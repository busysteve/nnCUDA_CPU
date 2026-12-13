#pragma once

#include "nn/context.hpp"
#include "nn/tensor.hpp"

#include <cstdint>

namespace hostkern {

void arena_reset(nn::Context& ctx);
float* arena_f32(nn::Context& ctx, int64_t n);
uint16_t* arena_bf16(nn::Context& ctx, int64_t n);
void zero_f32(nn::Context& ctx, float* dst, int64_t n);
void cast_f32_to_bf16(nn::Context& ctx, uint16_t* dst, const float* src, int64_t n);
void cast_bf16_to_f32(nn::Context& ctx, float* dst, const uint16_t* src, int64_t n);
void load_f32(nn::Context& ctx, float* dst, const nn::Tensor& src);
void store_tensor(nn::Context& ctx, nn::Tensor& dst, const float* src);
void gemm_nt_bf16(nn::Context& ctx, void* C, bool c_bf16, const uint16_t* A, const uint16_t* B, int M,
                  int N, int K, int batches, int ldc, int lda, int ldb, int64_t stride_c,
                  int64_t stride_a, int64_t stride_b, float alpha, float beta);
void gemm_nn_bf16(nn::Context& ctx, void* C, bool c_bf16, const uint16_t* A, const uint16_t* B, int M,
                  int N, int K, int batches, int ldc, int lda, int ldb, int64_t stride_c,
                  int64_t stride_a, int64_t stride_b, float alpha, float beta);
void gemm_tn_bf16(nn::Context& ctx, void* C, bool c_bf16, const uint16_t* A, const uint16_t* B, int M,
                  int N, int K, int batches, int ldc, int lda, int ldb, int64_t stride_c,
                  int64_t stride_a, int64_t stride_b, float alpha, float beta);
void launch_add_bias_bf16(nn::Context& ctx, uint16_t* y, const float* bias, int rows, int cols);
void launch_bias_grad_bf16(nn::Context& ctx, const uint16_t* grad_y, float* grad_bias, int rows,
                           int cols);

}  // namespace hostkern
