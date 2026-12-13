#include "activate_host.hpp"
#include "cpu_alloc.hpp"

#include "context_impl.hpp"
#include "gemm_cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hostkern {
using namespace nn;
namespace {

void* bump(std::vector<ArenaBlock>& blocks, size_t bytes) {
  const size_t align = 64;
  const size_t need = (bytes + align - 1) & ~(align - 1);
  if (need == 0) return nullptr;
  for (ArenaBlock& block : blocks) {
    if (block.used + need <= block.bytes) {
      void* ptr = static_cast<char*>(block.ptr) + block.used;
      block.used += need;
      return ptr;
    }
  }
  size_t cap = 1u << 20;
  if (!blocks.empty() && blocks.back().bytes > cap) cap = blocks.back().bytes * 2;
  if (cap < need) cap = need;
  ArenaBlock block;
  block.ptr = aligned_alloc_bytes(cap);
  block.bytes = cap;
  block.used = need;
  void* ptr = block.ptr;
  blocks.push_back(block);
  return ptr;
}

}  // namespace

void arena_reset(Context& ctx) {
  for (ArenaBlock& block : ContextAccess::get(ctx).cpu_f32_arena) block.used = 0;
  for (ArenaBlock& block : ContextAccess::get(ctx).cpu_bf16_arena) block.used = 0;
}

float* arena_f32(Context& ctx, int64_t n) {
  if (n <= 0) return nullptr;
  return static_cast<float*>(
      bump(ContextAccess::get(ctx).cpu_f32_arena, static_cast<size_t>(n) * sizeof(float)));
}

void zero_f32(Context&, float* dst, int64_t n) {
  if (n <= 0 || dst == nullptr) return;
  std::memset(dst, 0, static_cast<size_t>(n) * sizeof(float));
}

uint16_t* arena_bf16(Context& ctx, int64_t n) {
  if (n <= 0) return nullptr;
  return static_cast<uint16_t*>(
      bump(ContextAccess::get(ctx).cpu_bf16_arena, static_cast<size_t>(n) * sizeof(uint16_t)));
}

void cast_f32_to_bf16(Context& ctx, uint16_t* dst, const float* src, int64_t n) {
  if (n <= 0) return;
  pool_of(ctx).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) dst[i] = f32_to_bf16(src[i]);
  });
}

void cast_bf16_to_f32(Context& ctx, float* dst, const uint16_t* src, int64_t n) {
  if (n <= 0) return;
  pool_of(ctx).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) dst[i] = bf16_to_f32(src[i]);
  });
}

void load_f32(Context& ctx, float* dst, const Tensor& src) {
  if (src.dtype() == DType::Float32) {
    std::memcpy(dst, src.data(), static_cast<size_t>(src.numel()) * sizeof(float));
    return;
  }
  cast_bf16_to_f32(ctx, dst, src.bf16_data(), src.numel());
}

void store_tensor(Context& ctx, Tensor& dst, const float* src) {
  if (dst.dtype() == DType::Float32) {
    std::memcpy(dst.data(), src, static_cast<size_t>(dst.numel()) * sizeof(float));
    return;
  }
  cast_f32_to_bf16(ctx, dst.bf16_data(), src, dst.numel());
}

void gemm_nt_bf16(Context& ctx, void* C, bool c_bf16, const uint16_t* A, const uint16_t* B, int M,
                  int N, int K, int batches, int ldc, int lda, int ldb, int64_t stride_c,
                  int64_t stride_a, int64_t stride_b, float alpha, float beta) {
  gemm_strided_batched_bf16(ctx, false, true, M, N, K, batches, alpha, A, lda, stride_a, B, ldb,
                            stride_b, beta, C, c_bf16, ldc, stride_c);
}

void gemm_nn_bf16(Context& ctx, void* C, bool c_bf16, const uint16_t* A, const uint16_t* B, int M,
                  int N, int K, int batches, int ldc, int lda, int ldb, int64_t stride_c,
                  int64_t stride_a, int64_t stride_b, float alpha, float beta) {
  gemm_strided_batched_bf16(ctx, false, false, M, N, K, batches, alpha, A, lda, stride_a, B, ldb,
                            stride_b, beta, C, c_bf16, ldc, stride_c);
}

void gemm_tn_bf16(Context& ctx, void* C, bool c_bf16, const uint16_t* A, const uint16_t* B, int M,
                  int N, int K, int batches, int ldc, int lda, int ldb, int64_t stride_c,
                  int64_t stride_a, int64_t stride_b, float alpha, float beta) {
  gemm_strided_batched_bf16(ctx, true, false, M, N, K, batches, alpha, A, lda, stride_a, B, ldb,
                            stride_b, beta, C, c_bf16, ldc, stride_c);
}

void launch_add_bias_bf16(Context& ctx, uint16_t* y, const float* bias, int rows, int cols) {
  if (rows <= 0 || cols <= 0) return;
  const int64_t grain = std::max<int64_t>(1, 4096 / cols);
  pool_of(ctx).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      uint16_t* row = y + r * cols;
      for (int c = 0; c < cols; ++c) {
        row[c] = f32_to_bf16(bf16_to_f32(row[c]) + bias[c]);
      }
    }
  });
}

void launch_bias_grad_bf16(Context& ctx, const uint16_t* grad_y, float* grad_bias, int rows,
                           int cols) {
  if (rows <= 0 || cols <= 0) return;
  const int nthreads = pool_of(ctx).num_threads();
  if (nthreads <= 1 || static_cast<int64_t>(rows) * cols < 16384) {
    for (int r = 0; r < rows; ++r) {
      const uint16_t* row = grad_y + static_cast<int64_t>(r) * cols;
      for (int c = 0; c < cols; ++c) grad_bias[c] += bf16_to_f32(row[c]);
    }
    return;
  }
  const int64_t grain = std::max<int64_t>(1, 4096 / cols);
  std::vector<float> partials(static_cast<size_t>(nthreads) * static_cast<size_t>(cols), 0.f);
  pool_of(ctx).parallel_for_tid(rows, grain, [&](int tid, int64_t r0, int64_t r1) {
    float* acc = partials.data() + static_cast<size_t>(tid) * static_cast<size_t>(cols);
    for (int64_t r = r0; r < r1; ++r) {
      const uint16_t* row = grad_y + r * cols;
      for (int c = 0; c < cols; ++c) acc[c] += bf16_to_f32(row[c]);
    }
  });
  for (int t = 0; t < nthreads; ++t) {
    const float* acc = partials.data() + static_cast<size_t>(t) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) grad_bias[c] += acc[c];
  }
}

}  // namespace hostkern
