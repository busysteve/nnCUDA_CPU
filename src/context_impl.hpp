#pragma once

#include "cpu_alloc.hpp"
#include "cudnn_api.hpp"
#include "nn/context.hpp"
#include "thread_pool.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <vector>

namespace nn {

struct ArenaBlock {
  void* ptr = nullptr;
  size_t bytes = 0;
  size_t used = 0;
};

struct Context::Impl {
  cudaStream_t stream = nullptr;
  cudnnHandle_t cudnn = nullptr;
  cublasHandle_t cublas = nullptr;
  DType activation = DType::BFloat16;
  std::vector<ArenaBlock> f32_arena;
  std::vector<ArenaBlock> bf16_arena;
  std::vector<ArenaBlock> cpu_f32_arena;
  std::vector<ArenaBlock> cpu_bf16_arena;
  std::atomic<size_t> cuda_allocated_bytes{0};
  size_t cuda_memory_limit = 0;
  size_t cuda_memory_reserve = 0;
  bool auto_split = true;
  int cuda_layers_override = -1;
  bool training_budget = false;
};

struct ContextAccess {
  static Context::Impl& get(Context& ctx) { return *ctx.impl_; }
  static const Context::Impl& get(const Context& ctx) { return *ctx.impl_; }
};

inline cudaStream_t stream_of(Context& ctx) { return ContextAccess::get(ctx).stream; }
inline cudnnHandle_t cudnn_of(Context& ctx) { return ContextAccess::get(ctx).cudnn; }
inline cublasHandle_t cublas_of(Context& ctx) { return ContextAccess::get(ctx).cublas; }

inline ThreadPool& pool_of(Context&) { return ThreadPool::global(); }
inline ThreadPool& pool_of(const Context&) { return ThreadPool::global(); }

}  // namespace nn
