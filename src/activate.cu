#include "activate.hpp"

#include "check.hpp"
#include "gemm_cpu.hpp"
#include "host/activate_host.hpp"
#include "nn/error.hpp"
#include "nn/place.hpp"
#include "context_impl.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nn {
namespace {

int blocks_for(int64_t n) { return static_cast<int>((n + 255) / 256); }

__device__ uint16_t dev_f32_to_bf16(float value) {
  uint32_t bits = __float_as_uint(value);
  const uint32_t exp = bits & 0x7f800000u;
  if (exp == 0x7f800000u) return static_cast<uint16_t>(bits >> 16);
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

__device__ float dev_bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__global__ void cast_to_bf16_kernel(uint16_t* dst, const float* src, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = dev_f32_to_bf16(src[i]);
}

__global__ void cast_to_f32_kernel(float* dst, const uint16_t* src, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = dev_bf16_to_f32(src[i]);
}

__global__ void add_bias_bf16_kernel(uint16_t* y, const float* bias, int rows, int cols) {
  const int64_t n = static_cast<int64_t>(rows) * cols;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float value = dev_bf16_to_f32(y[i]) + bias[i % cols];
  y[i] = dev_f32_to_bf16(value);
}

__global__ void bias_grad_bf16_kernel(const uint16_t* grad_y, float* grad_bias, int rows, int cols) {
  const int col = static_cast<int>(blockIdx.x);
  if (col >= cols) return;
  float sum = 0.f;
  for (int row = static_cast<int>(threadIdx.x); row < rows; row += static_cast<int>(blockDim.x)) {
    sum += dev_bf16_to_f32(grad_y[static_cast<int64_t>(row) * cols + col]);
  }
  __shared__ float buffer[256];
  buffer[threadIdx.x] = sum;
  __syncthreads();
  for (int offset = static_cast<int>(blockDim.x) / 2; offset > 0; offset >>= 1) {
    if (static_cast<int>(threadIdx.x) < offset) buffer[threadIdx.x] += buffer[threadIdx.x + offset];
    __syncthreads();
  }
  if (threadIdx.x == 0) grad_bias[col] += buffer[0];
}

__global__ void matvec_bf16_f32_kernel(float* __restrict__ y, const float* __restrict__ x,
                                       const uint16_t* __restrict__ w, int N, int K, float alpha,
                                       float beta) {
  const int row =
      static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
  if (row >= N) return;
  const uint16_t* w_row = w + static_cast<int64_t>(row) * K;
  float sum = 0.f;
  int k = static_cast<int>(threadIdx.x);
  if ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int k4 = K >> 2;
    for (int i = k; i < k4; i += 32) {
      const uint2 wb = w4[i];
      const float4 xv = x4[i];
      sum += dev_bf16_to_f32(static_cast<uint16_t>(wb.x & 0xffffu)) * xv.x;
      sum += dev_bf16_to_f32(static_cast<uint16_t>(wb.x >> 16)) * xv.y;
      sum += dev_bf16_to_f32(static_cast<uint16_t>(wb.y & 0xffffu)) * xv.z;
      sum += dev_bf16_to_f32(static_cast<uint16_t>(wb.y >> 16)) * xv.w;
    }
  } else {
    for (; k < K; k += 32) {
      sum += dev_bf16_to_f32(w_row[k]) * x[k];
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  if (threadIdx.x == 0) {
    y[row] = (beta == 0.f) ? (alpha * sum) : (alpha * sum + beta * y[row]);
  }
}

void* bump(Context& ctx, std::vector<ArenaBlock>& blocks, size_t bytes) {
  const size_t align = 256;
  const size_t need = (bytes + align - 1) & ~(align - 1);
  if (need == 0) return nullptr;
  for (ArenaBlock& block : blocks) {
    if (block.used + need <= block.bytes) {
      void* ptr = static_cast<char*>(block.ptr) + block.used;
      block.used += need;
      return ptr;
    }
  }
  // Reclaim any completely unused smaller blocks before allocating a larger one
  // so scratch VRAM does not grow unboundedly across layers of different widths.
  auto& counter = ContextAccess::get(ctx).cuda_allocated_bytes;
  size_t write_idx = 0;
  bool synced = false;
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i].used == 0) {
      if (!synced) {
        ctx.synchronize();
        synced = true;
      }
      cudaFree(blocks[i].ptr);
      size_t cur = counter.load(std::memory_order_relaxed);
      while (cur > 0) {
        const size_t next = cur > blocks[i].bytes ? cur - blocks[i].bytes : 0;
        if (counter.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
      }
    } else {
      blocks[write_idx++] = blocks[i];
    }
  }
  blocks.resize(write_idx);

  size_t cap = 1u << 20;
  if (!blocks.empty() && blocks.back().bytes > cap) {
    cap = std::min(blocks.back().bytes * 2, blocks.back().bytes + (32u << 20));
  }
  if (cap < need) {
    const size_t mb = 1u << 20;
    cap = (need + mb - 1) & ~(mb - 1);
  }
  ArenaBlock block;
  check_cuda(cudaMalloc(&block.ptr, cap), "cudaMalloc");
  counter.fetch_add(cap, std::memory_order_relaxed);
  block.bytes = cap;
  block.used = need;
  void* ptr = block.ptr;
  blocks.push_back(block);
  return ptr;
}

void gemm_bf16(Context& ctx, cublasOperation_t trans_a, cublasOperation_t trans_b, int m, int n, int k,
               const void* A, int lda, int64_t stride_a, const void* B, int ldb, int64_t stride_b,
               void* C, bool c_bf16, int ldc, int64_t stride_c, int batches, float alpha, float beta) {
  if (m <= 0 || n <= 0 || batches <= 0) return;
  cublasHandle_t handle = cublas_of(ctx);
  cublasMath_t previous = CUBLAS_DEFAULT_MATH;
  check_cublas(cublasGetMathMode(handle, &previous), "cublasGetMathMode");
  check_cublas(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
  const cudaDataType_t ctype = c_bf16 ? CUDA_R_16BF : CUDA_R_32F;
  check_cublas(cublasGemmStridedBatchedEx(handle, trans_a, trans_b, m, n, k, &alpha, A, CUDA_R_16BF, lda,
                                          static_cast<long long>(stride_a), B, CUDA_R_16BF, ldb,
                                          static_cast<long long>(stride_b), &beta, C, ctype, ldc,
                                          static_cast<long long>(stride_c), batches, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT),
               "cublasGemmStridedBatchedEx");
  check_cublas(cublasSetMathMode(handle, previous), "cublasSetMathMode");
}

}  // namespace

void arena_reset(Context& ctx) {
  if (active_place() == Place::Cpu) {
    hostkern::arena_reset(ctx);
    return;
  }
  for (ArenaBlock& block : ContextAccess::get(ctx).f32_arena) block.used = 0;
  for (ArenaBlock& block : ContextAccess::get(ctx).bf16_arena) block.used = 0;
}

float* arena_f32(Context& ctx, int64_t n) {
  if (active_place() == Place::Cpu) return hostkern::arena_f32(ctx, n);
  if (n <= 0) return nullptr;
  return static_cast<float*>(bump(ctx, ContextAccess::get(ctx).f32_arena, static_cast<size_t>(n) * sizeof(float)));
}

void zero_f32(Context& ctx, float* dst, int64_t n) {
  if (active_place() == Place::Cpu) {
    hostkern::zero_f32(ctx, dst, n);
    return;
  }
  if (n <= 0 || dst == nullptr) return;
  check_cuda(cudaMemsetAsync(dst, 0, static_cast<size_t>(n) * sizeof(float), stream_of(ctx)),
             "cudaMemsetAsync");
}

uint16_t* arena_bf16(Context& ctx, int64_t n) {
  if (active_place() == Place::Cpu) return hostkern::arena_bf16(ctx, n);
  if (n <= 0) return nullptr;
  return static_cast<uint16_t*>(
      bump(ctx, ContextAccess::get(ctx).bf16_arena, static_cast<size_t>(n) * sizeof(uint16_t)));
}

void cast_f32_to_bf16(Context& ctx, uint16_t* dst, const float* src, int64_t n) {
  if (active_place() == Place::Cpu) {
    hostkern::cast_f32_to_bf16(ctx, dst, src, n);
    return;
  }
  if (n <= 0) return;
  cast_to_bf16_kernel<<<blocks_for(n), 256, 0, stream_of(ctx)>>>(dst, src, n);
  check_cuda(cudaGetLastError(), "cast_f32_to_bf16");
}

void cast_bf16_to_f32(Context& ctx, float* dst, const uint16_t* src, int64_t n) {
  if (active_place() == Place::Cpu) {
    hostkern::cast_bf16_to_f32(ctx, dst, src, n);
    return;
  }
  if (n <= 0) return;
  cast_to_f32_kernel<<<blocks_for(n), 256, 0, stream_of(ctx)>>>(dst, src, n);
  check_cuda(cudaGetLastError(), "cast_bf16_to_f32");
}

void load_f32(Context& ctx, float* dst, const Tensor& src) {
  if (active_place() == Place::Cpu) {
    hostkern::load_f32(ctx, dst, src);
    return;
  }
  if (src.dtype() == DType::Float32) {
    check_cuda(cudaMemcpyAsync(dst, src.data(), static_cast<size_t>(src.numel()) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_of(ctx)),
               "cudaMemcpyAsync");
    return;
  }
  cast_bf16_to_f32(ctx, dst, src.bf16_data(), src.numel());
}

void store_tensor(Context& ctx, Tensor& dst, const float* src) {
  if (active_place() == Place::Cpu) {
    hostkern::store_tensor(ctx, dst, src);
    return;
  }
  if (dst.dtype() == DType::Float32) {
    check_cuda(cudaMemcpyAsync(dst.data(), src, static_cast<size_t>(dst.numel()) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_of(ctx)),
               "cudaMemcpyAsync");
    return;
  }
  cast_f32_to_bf16(ctx, dst.bf16_data(), src, dst.numel());
}

void gemm_nt_bf16(Context& ctx, void* C, bool c_bf16, const uint16_t* A, const uint16_t* B, int M, int N,
                  int K, int batches, int ldc, int lda, int ldb, int64_t stride_c, int64_t stride_a,
                  int64_t stride_b, float alpha, float beta) {
  if (active_place() == Place::Cpu) {
    hostkern::gemm_nt_bf16(ctx, C, c_bf16, A, B, M, N, K, batches, ldc, lda, ldb, stride_c, stride_a, stride_b, alpha, beta);
    return;
  }
  // Row-major C = A B^T. cuBLAS is column-major: C = B^T A with the same leading dimensions.
  gemm_bf16(ctx, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, B, ldb, stride_b, A, lda, stride_a, C, c_bf16, ldc,
            stride_c, batches, alpha, beta);
}

void gemm_nn_bf16(Context& ctx, void* C, bool c_bf16, const uint16_t* A, const uint16_t* B, int M, int N,
                  int K, int batches, int ldc, int lda, int ldb, int64_t stride_c, int64_t stride_a,
                  int64_t stride_b, float alpha, float beta) {
  if (active_place() == Place::Cpu) {
    hostkern::gemm_nn_bf16(ctx, C, c_bf16, A, B, M, N, K, batches, ldc, lda, ldb, stride_c, stride_a, stride_b, alpha, beta);
    return;
  }
  gemm_bf16(ctx, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, B, ldb, stride_b, A, lda, stride_a, C, c_bf16, ldc,
            stride_c, batches, alpha, beta);
}

void gemm_tn_bf16(Context& ctx, void* C, bool c_bf16, const uint16_t* A, const uint16_t* B, int M, int N,
                  int K, int batches, int ldc, int lda, int ldb, int64_t stride_c, int64_t stride_a,
                  int64_t stride_b, float alpha, float beta) {
  if (active_place() == Place::Cpu) {
    hostkern::gemm_tn_bf16(ctx, C, c_bf16, A, B, M, N, K, batches, ldc, lda, ldb, stride_c, stride_a, stride_b, alpha, beta);
    return;
  }
  gemm_bf16(ctx, CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, B, ldb, stride_b, A, lda, stride_a, C, c_bf16, ldc,
            stride_c, batches, alpha, beta);
}

void launch_add_bias_bf16(Context& ctx, uint16_t* y, const float* bias, int rows, int cols) {
  if (active_place() == Place::Cpu) {
    hostkern::launch_add_bias_bf16(ctx, y, bias, rows, cols);
    return;
  }
  const int64_t n = static_cast<int64_t>(rows) * cols;
  if (n <= 0) return;
  add_bias_bf16_kernel<<<blocks_for(n), 256, 0, stream_of(ctx)>>>(y, bias, rows, cols);
  check_cuda(cudaGetLastError(), "add_bias_bf16");
}

void launch_bias_grad_bf16(Context& ctx, const uint16_t* grad_y, float* grad_bias, int rows, int cols) {
  if (active_place() == Place::Cpu) {
    hostkern::launch_bias_grad_bf16(ctx, grad_y, grad_bias, rows, cols);
    return;
  }
  if (cols <= 0) return;
  bias_grad_bf16_kernel<<<cols, 256, 0, stream_of(ctx)>>>(grad_y, grad_bias, rows, cols);
  check_cuda(cudaGetLastError(), "bias_grad_bf16");
}

void matmul_nt(Context& ctx, const Tensor& x, const Tensor& w, Tensor& y, int M, int N, int K,
               int64_t row_offset, float alpha, float beta) {
  if (M < 1 || N < 1 || K < 1) throw Error("matmul_nt shape");
  if (x.dtype() != DType::Float32 || y.dtype() != DType::Float32) throw Error("matmul_nt dtype");
  if (&x.context() != &ctx || &w.context() != &ctx || &y.context() != &ctx) {
    throw Error("matmul_nt context");
  }
  if (x.place() != w.place() || y.place() != w.place()) throw Error("matmul_nt place");
  const int64_t x_need = static_cast<int64_t>(M) * K;
  const int64_t y_need = static_cast<int64_t>(M) * N;
  if (x.numel() < x_need || y.numel() < y_need) throw Error("matmul_nt buffer too small");
  if (w.numel() % K != 0) throw Error("matmul_nt weight shape");
  const int64_t total_rows = w.numel() / K;
  if (row_offset < 0 || row_offset + N > total_rows) throw Error("matmul_nt row_offset out of range");
  const int64_t w_elem_offset = row_offset * static_cast<int64_t>(K);

  bind_device(ctx, w.place());
  if (w.place() == Place::Cpu) {
    if (w.dtype() == DType::BFloat16) {
      arena_reset(ctx);
      uint16_t* x_bf = arena_bf16(ctx, x_need);
      cast_f32_to_bf16(ctx, x_bf, x.data(), x_need);
      gemm_nt_bf16(ctx, y.data(), false, x_bf, w.bf16_data() + w_elem_offset, M, N, K, 1, N, K, K,
                   y_need, x_need, static_cast<int64_t>(N) * K, alpha, beta);
    } else {
      gemm_f32(ctx, false, true, M, N, K, alpha, x.data(), K, w.data() + w_elem_offset, K, beta,
               y.data(), N);
    }
    return;
  }

  if (w.dtype() == DType::BFloat16) {
    if (M == 1) {
      const dim3 block(32, 4);
      const int grid = (N + 3) / 4;
      matvec_bf16_f32_kernel<<<grid, block, 0, stream_of(ctx)>>>(
          y.data(), x.data(), w.bf16_data() + w_elem_offset, N, K, alpha, beta);
      check_cuda(cudaGetLastError(), "matvec_bf16_f32_kernel");
      return;
    }
    arena_reset(ctx);
    uint16_t* x_bf = arena_bf16(ctx, x_need);
    cast_f32_to_bf16(ctx, x_bf, x.data(), x_need);
    gemm_nt_bf16(ctx, y.data(), false, x_bf, w.bf16_data() + w_elem_offset, M, N, K, 1, N, K, K,
                 y_need, x_need, static_cast<int64_t>(N) * K, alpha, beta);
    return;
  }

  check_cublas(cublasGemmEx(cublas_of(ctx), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                            w.data() + w_elem_offset, CUDA_R_32F, K, x.data(), CUDA_R_32F, K, &beta,
                            y.data(), CUDA_R_32F, N, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
               "cublasGemmEx");
}

}  // namespace nn
