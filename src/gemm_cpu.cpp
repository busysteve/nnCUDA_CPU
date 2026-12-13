#include "gemm_cpu.hpp"

#include "context_impl.hpp"
#include "nn/dtype.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define NNCPU_HAS_AVX2 1
#else
#define NNCPU_HAS_AVX2 0
#endif

namespace nn {
namespace {

#if NNCPU_HAS_AVX2
constexpr int kMR = 6;
constexpr int kNR = 16;
constexpr int kMC = 72;   // multiple of 6
constexpr int kNC = 256;  // multiple of 16
constexpr int kKC = 256;
#else
constexpr int kMR = 4;
constexpr int kNR = 8;
constexpr int kMC = 64;   // multiple of 4
constexpr int kNC = 256;  // multiple of 8
constexpr int kKC = 256;
#endif

struct GemmScratch {
  float* a_pack = nullptr;
  float* b_pack = nullptr;
  float* c_tile = nullptr;

  GemmScratch() {
    a_pack = static_cast<float*>(aligned_alloc_bytes(static_cast<size_t>(kMC) * kKC * sizeof(float)));
    b_pack = static_cast<float*>(aligned_alloc_bytes(static_cast<size_t>(kKC) * kNC * sizeof(float)));
    c_tile = static_cast<float*>(aligned_alloc_bytes(static_cast<size_t>(kMC) * kNC * sizeof(float)));
  }

  ~GemmScratch() {
    aligned_free_bytes(a_pack);
    aligned_free_bytes(b_pack);
    aligned_free_bytes(c_tile);
  }
};

GemmScratch& thread_scratch() {
  thread_local GemmScratch scratch;
  return scratch;
}

inline float load_elem(const float* p, int64_t idx) { return p[idx]; }
inline float load_elem(const uint16_t* p, int64_t idx) { return bf16_to_f32(p[idx]); }

template <typename T>
void pack_a(const T* A, int lda, bool trans_a, int m0, int mc, int k0, int kc, float* dst) {
  for (int i = 0; i < mc; i += kMR) {
    const int mr = std::min(kMR, mc - i);
    float* out = dst + static_cast<size_t>(i) * kc;
    if (!trans_a) {
      if (mr == kMR) {
        const T* r0 = A + static_cast<int64_t>(m0 + i + 0) * lda + k0;
        const T* r1 = A + static_cast<int64_t>(m0 + i + 1) * lda + k0;
        const T* r2 = A + static_cast<int64_t>(m0 + i + 2) * lda + k0;
        const T* r3 = A + static_cast<int64_t>(m0 + i + 3) * lda + k0;
#if NNCPU_HAS_AVX2
        const T* r4 = A + static_cast<int64_t>(m0 + i + 4) * lda + k0;
        const T* r5 = A + static_cast<int64_t>(m0 + i + 5) * lda + k0;
#endif
        for (int p = 0; p < kc; ++p) {
          out[0] = load_elem(r0, p);
          out[1] = load_elem(r1, p);
          out[2] = load_elem(r2, p);
          out[3] = load_elem(r3, p);
#if NNCPU_HAS_AVX2
          out[4] = load_elem(r4, p);
          out[5] = load_elem(r5, p);
#endif
          out += kMR;
        }
      } else {
        for (int p = 0; p < kc; ++p) {
          for (int ii = 0; ii < mr; ++ii) {
            out[ii] = load_elem(A, static_cast<int64_t>(m0 + i + ii) * lda + (k0 + p));
          }
          for (int ii = mr; ii < kMR; ++ii) out[ii] = 0.f;
          out += kMR;
        }
      }
    } else {
      for (int p = 0; p < kc; ++p) {
        const T* row = A + static_cast<int64_t>(k0 + p) * lda + (m0 + i);
        for (int ii = 0; ii < mr; ++ii) out[ii] = load_elem(row, ii);
        for (int ii = mr; ii < kMR; ++ii) out[ii] = 0.f;
        out += kMR;
      }
    }
  }
}

template <typename T>
void pack_b(const T* B, int ldb, bool trans_b, int k0, int kc, int n0, int nc, float* dst) {
  for (int j = 0; j < nc; j += kNR) {
    const int nr = std::min(kNR, nc - j);
    float* out = dst + static_cast<size_t>(j) * kc;
    if (!trans_b) {
      if (nr == kNR) {
        for (int p = 0; p < kc; ++p) {
          const T* row = B + static_cast<int64_t>(k0 + p) * ldb + (n0 + j);
          for (int jj = 0; jj < kNR; ++jj) out[jj] = load_elem(row, jj);
          out += kNR;
        }
      } else {
        for (int p = 0; p < kc; ++p) {
          const T* row = B + static_cast<int64_t>(k0 + p) * ldb + (n0 + j);
          for (int jj = 0; jj < nr; ++jj) out[jj] = load_elem(row, jj);
          for (int jj = nr; jj < kNR; ++jj) out[jj] = 0.f;
          out += kNR;
        }
      }
    } else {
      for (int p = 0; p < kc; ++p) {
        for (int jj = 0; jj < nr; ++jj) {
          out[jj] = load_elem(B, static_cast<int64_t>(n0 + j + jj) * ldb + (k0 + p));
        }
        for (int jj = nr; jj < kNR; ++jj) out[jj] = 0.f;
        out += kNR;
      }
    }
  }
}

#if NNCPU_HAS_AVX2
inline void microkernel(int kc, const float* __restrict__ ap, const float* __restrict__ bp,
                        float* __restrict__ cp, int ldc_tile) {
  __m256 c00 = _mm256_load_ps(cp + 0 * ldc_tile);
  __m256 c01 = _mm256_load_ps(cp + 0 * ldc_tile + 8);
  __m256 c10 = _mm256_load_ps(cp + 1 * ldc_tile);
  __m256 c11 = _mm256_load_ps(cp + 1 * ldc_tile + 8);
  __m256 c20 = _mm256_load_ps(cp + 2 * ldc_tile);
  __m256 c21 = _mm256_load_ps(cp + 2 * ldc_tile + 8);
  __m256 c30 = _mm256_load_ps(cp + 3 * ldc_tile);
  __m256 c31 = _mm256_load_ps(cp + 3 * ldc_tile + 8);
  __m256 c40 = _mm256_load_ps(cp + 4 * ldc_tile);
  __m256 c41 = _mm256_load_ps(cp + 4 * ldc_tile + 8);
  __m256 c50 = _mm256_load_ps(cp + 5 * ldc_tile);
  __m256 c51 = _mm256_load_ps(cp + 5 * ldc_tile + 8);

  int p = 0;
  for (; p + 3 < kc; p += 4) {
    for (int u = 0; u < 4; ++u) {
      const __m256 b0 = _mm256_load_ps(bp);
      const __m256 b1 = _mm256_load_ps(bp + 8);
      __m256 a = _mm256_broadcast_ss(ap + 0);
      c00 = _mm256_fmadd_ps(a, b0, c00);
      c01 = _mm256_fmadd_ps(a, b1, c01);
      a = _mm256_broadcast_ss(ap + 1);
      c10 = _mm256_fmadd_ps(a, b0, c10);
      c11 = _mm256_fmadd_ps(a, b1, c11);
      a = _mm256_broadcast_ss(ap + 2);
      c20 = _mm256_fmadd_ps(a, b0, c20);
      c21 = _mm256_fmadd_ps(a, b1, c21);
      a = _mm256_broadcast_ss(ap + 3);
      c30 = _mm256_fmadd_ps(a, b0, c30);
      c31 = _mm256_fmadd_ps(a, b1, c31);
      a = _mm256_broadcast_ss(ap + 4);
      c40 = _mm256_fmadd_ps(a, b0, c40);
      c41 = _mm256_fmadd_ps(a, b1, c41);
      a = _mm256_broadcast_ss(ap + 5);
      c50 = _mm256_fmadd_ps(a, b0, c50);
      c51 = _mm256_fmadd_ps(a, b1, c51);
      ap += 6;
      bp += 16;
    }
  }
  for (; p < kc; ++p) {
    const __m256 b0 = _mm256_load_ps(bp);
    const __m256 b1 = _mm256_load_ps(bp + 8);
    __m256 a = _mm256_broadcast_ss(ap + 0);
    c00 = _mm256_fmadd_ps(a, b0, c00);
    c01 = _mm256_fmadd_ps(a, b1, c01);
    a = _mm256_broadcast_ss(ap + 1);
    c10 = _mm256_fmadd_ps(a, b0, c10);
    c11 = _mm256_fmadd_ps(a, b1, c11);
    a = _mm256_broadcast_ss(ap + 2);
    c20 = _mm256_fmadd_ps(a, b0, c20);
    c21 = _mm256_fmadd_ps(a, b1, c21);
    a = _mm256_broadcast_ss(ap + 3);
    c30 = _mm256_fmadd_ps(a, b0, c30);
    c31 = _mm256_fmadd_ps(a, b1, c31);
    a = _mm256_broadcast_ss(ap + 4);
    c40 = _mm256_fmadd_ps(a, b0, c40);
    c41 = _mm256_fmadd_ps(a, b1, c41);
    a = _mm256_broadcast_ss(ap + 5);
    c50 = _mm256_fmadd_ps(a, b0, c50);
    c51 = _mm256_fmadd_ps(a, b1, c51);
    ap += 6;
    bp += 16;
  }

  _mm256_store_ps(cp + 0 * ldc_tile, c00);
  _mm256_store_ps(cp + 0 * ldc_tile + 8, c01);
  _mm256_store_ps(cp + 1 * ldc_tile, c10);
  _mm256_store_ps(cp + 1 * ldc_tile + 8, c11);
  _mm256_store_ps(cp + 2 * ldc_tile, c20);
  _mm256_store_ps(cp + 2 * ldc_tile + 8, c21);
  _mm256_store_ps(cp + 3 * ldc_tile, c30);
  _mm256_store_ps(cp + 3 * ldc_tile + 8, c31);
  _mm256_store_ps(cp + 4 * ldc_tile, c40);
  _mm256_store_ps(cp + 4 * ldc_tile + 8, c41);
  _mm256_store_ps(cp + 5 * ldc_tile, c50);
  _mm256_store_ps(cp + 5 * ldc_tile + 8, c51);
}
#else
inline void microkernel(int kc, const float* __restrict__ ap, const float* __restrict__ bp,
                        float* __restrict__ cp, int ldc_tile) {
  float c[kMR][kNR];
  for (int i = 0; i < kMR; ++i) {
    for (int j = 0; j < kNR; ++j) c[i][j] = cp[i * ldc_tile + j];
  }
  for (int p = 0; p < kc; ++p) {
    for (int i = 0; i < kMR; ++i) {
      const float a = ap[i];
      for (int j = 0; j < kNR; ++j) c[i][j] += a * bp[j];
    }
    ap += kMR;
    bp += kNR;
  }
  for (int i = 0; i < kMR; ++i) {
    for (int j = 0; j < kNR; ++j) cp[i * ldc_tile + j] = c[i][j];
  }
}
#endif

inline void store_tile(void* C_void, bool c_bf16, int ldc, int m0, int mc, int n0, int nc,
                       const float* c_tile, int ldc_tile, float alpha, float beta) {
  if (!c_bf16) {
    float* C = static_cast<float*>(C_void);
    if (beta == 0.f) {
      if (alpha == 1.f) {
        for (int i = 0; i < mc; ++i) {
          std::memcpy(C + static_cast<int64_t>(m0 + i) * ldc + n0, c_tile + i * ldc_tile,
                      static_cast<size_t>(nc) * sizeof(float));
        }
      } else {
        for (int i = 0; i < mc; ++i) {
          float* dst = C + static_cast<int64_t>(m0 + i) * ldc + n0;
          const float* src = c_tile + i * ldc_tile;
          for (int j = 0; j < nc; ++j) dst[j] = alpha * src[j];
        }
      }
    } else if (beta == 1.f && alpha == 1.f) {
      for (int i = 0; i < mc; ++i) {
        float* dst = C + static_cast<int64_t>(m0 + i) * ldc + n0;
        const float* src = c_tile + i * ldc_tile;
        for (int j = 0; j < nc; ++j) dst[j] += src[j];
      }
    } else {
      for (int i = 0; i < mc; ++i) {
        float* dst = C + static_cast<int64_t>(m0 + i) * ldc + n0;
        const float* src = c_tile + i * ldc_tile;
        for (int j = 0; j < nc; ++j) dst[j] = beta * dst[j] + alpha * src[j];
      }
    }
    return;
  }

  uint16_t* C = static_cast<uint16_t*>(C_void);
  if (beta == 0.f) {
    for (int i = 0; i < mc; ++i) {
      uint16_t* dst = C + static_cast<int64_t>(m0 + i) * ldc + n0;
      const float* src = c_tile + i * ldc_tile;
      for (int j = 0; j < nc; ++j) dst[j] = f32_to_bf16(alpha * src[j]);
    }
  } else {
    for (int i = 0; i < mc; ++i) {
      uint16_t* dst = C + static_cast<int64_t>(m0 + i) * ldc + n0;
      const float* src = c_tile + i * ldc_tile;
      for (int j = 0; j < nc; ++j) {
        dst[j] = f32_to_bf16(beta * bf16_to_f32(dst[j]) + alpha * src[j]);
      }
    }
  }
}

template <typename InT>
void compute_block(const InT* A, int lda, bool trans_a, const InT* B, int ldb, bool trans_b,
                   void* C, bool c_bf16, int ldc, int m0, int mc, int n0, int nc, int K,
                   float alpha, float beta) {
  GemmScratch& scratch = thread_scratch();
  const int mc_pad = ((mc + kMR - 1) / kMR) * kMR;
  const int nc_pad = ((nc + kNR - 1) / kNR) * kNR;
  std::memset(scratch.c_tile, 0, static_cast<size_t>(mc_pad) * nc_pad * sizeof(float));

  for (int k0 = 0; k0 < K; k0 += kKC) {
    const int kc = std::min(kKC, K - k0);
    pack_a(A, lda, trans_a, m0, mc, k0, kc, scratch.a_pack);
    pack_b(B, ldb, trans_b, k0, kc, n0, nc, scratch.b_pack);
    for (int i = 0; i < mc; i += kMR) {
      const float* ap = scratch.a_pack + static_cast<size_t>(i) * kc;
      for (int j = 0; j < nc; j += kNR) {
        const float* bp = scratch.b_pack + static_cast<size_t>(j) * kc;
        microkernel(kc, ap, bp, scratch.c_tile + static_cast<size_t>(i) * nc_pad + j, nc_pad);
      }
    }
  }

  store_tile(C, c_bf16, ldc, m0, mc, n0, nc, scratch.c_tile, nc_pad, alpha, beta);
}

#if NNCPU_HAS_AVX2
inline float hsum256(__m256 v) {
  const __m128 low = _mm256_castps256_ps128(v);
  const __m128 high = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(low, high);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
}

inline float dot_f32_avx2(const float* a, const float* b, int K) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int k = 0;
  for (; k + 15 < K; k += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), acc1);
  }
  acc0 = _mm256_add_ps(acc0, acc1);
  for (; k + 7 < K; k += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
  }
  float sum = hsum256(acc0);
  for (; k < K; ++k) sum += a[k] * b[k];
  return sum;
}
#endif

// Fast GEMV specialization for M == 1, Float32, trans_a == false, trans_b == true (token decode).
void gemv_nt_f32(Context& ctx, int N, int K, int batches, float alpha, const float* A,
                 int64_t stride_a, const float* B, int ldb, int64_t stride_b, float beta,
                 float* C, int64_t stride_c) {
  const int64_t total = static_cast<int64_t>(batches) * N;
  const int64_t work = total * K;
  const int64_t grain = work >= 32768 ? std::max<int64_t>(1, 4096 / std::max(K, 1)) : total;
  pool_of(ctx).parallel_for(total, grain, [&](int64_t begin, int64_t end) {
    for (int64_t idx = begin; idx < end; ++idx) {
      const int b = static_cast<int>(idx / N);
      const int j = static_cast<int>(idx - static_cast<int64_t>(b) * N);
      const float* a = A + static_cast<int64_t>(b) * stride_a;
      const float* brow = B + static_cast<int64_t>(b) * stride_b + static_cast<int64_t>(j) * ldb;
#if NNCPU_HAS_AVX2
      const float sum = dot_f32_avx2(a, brow, K);
#else
      float sum = 0.f;
      for (int k = 0; k < K; ++k) sum += a[k] * brow[k];
#endif
      float* dst = C + static_cast<int64_t>(b) * stride_c + j;
      if (beta == 0.f) {
        *dst = alpha * sum;
      } else {
        *dst = beta * (*dst) + alpha * sum;
      }
    }
  });
}

template <typename InT>
void gemm_impl(Context& ctx, bool trans_a, bool trans_b, int M, int N, int K, int batches,
               float alpha, const InT* A, int lda, int64_t stride_a, const InT* B, int ldb,
               int64_t stride_b, float beta, void* C_void, bool c_bf16, int ldc, int64_t stride_c) {
  if (M <= 0 || N <= 0 || batches <= 0) return;

  const size_t c_elem_bytes = c_bf16 ? sizeof(uint16_t) : sizeof(float);
  if (K <= 0) {
    for (int b = 0; b < batches; ++b) {
      char* cb = static_cast<char*>(C_void) + static_cast<int64_t>(b) * stride_c * c_elem_bytes;
      for (int i = 0; i < M; ++i) {
        if (!c_bf16) {
          float* row = reinterpret_cast<float*>(cb) + static_cast<int64_t>(i) * ldc;
          if (beta == 0.f) {
            std::memset(row, 0, static_cast<size_t>(N) * sizeof(float));
          } else {
            for (int j = 0; j < N; ++j) row[j] *= beta;
          }
        } else {
          uint16_t* row = reinterpret_cast<uint16_t*>(cb) + static_cast<int64_t>(i) * ldc;
          if (beta == 0.f) {
            std::memset(row, 0, static_cast<size_t>(N) * sizeof(uint16_t));
          } else {
            for (int j = 0; j < N; ++j) row[j] = f32_to_bf16(beta * bf16_to_f32(row[j]));
          }
        }
      }
    }
    return;
  }

  // Choose adaptive tile sizes so small/medium matrices still split across threads.
  const int nthreads = pool_of(ctx).num_threads();
  int mc_step = kMC;
  int nc_step = kNC;
  const int64_t total_flops = static_cast<int64_t>(batches) * M * N * K;

  if (total_flops >= 32768 && nthreads > 1) {
    // Shrink tiles slightly if default tiles yield fewer blocks than threads.
    while (static_cast<int64_t>(batches) * ((M + mc_step - 1) / mc_step) *
               ((N + nc_step - 1) / nc_step) <
           nthreads) {
      if (mc_step > kMR * 2 && M > mc_step / 2) {
        mc_step = std::max(kMR, ((mc_step / 2 + kMR - 1) / kMR) * kMR);
      } else if (nc_step > kNR * 2 && N > nc_step / 2) {
        nc_step = std::max(kNR, ((nc_step / 2 + kNR - 1) / kNR) * kNR);
      } else {
        break;
      }
    }
  }

  const int m_blocks = (M + mc_step - 1) / mc_step;
  const int n_blocks = (N + nc_step - 1) / nc_step;
  const int64_t total_tasks = static_cast<int64_t>(batches) * m_blocks * n_blocks;

  auto run_task = [&](int64_t task) {
    const int64_t mn_blocks = static_cast<int64_t>(m_blocks) * n_blocks;
    const int b = static_cast<int>(task / mn_blocks);
    const int64_t rem = task - static_cast<int64_t>(b) * mn_blocks;
    const int mb = static_cast<int>(rem / n_blocks);
    const int nb = static_cast<int>(rem - static_cast<int64_t>(mb) * n_blocks);

    const int m0 = mb * mc_step;
    const int mc = std::min(mc_step, M - m0);
    const int n0 = nb * nc_step;
    const int nc = std::min(nc_step, N - n0);

    const InT* Ab = A + static_cast<int64_t>(b) * stride_a;
    const InT* Bb = B + static_cast<int64_t>(b) * stride_b;
    void* Cb = static_cast<char*>(C_void) + static_cast<int64_t>(b) * stride_c * c_elem_bytes;
    compute_block(Ab, lda, trans_a, Bb, ldb, trans_b, Cb, c_bf16, ldc, m0, mc, n0, nc, K, alpha,
                  beta);
  };

  if (total_tasks <= 1 || total_flops < 16384) {
    for (int64_t t = 0; t < total_tasks; ++t) run_task(t);
    return;
  }

  pool_of(ctx).parallel_for(total_tasks, 1, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) run_task(t);
  });
}

}  // namespace

void gemm_f32(Context& ctx, bool trans_a, bool trans_b, int M, int N, int K, float alpha,
              const float* A, int lda, const float* B, int ldb, float beta, float* C, int ldc) {
  if (M == 1 && !trans_a && trans_b && K > 0 && N > 0) {
    gemv_nt_f32(ctx, N, K, 1, alpha, A, 0, B, ldb, 0, beta, C, 0);
    return;
  }
  gemm_impl<float>(ctx, trans_a, trans_b, M, N, K, 1, alpha, A, lda, 0, B, ldb, 0, beta, C, false,
                   ldc, 0);
}

void gemm_strided_batched_f32(Context& ctx, bool trans_a, bool trans_b, int M, int N, int K,
                              int batches, float alpha, const float* A, int lda, int64_t stride_a,
                              const float* B, int ldb, int64_t stride_b, float beta, float* C,
                              int ldc, int64_t stride_c) {
  if (M == 1 && !trans_a && trans_b && K > 0 && N > 0 && batches > 0) {
    gemv_nt_f32(ctx, N, K, batches, alpha, A, stride_a, B, ldb, stride_b, beta, C, stride_c);
    return;
  }
  gemm_impl<float>(ctx, trans_a, trans_b, M, N, K, batches, alpha, A, lda, stride_a, B, ldb,
                   stride_b, beta, C, false, ldc, stride_c);
}

void gemm_strided_batched_bf16(Context& ctx, bool trans_a, bool trans_b, int M, int N, int K,
                               int batches, float alpha, const uint16_t* A, int lda,
                               int64_t stride_a, const uint16_t* B, int ldb, int64_t stride_b,
                               float beta, void* C, bool c_bf16, int ldc, int64_t stride_c) {
  gemm_impl<uint16_t>(ctx, trans_a, trans_b, M, N, K, batches, alpha, A, lda, stride_a, B, ldb,
                      stride_b, beta, C, c_bf16, ldc, stride_c);
}

}  // namespace nn
