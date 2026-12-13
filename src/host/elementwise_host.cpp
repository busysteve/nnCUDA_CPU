#include "kernels.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "nn/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace nn {
namespace {

inline float gelu_forward(float x) {
  constexpr float kInvSqrt2 = 0.7071067811865476f;
  return 0.5f * x * (1.f + std::erff(x * kInvSqrt2));
}

inline float gelu_grad(float x) {
  constexpr float kInvSqrt2 = 0.7071067811865476f;
  constexpr float kInvSqrt2Pi = 0.3989422804014327f;
  const float cdf = 0.5f * (1.f + std::erff(x * kInvSqrt2));
  const float pdf = kInvSqrt2Pi * std::expf(-0.5f * x * x);
  return cdf + x * pdf;
}

inline float sigmoid_stable(float x) {
  if (x >= 0.f) {
    const float z = std::expf(-x);
    return 1.f / (1.f + z);
  }
  const float z = std::expf(x);
  return z / (1.f + z);
}

inline float silu(float x) { return x * sigmoid_stable(x); }

inline float silu_grad(float x) {
  const float s = sigmoid_stable(x);
  return s * (1.f + x * (1.f - s));
}

}  // namespace

void launch_add_bias(Context& ctx, float* y, const float* bias, int rows, int cols) {
  if (rows <= 0 || cols <= 0) return;
  const int64_t grain = std::max<int64_t>(1, 4096 / cols);
  pool_of(ctx).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      float* row = y + r * cols;
      for (int c = 0; c < cols; ++c) row[c] += bias[c];
    }
  });
}

void launch_bias_grad(Context& ctx, const float* grad_y, float* grad_bias, int rows, int cols) {
  if (rows <= 0 || cols <= 0) return;
  const int nthreads = pool_of(ctx).num_threads();
  if (nthreads <= 1 || static_cast<int64_t>(rows) * cols < 16384) {
    for (int r = 0; r < rows; ++r) {
      const float* row = grad_y + static_cast<int64_t>(r) * cols;
      for (int c = 0; c < cols; ++c) grad_bias[c] += row[c];
    }
    return;
  }
  const int64_t grain = std::max<int64_t>(1, 4096 / cols);
  std::vector<float> partials(static_cast<size_t>(nthreads) * static_cast<size_t>(cols), 0.f);
  pool_of(ctx).parallel_for_tid(rows, grain, [&](int tid, int64_t r0, int64_t r1) {
    float* acc = partials.data() + static_cast<size_t>(tid) * static_cast<size_t>(cols);
    for (int64_t r = r0; r < r1; ++r) {
      const float* row = grad_y + r * cols;
      for (int c = 0; c < cols; ++c) acc[c] += row[c];
    }
  });
  for (int t = 0; t < nthreads; ++t) {
    const float* acc = partials.data() + static_cast<size_t>(t) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) grad_bias[c] += acc[c];
  }
}

void launch_add2(Context& ctx, float* dst, const float* a, const float* b, int64_t n) {
  if (n <= 0) return;
  pool_of(ctx).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) dst[i] = a[i] + b[i];
  });
}

void launch_mul(Context& ctx, float* y, const float* a, const float* b, int64_t n) {
  if (n <= 0) return;
  pool_of(ctx).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) y[i] = a[i] * b[i];
  });
}

void launch_gelu(Context& ctx, float* y, const float* x, int64_t n) {
  if (n <= 0) return;
  pool_of(ctx).parallel_for(n, 2048, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) y[i] = gelu_forward(x[i]);
  });
}

void launch_gelu_backward(Context& ctx, float* grad_x, const float* x, const float* grad_y,
                          int64_t n) {
  if (n <= 0) return;
  pool_of(ctx).parallel_for(n, 2048, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) grad_x[i] = grad_y[i] * gelu_grad(x[i]);
  });
}

void launch_swiglu(Context& ctx, float* y, const float* x, int rows, int64_t inner) {
  if (rows <= 0 || inner <= 0) return;
  const int64_t grain = std::max<int64_t>(1, 2048 / inner);
  pool_of(ctx).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
    for (int64_t row = r0; row < r1; ++row) {
      const float* gate = x + row * (inner * 2);
      const float* value = gate + inner;
      float* out = y + row * inner;
      for (int64_t col = 0; col < inner; ++col) out[col] = silu(gate[col]) * value[col];
    }
  });
}

void launch_swiglu_backward(Context& ctx, float* grad_x, const float* x, const float* grad_y,
                            int rows, int64_t inner) {
  if (rows <= 0 || inner <= 0) return;
  const int64_t grain = std::max<int64_t>(1, 2048 / inner);
  pool_of(ctx).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
    for (int64_t row = r0; row < r1; ++row) {
      const float* gate = x + row * (inner * 2);
      const float* value = gate + inner;
      const float* dy = grad_y + row * inner;
      float* dgate = grad_x + row * (inner * 2);
      float* dvalue = dgate + inner;
      for (int64_t col = 0; col < inner; ++col) {
        const float g = gate[col];
        dgate[col] = dy[col] * value[col] * silu_grad(g);
        dvalue[col] = dy[col] * silu(g);
      }
    }
  });
}

void launch_tanh(Context& ctx, float* y, const float* x, int64_t n) {
  if (n <= 0) return;
  pool_of(ctx).parallel_for(n, 2048, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) y[i] = std::tanhf(x[i]);
  });
}

void launch_tanh_backward(Context& ctx, float* grad_x, const float* y, const float* grad_y,
                          int64_t n) {
  if (n <= 0) return;
  pool_of(ctx).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const float h = y[i];
      grad_x[i] = grad_y[i] * (1.f - h * h);
    }
  });
}

void launch_gather_time(Context& ctx, float* dst, const float* src, int batch, int time,
                        int features, int index) {
  if (batch <= 0 || features <= 0) return;
  const int64_t grain = std::max<int64_t>(1, 4096 / features);
  pool_of(ctx).parallel_for(batch, grain, [&](int64_t b0, int64_t b1) {
    for (int64_t b = b0; b < b1; ++b) {
      std::memcpy(dst + b * features, src + (b * time + index) * features,
                  static_cast<size_t>(features) * sizeof(float));
    }
  });
}

void launch_scatter_time(Context& ctx, float* dst, const float* src, int batch, int time,
                         int features, int index) {
  if (batch <= 0 || features <= 0) return;
  const int64_t grain = std::max<int64_t>(1, 4096 / features);
  pool_of(ctx).parallel_for(batch, grain, [&](int64_t b0, int64_t b1) {
    for (int64_t b = b0; b < b1; ++b) {
      std::memcpy(dst + (b * time + index) * features, src + b * features,
                  static_cast<size_t>(features) * sizeof(float));
    }
  });
}

}  // namespace nn
