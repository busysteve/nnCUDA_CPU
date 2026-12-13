#include "kernels.hpp"

#include "context_impl.hpp"

#include <cmath>
#include <vector>

namespace nn {

void launch_adamw(Context& ctx, float* param, float* m, float* v, const float* grad, int64_t n,
                  float lr, float beta1, float beta2, float eps, float weight_decay, float bc1,
                  float bc2) {
  if (n <= 0) return;
  const float one_minus_b1 = 1.f - beta1;
  const float one_minus_b2 = 1.f - beta2;
  const float inv_bc1 = 1.f / bc1;
  const float inv_bc2 = 1.f / bc2;
  pool_of(ctx).parallel_for(n, 4096, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const float g = grad[i];
      const float m_new = beta1 * m[i] + one_minus_b1 * g;
      const float v_new = beta2 * v[i] + one_minus_b2 * g * g;
      m[i] = m_new;
      v[i] = v_new;
      const float m_hat = m_new * inv_bc1;
      const float v_hat = v_new * inv_bc2;
      const float update = m_hat / (std::sqrtf(v_hat) + eps) + weight_decay * param[i];
      param[i] = param[i] - lr * update;
    }
  });
}

double launch_sum_squares(Context& ctx, const float* x, int64_t n) {
  if (n <= 0) return 0.0;
  const int nthreads = pool_of(ctx).num_threads();
  std::vector<double> partials(static_cast<size_t>(nthreads), 0.0);
  pool_of(ctx).parallel_for_tid(n, 8192, [&](int tid, int64_t begin, int64_t end) {
    double sum = 0.0;
    for (int64_t i = begin; i < end; ++i) {
      const double value = static_cast<double>(x[i]);
      sum += value * value;
    }
    partials[static_cast<size_t>(tid)] += sum;
  });
  double total = 0.0;
  for (double p : partials) total += p;
  return total;
}

void launch_scale(Context& ctx, float* x, int64_t n, float scale) {
  if (n <= 0) return;
  pool_of(ctx).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) x[i] *= scale;
  });
}

}  // namespace nn
