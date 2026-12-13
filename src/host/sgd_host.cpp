#include "kernels.hpp"

#include "context_impl.hpp"

namespace nn {

void launch_sgd(Context& ctx, float* param, float* velocity, const float* grad, int64_t n,
                float learning_rate, float momentum) {
  if (n <= 0) return;
  pool_of(ctx).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const float updated = momentum * velocity[i] + grad[i];
      velocity[i] = updated;
      param[i] = param[i] - learning_rate * updated;
    }
  });
}

}  // namespace nn
