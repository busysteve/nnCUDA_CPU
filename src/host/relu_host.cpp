#include "nn/layers/relu.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "nn/error.hpp"

namespace nn {










const Tensor& ReLU::forward_host(const Tensor& input) {
  const std::vector<int>& shape = input.shape();
  if (shape.size() != 2 && shape.size() != 3 && shape.size() != 4) throw Error("ReLU rank");
  ensure_activation(cache_x_, *ctx_, shape);
  ensure_activation(output_, *ctx_, shape);
  const int64_t n = input.numel();
  if (output_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* x = stage_f32(*ctx_, input);
    float* y = arena_f32(*ctx_, n);
    pool_of(*ctx_).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) y[i] = x[i] > 0.f ? x[i] : 0.f;
    });
    keep_f32(*ctx_, *cache_x_, x);
    keep_f32(*ctx_, *output_, y);
    return *output_;
  }
  cache_x_->copy_from(input);
  const float* x = cache_x_->data();
  float* y = output_->data();
  pool_of(*ctx_).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) y[i] = x[i] > 0.f ? x[i] : 0.f;
  });
  return *output_;
}

const Tensor& ReLU::backward_host(const Tensor& grad_output) {
  if (!cache_x_ || !output_ || grad_output.shape() != output_->shape()) {
    throw Error("ReLU backward shape");
  }
  ensure_activation(grad_input_, *ctx_, grad_output.shape());
  const int64_t n = grad_output.numel();
  if (grad_input_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* x = stage_f32(*ctx_, *cache_x_);
    float* dy = stage_f32(*ctx_, grad_output);
    float* dx = arena_f32(*ctx_, n);
    pool_of(*ctx_).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) dx[i] = x[i] > 0.f ? dy[i] : 0.f;
    });
    keep_f32(*ctx_, *grad_input_, dx);
    return *grad_input_;
  }
  const float* x = cache_x_->data();
  const float* dy = grad_output.data();
  float* dx = grad_input_->data();
  pool_of(*ctx_).parallel_for(n, 8192, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) dx[i] = x[i] > 0.f ? dy[i] : 0.f;
  });
  return *grad_input_;
}

}  // namespace nn
