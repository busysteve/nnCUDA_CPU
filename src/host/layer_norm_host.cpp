#include "nn/layers/layer_norm.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "nn/error.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace nn {
namespace {

void layer_norm_forward_cpu(Context& ctx, float* y, float* mean_out, float* inv_std_out,
                            const float* x, const float* gamma, const float* beta, int rows,
                            int cols, float eps) {
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(cols, 1));
  pool_of(ctx).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
    for (int64_t row = r0; row < r1; ++row) {
      const float* row_x = x + row * cols;
      float* row_y = y + row * cols;
      float sum = 0.f;
      for (int c = 0; c < cols; ++c) sum += row_x[c];
      const float mean = sum / static_cast<float>(cols);

      float var_sum = 0.f;
      for (int c = 0; c < cols; ++c) {
        const float diff = row_x[c] - mean;
        var_sum += diff * diff;
      }
      const float inv_std = 1.f / std::sqrt(var_sum / static_cast<float>(cols) + eps);
      mean_out[row] = mean;
      inv_std_out[row] = inv_std;
      for (int c = 0; c < cols; ++c) {
        const float xhat = (row_x[c] - mean) * inv_std;
        row_y[c] = xhat * gamma[c] + beta[c];
      }
    }
  });
}

void layer_norm_backward_cpu(Context& ctx, float* dx, const float* dy, const float* x,
                             const float* mean, const float* inv_std, const float* gamma,
                             float* grad_gamma, float* grad_beta, int rows, int cols) {
  const int nthreads = pool_of(ctx).num_threads();
  const int64_t total = static_cast<int64_t>(rows) * cols;
  if (nthreads <= 1 || total < 16384) {
    for (int row = 0; row < rows; ++row) {
      const int64_t base = static_cast<int64_t>(row) * cols;
      const float m = mean[row];
      const float inv = inv_std[row];
      float sum_dhat = 0.f;
      float sum_dhat_xhat = 0.f;
      for (int c = 0; c < cols; ++c) {
        const float xhat = (x[base + c] - m) * inv;
        const float dy_v = dy[base + c];
        const float dhat = dy_v * gamma[c];
        sum_dhat += dhat;
        sum_dhat_xhat += dhat * xhat;
        grad_gamma[c] += dy_v * xhat;
        grad_beta[c] += dy_v;
      }
      const float mean_dhat = sum_dhat / static_cast<float>(cols);
      const float mean_dhat_xhat = sum_dhat_xhat / static_cast<float>(cols);
      for (int c = 0; c < cols; ++c) {
        const float xhat = (x[base + c] - m) * inv;
        const float dhat = dy[base + c] * gamma[c];
        dx[base + c] = inv * (dhat - mean_dhat - xhat * mean_dhat_xhat);
      }
    }
    return;
  }

  std::vector<float> partial_g(static_cast<size_t>(nthreads) * static_cast<size_t>(cols), 0.f);
  std::vector<float> partial_b(static_cast<size_t>(nthreads) * static_cast<size_t>(cols), 0.f);
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(cols, 1));
  pool_of(ctx).parallel_for_tid(rows, grain, [&](int tid, int64_t r0, int64_t r1) {
    float* pg = partial_g.data() + static_cast<size_t>(tid) * static_cast<size_t>(cols);
    float* pb = partial_b.data() + static_cast<size_t>(tid) * static_cast<size_t>(cols);
    for (int64_t row = r0; row < r1; ++row) {
      const int64_t base = row * cols;
      const float m = mean[row];
      const float inv = inv_std[row];
      float sum_dhat = 0.f;
      float sum_dhat_xhat = 0.f;
      for (int c = 0; c < cols; ++c) {
        const float xhat = (x[base + c] - m) * inv;
        const float dy_v = dy[base + c];
        const float dhat = dy_v * gamma[c];
        sum_dhat += dhat;
        sum_dhat_xhat += dhat * xhat;
        pg[c] += dy_v * xhat;
        pb[c] += dy_v;
      }
      const float mean_dhat = sum_dhat / static_cast<float>(cols);
      const float mean_dhat_xhat = sum_dhat_xhat / static_cast<float>(cols);
      for (int c = 0; c < cols; ++c) {
        const float xhat = (x[base + c] - m) * inv;
        const float dhat = dy[base + c] * gamma[c];
        dx[base + c] = inv * (dhat - mean_dhat - xhat * mean_dhat_xhat);
      }
    }
  });
  for (int t = 0; t < nthreads; ++t) {
    const float* pg = partial_g.data() + static_cast<size_t>(t) * static_cast<size_t>(cols);
    const float* pb = partial_b.data() + static_cast<size_t>(t) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) {
      grad_gamma[c] += pg[c];
      grad_beta[c] += pb[c];
    }
  }
}

int normalized_rows(const Tensor& input, int normalized_shape) {
  const std::vector<int>& shape = input.shape();
  if ((shape.size() != 2 && shape.size() != 3) || shape.back() != normalized_shape) {
    throw Error("LayerNorm input shape");
  }
  return static_cast<int>(input.numel() / normalized_shape);
}

Context& require_layer_norm(Context& ctx, int normalized_shape, float eps) {
  if (normalized_shape < 1) throw Error("LayerNorm size");
  if (!(eps > 0.f) || !std::isfinite(eps)) throw Error("LayerNorm eps");
  return ctx;
}

}  // namespace







const Tensor& LayerNorm::forward_host(const Tensor& input) {
  const int rows = normalized_rows(input, normalized_shape_);
  const std::vector<int>& shape = input.shape();
  ensure_activation(cache_x_, *ctx_, shape);
  ensure_activation(output_, *ctx_, shape);
  ensure_tensor(mean_, *ctx_, std::vector<int>{rows});
  ensure_tensor(inv_std_, *ctx_, std::vector<int>{rows});
  if (output_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* x = stage_f32(*ctx_, input);
    float* y = arena_f32(*ctx_, output_->numel());
    layer_norm_forward_cpu(*ctx_, y, mean_->data(), inv_std_->data(), x, weight_.data(),
                           bias_.data(), rows, normalized_shape_, eps_);
    keep_f32(*ctx_, *cache_x_, x);
    keep_f32(*ctx_, *output_, y);
    return *output_;
  }
  cache_x_->copy_from(input);
  layer_norm_forward_cpu(*ctx_, output_->data(), mean_->data(), inv_std_->data(), cache_x_->data(),
                         weight_.data(), bias_.data(), rows, normalized_shape_, eps_);
  return *output_;
}

const Tensor& LayerNorm::backward_host(const Tensor& grad_output) {
  if (!cache_x_ || !mean_ || !inv_std_ || grad_output.shape() != cache_x_->shape()) {
    throw Error("LayerNorm backward shape");
  }
  const int rows = static_cast<int>(mean_->numel());
  ensure_activation(grad_input_, *ctx_, cache_x_->shape());
  if (grad_input_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* x = stage_f32(*ctx_, *cache_x_);
    float* dy = stage_f32(*ctx_, grad_output);
    float* dx = arena_f32(*ctx_, cache_x_->numel());
    layer_norm_backward_cpu(*ctx_, dx, dy, x, mean_->data(), inv_std_->data(), weight_.data(),
                            grad_weight_.data(), grad_bias_.data(), rows, normalized_shape_);
    keep_f32(*ctx_, *grad_input_, dx);
    return *grad_input_;
  }
  layer_norm_backward_cpu(*ctx_, grad_input_->data(), grad_output.data(), cache_x_->data(),
                          mean_->data(), inv_std_->data(), weight_.data(), grad_weight_.data(),
                          grad_bias_.data(), rows, normalized_shape_);
  return *grad_input_;
}

}  // namespace nn
