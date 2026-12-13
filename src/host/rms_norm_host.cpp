#include "nn/layers/rms_norm.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "nn/error.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace nn {
namespace {

void rms_norm_forward_cpu(Context& ctx, float* y, float* inv_rms_out, const float* x,
                          const float* weight, int rows, int cols, float eps) {
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(cols, 1));
  pool_of(ctx).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
    for (int64_t row = r0; row < r1; ++row) {
      const float* row_x = x + row * cols;
      float* row_y = y + row * cols;
      float sq = 0.f;
      for (int c = 0; c < cols; ++c) sq += row_x[c] * row_x[c];
      const float inv_rms = 1.f / std::sqrt(sq / static_cast<float>(cols) + eps);
      inv_rms_out[row] = inv_rms;
      for (int c = 0; c < cols; ++c) row_y[c] = row_x[c] * inv_rms * weight[c];
    }
  });
}

void rms_norm_backward_cpu(Context& ctx, float* dx, const float* dy, const float* x,
                           const float* inv_rms, const float* weight, float* grad_weight, int rows,
                           int cols) {
  const int nthreads = pool_of(ctx).num_threads();
  const int64_t total = static_cast<int64_t>(rows) * cols;
  if (nthreads <= 1 || total < 16384) {
    for (int row = 0; row < rows; ++row) {
      const int64_t base = static_cast<int64_t>(row) * cols;
      const float inv = inv_rms[row];
      float sum_dhat_xhat = 0.f;
      for (int c = 0; c < cols; ++c) {
        const float xhat = x[base + c] * inv;
        const float dy_v = dy[base + c];
        sum_dhat_xhat += dy_v * weight[c] * xhat;
        grad_weight[c] += dy_v * xhat;
      }
      const float mean_dhat_xhat = sum_dhat_xhat / static_cast<float>(cols);
      for (int c = 0; c < cols; ++c) {
        const float xhat = x[base + c] * inv;
        const float dhat = dy[base + c] * weight[c];
        dx[base + c] = inv * (dhat - xhat * mean_dhat_xhat);
      }
    }
    return;
  }

  std::vector<float> partial_w(static_cast<size_t>(nthreads) * static_cast<size_t>(cols), 0.f);
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(cols, 1));
  pool_of(ctx).parallel_for_tid(rows, grain, [&](int tid, int64_t r0, int64_t r1) {
    float* pw = partial_w.data() + static_cast<size_t>(tid) * static_cast<size_t>(cols);
    for (int64_t row = r0; row < r1; ++row) {
      const int64_t base = row * cols;
      const float inv = inv_rms[row];
      float sum_dhat_xhat = 0.f;
      for (int c = 0; c < cols; ++c) {
        const float xhat = x[base + c] * inv;
        const float dy_v = dy[base + c];
        sum_dhat_xhat += dy_v * weight[c] * xhat;
        pw[c] += dy_v * xhat;
      }
      const float mean_dhat_xhat = sum_dhat_xhat / static_cast<float>(cols);
      for (int c = 0; c < cols; ++c) {
        const float xhat = x[base + c] * inv;
        const float dhat = dy[base + c] * weight[c];
        dx[base + c] = inv * (dhat - xhat * mean_dhat_xhat);
      }
    }
  });
  for (int t = 0; t < nthreads; ++t) {
    const float* pw = partial_w.data() + static_cast<size_t>(t) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) grad_weight[c] += pw[c];
  }
}

int normalized_rows(const Tensor& input, int normalized_shape) {
  const std::vector<int>& shape = input.shape();
  if (shape.size() < 2 || shape.back() != normalized_shape) {
    throw Error("RMSNorm input shape");
  }
  return static_cast<int>(input.numel() / normalized_shape);
}

Context& require_rms_norm(Context& ctx, int normalized_shape, float eps) {
  if (normalized_shape < 1) throw Error("RMSNorm size");
  if (!(eps > 0.f) || !std::isfinite(eps)) throw Error("RMSNorm eps");
  return ctx;
}

}  // namespace







const Tensor& RMSNorm::forward_host(const Tensor& input) {
  const int rows = normalized_rows(input, normalized_shape_);
  const std::vector<int>& shape = input.shape();
  ensure_activation(cache_x_, *ctx_, shape);
  ensure_activation(output_, *ctx_, shape);
  ensure_tensor(inv_rms_, *ctx_, std::vector<int>{rows});
  if (output_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* x = stage_f32(*ctx_, input);
    float* y = arena_f32(*ctx_, output_->numel());
    rms_norm_forward_cpu(*ctx_, y, inv_rms_->data(), x, weight_.data(), rows, normalized_shape_,
                         eps_);
    keep_f32(*ctx_, *cache_x_, x);
    keep_f32(*ctx_, *output_, y);
    return *output_;
  }
  cache_x_->copy_from(input);
  rms_norm_forward_cpu(*ctx_, output_->data(), inv_rms_->data(), cache_x_->data(), weight_.data(),
                       rows, normalized_shape_, eps_);
  return *output_;
}

const Tensor& RMSNorm::backward_host(const Tensor& grad_output) {
  if (!cache_x_ || !inv_rms_ || grad_output.shape() != cache_x_->shape()) {
    throw Error("RMSNorm backward shape");
  }
  const int rows = static_cast<int>(inv_rms_->numel());
  ensure_activation(grad_input_, *ctx_, cache_x_->shape());
  if (grad_input_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* x = stage_f32(*ctx_, *cache_x_);
    float* dy = stage_f32(*ctx_, grad_output);
    float* dx = arena_f32(*ctx_, cache_x_->numel());
    rms_norm_backward_cpu(*ctx_, dx, dy, x, inv_rms_->data(), weight_.data(), grad_weight_.data(),
                          rows, normalized_shape_);
    keep_f32(*ctx_, *grad_input_, dx);
    return *grad_input_;
  }
  rms_norm_backward_cpu(*ctx_, grad_input_->data(), grad_output.data(), cache_x_->data(),
                        inv_rms_->data(), weight_.data(), grad_weight_.data(), rows,
                        normalized_shape_);
  return *grad_input_;
}

}  // namespace nn
