#include "nn/layers/linear.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "gemm_cpu.hpp"
#include "kernels.hpp"
#include "nn/error.hpp"
#include "nn/init.hpp"

#include <cstdint>

namespace nn {
namespace {

int gemm_rows(const std::vector<int>& shape) {
  if (shape.size() == 2) return shape[0];
  if (shape.size() != 3) throw Error("Linear input shape");
  return static_cast<int>(static_cast<int64_t>(shape[0]) * shape[1]);
}

}  // namespace









const Tensor& Linear::forward_host(const Tensor& input) {
  const std::vector<int>& shape = input.shape();
  if ((shape.size() != 2 && shape.size() != 3) || shape.back() != in_features_) {
    throw Error("Linear input shape");
  }
  const int rows = gemm_rows(shape);
  std::vector<int> out_shape = shape;
  out_shape.back() = out_features_;
  ensure_activation(output_, *ctx_, out_shape);
  ensure_activation(cache_x_, *ctx_, shape);
  cache_x_->copy_from(input);

  if (output_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    const uint16_t* weight_bf = stage_bf16(*ctx_, weight_);
    const int64_t stride_c = static_cast<int64_t>(rows) * out_features_;
    const int64_t stride_a = static_cast<int64_t>(rows) * in_features_;
    const int64_t stride_b = static_cast<int64_t>(out_features_) * in_features_;
    gemm_nt_bf16(*ctx_, output_->bf16_data(), true, cache_x_->bf16_data(), weight_bf, rows,
                 out_features_, in_features_, 1, out_features_, in_features_, in_features_,
                 stride_c, stride_a, stride_b, 1.f, 0.f);
    if (bias_) launch_add_bias_bf16(*ctx_, output_->bf16_data(), bias_->data(), rows, out_features_);
    return *output_;
  }

  // Row-major y = x W^T: x is (rows, in), W is (out, in), y is (rows, out).
  gemm_f32(*ctx_, false, true, rows, out_features_, in_features_, 1.f, cache_x_->data(),
           in_features_, weight_.data(), in_features_, 0.f, output_->data(), out_features_);
  if (bias_) launch_add_bias(*ctx_, output_->data(), bias_->data(), rows, out_features_);
  return *output_;
}

const Tensor& Linear::backward_host(const Tensor& grad_output) {
  if (!cache_x_ || grad_output.shape().size() != cache_x_->shape().size() ||
      grad_output.shape().back() != out_features_) {
    throw Error("Linear backward shape");
  }
  const std::vector<int>& in_shape = cache_x_->shape();
  for (size_t axis = 0; axis + 1 < in_shape.size(); ++axis) {
    if (grad_output.shape()[axis] != in_shape[axis]) throw Error("Linear backward shape");
  }
  if (in_shape.size() != 2 && in_shape.size() != 3) throw Error("Linear backward shape");
  const int rows = gemm_rows(in_shape);
  ensure_activation(grad_input_, *ctx_, in_shape);

  if (grad_input_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    const uint16_t* grad_bf = stage_bf16(*ctx_, grad_output);
    const uint16_t* weight_bf = stage_bf16(*ctx_, weight_);
    const int64_t stride_g = static_cast<int64_t>(rows) * out_features_;
    const int64_t stride_x = static_cast<int64_t>(rows) * in_features_;
    const int64_t stride_w = static_cast<int64_t>(out_features_) * in_features_;
    gemm_nn_bf16(*ctx_, grad_input_->bf16_data(), true, grad_bf, weight_bf, rows, in_features_,
                 out_features_, 1, in_features_, out_features_, in_features_, stride_x, stride_g,
                 stride_w, 1.f, 0.f);
    gemm_tn_bf16(*ctx_, grad_weight_.data(), false, grad_bf, cache_x_->bf16_data(), out_features_,
                 in_features_, rows, 1, in_features_, out_features_, in_features_, stride_w,
                 stride_g, stride_x, 1.f, 1.f);
    if (grad_bias_) {
      launch_bias_grad_bf16(*ctx_, grad_bf, grad_bias_->data(), rows, out_features_);
    }
    return *grad_input_;
  }

  // dX = dY * W
  gemm_f32(*ctx_, false, false, rows, in_features_, out_features_, 1.f, grad_output.data(),
           out_features_, weight_.data(), in_features_, 0.f, grad_input_->data(), in_features_);
  // dW += dY^T * X
  gemm_f32(*ctx_, true, false, out_features_, in_features_, rows, 1.f, grad_output.data(),
           out_features_, cache_x_->data(), in_features_, 1.f, grad_weight_.data(), in_features_);
  if (grad_bias_) {
    launch_bias_grad(*ctx_, grad_output.data(), grad_bias_->data(), rows, out_features_);
  }
  return *grad_input_;
}

}  // namespace nn
