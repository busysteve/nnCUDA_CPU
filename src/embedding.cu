#include "nn/layers/embedding.hpp"

#include "activate.hpp"
#include "check.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "nn/error.hpp"
#include "nn/init.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nn {
namespace {

std::vector<int> embedding_weight_shape(int num_embeddings, int embedding_dim) {
  if (num_embeddings < 1 || embedding_dim < 1) throw Error("Embedding size");
  return {num_embeddings, embedding_dim};
}

__global__ void embedding_gather_kernel(float* out, const float* weight, const int64_t* indices,
                                        int64_t rows, int dim) {
  const int64_t n = rows * static_cast<int64_t>(dim);
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t row = i / dim;
  const int col = static_cast<int>(i - row * dim);
  const int64_t id = indices[row];
  out[i] = weight[id * static_cast<int64_t>(dim) + col];
}

__global__ void embedding_scatter_kernel(float* grad_weight, const float* grad_output,
                                         const int64_t* indices, int64_t rows, int dim) {
  const int64_t n = rows * static_cast<int64_t>(dim);
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t row = i / dim;
  const int col = static_cast<int>(i - row * dim);
  const int64_t id = indices[row];
  // One batch can name the same row twice; those rows must add, not overwrite.
  atomicAdd(grad_weight + id * static_cast<int64_t>(dim) + col, grad_output[i]);
}

int blocks_for(int64_t n) {
  const int64_t blocks = (n + 255) / 256;
  if (blocks > 0x7fffffffLL) return 0x7fffffff;
  return static_cast<int>(blocks);
}

std::vector<int64_t> indices_to_host(const IndexTensor& indices) {
  indices.context().synchronize();
  std::vector<int64_t> host(static_cast<size_t>(indices.numel()));
  check_cuda(cudaMemcpy(host.data(), indices.data(), host.size() * sizeof(int64_t),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy");
  return host;
}

}  // namespace

Embedding::Embedding(Context& ctx, int num_embeddings, int embedding_dim, std::mt19937& rng)
    : ctx_(&ctx),
      num_embeddings_(num_embeddings),
      embedding_dim_(embedding_dim),
      weight_(ctx, embedding_weight_shape(num_embeddings, embedding_dim)),
      grad_weight_(Tensor::lazy_zero(ctx, {num_embeddings, embedding_dim})) {
  normal_(weight_, 0.f, 0.02f, rng);
}

std::vector<NamedParam> Embedding::parameters() const {
  return {NamedParam{"weight", const_cast<Tensor*>(&weight_), const_cast<Tensor*>(&grad_weight_)}};
}

void Embedding::zero_grad() { grad_weight_.zero(); }

const Tensor& Embedding::forward(const Tensor&) {
  bind_device(*ctx_, place_);
  throw Error("Embedding requires indices");
}

const Tensor& Embedding::forward_indices(const IndexTensor& indices) {
  bind_device(*ctx_, place_);
  if (&indices.context() != ctx_) throw Error("Embedding context");
  const std::vector<int64_t> host = indices_to_host(indices);
  for (int64_t id : host) {
    if (id < 0 || id >= static_cast<int64_t>(num_embeddings_)) throw Error("index out of range");
  }
  std::vector<int> out_shape = indices.shape();
  out_shape.push_back(embedding_dim_);
  ensure_activation(output_, *ctx_, out_shape);

  if (place_ == Place::Cpu) {
    host_cache_indices_ = host;
    const int64_t rows = static_cast<int64_t>(host_cache_indices_.size());
    const float* w = weight_.data();
    const int dim = embedding_dim_;
    const int64_t grain = std::max<int64_t>(1, 4096 / std::max(dim, 1));
    if (output_->dtype() == DType::BFloat16) {
      uint16_t* dst = output_->bf16_data();
      pool_of(*ctx_).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
          const float* src = w + host_cache_indices_[static_cast<size_t>(r)] * static_cast<int64_t>(dim);
          uint16_t* out = dst + r * static_cast<int64_t>(dim);
          for (int c = 0; c < dim; ++c) out[c] = f32_to_bf16(src[c]);
        }
      });
    } else {
      float* dst = output_->data();
      pool_of(*ctx_).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
          const float* src = w + host_cache_indices_[static_cast<size_t>(r)] * static_cast<int64_t>(dim);
          std::memcpy(dst + r * static_cast<int64_t>(dim), src, static_cast<size_t>(dim) * sizeof(float));
        }
      });
    }
    return *output_;
  }

  if (!cache_indices_ || cache_indices_->shape() != indices.shape()) {
    cache_indices_.emplace(*ctx_, indices.shape());
  }
  cache_indices_->copy_from_host(host.data(), indices.numel());
  // copy_from_host is async; the local buffer has to stay alive until it finishes.
  ctx_->synchronize();

  const int64_t rows = cache_indices_->numel();
  const int64_t n = rows * static_cast<int64_t>(embedding_dim_);
  if (output_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* y = arena_f32(*ctx_, output_->numel());
    embedding_gather_kernel<<<blocks_for(n), 256, 0, stream_of(*ctx_)>>>(
        y, weight_.data(), cache_indices_->data(), rows, embedding_dim_);
    check_cuda(cudaGetLastError(), "embedding_gather");
    keep_f32(*ctx_, *output_, y);
    return *output_;
  }
  embedding_gather_kernel<<<blocks_for(n), 256, 0, stream_of(*ctx_)>>>(
      output_->data(), weight_.data(), cache_indices_->data(), rows, embedding_dim_);
  check_cuda(cudaGetLastError(), "embedding_gather");
  return *output_;
}

const Tensor& Embedding::backward(const Tensor& grad_output) {
  bind_device(*ctx_, place_);
  if (place_ == Place::Cpu) {
    if (host_cache_indices_.empty() || !output_) throw Error("Embedding backward without forward");
    if (grad_output.shape() != output_->shape()) throw Error("Embedding backward shape");
    const int64_t rows = static_cast<int64_t>(host_cache_indices_.size());
    const int dim = embedding_dim_;
    float* gw = grad_weight_.data();
    const float* dy = nullptr;
    if (grad_output.dtype() == DType::BFloat16) {
      arena_reset(*ctx_);
      dy = stage_f32(*ctx_, grad_output);
    } else {
      dy = grad_output.data();
    }
    // Parallelize across the feature axis so duplicate row indices never race.
    const int64_t grain = std::max<int64_t>(64, 4096 / std::max<int64_t>(rows, 1));
    pool_of(*ctx_).parallel_for(dim, grain, [&](int64_t c0, int64_t c1) {
      for (int64_t r = 0; r < rows; ++r) {
        const int64_t id = host_cache_indices_[static_cast<size_t>(r)];
        float* dst = gw + id * static_cast<int64_t>(dim);
        const float* src = dy + r * static_cast<int64_t>(dim);
        for (int64_t c = c0; c < c1; ++c) dst[c] += src[c];
      }
    });
    ensure_activation(grad_input_, *ctx_, grad_output.shape());
    grad_input_->zero();
    return *grad_input_;
  }

  if (!cache_indices_ || !output_) throw Error("Embedding backward without forward");
  if (grad_output.shape() != output_->shape()) throw Error("Embedding backward shape");
  const int64_t rows = cache_indices_->numel();
  const int64_t n = rows * static_cast<int64_t>(embedding_dim_);
  if (grad_output.dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* dy = stage_f32(*ctx_, grad_output);
    embedding_scatter_kernel<<<blocks_for(n), 256, 0, stream_of(*ctx_)>>>(
        grad_weight_.data(), dy, cache_indices_->data(), rows, embedding_dim_);
  } else {
    embedding_scatter_kernel<<<blocks_for(n), 256, 0, stream_of(*ctx_)>>>(
        grad_weight_.data(), grad_output.data(), cache_indices_->data(), rows, embedding_dim_);
  }
  check_cuda(cudaGetLastError(), "embedding_scatter");
  // Ids are discrete. Own a zero tensor so the returned reference follows the layer rule.
  ensure_activation(grad_input_, *ctx_, grad_output.shape());
  grad_input_->zero();
  return *grad_input_;
}

void Embedding::set_place(Place place) {
  if (place_ == place) return;
  Layer::set_place(place);
  weight_.migrate(place);
  grad_weight_.migrate(place);
  cache_indices_.reset();
  host_cache_indices_.clear();
  output_.reset();
  grad_input_.reset();
}

}  // namespace nn
