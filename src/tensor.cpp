#include "nn/tensor.hpp"

#include "activate.hpp"
#include "check.hpp"
#include "context_impl.hpp"
#include "cpu_alloc.hpp"

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>

#include <cstring>
#include <utility>
#include <vector>

namespace nn {
namespace {

int64_t checked_numel(const std::vector<int>& shape) {
  if (shape.empty() || shape.size() > 4) throw Error("tensor rank out of range");
  int64_t n = 1;
  for (int dim : shape) {
    if (dim < 1) throw Error("tensor dimension out of range");
    if (n > static_cast<int64_t>(INT32_MAX) / dim) throw Error("tensor numel out of range");
    n *= dim;
  }
  return n;
}

void copy_bytes(void* dst, Place dst_place, const void* src, Place src_place, size_t bytes, Context& ctx) {
  if (bytes == 0) return;
  if (dst_place == Place::Cpu && src_place == Place::Cpu) {
    std::memcpy(dst, src, bytes);
    return;
  }
  if (dst_place == Place::Cuda && src_place == Place::Cuda) {
    check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream_of(ctx)), "cudaMemcpyAsync");
    return;
  }
  if (dst_place == Place::Cpu && src_place == Place::Cuda) {
    check_cuda(cudaStreamSynchronize(stream_of(ctx)), "cudaStreamSynchronize");
    check_cuda(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
    return;
  }
  check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_of(ctx)), "cudaMemcpyAsync");
}

}  // namespace

Tensor::Tensor(Context& ctx, std::vector<int> shape)
    : Tensor(ctx, std::move(shape), DType::Float32, Place::Cuda) {}

Tensor::Tensor(Context& ctx, std::vector<int> shape, DType dtype)
    : Tensor(ctx, std::move(shape), dtype, Place::Cuda) {}

Tensor::Tensor(Context& ctx, std::vector<int> shape, DType dtype, Place place)
    : ctx_(&ctx), shape_(std::move(shape)), dtype_(dtype), place_(place) {
  if (dtype_ != DType::Float32 && dtype_ != DType::BFloat16) throw Error("dtype");
  numel_ = checked_numel(shape_);
  allocate();
}

void Tensor::allocate() {
  bytes_ = static_cast<size_t>(numel_) * static_cast<size_t>(dtype_size(dtype_));
  if (bytes_ == 0) {
    storage_ = nullptr;
    return;
  }
  if (place_ == Place::Cpu) {
    storage_ = aligned_alloc_bytes(bytes_);
    return;
  }
  check_cuda(cudaMalloc(&storage_, bytes_), "cudaMalloc");
}

void Tensor::release() noexcept {
  if (!storage_) return;
  if (place_ == Place::Cpu) {
    aligned_free_bytes(storage_);
  } else {
    if (ctx_) cudaStreamSynchronize(stream_of(*ctx_));
    cudaFree(storage_);
  }
  storage_ = nullptr;
  bytes_ = 0;
  numel_ = 0;
}

Tensor::~Tensor() { release(); }

Tensor::Tensor(Tensor&& other) noexcept
    : ctx_(other.ctx_),
      shape_(std::move(other.shape_)),
      numel_(other.numel_),
      dtype_(other.dtype_),
      place_(other.place_),
      storage_(other.storage_),
      bytes_(other.bytes_) {
  other.ctx_ = nullptr;
  other.numel_ = 0;
  other.storage_ = nullptr;
  other.bytes_ = 0;
  other.place_ = Place::Cuda;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
  if (this == &other) return *this;
  release();
  ctx_ = other.ctx_;
  shape_ = std::move(other.shape_);
  numel_ = other.numel_;
  dtype_ = other.dtype_;
  place_ = other.place_;
  storage_ = other.storage_;
  bytes_ = other.bytes_;
  other.ctx_ = nullptr;
  other.numel_ = 0;
  other.storage_ = nullptr;
  other.bytes_ = 0;
  other.place_ = Place::Cuda;
  return *this;
}

float* Tensor::data() {
  if (dtype_ != DType::Float32) throw Error("tensor dtype");
  return static_cast<float*>(storage_);
}

const float* Tensor::data() const {
  if (dtype_ != DType::Float32) throw Error("tensor dtype");
  return static_cast<const float*>(storage_);
}

uint16_t* Tensor::bf16_data() {
  if (dtype_ != DType::BFloat16) throw Error("tensor dtype");
  return static_cast<uint16_t*>(storage_);
}

const uint16_t* Tensor::bf16_data() const {
  if (dtype_ != DType::BFloat16) throw Error("tensor dtype");
  return static_cast<const uint16_t*>(storage_);
}

void Tensor::fill(float value) {
  if (place_ == Place::Cpu) {
    if (bytes_ == 0) return;
    if (dtype_ == DType::Float32) {
      float* ptr = data();
      for (int64_t i = 0; i < numel_; ++i) ptr[i] = value;
      return;
    }
    uint16_t* ptr = bf16_data();
    const uint16_t bits = f32_to_bf16(value);
    for (int64_t i = 0; i < numel_; ++i) ptr[i] = bits;
    return;
  }
  if (dtype_ == DType::Float32) {
    thrust::device_ptr<float> ptr(data());
    thrust::fill(thrust::cuda::par.on(stream_of(*ctx_)), ptr, ptr + numel_, value);
    return;
  }
  if (value == 0.f) {
    zero();
    return;
  }
  std::vector<uint16_t> host(static_cast<size_t>(numel_), f32_to_bf16(value));
  check_cuda(cudaMemcpyAsync(storage_, host.data(), bytes_, cudaMemcpyHostToDevice, stream_of(*ctx_)),
             "cudaMemcpyAsync");
  ctx_->synchronize();
}

void Tensor::zero() {
  if (bytes_ == 0) return;
  if (place_ == Place::Cpu) {
    std::memset(storage_, 0, bytes_);
    return;
  }
  check_cuda(cudaMemsetAsync(storage_, 0, bytes_, stream_of(*ctx_)), "cudaMemsetAsync");
}

void Tensor::copy_from(const Tensor& src) {
  if (numel_ != src.numel_) throw Error("tensor copy numel mismatch");
  if (storage_ == src.storage_) return;
  if (&src.context() != ctx_) {
    const std::vector<float> host = src.to_host();
    copy_from_host(host);
    return;
  }
  if (dtype_ == src.dtype_) {
    copy_bytes(storage_, place_, src.storage_, src.place_, bytes_, *ctx_);
    return;
  }
  if (place_ == Place::Cuda && src.place_ == Place::Cuda) {
    if (dtype_ == DType::BFloat16 && src.dtype_ == DType::Float32) {
      cast_f32_to_bf16(*ctx_, bf16_data(), src.data(), numel_);
      return;
    }
    if (dtype_ == DType::Float32 && src.dtype_ == DType::BFloat16) {
      cast_bf16_to_f32(*ctx_, data(), src.bf16_data(), numel_);
      return;
    }
  }
  const std::vector<float> host = src.to_host();
  copy_from_host(host);
}

void Tensor::copy_from_host(const float* src, int64_t n) {
  if (n != numel_) throw Error("tensor host copy numel mismatch");
  if (dtype_ == DType::Float32) {
    if (place_ == Place::Cpu) {
      if (bytes_ > 0) std::memcpy(storage_, src, bytes_);
      return;
    }
    check_cuda(cudaMemcpyAsync(storage_, src, bytes_, cudaMemcpyHostToDevice, stream_of(*ctx_)),
               "cudaMemcpyAsync");
    return;
  }
  if (place_ == Place::Cpu) {
    uint16_t* dst = bf16_data();
    for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
    return;
  }
  std::vector<uint16_t> host(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) host[static_cast<size_t>(i)] = f32_to_bf16(src[i]);
  check_cuda(cudaMemcpyAsync(storage_, host.data(), bytes_, cudaMemcpyHostToDevice, stream_of(*ctx_)),
             "cudaMemcpyAsync");
  ctx_->synchronize();
}

void Tensor::copy_from_host(const std::vector<float>& src) {
  copy_from_host(src.data(), static_cast<int64_t>(src.size()));
}

std::vector<float> Tensor::to_host() const {
  if (place_ == Place::Cpu) {
    if (dtype_ == DType::Float32) {
      const float* ptr = data();
      return std::vector<float>(ptr, ptr + numel_);
    }
    const uint16_t* bits = bf16_data();
    std::vector<float> host(static_cast<size_t>(numel_));
    for (size_t i = 0; i < host.size(); ++i) host[i] = bf16_to_f32(bits[i]);
    return host;
  }
  ctx_->synchronize();
  if (dtype_ == DType::Float32) {
    std::vector<float> host(static_cast<size_t>(numel_));
    check_cuda(cudaMemcpy(host.data(), storage_, bytes_, cudaMemcpyDeviceToHost), "cudaMemcpy");
    return host;
  }
  std::vector<uint16_t> bits(static_cast<size_t>(numel_));
  check_cuda(cudaMemcpy(bits.data(), storage_, bytes_, cudaMemcpyDeviceToHost), "cudaMemcpy");
  std::vector<float> host(bits.size());
  for (size_t i = 0; i < bits.size(); ++i) host[i] = bf16_to_f32(bits[i]);
  return host;
}

Tensor Tensor::reshape(const std::vector<int>& shape) const {
  if (checked_numel(shape) != numel_) throw Error("tensor reshape numel mismatch");
  Tensor out(*ctx_, shape, dtype_, place_);
  out.copy_from(*this);
  return out;
}

void Tensor::migrate(Place place) {
  if (place_ == place) return;
  if (!storage_) {
    place_ = place;
    return;
  }
  const Place old_place = place_;
  void* old_storage = storage_;
  const size_t bytes = bytes_;
  place_ = place;
  storage_ = nullptr;
  try {
    allocate();
    copy_bytes(storage_, place_, old_storage, old_place, bytes, *ctx_);
    if (place_ == Place::Cuda || old_place == Place::Cuda) ctx_->synchronize();
  } catch (...) {
    if (storage_) {
      if (place_ == Place::Cpu) aligned_free_bytes(storage_);
      else cudaFree(storage_);
      storage_ = nullptr;
    }
    place_ = old_place;
    storage_ = old_storage;
    bytes_ = bytes;
    throw;
  }
  if (old_place == Place::Cpu) aligned_free_bytes(old_storage);
  else cudaFree(old_storage);
}

}  // namespace nn
