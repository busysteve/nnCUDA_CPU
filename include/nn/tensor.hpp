#pragma once

#include "nn/context.hpp"
#include "nn/place.hpp"

#include <cstdint>
#include <vector>

namespace nn {

class Tensor {
 public:
  Tensor(Context& ctx, std::vector<int> shape);
  Tensor(Context& ctx, std::vector<int> shape, DType dtype);
  Tensor(Context& ctx, std::vector<int> shape, DType dtype, Place place);
  // Creates a zero-valued tensor whose storage is deferred until first data access.
  static Tensor lazy_zero(Context& ctx, std::vector<int> shape, DType dtype = DType::Float32);
  static Tensor lazy_zero(Context& ctx, std::vector<int> shape, DType dtype, Place place);
  ~Tensor();
  Tensor(Tensor&& other) noexcept;
  Tensor& operator=(Tensor&& other) noexcept;
  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;

  Context& context() const { return *ctx_; }
  int rank() const { return static_cast<int>(shape_.size()); }
  const std::vector<int>& shape() const { return shape_; }
  int64_t numel() const { return numel_; }
  DType dtype() const { return dtype_; }
  Place place() const { return place_; }
  size_t bytes() const { return bytes_; }
  bool is_lazy_zero() const { return lazy_zero_ && storage_ == nullptr; }
  // Float32 storage. Throws tensor dtype when the tensor is BFloat16.
  float* data();
  const float* data() const;
  // BFloat16 storage. Throws tensor dtype when the tensor is Float32.
  uint16_t* bf16_data();
  const uint16_t* bf16_data() const;

  void zero();
  void fill(float value);
  void scale(float factor);
  void copy_from(const Tensor& src);
  void copy_from_host(const float* src, int64_t n);
  void copy_from_host(const std::vector<float>& src);
  void copy_from_host_bf16(const uint16_t* src, int64_t n);
  void copy_from_host_prefix(const float* src, int64_t n);
  void copy_to_host_prefix(float* dst, int64_t n) const;
  // Widens BFloat16 values to float.
  std::vector<float> to_host() const;

  Tensor reshape(const std::vector<int>& shape) const;
  void migrate(Place place);

 private:
  struct LazyTag {};
  Tensor(Context& ctx, std::vector<int> shape, DType dtype, Place place, LazyTag);
  void release() noexcept;
  void allocate() const;
  void ensure_materialized() const;

  Context* ctx_ = nullptr;
  std::vector<int> shape_;
  int64_t numel_ = 0;
  DType dtype_ = DType::Float32;
  Place place_ = Place::Cuda;
  mutable void* storage_ = nullptr;
  size_t bytes_ = 0;
  mutable bool lazy_zero_ = false;
};

// Row-major Y = alpha * X * W_slice^T + beta * Y.
// X is (M, K) Float32 (leading M * K elements of x),
// W is (total_rows, K) Float32 or BFloat16 (N rows starting at row_offset),
// Y is (M, N) Float32 (leading M * N elements of y).
void matmul_nt(Context& ctx, const Tensor& x, const Tensor& w, Tensor& y, int M, int N, int K,
               int64_t row_offset = 0, float alpha = 1.f, float beta = 0.f);

}  // namespace nn
