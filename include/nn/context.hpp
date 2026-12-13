#pragma once

#include "nn/dtype.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace nn {

struct DeviceInfo {
  int index;
  std::string name;
};

struct MemoryInfo {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
};

// Visible CUDA devices. Context() leaves the current device alone.
int device_count();
std::string device_name(int device);
// Same devices as device_count(), in index order.
std::vector<DeviceInfo> detect_devices();
// "auto" is the first detected device. Any other choice is a decimal index.
// Throws device when nothing was detected, the text is neither, or the index is outside the list.
int select_device(const std::string& choice);

class Context {
 public:
  Context();
  // Calls cudaSetDevice. Throws device when the index is outside 0 .. device_count()-1.
  explicit Context(int device);
  // "auto" or a decimal index. Same rules as select_device, then cudaSetDevice.
  explicit Context(const std::string& choice);
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  Context(Context&&) = delete;
  Context& operator=(Context&&) = delete;

  void synchronize() const;

  // Retained activations use this dtype. Parameters, gradients Adam sees, and
  // checkpoints stay Float32. The default is BFloat16.
  void set_activation_dtype(DType dtype);
  DType activation_dtype() const;

  // GPU-first, CPU-second memory budget and automatic layer splitting.
  MemoryInfo cuda_memory_info() const;
  // Live CUDA bytes allocated by Tensors and scratch arenas on this Context.
  size_t cuda_allocated_bytes() const;
  // Bytes available for placing new CUDA layer weights/state after reserve and limit.
  size_t available_cuda_bytes() const;

  // Optional explicit cap on CUDA bytes for this Context (0 = unlimited, use free - reserve).
  void set_cuda_memory_limit(size_t bytes);
  size_t cuda_memory_limit() const;

  // Headroom kept free on the GPU for activations, KV cache, cuBLAS/cuDNN workspace, and driver.
  void set_cuda_memory_reserve(size_t bytes);
  size_t cuda_memory_reserve() const;

  // Enable/disable automatic GPU-first, CPU-second splitting during build and load. Default: true.
  void set_auto_split(bool enabled);
  bool auto_split() const;

  // Optional explicit CUDA trunk layer count override (-1 = auto, >= 0 = fixed CUDA layers).
  void set_cuda_layers_override(int count);
  int cuda_layers_override() const;

  // When true, auto-split budgets for training (weights + gradients + AdamW moments + activations)
  // rather than inference (weights + KV cache). Default: false.
  void set_training_budget(bool enabled);
  bool training_budget() const;

  // Releases cached CUDA and CPU scratch arena buffers.
  void release_scratch();

 private:
  void open_handles();
  struct Impl;
  std::unique_ptr<Impl> impl_;
  friend struct ContextAccess;
};

}  // namespace nn
