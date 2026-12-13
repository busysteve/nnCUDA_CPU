#include "context_impl.hpp"
#include "check.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace nn {
namespace {

std::string trimmed(std::string text) {
  auto space = [](unsigned char c) { return std::isspace(c) != 0; };
  while (!text.empty() && space(static_cast<unsigned char>(text.front()))) text.erase(text.begin());
  while (!text.empty() && space(static_cast<unsigned char>(text.back()))) text.pop_back();
  return text;
}

bool is_auto(const std::string& text) {
  if (text.size() != 4) return false;
  return std::tolower(static_cast<unsigned char>(text[0])) == 'a' &&
         std::tolower(static_cast<unsigned char>(text[1])) == 'u' &&
         std::tolower(static_cast<unsigned char>(text[2])) == 't' &&
         std::tolower(static_cast<unsigned char>(text[3])) == 'o';
}

bool parse_index(const std::string& text, int& index) {
  if (text.empty()) return false;
  int value = 0;
  for (char ch : text) {
    if (ch < '0' || ch > '9') return false;
    const int digit = ch - '0';
    if (value > (2147483647 - digit) / 10) return false;
    value = value * 10 + digit;
  }
  index = value;
  return true;
}

bool parse_size_t(const std::string& text, size_t& out) {
  if (text.empty()) return false;
  size_t value = 0;
  for (char ch : text) {
    if (ch < '0' || ch > '9') return false;
    const size_t digit = static_cast<size_t>(ch - '0');
    if (value > (std::numeric_limits<size_t>::max() - digit) / 10) return false;
    value = value * 10 + digit;
  }
  out = value;
  return true;
}

std::string lowercase(std::string text) {
  for (char& ch : text) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return text;
}

}  // namespace

void Context::open_handles() {
  check_cuda(cudaStreamCreate(&impl_->stream), "cudaStreamCreate");
  check_cudnn(cudnnCreate(&impl_->cudnn), "cudnnCreate");
  check_cudnn(cudnnSetStream(impl_->cudnn, impl_->stream), "cudnnSetStream");
  check_cublas(cublasCreate(&impl_->cublas), "cublasCreate");
  check_cublas(cublasSetStream(impl_->cublas, impl_->stream), "cublasSetStream");
  check_cublas(cublasSetMathMode(impl_->cublas, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");

  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes > 0) {
    const size_t pct = total_bytes * 15 / 100;
    const size_t floor_reserve = 512ull << 20;
    const size_t cap_reserve = total_bytes / 4;
    impl_->cuda_memory_reserve = std::min(cap_reserve, std::max(floor_reserve, pct));
  } else {
    impl_->cuda_memory_reserve = 512ull << 20;
  }

  if (const char* env = std::getenv("NN_AUTO_SPLIT")) {
    const std::string v = lowercase(trimmed(env));
    if (v == "0" || v == "false" || v == "off" || v == "no") impl_->auto_split = false;
    else if (v == "1" || v == "true" || v == "on" || v == "yes") impl_->auto_split = true;
  }
  if (const char* env = std::getenv("NN_CUDA_RESERVE_MB")) {
    size_t mb = 0;
    if (parse_size_t(trimmed(env), mb)) {
      impl_->cuda_memory_reserve = mb <= (std::numeric_limits<size_t>::max() >> 20) ? (mb << 20)
                                                                                     : std::numeric_limits<size_t>::max();
    }
  }
  if (const char* env = std::getenv("NN_CUDA_MEMORY_LIMIT_MB")) {
    size_t mb = 0;
    if (parse_size_t(trimmed(env), mb)) {
      if (mb == 0) {
        impl_->cuda_layers_override = 0;
      } else {
        impl_->cuda_memory_limit = mb <= (std::numeric_limits<size_t>::max() >> 20) ? (mb << 20)
                                                                                     : std::numeric_limits<size_t>::max();
      }
    }
  }
  if (const char* env = std::getenv("NN_CUDA_LAYERS")) {
    const std::string v = trimmed(env);
    if (is_auto(v)) {
      impl_->cuda_layers_override = -1;
    } else {
      int n = 0;
      if (parse_index(v, n)) impl_->cuda_layers_override = n;
    }
  }
}

int device_count() {
  int count = 0;
  check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  return count;
}

std::string device_name(int device) {
  if (device < 0 || device >= device_count()) throw Error("device");
  cudaDeviceProp prop{};
  check_cuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  return prop.name;
}

std::vector<DeviceInfo> detect_devices() {
  const int count = device_count();
  std::vector<DeviceInfo> found;
  found.reserve(static_cast<size_t>(count));
  for (int device = 0; device < count; ++device) {
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    found.push_back(DeviceInfo{device, prop.name});
  }
  return found;
}

int select_device(const std::string& choice) {
  const std::vector<DeviceInfo> found = detect_devices();
  if (found.empty()) throw Error("device");
  const std::string text = trimmed(choice);
  if (is_auto(text)) return found.front().index;
  int index = 0;
  if (!parse_index(text, index) || index >= static_cast<int>(found.size())) throw Error("device");
  return index;
}

Context::Context() : impl_(std::make_unique<Impl>()) { open_handles(); }

Context::Context(int device) : impl_(std::make_unique<Impl>()) {
  if (device < 0 || device >= device_count()) throw Error("device");
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
  open_handles();
}

Context::Context(const std::string& choice) : impl_(std::make_unique<Impl>()) {
  check_cuda(cudaSetDevice(select_device(choice)), "cudaSetDevice");
  open_handles();
}

Context::~Context() {
  if (!impl_) return;
  for (const ArenaBlock& block : impl_->f32_arena) cudaFree(block.ptr);
  for (const ArenaBlock& block : impl_->bf16_arena) cudaFree(block.ptr);
  for (const ArenaBlock& block : impl_->cpu_f32_arena) aligned_free_bytes(block.ptr);
  for (const ArenaBlock& block : impl_->cpu_bf16_arena) aligned_free_bytes(block.ptr);
  if (impl_->cublas) cublasDestroy(impl_->cublas);
  if (impl_->cudnn) cudnnDestroy(impl_->cudnn);
  if (impl_->stream) cudaStreamDestroy(impl_->stream);
}

void Context::set_activation_dtype(DType dtype) {
  if (dtype != DType::Float32 && dtype != DType::BFloat16) throw Error("dtype");
  impl_->activation = dtype;
}

DType Context::activation_dtype() const { return impl_->activation; }

void Context::synchronize() const {
  check_cuda(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize");
}

MemoryInfo Context::cuda_memory_info() const {
  MemoryInfo info;
  check_cuda(cudaMemGetInfo(&info.free_bytes, &info.total_bytes), "cudaMemGetInfo");
  return info;
}

size_t Context::cuda_allocated_bytes() const {
  return impl_->cuda_allocated_bytes.load(std::memory_order_relaxed);
}

size_t Context::available_cuda_bytes() const {
  const MemoryInfo info = cuda_memory_info();
  const size_t phys_usable =
      info.free_bytes > impl_->cuda_memory_reserve ? (info.free_bytes - impl_->cuda_memory_reserve) : 0;
  if (impl_->cuda_memory_limit > 0) {
    const size_t alloc = impl_->cuda_allocated_bytes.load(std::memory_order_relaxed);
    const size_t limit_remaining =
        impl_->cuda_memory_limit > alloc ? (impl_->cuda_memory_limit - alloc) : 0;
    return std::min(phys_usable, limit_remaining);
  }
  return phys_usable;
}

void Context::set_cuda_memory_limit(size_t bytes) { impl_->cuda_memory_limit = bytes; }
size_t Context::cuda_memory_limit() const { return impl_->cuda_memory_limit; }

void Context::set_cuda_memory_reserve(size_t bytes) { impl_->cuda_memory_reserve = bytes; }
size_t Context::cuda_memory_reserve() const { return impl_->cuda_memory_reserve; }

void Context::set_auto_split(bool enabled) { impl_->auto_split = enabled; }
bool Context::auto_split() const { return impl_->auto_split; }

void Context::set_cuda_layers_override(int count) {
  if (count < -1) throw Error("cuda layers");
  impl_->cuda_layers_override = count;
}
int Context::cuda_layers_override() const { return impl_->cuda_layers_override; }

void Context::set_training_budget(bool enabled) { impl_->training_budget = enabled; }
bool Context::training_budget() const { return impl_->training_budget; }

void Context::release_scratch() {
  if (!impl_) return;
  synchronize();
  size_t freed_cuda = 0;
  for (const ArenaBlock& block : impl_->f32_arena) {
    cudaFree(block.ptr);
    freed_cuda += block.bytes;
  }
  for (const ArenaBlock& block : impl_->bf16_arena) {
    cudaFree(block.ptr);
    freed_cuda += block.bytes;
  }
  impl_->f32_arena.clear();
  impl_->bf16_arena.clear();
  if (freed_cuda > 0) {
    const size_t prev = impl_->cuda_allocated_bytes.load(std::memory_order_relaxed);
    impl_->cuda_allocated_bytes.store(prev > freed_cuda ? prev - freed_cuda : 0, std::memory_order_relaxed);
  }
  for (const ArenaBlock& block : impl_->cpu_f32_arena) aligned_free_bytes(block.ptr);
  for (const ArenaBlock& block : impl_->cpu_bf16_arena) aligned_free_bytes(block.ptr);
  impl_->cpu_f32_arena.clear();
  impl_->cpu_bf16_arena.clear();
}

}  // namespace nn
