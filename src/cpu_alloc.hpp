#pragma once

#include "nn/error.hpp"

#include <cstddef>
#include <cstdlib>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace nn {

constexpr size_t kCpuAlign = 64;

inline void* aligned_alloc_bytes(size_t bytes) {
  const size_t size = bytes == 0 ? kCpuAlign : ((bytes + kCpuAlign - 1) & ~(kCpuAlign - 1));
  void* ptr = nullptr;
#if defined(_MSC_VER)
  ptr = _aligned_malloc(size, kCpuAlign);
#else
  if (posix_memalign(&ptr, kCpuAlign, size) != 0) ptr = nullptr;
#endif
  if (!ptr) throw Error("cpu_alloc: out of memory");
  return ptr;
}

inline void aligned_free_bytes(void* ptr) noexcept {
  if (!ptr) return;
#if defined(_MSC_VER)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

}  // namespace nn
