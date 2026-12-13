#pragma once

#include <cstdint>

namespace nn {

class Context;

// Where a tensor's bytes live, and where a layer runs.
enum class Place : uint8_t { Cuda = 0, Cpu = 1 };

// The place bound by the layer or optimizer step now running on this thread.
// Kernel wrappers read it to choose the CUDA launch or the host loop.
Place active_place();
Context& active_context();
void bind_device(Context& ctx, Place place);

// Default place for newly constructed tensors and CPU-capable layers on this thread.
Place default_place();

// Temporarily overrides default_place() on the current thread.
class ScopedPlace {
 public:
  explicit ScopedPlace(Place place);
  ~ScopedPlace();
  ScopedPlace(const ScopedPlace&) = delete;
  ScopedPlace& operator=(const ScopedPlace&) = delete;

 private:
  Place previous_;
};

}  // namespace nn
