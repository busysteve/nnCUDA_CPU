#include "nn/place.hpp"

namespace nn {
namespace {

Place& place_slot() {
  static thread_local Place place = Place::Cuda;
  return place;
}

Context*& context_slot() {
  static thread_local Context* ctx = nullptr;
  return ctx;
}

}  // namespace

Place active_place() { return place_slot(); }

Context& active_context() { return *context_slot(); }

void bind_device(Context& ctx, Place place) {
  context_slot() = &ctx;
  place_slot() = place;
}

}  // namespace nn
