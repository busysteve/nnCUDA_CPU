#include "nn/place.hpp"
#include "place_internal.hpp"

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

Place& default_place_slot() {
  static thread_local Place place = Place::Cuda;
  return place;
}

bool& skip_param_init_slot() {
  static thread_local bool skip = false;
  return skip;
}

}  // namespace

Place active_place() { return place_slot(); }

Context& active_context() { return *context_slot(); }

void bind_device(Context& ctx, Place place) {
  context_slot() = &ctx;
  place_slot() = place;
}

Place default_place() { return default_place_slot(); }

ScopedPlace::ScopedPlace(Place place) : previous_(default_place_slot()) {
  default_place_slot() = place;
}

ScopedPlace::~ScopedPlace() { default_place_slot() = previous_; }

bool skip_param_init() { return skip_param_init_slot(); }

ScopedSkipParamInit::ScopedSkipParamInit(bool skip) : previous_(skip_param_init_slot()) {
  skip_param_init_slot() = skip;
}

ScopedSkipParamInit::~ScopedSkipParamInit() { skip_param_init_slot() = previous_; }

}  // namespace nn
