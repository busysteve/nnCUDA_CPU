#include "nn/init.hpp"

#include "nn/error.hpp"
#include "place_internal.hpp"

#include <cmath>
#include <vector>

namespace nn {

void kaiming_normal(Tensor& weight, int fan_in, std::mt19937& rng) {
  if (fan_in < 1) throw Error("kaiming fan_in");
  normal_(weight, 0.f, std::sqrt(2.f / static_cast<float>(fan_in)), rng);
}

void normal_(Tensor& tensor, float mean, float stddev, std::mt19937& rng) {
  if (!(stddev > 0.f) || !std::isfinite(stddev)) throw Error("normal_ std");
  if (!std::isfinite(mean)) throw Error("normal_ mean");
  if (skip_param_init()) return;
  std::normal_distribution<float> dist(mean, stddev);
  std::vector<float> host(static_cast<size_t>(tensor.numel()));
  for (float& value : host) value = dist(rng);
  tensor.copy_from_host(host);
  if (tensor.place() == Place::Cuda) tensor.context().synchronize();
}

}  // namespace nn
