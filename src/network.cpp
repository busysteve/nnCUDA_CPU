#include "nn/network.hpp"

#include "nn/error.hpp"
#include "nn/place.hpp"
#include "placement_plan.hpp"

#include <algorithm>

namespace nn {
namespace {

std::string join_name(const std::string& prefix, const std::string& name) {
  if (prefix.empty()) return name;
  return prefix + "." + name;
}

void stage_to(const Tensor& src, Place place, std::optional<Tensor>& hop) {
  if (!hop || hop->shape() != src.shape() || hop->dtype() != src.dtype() || hop->place() != place) {
    hop.emplace(src.context(), src.shape(), src.dtype(), place);
  }
  hop->copy_from(src);
}

}  // namespace

Network::Network(Context& ctx, Family family, std::vector<std::unique_ptr<Layer>> layers,
                 std::variant<MlpConfig, ConvConfig, ResNetConfig, ConvResNetConfig, RnnConfig,
                              TransformerConfig> config)
    : ctx_(&ctx), family_(family), layers_(std::move(layers)), config_(std::move(config)) {
  int leading_cuda = 0;
  for (const std::unique_ptr<Layer>& layer : layers_) {
    if (layer->place() == Place::Cuda) ++leading_cuda;
    else break;
  }
  cuda_layers_ = leading_cuda;
}

const Tensor& Network::forward(const Tensor& input) {
  if (layers_.empty()) throw Error("empty network");
  const Tensor* current = &input;
  for (const std::unique_ptr<Layer>& layer : layers_) {
    if (current->place() != layer->place()) {
      stage_to(*current, layer->place(), hop_);
      current = &*hop_;
    }
    current = &layer->forward(*current);
  }
  return *current;
}

const Tensor& Network::backward(const Tensor& grad_output) {
  if (layers_.empty()) throw Error("empty network");
  const Tensor* grad = &grad_output;
  for (auto it = layers_.rbegin(); it != layers_.rend(); ++it) {
    if (grad->place() != (*it)->place()) {
      stage_to(*grad, (*it)->place(), grad_hop_);
      grad = &*grad_hop_;
    }
    grad = &(*it)->backward(*grad);
  }
  return *grad;
}

void Network::set_cuda_layers(int count) {
  if (count < 0 || count > static_cast<int>(layers_.size())) throw Error("cuda layers");
  for (size_t i = static_cast<size_t>(count); i < layers_.size(); ++i) {
    if (!layers_[i]->cpu_supported()) throw Error("cpu place");
  }
  for (size_t i = 0; i < layers_.size(); ++i) {
    layers_[i]->set_place(i < static_cast<size_t>(count) ? Place::Cuda : Place::Cpu);
  }
  if (count < cuda_layers_) ctx_->release_scratch();
  cuda_layers_ = count;
  hop_.reset();
  grad_hop_.reset();
}

int Network::auto_split(bool for_training) {
  std::vector<LayerCost> costs;
  costs.reserve(layers_.size());
  size_t current_cuda_param_bytes = 0;
  for (const std::unique_ptr<Layer>& layer : layers_) {
    LayerCost cost;
    cost.cpu_supported = layer->cpu_supported();
    for (const NamedParam& p : layer->parameters()) {
      const size_t n = static_cast<size_t>(p.value->numel());
      cost.params += n;
      cost.largest_weight_numel = std::max(cost.largest_weight_numel, n);
      if (p.value->place() == Place::Cuda) current_cuda_param_bytes += p.value->bytes();
      if (p.grad && !p.grad->is_lazy_zero() && p.grad->place() == Place::Cuda) {
        current_cuda_param_bytes += p.grad->bytes();
      }
    }
    costs.push_back(cost);
  }
  const int total = static_cast<int>(costs.size());
  int min_cuda = 0;
  for (int i = 0; i < total; ++i) {
    if (!costs[static_cast<size_t>(i)].cpu_supported) min_cuda = i + 1;
  }
  int target = total;
  if (ctx_->cuda_layers_override() >= 0) {
    target = std::max(min_cuda, std::min(ctx_->cuda_layers_override(), total));
  } else {
    const BudgetMode mode = for_training ? BudgetMode::TrainAdamW : BudgetMode::Inference;
    const size_t bpp = bytes_per_param(mode);
    const size_t budget = ctx_->available_cuda_bytes() + current_cuda_param_bytes;
    size_t used = 0;
    size_t arena = 0;
    target = min_cuda;
    for (int i = 0; i < total; ++i) {
      const LayerCost& c = costs[static_cast<size_t>(i)];
      const size_t next_used = used + c.params * bpp;
      const size_t next_arena = std::max(arena, bf16_stage_bytes(*ctx_, c.largest_weight_numel));
      if (i < min_cuda) {
        used = next_used;
        arena = next_arena;
        continue;
      }
      if (next_used + next_arena <= budget) {
        used = next_used;
        arena = next_arena;
        target = i + 1;
      } else {
        break;
      }
    }
  }
  set_cuda_layers(target);
  return target;
}

void Network::zero_grad() {
  for (const std::unique_ptr<Layer>& layer : layers_) layer->zero_grad();
}

void Network::train() {
  training_ = true;
  for (const std::unique_ptr<Layer>& layer : layers_) layer->set_training(true);
}

void Network::eval() {
  training_ = false;
  for (const std::unique_ptr<Layer>& layer : layers_) layer->set_training(false);
}

std::vector<NamedParam> Network::parameters() const {
  std::vector<NamedParam> params;
  for (const std::unique_ptr<Layer>& layer : layers_) {
    for (NamedParam param : layer->parameters()) {
      param.name = join_name(layer->name(), param.name);
      params.push_back(param);
    }
  }
  return params;
}

std::vector<NamedBuffer> Network::buffers() const {
  std::vector<NamedBuffer> buffers;
  for (const std::unique_ptr<Layer>& layer : layers_) {
    for (NamedBuffer buffer : layer->buffers()) {
      buffer.name = join_name(layer->name(), buffer.name);
      buffers.push_back(buffer);
    }
  }
  return buffers;
}

}  // namespace nn
