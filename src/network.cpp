#include "nn/network.hpp"

#include "nn/error.hpp"
#include "nn/place.hpp"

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
  cuda_layers_ = static_cast<int>(layers_.size());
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
  cuda_layers_ = count;
  hop_.reset();
  grad_hop_.reset();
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
