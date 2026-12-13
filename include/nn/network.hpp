#pragma once

#include "nn/checkpoint.hpp"
#include "nn/config.hpp"
#include "nn/layer.hpp"
#include "nn/optim.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace nn {

enum class Family : uint32_t {
  Mlp = 1,
  Conv = 2,
  ResNet = 3,
  ConvResNet = 4,
  Rnn = 5,
  Transformer = 6
};

class Network {
 public:
  Network(Context& ctx, Family family, std::vector<std::unique_ptr<Layer>> layers,
          std::variant<MlpConfig, ConvConfig, ResNetConfig, ConvResNetConfig, RnnConfig, TransformerConfig> config);
  Network(Network&&) noexcept = default;
  Network& operator=(Network&&) noexcept = default;
  Network(const Network&) = delete;
  Network& operator=(const Network&) = delete;

  const Tensor& forward(const Tensor& input);
  const Tensor& backward(const Tensor& grad_output);
  void zero_grad();
  void train();
  void eval();
  bool training() const { return training_; }
  Family family() const { return family_; }
  int layer_count() const { return static_cast<int>(layers_.size()); }
  int cuda_layers() const { return cuda_layers_; }
  // First `count` top-level layers stay on CUDA. The rest move to CPU.
  // `count == layer_count()` is all CUDA. 0 is all CPU.
  void set_cuda_layers(int count);
  // Automatically places as many leading layers as fit in available GPU memory
  // and moves the remaining suffix layers to CPU. Returns the resulting cuda_layers().
  int auto_split(bool for_training = false);
  const std::variant<MlpConfig, ConvConfig, ResNetConfig, ConvResNetConfig, RnnConfig, TransformerConfig>& config() const {
    return config_;
  }

  std::vector<NamedParam> parameters() const;
  std::vector<NamedBuffer> buffers() const;

  void save(const std::filesystem::path& path, const Sgd* optimizer) const;
  void save(const std::filesystem::path& path, const AdamW* optimizer) const;
  // nullptr stays version 1. An AdamW* (including null) is version 2.
  void save(const std::filesystem::path& path, std::nullptr_t) const {
    save(path, static_cast<const Sgd*>(nullptr));
  }

  struct Loaded;
  static Loaded load(Context& ctx, const std::filesystem::path& path, LoadMode mode);

 private:
  Context* ctx_ = nullptr;
  Family family_ = Family::Mlp;
  std::vector<std::unique_ptr<Layer>> layers_;
  std::variant<MlpConfig, ConvConfig, ResNetConfig, ConvResNetConfig, RnnConfig, TransformerConfig> config_;
  bool training_ = true;
  std::optional<Tensor> hop_;
  std::optional<Tensor> grad_hop_;
  int cuda_layers_ = 0;
};

struct Network::Loaded {
  Network network;
  std::optional<Sgd> optimizer;
  std::optional<AdamW> adamw;
  uint64_t step = 0;
};

}  // namespace nn
