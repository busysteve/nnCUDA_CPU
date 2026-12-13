#include "nn/builders.hpp"

#include "nn/layers/batch_norm2d.hpp"
#include "nn/layers/conv2d.hpp"
#include "nn/layers/flatten.hpp"
#include "nn/layers/gelu.hpp"
#include "nn/layers/global_avg_pool2d.hpp"
#include "nn/layers/last_step.hpp"
#include "nn/layers/layer_norm.hpp"
#include "nn/layers/linear.hpp"
#include "nn/layers/rms_norm.hpp"
#include "nn/layers/max_pool2d.hpp"
#include "nn/layers/relu.hpp"
#include "nn/layers/residual_block.hpp"
#include "nn/layers/rnn.hpp"
#include "nn/layers/swiglu.hpp"
#include "nn/layers/transformer_block.hpp"
#include "nn/place.hpp"
#include "placement_plan.hpp"

#include <random>

namespace nn {
namespace {

std::string index_name(const std::string& prefix, size_t index) {
  return prefix + "." + std::to_string(index);
}

LayerCost linear_cost(int in, int out, bool bias) {
  const size_t w = static_cast<size_t>(in) * static_cast<size_t>(out);
  return LayerCost{w + (bias ? static_cast<size_t>(out) : 0u), w, true};
}

LayerCost conv_cost(int in_c, int out_c, int k, bool bias) {
  const size_t w = static_cast<size_t>(out_c) * static_cast<size_t>(in_c) *
                   static_cast<size_t>(k) * static_cast<size_t>(k);
  return LayerCost{w + (bias ? static_cast<size_t>(out_c) : 0u), w, false};
}

LayerCost bn_cost(int c) {
  return LayerCost{static_cast<size_t>(c) * 2u, 0, false};
}

LayerCost residual_cost(int in_c, int out_c, int stride) {
  size_t p = static_cast<size_t>(out_c) * static_cast<size_t>(in_c) * 9u + static_cast<size_t>(out_c) * 2u;
  p += static_cast<size_t>(out_c) * static_cast<size_t>(out_c) * 9u + static_cast<size_t>(out_c) * 2u;
  if (stride != 1 || in_c != out_c) {
    p += static_cast<size_t>(out_c) * static_cast<size_t>(in_c) + static_cast<size_t>(out_c) * 2u;
  }
  return LayerCost{p, 0, false};
}

Place layer_place(int index, int cuda_layers) {
  return index < cuda_layers ? Place::Cuda : Place::Cpu;
}

}  // namespace

Network build_mlp(Context& ctx, const MlpConfig& config, uint32_t seed) {
  validate(config);
  std::mt19937 rng(seed);
  std::vector<int> widths = config.hidden;
  widths.push_back(config.output_size);

  std::vector<LayerCost> costs;
  {
    int in = config.input_size;
    for (size_t i = 0; i < widths.size(); ++i) {
      const bool last = i + 1 == widths.size();
      const int out = (!last && config.activation == Activation::SwiGLU) ? widths[i] * 2 : widths[i];
      costs.push_back(linear_cost(in, out, true));
      if (!last) costs.push_back(LayerCost{0, 0, true});
      in = widths[i];
    }
  }
  const int cuda_layers = plan_network_layers(ctx, costs, default_budget_mode(ctx));

  std::vector<std::unique_ptr<Layer>> layers;
  int in = config.input_size;
  int idx = 0;
  for (size_t i = 0; i < widths.size(); ++i) {
    const bool last = i + 1 == widths.size();
    const int out = (!last && config.activation == Activation::SwiGLU) ? widths[i] * 2 : widths[i];
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto linear = std::make_unique<Linear>(ctx, in, out, rng);
      linear->set_name(index_name("fc", i));
      layers.push_back(std::move(linear));
    }
    if (!last) {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      if (config.activation == Activation::Gelu) {
        layers.push_back(std::make_unique<GELU>(ctx));
      } else if (config.activation == Activation::SwiGLU) {
        layers.push_back(std::make_unique<SwiGLU>(ctx));
      } else {
        layers.push_back(std::make_unique<ReLU>(ctx));
      }
    }
    in = widths[i];
  }
  return Network(ctx, Family::Mlp, std::move(layers), config);
}

Network build_conv(Context& ctx, const ConvConfig& config, uint32_t seed) {
  validate(config);
  std::mt19937 rng(seed);

  std::vector<LayerCost> costs;
  int features = 0;
  {
    int channels = config.in_channels;
    int height = config.in_height;
    int width = config.in_width;
    for (const ConvSpec& spec : config.convs) {
      costs.push_back(conv_cost(channels, spec.out_channels, spec.kernel, true));
      costs.push_back(LayerCost{0, 0, true});
      costs.push_back(LayerCost{0, 0, false});
      channels = spec.out_channels;
      height = conv_out_size(height, spec.kernel, spec.stride, spec.pad);
      width = conv_out_size(width, spec.kernel, spec.stride, spec.pad);
      height = conv_out_size(height, config.pool.kernel, config.pool.stride, 0);
      width = conv_out_size(width, config.pool.kernel, config.pool.stride, 0);
    }
    costs.push_back(LayerCost{0, 0, true});  // Flatten
    features = channels * height * width;
    int f = features;
    for (size_t i = 0; i < config.fc.size(); ++i) {
      costs.push_back(linear_cost(f, config.fc[i], true));
      if (i + 1 != config.fc.size()) costs.push_back(LayerCost{0, 0, true});
      f = config.fc[i];
    }
  }
  const int cuda_layers = plan_network_layers(ctx, costs, default_budget_mode(ctx));

  std::vector<std::unique_ptr<Layer>> layers;
  int channels = config.in_channels;
  int idx = 0;
  for (size_t i = 0; i < config.convs.size(); ++i) {
    const ConvSpec& spec = config.convs[i];
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto conv = std::make_unique<Conv2d>(ctx, channels, spec.out_channels, spec.kernel, spec.stride,
                                           spec.pad, true, rng);
      conv->set_name(index_name("conv", i));
      layers.push_back(std::move(conv));
    }
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      layers.push_back(std::make_unique<ReLU>(ctx));
    }
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto pool = std::make_unique<MaxPool2d>(ctx, config.pool.kernel, config.pool.stride);
      pool->set_name(index_name("pool", i));
      layers.push_back(std::move(pool));
    }
    channels = spec.out_channels;
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    layers.push_back(std::make_unique<Flatten>());
  }
  for (size_t i = 0; i < config.fc.size(); ++i) {
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto linear = std::make_unique<Linear>(ctx, features, config.fc[i], rng);
      linear->set_name(index_name("fc", i));
      layers.push_back(std::move(linear));
    }
    if (i + 1 != config.fc.size()) {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      layers.push_back(std::make_unique<ReLU>(ctx));
    }
    features = config.fc[i];
  }
  return Network(ctx, Family::Conv, std::move(layers), config);
}

Network build_resnet(Context& ctx, const ResNetConfig& config, uint32_t seed) {
  validate(config);
  std::mt19937 rng(seed);

  std::vector<LayerCost> costs;
  {
    costs.push_back(conv_cost(config.in_channels, config.stem_channels, 3, false));
    costs.push_back(bn_cost(config.stem_channels));
    costs.push_back(LayerCost{0, 0, true});
    int channels = config.stem_channels;
    for (size_t stage = 0; stage < config.blocks_per_stage.size(); ++stage) {
      const int width = config.stage_widths[stage];
      for (int block = 0; block < config.blocks_per_stage[stage]; ++block) {
        const int stride = (stage > 0 && block == 0) ? 2 : 1;
        costs.push_back(residual_cost(channels, width, stride));
        channels = width;
      }
    }
    costs.push_back(LayerCost{0, 0, false});  // GlobalAvgPool2d
    costs.push_back(LayerCost{0, 0, true});   // Flatten
    costs.push_back(linear_cost(channels, config.output_size, true));
  }
  const int cuda_layers = plan_network_layers(ctx, costs, default_budget_mode(ctx));

  std::vector<std::unique_ptr<Layer>> layers;
  int idx = 0;
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    auto stem = std::make_unique<Conv2d>(ctx, config.in_channels, config.stem_channels, 3, 1, 1, false, rng);
    stem->set_name("stem");
    layers.push_back(std::move(stem));
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    auto stem_bn = std::make_unique<BatchNorm2d>(ctx, config.stem_channels);
    stem_bn->set_name("stem.bn");
    layers.push_back(std::move(stem_bn));
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    layers.push_back(std::make_unique<ReLU>(ctx));
  }

  int channels = config.stem_channels;
  for (size_t stage = 0; stage < config.blocks_per_stage.size(); ++stage) {
    const int width = config.stage_widths[stage];
    for (int block = 0; block < config.blocks_per_stage[stage]; ++block) {
      const int stride = (stage > 0 && block == 0) ? 2 : 1;
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto residual = std::make_unique<ResidualBlock>(ctx, channels, width, stride, rng);
      residual->set_name("stages." + std::to_string(stage) + ".blocks." + std::to_string(block));
      layers.push_back(std::move(residual));
      channels = width;
    }
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    layers.push_back(std::make_unique<GlobalAvgPool2d>(ctx));
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    layers.push_back(std::make_unique<Flatten>());
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    auto head = std::make_unique<Linear>(ctx, channels, config.output_size, rng);
    head->set_name("head");
    layers.push_back(std::move(head));
  }
  return Network(ctx, Family::ResNet, std::move(layers), config);
}

Network build_conv_resnet(Context& ctx, const ConvResNetConfig& config, uint32_t seed) {
  validate(config);
  std::mt19937 rng(seed);

  std::vector<LayerCost> costs;
  {
    int channels = config.in_channels;
    int height = config.in_height;
    int width = config.in_width;
    for (const ConvSpec& spec : config.convs) {
      costs.push_back(conv_cost(channels, spec.out_channels, spec.kernel, true));
      costs.push_back(LayerCost{0, 0, true});
      costs.push_back(LayerCost{0, 0, false});
      channels = spec.out_channels;
      height = conv_out_size(height, spec.kernel, spec.stride, spec.pad);
      width = conv_out_size(width, spec.kernel, spec.stride, spec.pad);
      height = conv_out_size(height, config.pool.kernel, config.pool.stride, 0);
      width = conv_out_size(width, config.pool.kernel, config.pool.stride, 0);
    }
    if (config.stem_channels > 0) {
      costs.push_back(conv_cost(channels, config.stem_channels, 3, false));
      costs.push_back(bn_cost(config.stem_channels));
      costs.push_back(LayerCost{0, 0, true});
      channels = config.stem_channels;
    }
    for (size_t stage = 0; stage < config.blocks_per_stage.size(); ++stage) {
      const int stage_width = config.stage_widths[stage];
      for (int block = 0; block < config.blocks_per_stage[stage]; ++block) {
        const int stride = (stage > 0 && block == 0) ? 2 : 1;
        costs.push_back(residual_cost(channels, stage_width, stride));
        channels = stage_width;
      }
    }
    int features = channels;
    if (!config.blocks_per_stage.empty()) {
      costs.push_back(LayerCost{0, 0, false});  // GlobalAvgPool2d
    } else {
      features = channels * height * width;
    }
    costs.push_back(LayerCost{0, 0, true});  // Flatten
    for (size_t i = 0; i < config.fc.size(); ++i) {
      costs.push_back(linear_cost(features, config.fc[i], true));
      if (i + 1 != config.fc.size()) costs.push_back(LayerCost{0, 0, true});
      features = config.fc[i];
    }
  }
  const int cuda_layers = plan_network_layers(ctx, costs, default_budget_mode(ctx));

  std::vector<std::unique_ptr<Layer>> layers;
  int channels = config.in_channels;
  int height = config.in_height;
  int width = config.in_width;
  int idx = 0;

  for (size_t i = 0; i < config.convs.size(); ++i) {
    const ConvSpec& spec = config.convs[i];
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto conv = std::make_unique<Conv2d>(ctx, channels, spec.out_channels, spec.kernel, spec.stride,
                                           spec.pad, true, rng);
      conv->set_name(index_name("conv", i));
      layers.push_back(std::move(conv));
    }
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      layers.push_back(std::make_unique<ReLU>(ctx));
    }
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto pool = std::make_unique<MaxPool2d>(ctx, config.pool.kernel, config.pool.stride);
      pool->set_name(index_name("pool", i));
      layers.push_back(std::move(pool));
    }
    channels = spec.out_channels;
    height = conv_out_size(height, spec.kernel, spec.stride, spec.pad);
    width = conv_out_size(width, spec.kernel, spec.stride, spec.pad);
    height = conv_out_size(height, config.pool.kernel, config.pool.stride, 0);
    width = conv_out_size(width, config.pool.kernel, config.pool.stride, 0);
  }

  if (config.stem_channels > 0) {
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto stem = std::make_unique<Conv2d>(ctx, channels, config.stem_channels, 3, 1, 1, false, rng);
      stem->set_name("stem");
      layers.push_back(std::move(stem));
    }
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto stem_bn = std::make_unique<BatchNorm2d>(ctx, config.stem_channels);
      stem_bn->set_name("stem.bn");
      layers.push_back(std::move(stem_bn));
    }
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      layers.push_back(std::make_unique<ReLU>(ctx));
    }
    channels = config.stem_channels;
  }

  for (size_t stage = 0; stage < config.blocks_per_stage.size(); ++stage) {
    const int stage_width = config.stage_widths[stage];
    for (int block = 0; block < config.blocks_per_stage[stage]; ++block) {
      const int stride = (stage > 0 && block == 0) ? 2 : 1;
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto residual = std::make_unique<ResidualBlock>(ctx, channels, stage_width, stride, rng);
      residual->set_name("stages." + std::to_string(stage) + ".blocks." + std::to_string(block));
      layers.push_back(std::move(residual));
      channels = stage_width;
    }
  }

  int features = channels;
  if (!config.blocks_per_stage.empty()) {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    layers.push_back(std::make_unique<GlobalAvgPool2d>(ctx));
  } else {
    features = channels * height * width;
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    layers.push_back(std::make_unique<Flatten>());
  }
  for (size_t i = 0; i < config.fc.size(); ++i) {
    {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      auto linear = std::make_unique<Linear>(ctx, features, config.fc[i], rng);
      linear->set_name(index_name("fc", i));
      layers.push_back(std::move(linear));
    }
    if (i + 1 != config.fc.size()) {
      ScopedPlace guard(layer_place(idx++, cuda_layers));
      layers.push_back(std::make_unique<ReLU>(ctx));
    }
    features = config.fc[i];
  }
  return Network(ctx, Family::ConvResNet, std::move(layers), config);
}

Network build_rnn(Context& ctx, const RnnConfig& config, uint32_t seed) {
  validate(config);
  std::mt19937 rng(seed);

  std::vector<LayerCost> costs;
  {
    int features = config.input_size;
    for (int h : config.hidden) {
      const size_t w_ih = static_cast<size_t>(h) * static_cast<size_t>(features);
      const size_t w_hh = static_cast<size_t>(h) * static_cast<size_t>(h);
      costs.push_back(LayerCost{w_ih + w_hh + 2u * static_cast<size_t>(h), std::max(w_ih, w_hh), true});
      features = h;
    }
    costs.push_back(LayerCost{0, 0, true});  // LastStep
    costs.push_back(linear_cost(features, config.output_size, true));
  }
  const int cuda_layers = plan_network_layers(ctx, costs, default_budget_mode(ctx));

  std::vector<std::unique_ptr<Layer>> layers;
  int features = config.input_size;
  int idx = 0;
  for (size_t i = 0; i < config.hidden.size(); ++i) {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    auto rnn = std::make_unique<RNN>(ctx, features, config.hidden[i], rng);
    rnn->set_name(index_name("rnn", i));
    layers.push_back(std::move(rnn));
    features = config.hidden[i];
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    layers.push_back(std::make_unique<LastStep>());
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    auto head = std::make_unique<Linear>(ctx, features, config.output_size, rng);
    head->set_name("head");
    layers.push_back(std::move(head));
  }
  return Network(ctx, Family::Rnn, std::move(layers), config);
}

Network build_transformer_network(Context& ctx, const TransformerConfig& config, uint32_t seed) {
  validate(config);
  const TransformerConfig built = apply_bias_flags(config);
  std::mt19937 rng(seed);

  const std::vector<LayerCost> costs = transformer_trunk_costs(built);
  const int cuda_layers = plan_network_layers(ctx, costs, default_budget_mode(ctx));

  std::vector<std::unique_ptr<Layer>> layers;
  int idx = 0;
  for (int i = 0; i < built.num_layers; ++i) {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    TransformerBlockSpec spec;
    fill_transformer_block_spec(spec, built);
    auto block = std::make_unique<TransformerBlock>(ctx, spec, rng);
    block->set_name(index_name("blocks", static_cast<size_t>(i)));
    layers.push_back(std::move(block));
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    std::unique_ptr<Layer> final_ln;
    if (built.positional == PositionalEncoding::Rope) {
      final_ln = std::make_unique<RMSNorm>(ctx, built.d_model, built.rms_eps);
    } else {
      final_ln = std::make_unique<LayerNorm>(ctx, built.d_model);
    }
    final_ln->set_name("final_ln");
    layers.push_back(std::move(final_ln));
  }
  {
    ScopedPlace guard(layer_place(idx++, cuda_layers));
    auto lm_head = std::make_unique<Linear>(ctx, built.d_model, built.vocab_size, built.lm_head_bias, rng);
    lm_head->set_name("lm_head");
    layers.push_back(std::move(lm_head));
  }
  return Network(ctx, Family::Transformer, std::move(layers), built);
}

}  // namespace nn
