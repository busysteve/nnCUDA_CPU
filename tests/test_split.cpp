#include "check.hpp"

#include "nn/builders.hpp"
#include "nn/error.hpp"
#include "nn/loss.hpp"
#include "nn/optim.hpp"
#include "nn/transformer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

std::vector<float> sample(int64_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> host(static_cast<size_t>(n));
  for (float& value : host) value = dist(rng);
  return host;
}

void expect_close(const std::vector<float>& got, const std::vector<float>& ref, float tol, const char* what) {
  CHECK(got.size() == ref.size());
  float worst = 0.f;
  for (size_t i = 0; i < got.size(); ++i) {
    CHECK(std::isfinite(got[i]));
    CHECK(std::isfinite(ref[i]));
    worst = std::max(worst, std::fabs(got[i] - ref[i]));
  }
  if (worst > tol) {
    std::fprintf(stderr, "%s worst abs %g (tol %g)\n", what, worst, tol);
    std::exit(1);
  }
}

void expect_error(const char* message, const std::function<void()>& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const nn::Error& err) {
    threw = true;
    CHECK(std::strcmp(err.what(), message) == 0);
  }
  CHECK(threw);
}

const nn::Tensor* find_param(const nn::Network& net, const char* name) {
  for (const nn::NamedParam& param : net.parameters()) {
    if (param.name == name) return param.value;
  }
  return nullptr;
}

void compare_grads(const nn::Network& split, const nn::Network& full, float tol, const char* what) {
  const std::vector<nn::NamedParam> a = split.parameters();
  const std::vector<nn::NamedParam> b = full.parameters();
  CHECK(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    CHECK(a[i].name == b[i].name);
    CHECK(a[i].grad != nullptr);
    expect_close(a[i].grad->to_host(), b[i].grad->to_host(), tol, (std::string(what) + " " + a[i].name).c_str());
  }
}

nn::MlpConfig mlp_config() {
  nn::MlpConfig config;
  config.input_size = 16;
  config.hidden = {32};
  config.output_size = 8;
  config.activation = nn::Activation::Relu;
  return config;
}

void check_mlp(nn::Context& ctx, int cuda_layers, float tol) {
  nn::MlpConfig config = mlp_config();
  nn::Network full = nn::build_mlp(ctx, config, 1);
  nn::Network split = nn::build_mlp(ctx, config, 1);
  CHECK(split.layer_count() == 3);
  CHECK(split.cuda_layers() == 3);
  split.set_cuda_layers(cuda_layers);
  CHECK(split.cuda_layers() == cuda_layers);
  const nn::Tensor* first = find_param(split, "fc.0.weight");
  const nn::Tensor* second = find_param(split, "fc.1.weight");
  CHECK(first != nullptr && second != nullptr);
  CHECK(first->place() == (cuda_layers > 0 ? nn::Place::Cuda : nn::Place::Cpu));
  CHECK(second->place() == (cuda_layers > 2 ? nn::Place::Cuda : nn::Place::Cpu));

  nn::Tensor input(ctx, {4, 16});
  input.copy_from_host(sample(input.numel(), 7));
  const std::vector<float> full_out = full.forward(input).to_host();
  const std::vector<float> split_out = split.forward(input).to_host();
  expect_close(split_out, full_out, tol, "mlp logits");

  nn::Tensor grad(ctx, {4, 8});
  grad.fill(1.f);
  full.backward(grad);
  split.backward(grad);
  compare_grads(split, full, tol, "mlp grad");
}

}  // namespace

int test_split() {
  nn::Context ctx;
  ctx.set_activation_dtype(nn::DType::Float32);
  check_mlp(ctx, 0, 1e-3f);
  check_mlp(ctx, 1, 1e-3f);
  check_mlp(ctx, 2, 1e-3f);

  nn::MlpConfig config = mlp_config();
  nn::Network bad = nn::build_mlp(ctx, config, 1);
  expect_error("cuda layers", [&] { bad.set_cuda_layers(-1); });
  expect_error("cuda layers", [&] { bad.set_cuda_layers(bad.layer_count() + 1); });

  nn::Network early = nn::build_mlp(ctx, config, 3);
  nn::Sgd opt(early.parameters(), 1e-2f, 0.9f);
  const std::vector<float> before = find_param(early, "fc.1.weight")->to_host();
  early.set_cuda_layers(1);
  nn::Tensor input(ctx, {4, 16});
  input.copy_from_host(sample(input.numel(), 9));
  const nn::Tensor& logits = early.forward(input);
  nn::Tensor grad(ctx, logits.shape());
  grad.fill(1.f);
  early.backward(grad);
  opt.step();
  const std::vector<float> after = find_param(early, "fc.1.weight")->to_host();
  bool changed = false;
  for (size_t i = 0; i < before.size(); ++i) {
    CHECK(std::isfinite(after[i]));
    if (after[i] != before[i]) changed = true;
  }
  CHECK(changed);
  CHECK(find_param(early, "fc.1.weight")->place() == nn::Place::Cpu);
  size_t velocity_index = 0;
  bool saw_cuda_moment = false;
  bool saw_cpu_moment = false;
  for (const nn::NamedParam& param : early.parameters()) {
    if (param.name == "fc.0.weight") {
      CHECK(opt.velocity()[velocity_index].place() == nn::Place::Cuda);
      saw_cuda_moment = true;
    }
    if (param.name == "fc.1.weight") {
      CHECK(opt.velocity()[velocity_index].place() == nn::Place::Cpu);
      saw_cpu_moment = true;
    }
    ++velocity_index;
  }
  CHECK(saw_cuda_moment && saw_cpu_moment);

  nn::ConvConfig conv;
  conv.in_channels = 1;
  conv.in_height = 8;
  conv.in_width = 8;
  conv.convs.push_back(nn::ConvSpec{4, 3, 1, 1});
  conv.pool = nn::PoolSpec{2, 2};
  conv.fc = {4};
  nn::Network conv_net = nn::build_conv(ctx, conv, 1);
  CHECK(conv_net.layer_count() == 5);
  expect_error("cpu place", [&] { conv_net.set_cuda_layers(0); });
  nn::Network conv_full = nn::build_conv(ctx, conv, 1);
  nn::Network conv_split = nn::build_conv(ctx, conv, 1);
  conv_split.set_cuda_layers(4);
  nn::Tensor image(ctx, {2, 1, 8, 8});
  image.copy_from_host(sample(image.numel(), 11));
  expect_close(conv_split.forward(image).to_host(), conv_full.forward(image).to_host(), 1e-3f, "conv fc");

  nn::TransformerConfig trunk;
  trunk.vocab_size = 16;
  trunk.d_model = 32;
  trunk.num_heads = 4;
  trunk.num_layers = 2;
  trunk.d_ff = 64;
  trunk.max_seq_len = 8;
  trunk.dropout = 0.f;
  trunk.bias = false;
  trunk.activation = nn::TransformerActivation::Gelu;
  trunk.positional = nn::PositionalEncoding::LearnedAbsolute;
  nn::Network trunk_full = nn::build_transformer_network(ctx, trunk, 1);
  nn::Network trunk_split = nn::build_transformer_network(ctx, trunk, 1);
  CHECK(trunk_split.layer_count() == 4);
  trunk_split.set_cuda_layers(1);
  nn::Tensor tokens(ctx, {2, 4, 32});
  tokens.copy_from_host(sample(tokens.numel(), 13));
  expect_close(trunk_split.forward(tokens).to_host(), trunk_full.forward(tokens).to_host(), 1e-3f, "trunk");
  nn::Tensor trunk_grad(ctx, {2, 4, 16});
  trunk_grad.fill(1.f);
  trunk_full.backward(trunk_grad);
  trunk_split.backward(trunk_grad);
  compare_grads(trunk_split, trunk_full, 1e-3f, "trunk grad");

  nn::DeviceIndices labels(ctx, 4);
  const int64_t ids[4] = {1, 3, 0, 7};
  labels.copy_from_host(ids, 4);
  nn::Network loss_full = nn::build_mlp(ctx, config, 5);
  nn::Network loss_split = nn::build_mlp(ctx, config, 5);
  loss_split.set_cuda_layers(1);
  const nn::Tensor& full_logits = loss_full.forward(input);
  const nn::Tensor& split_logits = loss_split.forward(input);
  const nn::LossResult full_loss = nn::softmax_cross_entropy(ctx, full_logits, labels);
  const nn::LossResult split_loss = nn::softmax_cross_entropy(ctx, split_logits, labels);
  CHECK(std::fabs(full_loss.loss - split_loss.loss) <= 1e-3f);
  CHECK(split_loss.grad_logits.place() == nn::Place::Cpu);
  expect_close(split_loss.grad_logits.to_host(), full_loss.grad_logits.to_host(), 1e-3f, "loss grad");

  nn::Context bf16;
  nn::Network bf_full = nn::build_mlp(bf16, config, 1);
  nn::Network bf_split = nn::build_mlp(bf16, config, 1);
  bf_split.set_cuda_layers(1);
  nn::Tensor bf_input(bf16, {4, 16});
  bf_input.copy_from_host(sample(bf_input.numel(), 7));
  expect_close(bf_split.forward(bf_input).to_host(), bf_full.forward(bf_input).to_host(), 2e-2f, "bf16 logits");

  return 0;
}
