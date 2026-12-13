#include "check.hpp"

#include "nn/builders.hpp"
#include "nn/error.hpp"
#include "nn/index_tensor.hpp"
#include "nn/loss.hpp"
#include "nn/optim.hpp"
#include "nn/place.hpp"
#include "nn/transformer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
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

  // Full Transformer split: forward, backward (including tok_emb), prefill, decode_step, and AdamW.
  {
    nn::TransformerConfig qcfg;
    qcfg.vocab_size = 64;
    qcfg.d_model = 64;
    qcfg.num_heads = 4;
    qcfg.num_kv_heads = 2;
    qcfg.head_dim = 16;
    qcfg.num_layers = 4;
    qcfg.d_ff = 128;
    qcfg.max_seq_len = 16;
    qcfg.dropout = 0.f;
    qcfg.bias = false;
    qcfg.qk_norm = true;
    qcfg.activation = nn::TransformerActivation::SwiGLU;
    qcfg.positional = nn::PositionalEncoding::Rope;

    nn::Transformer ref(ctx, qcfg, 17);
    CHECK(ref.cuda_layers() == 6);
    CHECK(ref.embedding_place() == nn::Place::Cuda);

    // Lazy-zero grads: before backward, all grad tensors use zero storage.
    for (const nn::NamedParam& p : ref.parameters()) {
      CHECK(p.grad->is_lazy_zero());
    }

    nn::IndexTensor prompt(ctx, {2, 4});
    const int64_t prompt_ids[8] = {1, 5, 12, 7, 2, 9, 3, 15};
    prompt.copy_from_host(prompt_ids, 8);
    ctx.synchronize();

    const std::vector<float> ref_fwd = ref.forward(prompt).to_host();
    nn::Tensor t_grad(ctx, {2, 4, qcfg.vocab_size});
    t_grad.copy_from_host(sample(t_grad.numel(), 23));
    ref.zero_grad();
    ref.backward(t_grad);
    std::vector<std::vector<float>> ref_grads;
    for (const nn::NamedParam& p : ref.parameters()) ref_grads.push_back(p.grad->to_host());

    // Prefill + decode_step reference.
    ref.eval();
    nn::Transformer::GenerateState ref_state;
    const std::vector<float> ref_prefill = ref.prefill(prompt, ref_state, 8).to_host();
    nn::IndexTensor next_tok(ctx, {2, 1});
    const int64_t next_ids[2] = {11, 4};
    next_tok.copy_from_host(next_ids, 2);
    ctx.synchronize();
    const std::vector<float> ref_dec = ref.decode_step(next_tok, ref_state).to_host();

    for (int split_k : {0, 1, 2, 4, 5}) {
      nn::Transformer model(ctx, qcfg, 17);
      model.set_cuda_layers(split_k);
      CHECK(model.cuda_layers() == split_k);
      if (split_k == 0) CHECK(model.embedding_place() == nn::Place::Cpu);
      if (split_k == 2) model.set_embedding_place(nn::Place::Cpu);

      const std::vector<float> got_fwd = model.forward(prompt).to_host();
      expect_close(got_fwd, ref_fwd, 1e-3f, "transformer split fwd");

      model.zero_grad();
      model.backward(t_grad);
      const std::vector<nn::NamedParam> got_params = model.parameters();
      CHECK(got_params.size() == ref_grads.size());
      for (size_t i = 0; i < got_params.size(); ++i) {
        expect_close(got_params[i].grad->to_host(), ref_grads[i], 1e-3f,
                     ("transformer split grad " + got_params[i].name).c_str());
      }

      model.eval();
      nn::Transformer::GenerateState st;
      const std::vector<float> got_prefill = model.prefill(prompt, st, 8).to_host();
      expect_close(got_prefill, ref_prefill, 1e-3f, "transformer split prefill");
      const std::vector<float> got_dec = model.decode_step(next_tok, st).to_host();
      expect_close(got_dec, ref_dec, 1e-3f, "transformer split decode");
    }

    // Automatic GPU-first, CPU-second memory-limit splitting during construction and checkpoint load.
    const std::filesystem::path ckpt_dir =
        std::filesystem::temp_directory_path() / "nn_cuda_cpu_split_test";
    std::filesystem::create_directories(ckpt_dir);
    const std::filesystem::path ckpt_path = ckpt_dir / "transformer.bin";
    {
      nn::Transformer src(ctx, qcfg, 17);
      nn::AdamW opt(src.parameters(), 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
      src.zero_grad();
      src.forward(prompt);
      src.backward(t_grad);
      opt.step();
      src.eval();
      src.save(ckpt_path, &opt);
    }

    // Compute exact 2-block budget in Float32 inference mode (4 B/param).
    size_t one_block_bytes = 0;
    {
      nn::Transformer probe(ctx, qcfg, 17);
      for (const nn::NamedParam& p : probe.parameters()) {
        if (p.name.rfind("blocks.0.", 0) == 0) one_block_bytes += p.value->bytes();
      }
    }
    CHECK(one_block_bytes > 0);

    // 1) Auto-split on tight budget: ~2.5 blocks fits on GPU, rest on CPU.
    {
      nn::Context tight;
      tight.set_activation_dtype(nn::DType::Float32);
      const size_t limit = one_block_bytes * 2 + one_block_bytes / 2;
      tight.set_cuda_memory_limit(limit);
      nn::Transformer::Loaded loaded =
          nn::Transformer::load(tight, ckpt_path, nn::LoadMode::Inference);
      CHECK(loaded.model.cuda_layers() > 0);
      CHECK(loaded.model.cuda_layers() < loaded.model.network().layer_count());
      CHECK(tight.cuda_allocated_bytes() <= limit);

      // Verify inference still runs and matches a full-CUDA load.
      nn::Context full_ctx;
      full_ctx.set_activation_dtype(nn::DType::Float32);
      nn::Transformer::Loaded full =
          nn::Transformer::load(full_ctx, ckpt_path, nn::LoadMode::Inference);
      CHECK(full.model.cuda_layers() == full.model.network().layer_count());

      nn::IndexTensor p1(tight, {2, 4});
      p1.copy_from_host(prompt_ids, 8);
      tight.synchronize();
      nn::IndexTensor p2(full_ctx, {2, 4});
      p2.copy_from_host(prompt_ids, 8);
      full_ctx.synchronize();

      nn::Transformer::GenerateState s1;
      nn::Transformer::GenerateState s2;
      expect_close(loaded.model.prefill(p1, s1, 8).to_host(),
                   full.model.prefill(p2, s2, 8).to_host(), 1e-3f, "auto-split load prefill");
      nn::IndexTensor n1(tight, {2, 1});
      n1.copy_from_host(next_ids, 2);
      tight.synchronize();
      nn::IndexTensor n2(full_ctx, {2, 1});
      n2.copy_from_host(next_ids, 2);
      full_ctx.synchronize();
      expect_close(loaded.model.decode_step(n1, s1).to_host(),
                   full.model.decode_step(n2, s2).to_host(), 1e-3f, "auto-split load decode");
      // Confirm grads stayed lazy-zero during inference.
      for (const nn::NamedParam& p : loaded.model.parameters()) {
        CHECK(p.grad->is_lazy_zero());
      }
    }

    // 2) Auto-split with Resume + AdamW on tight budget.
    {
      nn::Context tight_train;
      tight_train.set_activation_dtype(nn::DType::Float32);
      // AdamW budgets 16 B/param (4x inference), so 10x one_block_bytes fits ~2 blocks with AdamW.
      tight_train.set_cuda_memory_limit(one_block_bytes * 10);
      nn::Transformer::Loaded resumed =
          nn::Transformer::load(tight_train, ckpt_path, nn::LoadMode::Resume);
      CHECK(resumed.adamw.has_value());
      CHECK(resumed.model.cuda_layers() > 0);
      CHECK(resumed.model.cuda_layers() < resumed.model.network().layer_count());
      nn::IndexTensor p1(tight_train, {2, 4});
      p1.copy_from_host(prompt_ids, 8);
      tight_train.synchronize();
      resumed.model.train();
      resumed.model.zero_grad();
      const nn::Tensor& out = resumed.model.forward(p1);
      nn::Tensor g1(tight_train, out.shape(), nn::DType::Float32, out.place());
      g1.fill(0.01f);
      resumed.model.backward(g1);
      resumed.adamw->step();
      CHECK(resumed.adamw->step_count() == 2);
    }

    // 3) Zero-block budget falls back cleanly to 100% CPU (0 CUDA weight bytes).
    {
      nn::Context cpu_only;
      cpu_only.set_activation_dtype(nn::DType::Float32);
      cpu_only.set_cuda_memory_limit(64);
      nn::Transformer cpu_model(cpu_only, qcfg, 17);
      CHECK(cpu_model.cuda_layers() == 0);
      CHECK(cpu_model.embedding_place() == nn::Place::Cpu);
      CHECK(cpu_only.cuda_allocated_bytes() == 0);
    }

    std::filesystem::remove_all(ckpt_dir);
  }

  // BFloat16 split Transformer (decode_step + forward).
  {
    nn::TransformerConfig bcfg;
    bcfg.vocab_size = 32;
    bcfg.d_model = 32;
    bcfg.num_heads = 4;
    bcfg.num_layers = 3;
    bcfg.d_ff = 64;
    bcfg.max_seq_len = 8;
    bcfg.dropout = 0.f;
    bcfg.bias = true;
    bcfg.activation = nn::TransformerActivation::Gelu;
    bcfg.positional = nn::PositionalEncoding::LearnedAbsolute;

    nn::Transformer full(bf16, bcfg, 5);
    nn::Transformer split(bf16, bcfg, 5);
    split.set_cuda_layers(2);
    full.eval();
    split.eval();
    nn::IndexTensor ids(bf16, {1, 3});
    const int64_t host_ids[3] = {2, 7, 11};
    ids.copy_from_host(host_ids, 3);
    bf16.synchronize();
    nn::Transformer::GenerateState s_full;
    nn::Transformer::GenerateState s_split;
    expect_close(split.prefill(ids, s_split, 6).to_host(), full.prefill(ids, s_full, 6).to_host(),
                 3e-2f, "bf16 transformer prefill");
    nn::IndexTensor nxt(bf16, {1, 1});
    const int64_t one = 9;
    nxt.copy_from_host(&one, 1);
    bf16.synchronize();
    expect_close(split.decode_step(nxt, s_split).to_host(), full.decode_step(nxt, s_full).to_host(),
                 3e-2f, "bf16 transformer decode");
  }

  // Direct BF16 upload, prefix host copies, and matmul_nt (CUDA + CPU, M=1 and M>1, row_offset, alpha/beta).
  {
    auto f32_to_bf16 = [](float v) -> uint16_t {
      uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      if ((bits & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>(bits >> 16);
      const uint32_t lsb = (bits >> 16) & 1u;
      bits += 0x7fffu + lsb;
      return static_cast<uint16_t>(bits >> 16);
    };
    auto bf16_to_f32 = [](uint16_t b) -> float {
      const uint32_t bits = static_cast<uint32_t>(b) << 16;
      float v = 0.f;
      std::memcpy(&v, &bits, sizeof(v));
      return v;
    };

    for (nn::Place place : {nn::Place::Cuda, nn::Place::Cpu}) {
      for (int K : {32, 13}) {
        const int total_rows = 24;
        const int row_offset = 6;
        const int N = 12;
        std::vector<float> w_f32(static_cast<size_t>(total_rows) * K);
        std::vector<uint16_t> w_bf16(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i) {
          w_f32[i] = 0.1f * static_cast<float>((static_cast<int>(i * 7 + 3) % 19) - 9);
          w_bf16[i] = f32_to_bf16(w_f32[i]);
        }

        nn::Tensor tw_bf16(ctx, {total_rows, K}, nn::DType::BFloat16, place);
        tw_bf16.copy_from_host_bf16(w_bf16.data(), static_cast<int64_t>(w_bf16.size()));
        nn::Tensor tw_f32(ctx, {total_rows, K}, nn::DType::Float32, place);
        tw_f32.copy_from_host(w_f32);

        // Oversized scratch buffers to verify prefix copy and matmul_nt bounds.
        nn::Tensor tx(ctx, {128}, nn::DType::Float32, place);
        nn::Tensor ty(ctx, {128}, nn::DType::Float32, place);

        for (int M : {1, 3}) {
          std::vector<float> x_host(static_cast<size_t>(M) * K);
          for (size_t i = 0; i < x_host.size(); ++i) {
            x_host[i] = 0.25f * static_cast<float>((static_cast<int>(i * 5 + 1) % 11) - 5);
          }
          std::vector<float> y_init(static_cast<size_t>(M) * N);
          for (size_t i = 0; i < y_init.size(); ++i) y_init[i] = 0.3f * static_cast<float>(i % 7);

          const float alpha = 0.75f;
          const float beta = 1.0f;
          std::vector<float> ref_bf16(static_cast<size_t>(M) * N, 0.f);
          std::vector<float> ref_f32(static_cast<size_t>(M) * N, 0.f);
          for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
              float s_bf = 0.f;
              float s_f = 0.f;
              for (int k = 0; k < K; ++k) {
                const size_t wi = static_cast<size_t>(row_offset + n) * K + k;
                const float xv = x_host[static_cast<size_t>(m) * K + k];
                s_bf += xv * bf16_to_f32(w_bf16[wi]);
                s_f += xv * w_f32[wi];
              }
              const size_t yi = static_cast<size_t>(m) * N + n;
              ref_bf16[yi] = alpha * s_bf + beta * y_init[yi];
              ref_f32[yi] = alpha * s_f + beta * y_init[yi];
            }
          }

          tx.copy_from_host_prefix(x_host.data(), static_cast<int64_t>(x_host.size()));
          ty.copy_from_host_prefix(y_init.data(), static_cast<int64_t>(y_init.size()));
          nn::matmul_nt(ctx, tx, tw_bf16, ty, M, N, K, row_offset, alpha, beta);
          std::vector<float> got_bf16(y_init.size(), 0.f);
          ty.copy_to_host_prefix(got_bf16.data(), static_cast<int64_t>(got_bf16.size()));
          expect_close(got_bf16, ref_bf16, 2e-2f, "matmul_nt bf16");

          ty.copy_from_host_prefix(y_init.data(), static_cast<int64_t>(y_init.size()));
          nn::matmul_nt(ctx, tx, tw_f32, ty, M, N, K, row_offset, alpha, beta);
          std::vector<float> got_f32(y_init.size(), 0.f);
          ty.copy_to_host_prefix(got_f32.data(), static_cast<int64_t>(got_f32.size()));
          expect_close(got_f32, ref_f32, 1e-4f, "matmul_nt f32");
        }
      }
    }
  }

  return 0;
}
