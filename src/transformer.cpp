#include "nn/transformer.hpp"

#include "activate.hpp"
#include "check.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "kernels.hpp"
#include "nn/error.hpp"
#include "nn/layers/layer_norm.hpp"
#include "nn/layers/linear.hpp"
#include "nn/layers/rms_norm.hpp"
#include "nn/layers/transformer_block.hpp"
#include "nn/place.hpp"
#include "placement_plan.hpp"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace nn {
namespace {

std::string join_name(const std::string& prefix, const std::string& name) {
  if (prefix.empty()) return name;
  return prefix + "." + name;
}

const TransformerConfig& transformer_config(const Network& network) {
  return std::get<TransformerConfig>(network.config());
}

void copy_ids(IndexTensor& dst, const std::vector<int64_t>& host, Context& ctx) {
  dst.copy_from_host(host.data(), dst.numel());
  // copy_from_host is async; the local buffer has to stay alive until it finishes.
  ctx.synchronize();
}

void stage_to(const Tensor& src, Place place, std::optional<Tensor>& hop) {
  if (!hop || hop->shape() != src.shape() || hop->dtype() != src.dtype() || hop->place() != place) {
    hop.emplace(src.context(), src.shape(), src.dtype(), place);
  }
  hop->copy_from(src);
}

const Tensor& add_embeddings(Context& ctx, const Tensor& tok, const Tensor* pos, const Tensor* typ,
                             std::optional<Tensor>& dst, std::optional<Tensor>& scratch) {
  bind_device(ctx, tok.place());
  if (pos != nullptr && typ != nullptr) {
    ensure_activation(scratch, ctx, tok.shape());
    if (scratch->dtype() == DType::BFloat16) {
      ensure_activation(dst, ctx, tok.shape());
      arena_reset(ctx);
      float* tok_f = stage_f32(ctx, tok);
      float* pos_f = stage_f32(ctx, *pos);
      float* typ_f = stage_f32(ctx, *typ);
      float* s = arena_f32(ctx, tok.numel());
      float* d = arena_f32(ctx, tok.numel());
      launch_add2(stream_of(ctx), s, tok_f, pos_f, tok.numel());
      launch_add2(stream_of(ctx), d, s, typ_f, tok.numel());
      keep_f32(ctx, *scratch, s);
      keep_f32(ctx, *dst, d);
      return *dst;
    }
    launch_add2(stream_of(ctx), scratch->data(), tok.data(), pos->data(), tok.numel());
    ensure_activation(dst, ctx, tok.shape());
    launch_add2(stream_of(ctx), dst->data(), scratch->data(), typ->data(), tok.numel());
    return *dst;
  }
  if (pos != nullptr || typ != nullptr) {
    const Tensor& extra = pos != nullptr ? *pos : *typ;
    ensure_activation(dst, ctx, tok.shape());
    if (dst->dtype() == DType::BFloat16) {
      arena_reset(ctx);
      float* a = stage_f32(ctx, tok);
      float* b = stage_f32(ctx, extra);
      float* y = arena_f32(ctx, tok.numel());
      launch_add2(stream_of(ctx), y, a, b, tok.numel());
      keep_f32(ctx, *dst, y);
      return *dst;
    }
    launch_add2(stream_of(ctx), dst->data(), tok.data(), extra.data(), tok.numel());
    return *dst;
  }
  return tok;
}

}  // namespace

Transformer::Transformer(Context& ctx, const TransformerConfig& config, uint32_t seed)
    : ctx_(&ctx) {
  validate(config);
  const TransformerPlan plan = plan_transformer(ctx, config, default_budget_mode(ctx));
  *this = Transformer(ctx, config, seed, plan.embedding_place, plan.cuda_layers);
}

Transformer::Transformer(Context& ctx, const TransformerConfig& config, uint32_t seed,
                         Place embedding_place, int cuda_layers)
    : ctx_(&ctx) {
  validate(config);
  const TransformerConfig built = apply_bias_flags(config);
  std::mt19937 rng(seed);
  {
    ScopedPlace emb_guard(embedding_place);
    tok_emb_ = std::make_unique<Embedding>(ctx, config.vocab_size, config.d_model, rng);
    tok_emb_->set_name("tok_emb");
    if (config.positional == PositionalEncoding::LearnedAbsolute) {
      pos_emb_ = std::make_unique<Embedding>(ctx, config.max_seq_len, config.d_model, rng);
      pos_emb_->set_name("pos_emb");
    }
    if (config.type_vocab_size > 0) {
      type_emb_ = std::make_unique<Embedding>(ctx, config.type_vocab_size, config.d_model, rng);
      type_emb_->set_name("type_emb");
    }
  }
  TransformerBlockSpec block_spec;
  fill_transformer_block_spec(block_spec, built);
  const bool rope = built.positional == PositionalEncoding::Rope;

  const int total_layers = config.num_layers + 2;
  const int keep_cuda = std::max(0, std::min(cuda_layers, total_layers));
  auto place_for = [keep_cuda](int index) { return index < keep_cuda ? Place::Cuda : Place::Cpu; };

  std::vector<std::unique_ptr<Layer>> layers;
  int layer_index = 0;
  for (int i = 0; i < config.num_layers; ++i) {
    ScopedPlace guard(place_for(layer_index++));
    auto block = std::make_unique<TransformerBlock>(ctx, block_spec, rng);
    block->set_name("blocks." + std::to_string(i));
    block_ptrs_.push_back(block.get());  // before the move
    layers.push_back(std::move(block));
  }
  {
    ScopedPlace guard(place_for(layer_index++));
    std::unique_ptr<Layer> final_ln;
    if (rope) {
      final_ln = std::make_unique<RMSNorm>(ctx, config.d_model, config.rms_eps);
    } else {
      final_ln = std::make_unique<LayerNorm>(ctx, config.d_model);
    }
    final_ln->set_name("final_ln");
    final_ln_ptr_ = final_ln.get();
    layers.push_back(std::move(final_ln));
  }
  {
    ScopedPlace guard(place_for(layer_index++));
    auto lm_head = std::make_unique<Linear>(ctx, config.d_model, config.vocab_size, built.lm_head_bias, rng);
    lm_head->set_name("lm_head");
    lm_head_ptr_ = lm_head.get();
    layers.push_back(std::move(lm_head));
  }
  network_ = Network(ctx, Family::Transformer, std::move(layers), built);
}

const Tensor& Transformer::forward(const IndexTensor& tokens) { return forward_tokens(tokens, nullptr); }

const Tensor& Transformer::forward(const IndexTensor& tokens, const IndexTensor& type_ids) {
  if (!type_emb_) throw std::invalid_argument("type_ids");
  if (type_ids.shape() != tokens.shape()) throw std::invalid_argument("type_ids");
  return forward_tokens(tokens, &type_ids);
}

const Tensor& Transformer::forward_tokens(const IndexTensor& tokens, const IndexTensor* type_ids) {
  if (tokens.shape().size() != 2) throw std::invalid_argument("tokens");
  if (type_ids != nullptr && !type_emb_) throw std::invalid_argument("type_ids");
  const int n = tokens.shape()[0];
  const int t = tokens.shape()[1];
  if (t > transformer_config(*network_).max_seq_len) throw std::invalid_argument("max_seq_len");

  const Tensor& tok = tok_emb_->forward_indices(tokens);
  const Tensor* pos = nullptr;
  if (pos_emb_) {
    if (!pos_ids_ || pos_ids_->shape()[0] != n || pos_ids_->shape()[1] != t) {
      pos_ids_.emplace(*ctx_, std::vector<int>{n, t});
      std::vector<int64_t> host(static_cast<size_t>(pos_ids_->numel()));
      for (int row = 0; row < n; ++row) {
        for (int col = 0; col < t; ++col) {
          host[static_cast<size_t>(row) * static_cast<size_t>(t) + static_cast<size_t>(col)] = col;
        }
      }
      copy_ids(*pos_ids_, host, *ctx_);
    }
    pos = &pos_emb_->forward_indices(*pos_ids_);
  }
  const Tensor* typ = nullptr;
  if (type_emb_) {
    const IndexTensor* ids = type_ids;
    if (ids == nullptr) {
      if (!type_zero_ || type_zero_->shape()[0] != n || type_zero_->shape()[1] != t) {
        type_zero_.emplace(*ctx_, std::vector<int>{n, t});
        copy_ids(*type_zero_, std::vector<int64_t>(static_cast<size_t>(type_zero_->numel()), 0), *ctx_);
      }
      ids = &*type_zero_;
    }
    typ = &type_emb_->forward_indices(*ids);
  }
  const Tensor& x = add_embeddings(*ctx_, tok, pos, typ, embedded_, embedded_pair_);
  const Tensor& logits = network_->forward(x);
  forwarded_ = true;
  used_embeddings_ = true;
  return logits;
}

void Transformer::reset_generate_state(GenerateState& st, int batch, int t_max) {
  // Cache owns Tensors, so it is not default-constructible and vector::resize cannot build it.
  std::vector<MultiHeadAttention::Cache> caches;
  caches.reserve(block_ptrs_.size());
  for (TransformerBlock* block : block_ptrs_) {
    const Place p = block->place();
    MultiHeadAttention::Cache cache{Tensor(*ctx_, {1, 1, 1, 1}, DType::Float32, p),
                                    Tensor(*ctx_, {1, 1, 1, 1}, DType::Float32, p), 0};
    block->attn().reset_cache(cache, batch, t_max);
    caches.push_back(std::move(cache));
  }
  st.layer_caches = std::move(caches);
  st.t = 0;
}

const Tensor& Transformer::decode_step(const IndexTensor& next_ids, GenerateState& st) {
  if (!transformer_config(*network_).causal) throw std::invalid_argument("causal");
  if (training()) throw std::invalid_argument("decode_step");
  if (&next_ids.context() != ctx_ || next_ids.shape().size() != 2 || next_ids.shape()[1] != 1) {
    throw std::invalid_argument("next_ids");
  }
  const int n = next_ids.shape()[0];
  if (st.layer_caches.size() != block_ptrs_.size()) throw std::invalid_argument("cache");
  for (const MultiHeadAttention::Cache& cache : st.layer_caches) {
    if (cache.k.rank() != 4 || cache.k.shape()[0] != n) throw std::invalid_argument("cache");
  }

  if (st.t >= transformer_config(*network_).max_seq_len) throw std::invalid_argument("max_seq_len");

  const Tensor& tok = tok_emb_->forward_indices(next_ids);
  const Tensor* pos = nullptr;
  if (pos_emb_) {
    if (!pos_step_ids_ || pos_step_ids_->shape()[0] != n || pos_step_ids_->shape()[1] != 1) {
      pos_step_ids_.emplace(*ctx_, std::vector<int>{n, 1});
    }
    copy_ids(*pos_step_ids_, std::vector<int64_t>(static_cast<size_t>(n), static_cast<int64_t>(st.t)), *ctx_);
    pos = &pos_emb_->forward_indices(*pos_step_ids_);
  }
  const Tensor* typ = nullptr;
  if (type_emb_) {
    if (!type_step_ids_ || type_step_ids_->shape()[0] != n || type_step_ids_->shape()[1] != 1) {
      type_step_ids_.emplace(*ctx_, std::vector<int>{n, 1});
      copy_ids(*type_step_ids_, std::vector<int64_t>(static_cast<size_t>(n), 0), *ctx_);
    }
    typ = &type_emb_->forward_indices(*type_step_ids_);
  }
  const Tensor* x = &add_embeddings(*ctx_, tok, pos, typ, embedded_step_, embedded_step_pair_);

  for (size_t i = 0; i < block_ptrs_.size(); ++i) {
    if (x->place() != block_ptrs_[i]->place()) {
      stage_to(*x, block_ptrs_[i]->place(), step_hop_);
      x = &*step_hop_;
    }
    if (st.layer_caches[i].k.place() != block_ptrs_[i]->place()) {
      st.layer_caches[i].k.migrate(block_ptrs_[i]->place());
      st.layer_caches[i].v.migrate(block_ptrs_[i]->place());
    }
    x = &block_ptrs_[i]->forward_cached(*x, st.layer_caches[i]);
  }
  if (x->place() != final_ln_ptr_->place()) {
    stage_to(*x, final_ln_ptr_->place(), step_hop_);
    x = &*step_hop_;
  }
  const Tensor* y = &final_ln_ptr_->forward(*x);
  if (y->place() != lm_head_ptr_->place()) {
    stage_to(*y, lm_head_ptr_->place(), step_hop_);
    y = &*step_hop_;
  }
  const Tensor& logits = lm_head_ptr_->forward(*y);
  st.t += 1;
  return logits;
}

const Tensor& Transformer::prefill(const IndexTensor& prompt_ids, GenerateState& st, int t_max) {
  if (!transformer_config(*network_).causal) throw std::invalid_argument("causal");
  if (prompt_ids.shape().size() != 2) throw std::invalid_argument("prompt_ids");
  const int n = prompt_ids.shape()[0];
  const int t_prompt = prompt_ids.shape()[1];
  if (t_prompt > t_max) throw std::invalid_argument("t_max");
  reset_generate_state(st, n, t_max);

  prompt_ids.context().synchronize();
  std::vector<int64_t> host(static_cast<size_t>(prompt_ids.numel()));
  check_cuda(cudaMemcpy(host.data(), prompt_ids.data(), host.size() * sizeof(int64_t),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy");

  IndexTensor column(*ctx_, {n, 1});
  const Tensor* logits = nullptr;
  for (int t = 0; t < t_prompt; ++t) {
    std::vector<int64_t> ids(static_cast<size_t>(n));
    for (int row = 0; row < n; ++row) {
      ids[static_cast<size_t>(row)] =
          host[static_cast<size_t>(row) * static_cast<size_t>(t_prompt) + static_cast<size_t>(t)];
    }
    column.copy_from_host(ids.data(), column.numel());
    // copy_from_host is async; the local buffer has to stay alive until it finishes.
    ctx_->synchronize();
    logits = &decode_step(column, st);
  }
  return *logits;
}

const Tensor& Transformer::forward(const Tensor& embeddings) {
  const TransformerConfig& config = transformer_config(*network_);
  if (embeddings.rank() != 3 || embeddings.shape().back() != config.d_model) {
    throw std::invalid_argument("embeddings");
  }
  const Tensor& logits = network_->forward(embeddings);
  forwarded_ = true;
  used_embeddings_ = false;
  return logits;
}

const Tensor& Transformer::backward(const Tensor& grad_logits) {
  if (!forwarded_) throw Error("Transformer backward without forward");
  const Tensor& grad_x = network_->backward(grad_logits);
  if (used_embeddings_) {
    const Tensor* grad_emb = &grad_x;
    if (grad_emb->place() != tok_emb_->place()) {
      stage_to(*grad_emb, tok_emb_->place(), emb_grad_hop_);
      grad_emb = &*emb_grad_hop_;
    }
    tok_emb_->backward(*grad_emb);
    if (pos_emb_) pos_emb_->backward(*grad_emb);
    if (type_emb_) type_emb_->backward(*grad_emb);
  }
  return grad_x;
}

void Transformer::zero_grad() {
  tok_emb_->zero_grad();
  if (pos_emb_) pos_emb_->zero_grad();
  if (type_emb_) type_emb_->zero_grad();
  network_->zero_grad();
}

void Transformer::train() {
  tok_emb_->set_training(true);
  if (pos_emb_) pos_emb_->set_training(true);
  if (type_emb_) type_emb_->set_training(true);
  network_->train();
}

void Transformer::eval() {
  tok_emb_->set_training(false);
  if (pos_emb_) pos_emb_->set_training(false);
  if (type_emb_) type_emb_->set_training(false);
  network_->eval();
}

bool Transformer::training() const { return network_->training(); }

std::vector<NamedParam> Transformer::parameters() const {
  std::vector<NamedParam> params;
  for (NamedParam param : tok_emb_->parameters()) {
    param.name = join_name(tok_emb_->name(), param.name);
    params.push_back(param);
  }
  if (pos_emb_) {
    for (NamedParam param : pos_emb_->parameters()) {
      param.name = join_name(pos_emb_->name(), param.name);
      params.push_back(param);
    }
  }
  if (type_emb_) {
    for (NamedParam param : type_emb_->parameters()) {
      param.name = join_name(type_emb_->name(), param.name);
      params.push_back(param);
    }
  }
  const std::vector<NamedParam> trunk = network_->parameters();
  params.insert(params.end(), trunk.begin(), trunk.end());
  return params;
}

const Network& Transformer::network() const { return *network_; }

void Transformer::set_cuda_layers(int count) {
  if (!network_) throw Error("cuda layers");
  network_->set_cuda_layers(count);
  if (count == 0) {
    set_embedding_place(Place::Cpu);
  } else if (count == network_->layer_count()) {
    set_embedding_place(Place::Cuda);
  }
  step_hop_.reset();
  emb_grad_hop_.reset();
}

int Transformer::cuda_layers() const {
  if (!network_) throw Error("cuda layers");
  return network_->cuda_layers();
}

Place Transformer::embedding_place() const {
  if (!tok_emb_) throw Error("cuda layers");
  return tok_emb_->place();
}

void Transformer::set_embedding_place(Place place) {
  if (!tok_emb_) throw Error("cuda layers");
  const Place old = tok_emb_->place();
  if (old == place) return;
  tok_emb_->set_place(place);
  if (pos_emb_) pos_emb_->set_place(place);
  if (type_emb_) type_emb_->set_place(place);
  embedded_.reset();
  embedded_pair_.reset();
  embedded_step_.reset();
  embedded_step_pair_.reset();
  step_hop_.reset();
  emb_grad_hop_.reset();
  if (old == Place::Cuda && place == Place::Cpu) ctx_->release_scratch();
}

int Transformer::auto_split(bool for_training) {
  if (!network_) throw Error("cuda layers");
  const TransformerConfig& cfg = transformer_config(*network_);
  const BudgetMode mode = for_training ? BudgetMode::TrainAdamW : BudgetMode::Inference;

  // Include CUDA bytes currently held by this Transformer in the available budget
  // so re-planning sees total budget available to this model.
  size_t current_cuda = 0;
  for (const NamedParam& p : parameters()) {
    if (p.value->place() == Place::Cuda) current_cuda += p.value->bytes();
    if (p.grad && !p.grad->is_lazy_zero() && p.grad->place() == Place::Cuda) {
      current_cuda += p.grad->bytes();
    }
  }
  const size_t saved_limit = ctx_->cuda_memory_limit();
  const size_t saved_reserve = ctx_->cuda_memory_reserve();
  // Plan with a temporary effective budget equal to available + current_cuda.
  TransformerPlan plan;
  if (ctx_->cuda_layers_override() >= 0) {
    plan = plan_transformer(*ctx_, cfg, mode);
  } else {
    const size_t eff_budget = ctx_->available_cuda_bytes() + current_cuda;
    const size_t bpp = bytes_per_param(mode);
    const TransformerConfig built = apply_bias_flags(cfg);
    const int L = built.num_layers;
    const int total = L + 2;
    const LayerCost blk = transformer_block_cost(built);
    const bool rope = built.positional == PositionalEncoding::Rope;
    const size_t fln_p = rope ? static_cast<size_t>(built.d_model) : 2u * static_cast<size_t>(built.d_model);
    const size_t head_w = static_cast<size_t>(built.vocab_size) * static_cast<size_t>(built.d_model);
    const size_t head_p = head_w + (built.lm_head_bias ? static_cast<size_t>(built.vocab_size) : 0u);
    const size_t emb_cost = transformer_embedding_params(built) * bpp;
    const size_t blk_cost = blk.params * bpp;
    const size_t fln_cost = fln_p * bpp;
    const size_t head_cost = head_p * bpp;
    const size_t blk_arena = bf16_stage_bytes(*ctx_, blk.largest_weight_numel);
    const size_t head_arena = std::max(blk_arena, bf16_stage_bytes(*ctx_, head_w));
    const size_t all_blocks = static_cast<size_t>(L) * blk_cost;

    if (emb_cost + all_blocks + fln_cost + head_cost + head_arena <= eff_budget) {
      plan = TransformerPlan{Place::Cuda, total};
    } else if (emb_cost + all_blocks + fln_cost + blk_arena <= eff_budget) {
      plan = TransformerPlan{Place::Cuda, L + 1};
    } else {
      int k_with_emb = 0;
      if (emb_cost + blk_arena <= eff_budget && blk_cost > 0) {
        k_with_emb = static_cast<int>(
            std::min<size_t>(static_cast<size_t>(L), (eff_budget - emb_cost - blk_arena) / blk_cost));
      }
      int k_no_emb = 0;
      if (blk_arena <= eff_budget && blk_cost > 0) {
        k_no_emb = static_cast<int>(
            std::min<size_t>(static_cast<size_t>(L), (eff_budget - blk_arena) / blk_cost));
      }
      if (k_no_emb == 0) {
        plan = TransformerPlan{Place::Cpu, 0};
      } else if (k_with_emb == k_no_emb) {
        plan = TransformerPlan{Place::Cuda, k_with_emb};
      } else {
        int k = k_no_emb;
        if (k == L && all_blocks + fln_cost + blk_arena <= eff_budget) {
          k = L + 1;
          if (all_blocks + fln_cost + head_cost + head_arena <= eff_budget) k = L + 2;
        }
        plan = TransformerPlan{Place::Cpu, k};
      }
    }
  }
  (void)saved_limit;
  (void)saved_reserve;

  // Move off GPU before moving onto GPU so peak VRAM never spikes.
  if (plan.embedding_place == Place::Cpu) set_embedding_place(Place::Cpu);
  if (plan.cuda_layers < network_->cuda_layers()) network_->set_cuda_layers(plan.cuda_layers);
  if (plan.embedding_place == Place::Cuda) set_embedding_place(Place::Cuda);
  if (plan.cuda_layers > network_->cuda_layers()) network_->set_cuda_layers(plan.cuda_layers);
  step_hop_.reset();
  emb_grad_hop_.reset();
  return network_->cuda_layers();
}

}  // namespace nn
