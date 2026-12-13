#pragma once

#include "nn/config.hpp"
#include "nn/context.hpp"
#include "nn/place.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nn {

enum class BudgetMode : uint8_t {
  Inference = 0,
  TrainSgd = 1,
  TrainAdamW = 2,
};

struct LayerCost {
  size_t params = 0;
  size_t largest_weight_numel = 0;
  bool cpu_supported = true;
};

struct TransformerPlan {
  Place embedding_place = Place::Cuda;
  int cuda_layers = 0;  // prefix of trunk layers (blocks.0..L-1, final_ln, lm_head)
};

inline size_t bytes_per_param(BudgetMode mode) {
  switch (mode) {
    case BudgetMode::Inference:
      return 4u;  // weights only (grads are lazy-zero)
    case BudgetMode::TrainSgd:
      return 12u;  // weight + grad + velocity
    case BudgetMode::TrainAdamW:
      return 16u;  // weight + grad + m + v
  }
  return 4u;
}

inline BudgetMode default_budget_mode(const Context& ctx) {
  return ctx.training_budget() ? BudgetMode::TrainAdamW : BudgetMode::Inference;
}

inline size_t bf16_stage_bytes(const Context& ctx, size_t largest_weight_numel) {
  if (ctx.activation_dtype() != DType::BFloat16) return 0;
  return largest_weight_numel * 2u;
}

inline int plan_network_layers(const Context& ctx, const std::vector<LayerCost>& layers, BudgetMode mode) {
  const int total = static_cast<int>(layers.size());
  int min_cuda = 0;
  for (int i = 0; i < total; ++i) {
    if (!layers[static_cast<size_t>(i)].cpu_supported) min_cuda = i + 1;
  }
  if (ctx.cuda_layers_override() >= 0) {
    return std::max(min_cuda, std::min(ctx.cuda_layers_override(), total));
  }
  if (!ctx.auto_split()) return total;

  const size_t budget = ctx.available_cuda_bytes();
  const size_t bpp = bytes_per_param(mode);
  size_t used = 0;
  size_t arena = 0;
  int keep = min_cuda;
  for (int i = 0; i < total; ++i) {
    const LayerCost& c = layers[static_cast<size_t>(i)];
    const size_t next_used = used + c.params * bpp;
    const size_t next_arena = std::max(arena, bf16_stage_bytes(ctx, c.largest_weight_numel));
    if (i < min_cuda) {
      used = next_used;
      arena = next_arena;
      continue;
    }
    if (next_used + next_arena <= budget) {
      used = next_used;
      arena = next_arena;
      keep = i + 1;
    } else {
      break;
    }
  }
  return keep;
}

inline size_t transformer_embedding_params(const TransformerConfig& cfg) {
  size_t n = static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(cfg.d_model);
  if (cfg.positional == PositionalEncoding::LearnedAbsolute) {
    n += static_cast<size_t>(cfg.max_seq_len) * static_cast<size_t>(cfg.d_model);
  }
  if (cfg.type_vocab_size > 0) {
    n += static_cast<size_t>(cfg.type_vocab_size) * static_cast<size_t>(cfg.d_model);
  }
  return n;
}

inline LayerCost transformer_block_cost(const TransformerConfig& built) {
  const int head_dim = built.head_dim == 0 ? built.d_model / built.num_heads : built.head_dim;
  const int kv = built.num_kv_heads == 0 ? built.num_heads : built.num_kv_heads;
  const size_t d = static_cast<size_t>(built.d_model);
  const size_t q_dim = static_cast<size_t>(built.num_heads) * static_cast<size_t>(head_dim);
  const size_t kv_dim = static_cast<size_t>(kv) * static_cast<size_t>(head_dim);
  const bool rope = built.positional == PositionalEncoding::Rope;
  const size_t norm_p = rope ? d : 2u * d;
  const size_t qk_norm_p = built.qk_norm ? 2u * static_cast<size_t>(head_dim) : 0u;
  const bool qkv_bias = built.split_bias ? built.qkv_bias : built.bias;
  const bool out_bias = built.split_bias ? built.attn_out_bias : built.bias;
  const bool mlp_bias = built.split_bias ? built.mlp_bias : built.bias;
  const size_t fc1_out =
      built.activation == TransformerActivation::SwiGLU ? static_cast<size_t>(built.d_ff) * 2u
                                                        : static_cast<size_t>(built.d_ff);
  const size_t d_ff = static_cast<size_t>(built.d_ff);

  size_t params = 2u * norm_p + qk_norm_p;
  params += q_dim * d + 2u * kv_dim * d + d * q_dim;
  if (qkv_bias) params += q_dim + 2u * kv_dim;
  if (out_bias) params += d;
  params += fc1_out * d + d * d_ff;
  if (mlp_bias) params += fc1_out + d;

  const size_t largest = std::max({q_dim * d, kv_dim * d, fc1_out * d, d * d_ff});
  return LayerCost{params, largest, true};
}

inline std::vector<LayerCost> transformer_trunk_costs(const TransformerConfig& built) {
  std::vector<LayerCost> costs;
  costs.reserve(static_cast<size_t>(built.num_layers) + 2u);
  const LayerCost blk = transformer_block_cost(built);
  for (int i = 0; i < built.num_layers; ++i) costs.push_back(blk);
  const bool rope = built.positional == PositionalEncoding::Rope;
  const size_t fln_p = rope ? static_cast<size_t>(built.d_model) : 2u * static_cast<size_t>(built.d_model);
  costs.push_back(LayerCost{fln_p, 0, true});
  const size_t head_w = static_cast<size_t>(built.vocab_size) * static_cast<size_t>(built.d_model);
  const size_t head_p = head_w + (built.lm_head_bias ? static_cast<size_t>(built.vocab_size) : 0u);
  costs.push_back(LayerCost{head_p, head_w, true});
  return costs;
}

inline TransformerPlan plan_transformer(const Context& ctx, const TransformerConfig& config, BudgetMode mode) {
  const TransformerConfig built = apply_bias_flags(config);
  const int L = built.num_layers;
  const int total = L + 2;
  const size_t bpp = bytes_per_param(mode);
  const size_t emb_cost = transformer_embedding_params(built) * bpp;

  if (ctx.cuda_layers_override() >= 0) {
    const int k = std::min(ctx.cuda_layers_override(), total);
    if (k == 0) return TransformerPlan{Place::Cpu, 0};
    if (ctx.cuda_memory_limit() > 0 && emb_cost > ctx.available_cuda_bytes()) {
      return TransformerPlan{Place::Cpu, k};
    }
    return TransformerPlan{Place::Cuda, k};
  }
  if (!ctx.auto_split()) {
    return TransformerPlan{Place::Cuda, total};
  }

  const size_t budget = ctx.available_cuda_bytes();
  const LayerCost blk = transformer_block_cost(built);
  const bool rope = built.positional == PositionalEncoding::Rope;
  const size_t fln_p = rope ? static_cast<size_t>(built.d_model) : 2u * static_cast<size_t>(built.d_model);
  const size_t head_w = static_cast<size_t>(built.vocab_size) * static_cast<size_t>(built.d_model);
  const size_t head_p = head_w + (built.lm_head_bias ? static_cast<size_t>(built.vocab_size) : 0u);

  const size_t blk_cost = blk.params * bpp;
  const size_t fln_cost = fln_p * bpp;
  const size_t head_cost = head_p * bpp;
  const size_t blk_arena = bf16_stage_bytes(ctx, blk.largest_weight_numel);
  const size_t head_arena = std::max(blk_arena, bf16_stage_bytes(ctx, head_w));
  const size_t all_blocks = static_cast<size_t>(L) * blk_cost;

  // 1. Entire model fits on GPU.
  if (emb_cost + all_blocks + fln_cost + head_cost + head_arena <= budget) {
    return TransformerPlan{Place::Cuda, total};
  }
  // 2. Embeddings + all transformer blocks + final norm fit; only lm_head spills to CPU.
  if (emb_cost + all_blocks + fln_cost + blk_arena <= budget) {
    return TransformerPlan{Place::Cuda, L + 1};
  }

  // 3. Blocks must be split across GPU and CPU.
  int k_with_emb = 0;
  if (emb_cost + blk_arena <= budget && blk_cost > 0) {
    k_with_emb = static_cast<int>(std::min<size_t>(static_cast<size_t>(L), (budget - emb_cost - blk_arena) / blk_cost));
  }
  int k_no_emb = 0;
  if (blk_arena <= budget && blk_cost > 0) {
    k_no_emb = static_cast<int>(std::min<size_t>(static_cast<size_t>(L), (budget - blk_arena) / blk_cost));
  }
  if (k_no_emb == 0) {
    return TransformerPlan{Place::Cpu, 0};
  }
  if (k_with_emb == k_no_emb) {
    return TransformerPlan{Place::Cuda, k_with_emb};
  }
  // Putting the zero-FLOP embedding lookup on CPU frees VRAM for more compute blocks on GPU.
  int k = k_no_emb;
  if (k == L && all_blocks + fln_cost + blk_arena <= budget) {
    k = L + 1;
    if (all_blocks + fln_cost + head_cost + head_arena <= budget) {
      k = L + 2;
    }
  }
  return TransformerPlan{Place::Cpu, k};
}

}  // namespace nn
