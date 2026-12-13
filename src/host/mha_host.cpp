#include "nn/layers/multi_head_attention.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "ensure.hpp"
#include "gemm_cpu.hpp"
#include "kernels.hpp"
#include "nn/error.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nn {
namespace {

constexpr float kMask = -1.0e9f;

void split_heads_cpu(Context& ctx, float* dst, const float* src, int batch_n, int time, int heads,
                     int dh) {
  const int64_t total_vecs = static_cast<int64_t>(batch_n) * time * heads;
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(dh, 1));
  pool_of(ctx).parallel_for(total_vecs, grain, [&](int64_t v0, int64_t v1) {
    for (int64_t v = v0; v < v1; ++v) {
      const int64_t h = v % heads;
      const int64_t t = (v / heads) % time;
      const int64_t b = v / (static_cast<int64_t>(heads) * time);
      const int64_t dst_vec = (b * heads + h) * time + t;
      std::memcpy(dst + dst_vec * dh, src + v * dh, static_cast<size_t>(dh) * sizeof(float));
    }
  });
}

void merge_heads_cpu(Context& ctx, float* dst, const float* src, int batch_n, int time, int heads,
                     int dh) {
  const int64_t total_vecs = static_cast<int64_t>(batch_n) * time * heads;
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(dh, 1));
  pool_of(ctx).parallel_for(total_vecs, grain, [&](int64_t v0, int64_t v1) {
    for (int64_t v = v0; v < v1; ++v) {
      const int64_t h = v % heads;
      const int64_t t = (v / heads) % time;
      const int64_t b = v / (static_cast<int64_t>(heads) * time);
      const int64_t src_vec = (b * heads + h) * time + t;
      std::memcpy(dst + v * dh, src + src_vec * dh, static_cast<size_t>(dh) * sizeof(float));
    }
  });
}

void repeat_kv_cpu(Context& ctx, float* dst, const float* src, int batch_n, int time, int kv_heads,
                   int group, int dh) {
  const int heads = kv_heads * group;
  const int64_t head_elems = static_cast<int64_t>(time) * dh;
  const int64_t total_heads = static_cast<int64_t>(batch_n) * heads;
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int64_t>(head_elems, 1));
  pool_of(ctx).parallel_for(total_heads, grain, [&](int64_t h0, int64_t h1) {
    for (int64_t idx = h0; idx < h1; ++idx) {
      const int64_t b = idx / heads;
      const int64_t h = idx - b * heads;
      const int64_t hkv = h / group;
      std::memcpy(dst + idx * head_elems, src + (b * kv_heads + hkv) * head_elems,
                  static_cast<size_t>(head_elems) * sizeof(float));
    }
  });
}

void sum_kv_cpu(Context& ctx, float* dst, const float* src, int batch_n, int time, int kv_heads,
                int group, int dh) {
  const int heads = kv_heads * group;
  const int64_t head_elems = static_cast<int64_t>(time) * dh;
  const int64_t total_kv = static_cast<int64_t>(batch_n) * kv_heads;
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int64_t>(head_elems, 1));
  pool_of(ctx).parallel_for(total_kv, grain, [&](int64_t idx0, int64_t idx1) {
    for (int64_t idx = idx0; idx < idx1; ++idx) {
      const int64_t b = idx / kv_heads;
      const int64_t hkv = idx - b * kv_heads;
      float* out = dst + idx * head_elems;
      const float* first = src + (b * heads + hkv * group) * head_elems;
      std::memcpy(out, first, static_cast<size_t>(head_elems) * sizeof(float));
      for (int g = 1; g < group; ++g) {
        const float* add = src + (b * heads + hkv * group + g) * head_elems;
        for (int64_t e = 0; e < head_elems; ++e) out[e] += add[e];
      }
    }
  });
}

void rope_qk_cpu(Context& ctx, float* q, float* k, int batch_heads, int time, int dh, int pos0,
                 bool inverse, float base_theta) {
  const int pairs = dh / 2;
  const float neg_log_theta = -std::logf(base_theta);
  std::vector<float> inv_freq(static_cast<size_t>(pairs));
  for (int p = 0; p < pairs; ++p) {
    inv_freq[static_cast<size_t>(p)] =
        std::expf(neg_log_theta * (2.f * static_cast<float>(p) / static_cast<float>(dh)));
  }

  const int64_t total_vecs = static_cast<int64_t>(batch_heads) * time;
  const int64_t grain = std::max<int64_t>(1, 2048 / std::max(dh, 1));
  pool_of(ctx).parallel_for(total_vecs, grain, [&](int64_t v0, int64_t v1) {
    for (int64_t vec = v0; vec < v1; ++vec) {
      const int t = static_cast<int>(vec % time);
      const float pos = static_cast<float>(pos0 + t);
      float* qv = q + vec * dh;
      float* kv = k + vec * dh;
      if (inverse) {
        for (int p = 0; p < pairs; ++p) {
          const float theta = pos * inv_freq[static_cast<size_t>(p)];
          const float c = std::cosf(theta);
          const float s = std::sinf(theta);
          const int idx = p * 2;
          const float q0 = qv[idx];
          const float q1 = qv[idx + 1];
          const float k0 = kv[idx];
          const float k1 = kv[idx + 1];
          qv[idx] = q0 * c + q1 * s;
          qv[idx + 1] = -q0 * s + q1 * c;
          kv[idx] = k0 * c + k1 * s;
          kv[idx + 1] = -k0 * s + k1 * c;
        }
      } else {
        for (int p = 0; p < pairs; ++p) {
          const float theta = pos * inv_freq[static_cast<size_t>(p)];
          const float c = std::cosf(theta);
          const float s = std::sinf(theta);
          const int idx = p * 2;
          const float q0 = qv[idx];
          const float q1 = qv[idx + 1];
          const float k0 = kv[idx];
          const float k1 = kv[idx + 1];
          qv[idx] = q0 * c - q1 * s;
          qv[idx + 1] = q0 * s + q1 * c;
          kv[idx] = k0 * c - k1 * s;
          kv[idx + 1] = k0 * s + k1 * c;
        }
      }
    }
  });
}

void causal_mask_cpu(Context& ctx, float* scores, int batch_heads, int time) {
  const int64_t rows = static_cast<int64_t>(batch_heads) * time;
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(time, 1));
  pool_of(ctx).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const int query = static_cast<int>(r % time);
      float* row = scores + r * time;
      for (int col = query + 1; col < time; ++col) row[col] = kMask;
    }
  });
}

void write_kv_f32_cpu(Context& ctx, float* dst, const float* src, int batch_heads, int t, int t_max,
                      int dh) {
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(dh, 1));
  pool_of(ctx).parallel_for(batch_heads, grain, [&](int64_t h0, int64_t h1) {
    for (int64_t h = h0; h < h1; ++h) {
      std::memcpy(dst + (h * static_cast<int64_t>(t_max) + t) * dh, src + h * dh,
                  static_cast<size_t>(dh) * sizeof(float));
    }
  });
}

void write_kv_bf16_cpu(Context& ctx, uint16_t* dst, const uint16_t* src, int batch_heads, int t,
                       int t_max, int dh) {
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(dh, 1));
  pool_of(ctx).parallel_for(batch_heads, grain, [&](int64_t h0, int64_t h1) {
    for (int64_t h = h0; h < h1; ++h) {
      std::memcpy(dst + (h * static_cast<int64_t>(t_max) + t) * dh, src + h * dh,
                  static_cast<size_t>(dh) * sizeof(uint16_t));
    }
  });
}

void softmax_rows_cpu(Context& ctx, float* out, const float* in, int64_t rows, int cols) {
  const int64_t grain = std::max<int64_t>(1, 2048 / std::max(cols, 1));
  pool_of(ctx).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* row_in = in + r * cols;
      float* row_out = out + r * cols;
      float max_v = -std::numeric_limits<float>::infinity();
      for (int c = 0; c < cols; ++c) {
        if (row_in[c] > max_v) max_v = row_in[c];
      }
      float sum = 0.f;
      for (int c = 0; c < cols; ++c) {
        const float e = std::expf(row_in[c] - max_v);
        row_out[c] = e;
        sum += e;
      }
      const float inv = 1.f / sum;
      for (int c = 0; c < cols; ++c) row_out[c] *= inv;
    }
  });
}

void softmax_backward_cpu(Context& ctx, float* ds, const float* probs, const float* dp,
                          int64_t rows, int cols, bool causal) {
  const int64_t grain = std::max<int64_t>(1, 4096 / std::max(cols, 1));
  pool_of(ctx).parallel_for(rows, grain, [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const int query = static_cast<int>(r % cols);
      const float* p = probs + r * cols;
      const float* g = dp + r * cols;
      float* out = ds + r * cols;
      float dot = 0.f;
      for (int c = 0; c < cols; ++c) dot += g[c] * p[c];
      for (int c = 0; c < cols; ++c) {
        out[c] = (causal && c > query) ? 0.f : p[c] * (g[c] - dot);
      }
    }
  });
}

void append_params(std::vector<NamedParam>& out, const Layer& layer, const char* prefix) {
  for (NamedParam param : layer.parameters()) {
    param.name = std::string(prefix) + param.name;
    out.push_back(param);
  }
}

Context* attention_context(Context& ctx, int d_model, int num_heads, int head_dim, int num_kv_heads,
                           bool use_rope, float rope_theta, float rms_eps) {
  if (d_model < 1 || num_heads < 1) throw Error("MultiHeadAttention size");
  const int dh = head_dim == 0 ? d_model / num_heads : head_dim;
  const int kv = num_kv_heads == 0 ? num_heads : num_kv_heads;
  if (head_dim == 0 && d_model % num_heads != 0) throw Error("MultiHeadAttention size");
  if (dh < 1 || kv < 1 || kv > num_heads || num_heads % kv != 0) {
    throw Error("MultiHeadAttention size");
  }
  if (dh > 0x7fffffff / num_heads || dh > 0x7fffffff / kv) throw Error("MultiHeadAttention size");
  if (use_rope && dh % 2 != 0) throw std::invalid_argument("use_rope");
  if (!(rope_theta > 0.f) || !std::isfinite(rope_theta)) throw std::invalid_argument("rope_theta");
  if (!(rms_eps > 0.f) || !std::isfinite(rms_eps)) throw std::invalid_argument("rms_eps");
  return &ctx;
}

}  // namespace







void MultiHeadAttention::lay_qkv_host(const Tensor& q, const Tensor& k, const Tensor& v, int time) {
  const int n = q.shape()[0];
  const int heads = num_heads_;
  const int kv = num_kv_heads_;
  const int group = heads / kv;
  const int dh = head_dim_;

  if (q_heads_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* q_src = stage_f32(*ctx_, q);
    float* q_dst = arena_f32(*ctx_, q_heads_->numel());
    split_heads_cpu(*ctx_, q_dst, q_src, n, time, heads, dh);
    keep_f32(*ctx_, *q_heads_, q_dst);
    if (q_norm_) q_heads_->copy_from(q_norm_->forward(*q_heads_));
    if (group == 1) {
      arena_reset(*ctx_);
      float* k_src = stage_f32(*ctx_, k);
      float* v_src = stage_f32(*ctx_, v);
      float* k_dst = arena_f32(*ctx_, k_heads_->numel());
      float* v_dst = arena_f32(*ctx_, v_heads_->numel());
      split_heads_cpu(*ctx_, k_dst, k_src, n, time, kv, dh);
      split_heads_cpu(*ctx_, v_dst, v_src, n, time, kv, dh);
      keep_f32(*ctx_, *k_heads_, k_dst);
      keep_f32(*ctx_, *v_heads_, v_dst);
      if (k_norm_) k_heads_->copy_from(k_norm_->forward(*k_heads_));
    } else {
      ensure_activation(k_kv_, *ctx_, {n, kv, time, dh});
      ensure_activation(v_kv_, *ctx_, {n, kv, time, dh});
      arena_reset(*ctx_);
      float* k_src = stage_f32(*ctx_, k);
      float* v_src = stage_f32(*ctx_, v);
      float* k_dst = arena_f32(*ctx_, k_kv_->numel());
      float* v_dst = arena_f32(*ctx_, v_kv_->numel());
      split_heads_cpu(*ctx_, k_dst, k_src, n, time, kv, dh);
      split_heads_cpu(*ctx_, v_dst, v_src, n, time, kv, dh);
      keep_f32(*ctx_, *k_kv_, k_dst);
      keep_f32(*ctx_, *v_kv_, v_dst);
      if (k_norm_) k_kv_->copy_from(k_norm_->forward(*k_kv_));
      arena_reset(*ctx_);
      float* k_packed = stage_f32(*ctx_, *k_kv_);
      float* v_packed = stage_f32(*ctx_, *v_kv_);
      float* k_rep = arena_f32(*ctx_, k_heads_->numel());
      float* v_rep = arena_f32(*ctx_, v_heads_->numel());
      repeat_kv_cpu(*ctx_, k_rep, k_packed, n, time, kv, group, dh);
      repeat_kv_cpu(*ctx_, v_rep, v_packed, n, time, kv, group, dh);
      keep_f32(*ctx_, *k_heads_, k_rep);
      keep_f32(*ctx_, *v_heads_, v_rep);
    }
    return;
  }

  split_heads_cpu(*ctx_, q_heads_->data(), q.data(), n, time, heads, dh);
  if (q_norm_) q_heads_->copy_from(q_norm_->forward(*q_heads_));
  if (group == 1) {
    split_heads_cpu(*ctx_, k_heads_->data(), k.data(), n, time, kv, dh);
    split_heads_cpu(*ctx_, v_heads_->data(), v.data(), n, time, kv, dh);
    if (k_norm_) k_heads_->copy_from(k_norm_->forward(*k_heads_));
  } else {
    ensure_activation(k_kv_, *ctx_, {n, kv, time, dh});
    ensure_activation(v_kv_, *ctx_, {n, kv, time, dh});
    split_heads_cpu(*ctx_, k_kv_->data(), k.data(), n, time, kv, dh);
    split_heads_cpu(*ctx_, v_kv_->data(), v.data(), n, time, kv, dh);
    if (k_norm_) k_kv_->copy_from(k_norm_->forward(*k_kv_));
    repeat_kv_cpu(*ctx_, k_heads_->data(), k_kv_->data(), n, time, kv, group, dh);
    repeat_kv_cpu(*ctx_, v_heads_->data(), v_kv_->data(), n, time, kv, group, dh);
  }
}

const Tensor& MultiHeadAttention::forward_host(const Tensor& input) {
  const std::vector<int>& shape = input.shape();
  if (shape.size() != 3 || shape[2] != d_model_) throw Error("MultiHeadAttention input shape");
  cached_forward_ = false;
  const int n = shape[0];
  const int time = shape[1];
  const int heads = num_heads_;
  const int dh = head_dim_;
  const int batch = n * heads;
  const std::vector<int> heads_shape = {n, heads, time, dh};
  const std::vector<int> score_shape = {n, heads, time, time};
  const std::vector<int> merged_shape = {n, time, q_dim_};

  ensure_activation(q_heads_, *ctx_, heads_shape);
  ensure_activation(k_heads_, *ctx_, heads_shape);
  ensure_activation(v_heads_, *ctx_, heads_shape);
  ensure_activation(scores_, *ctx_, score_shape);
  ensure_activation(attn_, *ctx_, score_shape);
  ensure_activation(context_, *ctx_, heads_shape);
  ensure_activation(merged_, *ctx_, merged_shape);
  ensure_activation(output_, *ctx_, shape);

  const float scale = 1.f / std::sqrt(static_cast<float>(dh));
  const int64_t stride_qk = static_cast<int64_t>(time) * dh;
  const int64_t stride_s = static_cast<int64_t>(time) * time;

  if (output_->dtype() == DType::BFloat16) {
    lay_qkv_host(q_->forward(input), k_->forward(input), v_->forward(input), time);
    if (use_rope_) {
      arena_reset(*ctx_);
      float* qf = stage_f32(*ctx_, *q_heads_);
      float* kf = stage_f32(*ctx_, *k_heads_);
      rope_qk_cpu(*ctx_, qf, kf, batch, time, dh, 0, false, rope_theta_);
      keep_f32(*ctx_, *q_heads_, qf);
      keep_f32(*ctx_, *k_heads_, kf);
    }
    arena_reset(*ctx_);
    gemm_nt_bf16(*ctx_, scores_->bf16_data(), true, stage_bf16(*ctx_, *q_heads_),
                 stage_bf16(*ctx_, *k_heads_), time, time, dh, batch, time, dh, dh, stride_s,
                 stride_qk, stride_qk, scale, 0.f);
    if (causal_) {
      arena_reset(*ctx_);
      float* scores = stage_f32(*ctx_, *scores_);
      causal_mask_cpu(*ctx_, scores, batch, time);
      keep_f32(*ctx_, *scores_, scores);
    }
    {
      arena_reset(*ctx_);
      float* scores = stage_f32(*ctx_, *scores_);
      float* attn = arena_f32(*ctx_, attn_->numel());
      softmax_rows_cpu(*ctx_, attn, scores, static_cast<int64_t>(batch) * time, time);
      keep_f32(*ctx_, *attn_, attn);
    }
    arena_reset(*ctx_);
    gemm_nn_bf16(*ctx_, context_->bf16_data(), true, stage_bf16(*ctx_, *attn_),
                 stage_bf16(*ctx_, *v_heads_), time, dh, time, batch, dh, time, dh, stride_qk,
                 stride_s, stride_qk, 1.f, 0.f);
    {
      arena_reset(*ctx_);
      float* ctx_f = stage_f32(*ctx_, *context_);
      float* merged = arena_f32(*ctx_, merged_->numel());
      merge_heads_cpu(*ctx_, merged, ctx_f, n, time, heads, dh);
      keep_f32(*ctx_, *merged_, merged);
    }
    output_->copy_from(out_->forward(*merged_));
    return *output_;
  }

  lay_qkv_host(q_->forward(input), k_->forward(input), v_->forward(input), time);
  if (use_rope_) {
    rope_qk_cpu(*ctx_, q_heads_->data(), k_heads_->data(), batch, time, dh, 0, false, rope_theta_);
  }
  gemm_strided_batched_f32(*ctx_, false, true, time, time, dh, batch, scale, q_heads_->data(), dh,
                           stride_qk, k_heads_->data(), dh, stride_qk, 0.f, scores_->data(), time,
                           stride_s);
  if (causal_) causal_mask_cpu(*ctx_, scores_->data(), batch, time);
  softmax_rows_cpu(*ctx_, attn_->data(), scores_->data(), static_cast<int64_t>(batch) * time, time);
  gemm_strided_batched_f32(*ctx_, false, false, time, dh, time, batch, 1.f, attn_->data(), time,
                           stride_s, v_heads_->data(), dh, stride_qk, 0.f, context_->data(), dh,
                           stride_qk);
  merge_heads_cpu(*ctx_, merged_->data(), context_->data(), n, time, heads, dh);
  output_->copy_from(out_->forward(*merged_));
  return *output_;
}



const Tensor& MultiHeadAttention::forward_cached_host(const Tensor& x_t, Cache& cache) {
  if (&x_t.context() != ctx_ || x_t.rank() != 3 || x_t.shape()[1] != 1 ||
      x_t.shape()[2] != d_model_) {
    throw std::invalid_argument("x_t");
  }
  const int n = x_t.shape()[0];
  const int heads = num_heads_;
  const int dh = head_dim_;
  const std::vector<int>& k_shape = cache.k.shape();
  if (&cache.k.context() != ctx_ || &cache.v.context() != ctx_ || cache.k.rank() != 4 ||
      cache.v.shape() != k_shape || k_shape[0] != n || k_shape[1] != heads || k_shape[3] != dh ||
      cache.t < 0 || cache.t >= k_shape[2]) {
    throw std::invalid_argument("cache");
  }
  cached_forward_ = true;

  const int t = cache.t;
  const int t_max = k_shape[2];
  const int tk = t + 1;
  constexpr int tq = 1;
  const int batch = n * heads;
  const std::vector<int> q_shape = {n, heads, tq, dh};
  const std::vector<int> score_shape = {n, heads, tq, tk};
  const std::vector<int> flat_shape = x_t.shape();
  const std::vector<int> merged_shape = {n, tq, q_dim_};

  ensure_activation(q_heads_, *ctx_, q_shape);
  ensure_activation(k_heads_, *ctx_, q_shape);
  ensure_activation(v_heads_, *ctx_, q_shape);
  ensure_activation(scores_, *ctx_, score_shape);
  ensure_activation(attn_, *ctx_, score_shape);
  ensure_activation(context_, *ctx_, q_shape);
  ensure_activation(merged_, *ctx_, merged_shape);
  ensure_activation(output_, *ctx_, flat_shape);

  const float scale = 1.f / std::sqrt(static_cast<float>(dh));
  const int64_t stride_k = static_cast<int64_t>(t_max) * dh;
  const int64_t stride_q = static_cast<int64_t>(tq) * dh;
  const int64_t stride_s = static_cast<int64_t>(tq) * tk;

  if (output_->dtype() == DType::BFloat16) {
    lay_qkv_host(q_->forward(x_t), k_->forward(x_t), v_->forward(x_t), tq);
    if (use_rope_) {
      arena_reset(*ctx_);
      float* qf = stage_f32(*ctx_, *q_heads_);
      float* kf = stage_f32(*ctx_, *k_heads_);
      rope_qk_cpu(*ctx_, qf, kf, batch, tq, dh, t, false, rope_theta_);
      keep_f32(*ctx_, *q_heads_, qf);
      keep_f32(*ctx_, *k_heads_, kf);
    }
    if (cache.k.dtype() == DType::BFloat16) {
      write_kv_bf16_cpu(*ctx_, cache.k.bf16_data(), k_heads_->bf16_data(), batch, t, t_max, dh);
      write_kv_bf16_cpu(*ctx_, cache.v.bf16_data(), v_heads_->bf16_data(), batch, t, t_max, dh);
    } else {
      arena_reset(*ctx_);
      float* kf = stage_f32(*ctx_, *k_heads_);
      float* vf = stage_f32(*ctx_, *v_heads_);
      write_kv_f32_cpu(*ctx_, cache.k.data(), kf, batch, t, t_max, dh);
      write_kv_f32_cpu(*ctx_, cache.v.data(), vf, batch, t, t_max, dh);
    }
    arena_reset(*ctx_);
    gemm_nt_bf16(*ctx_, scores_->bf16_data(), true, stage_bf16(*ctx_, *q_heads_),
                 stage_bf16(*ctx_, cache.k), tq, tk, dh, batch, tk, dh, dh, stride_s, stride_q,
                 stride_k, scale, 0.f);
    {
      arena_reset(*ctx_);
      float* scores = stage_f32(*ctx_, *scores_);
      float* attn = arena_f32(*ctx_, attn_->numel());
      softmax_rows_cpu(*ctx_, attn, scores, batch, tk);
      keep_f32(*ctx_, *attn_, attn);
    }
    arena_reset(*ctx_);
    gemm_nn_bf16(*ctx_, context_->bf16_data(), true, stage_bf16(*ctx_, *attn_),
                 stage_bf16(*ctx_, cache.v), tq, dh, tk, batch, dh, tk, dh, stride_q, stride_s,
                 stride_k, 1.f, 0.f);
    {
      arena_reset(*ctx_);
      float* ctx_f = stage_f32(*ctx_, *context_);
      float* merged = arena_f32(*ctx_, merged_->numel());
      merge_heads_cpu(*ctx_, merged, ctx_f, n, tq, heads, dh);
      keep_f32(*ctx_, *merged_, merged);
    }
    output_->copy_from(out_->forward(*merged_));
    cache.t = tk;
    return *output_;
  }

  lay_qkv_host(q_->forward(x_t), k_->forward(x_t), v_->forward(x_t), tq);
  if (use_rope_) {
    rope_qk_cpu(*ctx_, q_heads_->data(), k_heads_->data(), batch, tq, dh, t, false, rope_theta_);
  }
  write_kv_f32_cpu(*ctx_, cache.k.data(), k_heads_->data(), batch, t, t_max, dh);
  write_kv_f32_cpu(*ctx_, cache.v.data(), v_heads_->data(), batch, t, t_max, dh);

  gemm_strided_batched_f32(*ctx_, false, true, tq, tk, dh, batch, scale, q_heads_->data(), dh,
                           stride_q, cache.k.data(), dh, stride_k, 0.f, scores_->data(), tk,
                           stride_s);
  softmax_rows_cpu(*ctx_, attn_->data(), scores_->data(), batch, tk);
  gemm_strided_batched_f32(*ctx_, false, false, tq, dh, tk, batch, 1.f, attn_->data(), tk, stride_s,
                           cache.v.data(), dh, stride_k, 0.f, context_->data(), dh, stride_q);
  merge_heads_cpu(*ctx_, merged_->data(), context_->data(), n, tq, heads, dh);
  output_->copy_from(out_->forward(*merged_));
  cache.t = tk;
  return *output_;
}

const Tensor& MultiHeadAttention::backward_host(const Tensor& grad_output) {
  if (cached_forward_) throw std::invalid_argument("forward_cached");
  if (!output_ || !attn_ || !q_heads_ || !k_heads_ || !v_heads_ ||
      grad_output.shape() != output_->shape()) {
    throw Error("MultiHeadAttention backward shape");
  }
  const int n = grad_output.shape()[0];
  const int time = grad_output.shape()[1];
  const int heads = num_heads_;
  const int kv = num_kv_heads_;
  const int group = heads / kv;
  const int dh = head_dim_;
  const int batch = n * heads;
  const std::vector<int> heads_shape = {n, heads, time, dh};
  const std::vector<int> score_shape = {n, heads, time, time};
  const std::vector<int>& flat_shape = grad_output.shape();

  ensure_activation(d_context_, *ctx_, heads_shape);
  ensure_activation(d_attn_, *ctx_, score_shape);
  ensure_activation(d_scores_, *ctx_, score_shape);
  ensure_activation(d_q_, *ctx_, heads_shape);
  ensure_activation(d_k_, *ctx_, heads_shape);
  ensure_activation(d_v_, *ctx_, heads_shape);
  ensure_activation(q_flat_grad_, *ctx_, {n, time, q_dim_});
  ensure_activation(kv_flat_grad_, *ctx_, {n, time, kv_dim_});
  ensure_activation(grad_pair_, *ctx_, flat_shape);
  ensure_activation(grad_input_, *ctx_, flat_shape);

  const int64_t hidden = grad_output.numel();
  const float scale = 1.f / std::sqrt(static_cast<float>(dh));
  const int64_t stride_qk = static_cast<int64_t>(time) * dh;
  const int64_t stride_s = static_cast<int64_t>(time) * time;

  if (grad_input_->dtype() == DType::BFloat16) {
    const Tensor& d_merged = out_->backward(grad_output);
    {
      arena_reset(*ctx_);
      float* src = stage_f32(*ctx_, d_merged);
      float* dst = arena_f32(*ctx_, d_context_->numel());
      split_heads_cpu(*ctx_, dst, src, n, time, heads, dh);
      keep_f32(*ctx_, *d_context_, dst);
    }
    arena_reset(*ctx_);
    gemm_nt_bf16(*ctx_, d_attn_->bf16_data(), true, stage_bf16(*ctx_, *d_context_),
                 stage_bf16(*ctx_, *v_heads_), time, time, dh, batch, time, dh, dh, stride_s,
                 stride_qk, stride_qk, 1.f, 0.f);
    arena_reset(*ctx_);
    gemm_tn_bf16(*ctx_, d_v_->bf16_data(), true, stage_bf16(*ctx_, *attn_),
                 stage_bf16(*ctx_, *d_context_), time, dh, time, batch, dh, time, dh, stride_qk,
                 stride_s, stride_qk, 1.f, 0.f);
    {
      arena_reset(*ctx_);
      float* probs = stage_f32(*ctx_, *attn_);
      float* dp = stage_f32(*ctx_, *d_attn_);
      float* ds = arena_f32(*ctx_, d_scores_->numel());
      softmax_backward_cpu(*ctx_, ds, probs, dp, static_cast<int64_t>(batch) * time, time, causal_);
      keep_f32(*ctx_, *d_scores_, ds);
    }
    arena_reset(*ctx_);
    gemm_nn_bf16(*ctx_, d_q_->bf16_data(), true, stage_bf16(*ctx_, *d_scores_),
                 stage_bf16(*ctx_, *k_heads_), time, dh, time, batch, dh, time, dh, stride_qk,
                 stride_s, stride_qk, scale, 0.f);
    arena_reset(*ctx_);
    gemm_tn_bf16(*ctx_, d_k_->bf16_data(), true, stage_bf16(*ctx_, *d_scores_),
                 stage_bf16(*ctx_, *q_heads_), time, dh, time, batch, dh, time, dh, stride_qk,
                 stride_s, stride_qk, scale, 0.f);
    if (use_rope_) {
      arena_reset(*ctx_);
      float* dq = stage_f32(*ctx_, *d_q_);
      float* dk = stage_f32(*ctx_, *d_k_);
      rope_qk_cpu(*ctx_, dq, dk, batch, time, dh, 0, true, rope_theta_);
      keep_f32(*ctx_, *d_q_, dq);
      keep_f32(*ctx_, *d_k_, dk);
    }

    const Tensor* dq_src = &*d_q_;
    if (q_norm_) dq_src = &q_norm_->backward(*d_q_);
    {
      arena_reset(*ctx_);
      float* src = stage_f32(*ctx_, *dq_src);
      float* dst = arena_f32(*ctx_, q_flat_grad_->numel());
      merge_heads_cpu(*ctx_, dst, src, n, time, heads, dh);
      keep_f32(*ctx_, *q_flat_grad_, dst);
    }
    const Tensor& gq = q_->backward(*q_flat_grad_);

    const Tensor* dk_src = &*d_k_;
    if (group > 1) {
      ensure_activation(k_kv_, *ctx_, {n, kv, time, dh});
      arena_reset(*ctx_);
      float* src = stage_f32(*ctx_, *d_k_);
      float* dst = arena_f32(*ctx_, k_kv_->numel());
      sum_kv_cpu(*ctx_, dst, src, n, time, kv, group, dh);
      keep_f32(*ctx_, *k_kv_, dst);
      dk_src = &*k_kv_;
      if (k_norm_) dk_src = &k_norm_->backward(*k_kv_);
    } else if (k_norm_) {
      dk_src = &k_norm_->backward(*d_k_);
    }
    {
      arena_reset(*ctx_);
      float* src = stage_f32(*ctx_, *dk_src);
      float* dst = arena_f32(*ctx_, kv_flat_grad_->numel());
      merge_heads_cpu(*ctx_, dst, src, n, time, kv, dh);
      keep_f32(*ctx_, *kv_flat_grad_, dst);
    }
    const Tensor& gk = k_->backward(*kv_flat_grad_);

    const Tensor* dv_src = &*d_v_;
    if (group > 1) {
      ensure_activation(v_kv_, *ctx_, {n, kv, time, dh});
      arena_reset(*ctx_);
      float* src = stage_f32(*ctx_, *d_v_);
      float* dst = arena_f32(*ctx_, v_kv_->numel());
      sum_kv_cpu(*ctx_, dst, src, n, time, kv, group, dh);
      keep_f32(*ctx_, *v_kv_, dst);
      dv_src = &*v_kv_;
    }
    {
      arena_reset(*ctx_);
      float* src = stage_f32(*ctx_, *dv_src);
      float* dst = arena_f32(*ctx_, kv_flat_grad_->numel());
      merge_heads_cpu(*ctx_, dst, src, n, time, kv, dh);
      keep_f32(*ctx_, *kv_flat_grad_, dst);
    }
    const Tensor& gv = v_->backward(*kv_flat_grad_);

    arena_reset(*ctx_);
    float* gqf = stage_f32(*ctx_, gq);
    float* gkf = stage_f32(*ctx_, gk);
    float* gvf = stage_f32(*ctx_, gv);
    float* pair = arena_f32(*ctx_, grad_pair_->numel());
    float* dx = arena_f32(*ctx_, grad_input_->numel());
    launch_add2(*ctx_, pair, gqf, gkf, hidden);
    launch_add2(*ctx_, dx, pair, gvf, hidden);
    keep_f32(*ctx_, *grad_pair_, pair);
    keep_f32(*ctx_, *grad_input_, dx);
    return *grad_input_;
  }

  const Tensor& d_merged = out_->backward(grad_output);
  split_heads_cpu(*ctx_, d_context_->data(), d_merged.data(), n, time, heads, dh);
  // dAttn = dContext * V^T
  gemm_strided_batched_f32(*ctx_, false, true, time, time, dh, batch, 1.f, d_context_->data(), dh,
                           stride_qk, v_heads_->data(), dh, stride_qk, 0.f, d_attn_->data(), time,
                           stride_s);
  // dV = attn^T * dContext
  gemm_strided_batched_f32(*ctx_, true, false, time, dh, time, batch, 1.f, attn_->data(), time,
                           stride_s, d_context_->data(), dh, stride_qk, 0.f, d_v_->data(), dh,
                           stride_qk);
  softmax_backward_cpu(*ctx_, d_scores_->data(), attn_->data(), d_attn_->data(),
                       static_cast<int64_t>(batch) * time, time, causal_);
  // dQ = scale * dScores * K
  gemm_strided_batched_f32(*ctx_, false, false, time, dh, time, batch, scale, d_scores_->data(),
                           time, stride_s, k_heads_->data(), dh, stride_qk, 0.f, d_q_->data(), dh,
                           stride_qk);
  // dK = scale * dScores^T * Q
  gemm_strided_batched_f32(*ctx_, true, false, time, dh, time, batch, scale, d_scores_->data(),
                           time, stride_s, q_heads_->data(), dh, stride_qk, 0.f, d_k_->data(), dh,
                           stride_qk);
  if (use_rope_) {
    rope_qk_cpu(*ctx_, d_q_->data(), d_k_->data(), batch, time, dh, 0, true, rope_theta_);
  }

  const float* dq = d_q_->data();
  if (q_norm_) dq = q_norm_->backward(*d_q_).data();
  merge_heads_cpu(*ctx_, q_flat_grad_->data(), dq, n, time, heads, dh);
  const Tensor& gq = q_->backward(*q_flat_grad_);

  const float* dk = d_k_->data();
  if (group > 1) {
    ensure_activation(k_kv_, *ctx_, {n, kv, time, dh});
    sum_kv_cpu(*ctx_, k_kv_->data(), d_k_->data(), n, time, kv, group, dh);
    dk = k_kv_->data();
    if (k_norm_) dk = k_norm_->backward(*k_kv_).data();
  } else if (k_norm_) {
    dk = k_norm_->backward(*d_k_).data();
  }
  merge_heads_cpu(*ctx_, kv_flat_grad_->data(), dk, n, time, kv, dh);
  const Tensor& gk = k_->backward(*kv_flat_grad_);

  const float* dv = d_v_->data();
  if (group > 1) {
    ensure_activation(v_kv_, *ctx_, {n, kv, time, dh});
    sum_kv_cpu(*ctx_, v_kv_->data(), d_v_->data(), n, time, kv, group, dh);
    dv = v_kv_->data();
  }
  merge_heads_cpu(*ctx_, kv_flat_grad_->data(), dv, n, time, kv, dh);
  const Tensor& gv = v_->backward(*kv_flat_grad_);

  launch_add2(*ctx_, grad_pair_->data(), gq.data(), gk.data(), hidden);
  launch_add2(*ctx_, grad_input_->data(), grad_pair_->data(), gv.data(), hidden);
  return *grad_input_;
}

}  // namespace nn
