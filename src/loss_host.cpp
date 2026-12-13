#include "loss_host.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "nn/error.hpp"
#include "nn/place.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace nn {

LossResult softmax_cross_entropy_cpu(Context& ctx, const Tensor& logits, const DeviceIndices& labels) {
  if (logits.rank() != 2) throw Error("logits rank");
  const int n = logits.shape()[0];
  const int classes = logits.shape()[1];
  if (n <= 0 || classes <= 1) throw Error("logits shape");
  if (labels.size() != n) throw Error("label count mismatch");

  const std::vector<int64_t> label_host = labels.to_host();
  const int64_t* label_ptr = label_host.data();
  for (int row = 0; row < n; ++row) {
    if (label_ptr[row] < 0 || label_ptr[row] >= static_cast<int64_t>(classes)) {
      throw Error("label out of range");
    }
  }

  bind_device(ctx, Place::Cpu);
  LossResult result{0.f, Tensor(ctx, {n, classes}, DType::Float32, Place::Cpu)};
  const float* logits_ptr = nullptr;
  if (logits.dtype() == DType::BFloat16) {
    arena_reset(ctx);
    logits_ptr = stage_f32(ctx, logits);
  } else {
    logits_ptr = logits.data();
  }
  float* grad_ptr = result.grad_logits.data();
  const float inv_n = 1.f / static_cast<float>(n);

  const int nthreads = pool_of(ctx).num_threads();
  std::vector<double> partial_loss(static_cast<size_t>(nthreads), 0.0);
  const int64_t grain = std::max<int64_t>(1, 2048 / std::max(classes, 1));
  pool_of(ctx).parallel_for_tid(n, grain, [&](int tid, int64_t r0, int64_t r1) {
    double local_loss = 0.0;
    for (int64_t row = r0; row < r1; ++row) {
      const float* row_logits = logits_ptr + row * classes;
      float* row_grad = grad_ptr + row * classes;
      const int64_t label = label_ptr[row];

      float max_logit = -std::numeric_limits<float>::infinity();
      for (int c = 0; c < classes; ++c) {
        if (row_logits[c] > max_logit) max_logit = row_logits[c];
      }
      double sum = 0.0;
      for (int c = 0; c < classes; ++c) {
        const float e = std::expf(row_logits[c] - max_logit);
        row_grad[c] = e;
        sum += static_cast<double>(e);
      }
      const float inv_sum = static_cast<float>(1.0 / sum);
      for (int c = 0; c < classes; ++c) {
        const float prob = row_grad[c] * inv_sum;
        const float indicator = (static_cast<int64_t>(c) == label) ? 1.f : 0.f;
        row_grad[c] = (prob - indicator) * inv_n;
      }
      local_loss +=
          -(static_cast<double>(row_logits[label]) - (static_cast<double>(max_logit) + std::log(sum)));
    }
    partial_loss[static_cast<size_t>(tid)] += local_loss;
  });

  double total_loss = 0.0;
  for (double v : partial_loss) total_loss += v;
  result.loss = static_cast<float>(total_loss / static_cast<double>(n));
  return result;
}

LossResult sequence_cross_entropy_cpu(Context& ctx, const Tensor& logits, const IndexTensor& labels,
                                      int64_t ignore_index) {
  int classes = 0;
  int rows = 0;
  if (logits.rank() == 2) {
    rows = logits.shape()[0];
    classes = logits.shape()[1];
    if (labels.shape().size() != 1 || labels.shape()[0] != rows) throw Error("label shape");
  } else if (logits.rank() == 3) {
    if (labels.shape().size() != 2 || labels.shape()[0] != logits.shape()[0] ||
        labels.shape()[1] != logits.shape()[1]) {
      throw Error("label shape");
    }
    classes = logits.shape()[2];
    rows = static_cast<int>(static_cast<int64_t>(logits.shape()[0]) * logits.shape()[1]);
  } else {
    throw Error("logits rank");
  }
  if (classes <= 1) throw Error("logits shape");

  const std::vector<int64_t> label_host = labels.to_host();
  const int64_t* label_ptr = label_host.data();
  int n_valid = 0;
  for (int row = 0; row < rows; ++row) {
    const int64_t label = label_ptr[row];
    if (label == ignore_index) continue;
    if (label < 0 || label >= static_cast<int64_t>(classes)) throw Error("label out of range");
    ++n_valid;
  }

  bind_device(ctx, Place::Cpu);
  LossResult result{0.f, Tensor(ctx, logits.shape(), DType::Float32, Place::Cpu)};
  if (n_valid == 0) {
    result.grad_logits.zero();
    return result;
  }

  const float* logits_ptr = nullptr;
  if (logits.dtype() == DType::BFloat16) {
    arena_reset(ctx);
    logits_ptr = stage_f32(ctx, logits);
  } else {
    logits_ptr = logits.data();
  }
  float* grad_ptr = result.grad_logits.data();
  const float inv_n = 1.f / static_cast<float>(n_valid);

  const int nthreads = pool_of(ctx).num_threads();
  std::vector<double> partial_loss(static_cast<size_t>(nthreads), 0.0);
  const int64_t grain = std::max<int64_t>(1, 2048 / std::max(classes, 1));
  pool_of(ctx).parallel_for_tid(rows, grain, [&](int tid, int64_t r0, int64_t r1) {
    double local_loss = 0.0;
    for (int64_t row = r0; row < r1; ++row) {
      float* row_grad = grad_ptr + row * classes;
      const int64_t label = label_ptr[row];
      if (label == ignore_index) {
        std::memset(row_grad, 0, static_cast<size_t>(classes) * sizeof(float));
        continue;
      }
      const float* row_logits = logits_ptr + row * classes;
      float max_logit = -std::numeric_limits<float>::infinity();
      for (int c = 0; c < classes; ++c) {
        if (row_logits[c] > max_logit) max_logit = row_logits[c];
      }
      double sum = 0.0;
      for (int c = 0; c < classes; ++c) {
        const float e = std::expf(row_logits[c] - max_logit);
        row_grad[c] = e;
        sum += static_cast<double>(e);
      }
      const float inv_sum = static_cast<float>(1.0 / sum);
      for (int c = 0; c < classes; ++c) {
        const float prob = row_grad[c] * inv_sum;
        const float indicator = (static_cast<int64_t>(c) == label) ? 1.f : 0.f;
        row_grad[c] = (prob - indicator) * inv_n;
      }
      local_loss +=
          -(static_cast<double>(row_logits[label]) - (static_cast<double>(max_logit) + std::log(sum)));
    }
    partial_loss[static_cast<size_t>(tid)] += local_loss;
  });

  double total_loss = 0.0;
  for (double v : partial_loss) total_loss += v;
  result.loss = static_cast<float>(total_loss / static_cast<double>(n_valid));
  return result;
}

}  // namespace nn
