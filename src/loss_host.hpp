#pragma once

#include "nn/loss.hpp"

namespace nn {

LossResult softmax_cross_entropy_cpu(Context& ctx, const Tensor& logits, const DeviceIndices& labels);
LossResult sequence_cross_entropy_cpu(Context& ctx, const Tensor& logits, const IndexTensor& labels,
                                      int64_t ignore_index);

}  // namespace nn
